"""RAG-B2-v2 训练脚本（全量库版，1~7 天预见期，真实降雨）。

与 v1（train_rag_b2.py）的区别：
  - 检索库：retrieval_library_full.pt（训练期每天一条，含普通日）
  - qkey 管线：每条样本的检索 key = [过去31天标准化径流(31) + 未来7天标准化降雨预报(7)]，
    数据直接计算（不依赖模型权重），训练/建库/评估三端同一公式
  - 泄漏控制：soft_retrieve_full 的 target_dates 行级截断（条目日+7 <= T）

模型结构、损失、冻结策略、优化器、lr schedule 与 v1 完全一致（对照组 no_retrieval
不重训，直接复用 v1 权重 epsmodel/rag_b2_no_retrieval/eps_rag_b2_epoch_400.pt）。

用法（逐行执行）：
  python -m codes.train_rag_b2_v2 --config config/rag_config_b2_drum.yaml --limit 8 --epochs 1  # 冒烟
  python -m codes.train_rag_b2_v2 --config config/rag_config_b2_drum.yaml --tau 0.1 \
      --save_dir epsmodel/rag_b2_v2_soft --device cuda:1
"""
import argparse
import logging
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from pathlib import Path
from tqdm import tqdm

from codes.rag_config import load_config
from codes.create_data import create_X
from codes.create_data_exp2 import create_X_forecast, create_Y_seq, ForecastDataset
from codes.load_forcing import load_forcing
from codes.load_discharge import load_discharge
from codes.load_attribute import load_attribute
from codes.get_normal_attribute import get_normal_attribute
from codes.check_basin_start_date import check_basin_start_date
from codes.predefined_stats import get_mean_std_values
from codes.diffusion import Diffusion
from codes.epsilon_conditional_rag_b2 import (
    EpsModel_RAG_B2, load_rag_b2_from_pretrained, freeze_encoder_b2)
from codes.precompute_library_full import load_library_full
from codes.retrieval_full import make_qkey

_FORCING_SOURCES = {
    "daymet": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
    "nldas": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
    "maurer": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
}


class ForecastDatasetV2(torch.utils.data.Dataset):
    """v2 数据集：v1 的 (X, Xf, Y, target_date) + qkey [38]。"""

    def __init__(self, x, xf, y, qkeys, target_dates):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.xf = torch.tensor(xf, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.qkeys = torch.tensor(qkeys, dtype=torch.float32)
        self.target_dates = target_dates
        self.len = self.x.shape[0]

    def __getitem__(self, idx):
        return (self.x[idx], self.xf[idx], self.y[idx],
                self.qkeys[idx], self.target_dates[idx])

    def __len__(self):
        return self.len


def prepare_basins_v2(cfg, time_step, forecast_step, batch_size, basin_ids=None):
    """v2 训练数据：每条样本 (X[365,15], X_f[7], Y[7], qkey[38], target_date)。

    qkey = concat(discharge_z[t-30:t+1] (31), Xf[i] (7))，
    其中 t = time_step-1+i 为发布时刻在 discharge 序列中的索引。
    与建库端 build_basin_entries 的 key 公式完全一致。
    """
    camels_path = Path(cfg.data.camels_path)
    basin_list = np.loadtxt(cfg.data.basin_list, dtype=str, encoding="utf-8").tolist()
    path_attribute = camels_path / "camels_attributes"
    normal_attribute = get_normal_attribute(basin_list, path_attribute)
    mean_std_values = get_mean_std_values(dict(cfg.data.date_ranges))

    data_dir = camels_path / "usgs_streamflow"
    records = []
    for basin in basin_list:
        if basin_ids is not None and int(basin) not in basin_ids:
            continue
        start_date = check_basin_start_date(basin, data_dir)
        if start_date is None:
            print(f"[skip] basin {basin}: start_date not found")
            continue

        adjusted = dict(cfg.data.date_ranges)
        if start_date != pd.Timestamp("1980-01-01"):
            adjusted["train_start"] = start_date.strftime("%Y-%m-%dT00:00:00")

        try:
            forcing, area = load_forcing(camels_path, basin, is_train=True, is_valid=False,
                                         date_ranges=adjusted, forcing_sources=_FORCING_SOURCES,
                                         mean_std_values=mean_std_values)
            discharge = load_discharge(camels_path, basin, area, is_train=True,
                                       is_valid=False, date_ranges=adjusted)
        except (RuntimeError, FileNotFoundError) as e:
            print(f"[skip] basin {basin}: {e}")
            continue

        Y = np.array(create_Y_seq(discharge, time_step, forecast_step))
        n = len(Y)
        if n == 0:
            print(f"[skip] basin {basin}: 训练期天数不足")
            continue
        X = np.array(create_X(forcing, time_step))[:n]
        Xf = np.array(create_X_forecast(forcing, time_step, forecast_step, prcp_col=0))[:n]
        if len(X) != n or len(Xf) != n:
            raise ValueError(f"basin {basin}: 长度不一致 X={len(X)} Xf={len(Xf)} Y={n}")

        daily_dates = pd.date_range(start=pd.Timestamp(adjusted["train_start"][:10]),
                                    periods=len(discharge), freq="D")
        target_dates = daily_dates[time_step - 1: time_step - 1 + n].strftime("%Y-%m-%d").to_numpy()

        # ---- qkey：过去31天标准化径流 + 未来7天标准化降雨 ----
        # 必须在 bad 过滤之前按原始位置计算：过滤会使样本位置漂移，
        # 且过滤后 Xf 行数与 n 不再相等（会 shape 崩溃或静默错位）
        r_mean, r_std = float(np.mean(discharge)), float(np.std(discharge)) + 1e-8
        dis_z = (np.asarray(discharge, dtype=np.float64) - r_mean) / r_std
        idx = np.arange(n)[:, None] + np.arange(time_step - 31, time_step)[None, :]  # [n,31]
        runoff31 = dis_z[idx]
        qkeys = make_qkey(runoff31, np.asarray(Xf, dtype=np.float64))

        bad = (Y < 0).any(axis=1) | np.isnan(Y).any(axis=1)
        if bad.any():
            keep = ~bad
            X, Xf, Y, target_dates, qkeys = (X[keep], Xf[keep], Y[keep],
                                              target_dates[keep], qkeys[keep])
        if len(Y) == 0:
            print(f"[skip] basin {basin}: no valid samples")
            continue

        loader = torch.utils.data.DataLoader(
            ForecastDatasetV2(X, Xf, Y, qkeys, target_dates.tolist()),
            batch_size=batch_size, shuffle=True, drop_last=True)

        static = torch.tensor(load_attribute(basin, normal_attribute), dtype=torch.float32)
        records.append({
            "basin": basin,
            "loader": loader,
            "static": static,
            "std": float(np.std(discharge)),
        })

    return records


def rag_b2_v2_loss(model, diffusion, library, basin, x0, forecast, c, xs, q_std,
                   tau, target_dates, qkeys, ref_dropout=0.0, random_retrieval=False):
    """v2 条件损失：与 v1 相同的噪声 MSE，检索换成全量库 soft_retrieve_full。
    ref_dropout>0：训练期以该概率将整条参考（7 天联合）置零——检索 dropout，
    防止模型过度依赖检索通道，并使推理期"关闭检索"消融不再 OOD 崩溃。
    random_retrieval=True：Random 内容消融——参考在有效条目中均匀随机抽取，
    与形态相似度无关（RATD Table-3 对照），隔离检索内容价值 vs 额外容量。"""
    device = x0.device
    B = x0.shape[0]
    t = torch.randint(0, diffusion.n_steps, (B,), dtype=torch.long, device=device)
    noise = torch.randn_like(x0)
    xt = diffusion.q_sample(x0, t, eps=noise)

    t_emb = model.time_embedding(t / float(diffusion.n_steps))
    xd_emb, xs_emb = model.encode(c, xs)

    history_dis = None
    if library is not None:
        history_dis, _ = library.soft_retrieve_full(basin, qkeys, tau=tau,
                                                    target_dates=target_dates,
                                                    random=random_retrieval)
        if history_dis is not None and ref_dropout > 0.0:
            drop = (torch.rand(B, 1, device=device) < ref_dropout).float()
            history_dis = history_dis * (1.0 - drop)

    eps_theta = model.decode(xt, t_emb, xd_emb, xs_emb, forecast, history_dis=history_dis)

    weight = 1.0 / (q_std + 1e-8) ** 2
    loss = (weight * (noise - eps_theta) ** 2).mean()
    return loss


def train_rag_b2_v2(cfg, records, model, diffusion, library, save_dir, device,
                    epochs, lr_schedule, tau, logger, start_epoch=0,
                    ref_dropout=0.0, random_retrieval=False):
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable, lr=cfg.train.lr, betas=(0.9, 0.999), eps=1e-8,
                            weight_decay=0.01)

    for schedule_epoch, new_lr in lr_schedule:
        if start_epoch >= schedule_epoch:
            for pg in optimizer.param_groups:
                pg["lr"] = new_lr

    for epoch in range(start_epoch, epochs):
        for schedule_epoch, new_lr in lr_schedule:
            if epoch == schedule_epoch:
                for pg in optimizer.param_groups:
                    pg["lr"] = new_lr
                logger.info(f"Epoch {epoch + 1}/{epochs}: LR -> {new_lr:.1e}")
                break

        epoch_loss = []
        for rec in tqdm(records, desc=f"Train Epoch {epoch + 1}/{epochs}"):
            basin = rec["basin"]
            q_std = rec["std"]
            for rain, xf, runoff, qkey, tdates in rec["loader"]:
                optimizer.zero_grad()
                rain = rain.to(device)
                xf = xf.to(device)
                runoff = runoff.to(device)
                qkey = qkey.to(device)
                xs = rec["static"].to(device).unsqueeze(0).expand(runoff.shape[0], -1)

                loss = rag_b2_v2_loss(model, diffusion, library, basin, runoff, xf,
                                       rain, xs, q_std, tau, tdates, qkey,
                                       ref_dropout=ref_dropout,
                                       random_retrieval=random_retrieval)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                optimizer.step()
                epoch_loss.append(loss.item())

        avg = float(np.mean(epoch_loss))
        ckpt_path = os.path.join(save_dir, f"eps_rag_b2_epoch_{epoch + 1}.pt")
        torch.save(model.state_dict(), ckpt_path)
        logger.info(f"Epoch {epoch + 1}/{epochs}, loss={avg:.6f}, "
                    f"lr={optimizer.param_groups[0]['lr']:.1e}, saved={ckpt_path}")


def main():
    ap = argparse.ArgumentParser(description="RAG-B2-v2 全量库训练")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="rag_data")
    ap.add_argument("--library_path", type=str, default=None)
    ap.add_argument("--save_dir", type=str, default="epsmodel/rag_b2_v2_soft")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--basin_ids", type=str, default=None,
                    help="只训指定流域，逗号分隔 ID（提前过滤，跳过无关流域加载）")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--tau", type=float, default=0.03,
                    help="全量库余弦相似度温度。实测 38 维 key 的相似度头部平坦："
                         "tau=0.1 时 top50 条目仅占 39% 权重（参考被稀释成库均值，"
                         "重演 v1 磨平病）；tau=0.03 时 top50 占 ~97%（集中但保留"
                         "邻域多样性）；tau=0.01 时 top1 独裁（单条噪声风险）。默认 0.03")
    ap.add_argument("--ref_dropout", type=float, default=0.0,
                    help="训练期以该概率将检索参考整行置零（检索 dropout，0=关闭）。"
                         "防过度依赖检索通道，使推理期关检索消融不再 OOD 崩溃。"
                         "默认 0：保持与 v1 单变量对照（只改库）")
    ap.add_argument("--random_retrieval", type=int, default=0,
                    help="1=Random 内容消融：训练期参考在有效条目中均匀随机抽取"
                         "（RATD Table-3 对照），隔离检索内容价值 vs 额外容量。"
                         "评估时须用同目录的 random 参考（评估脚本 --random_retrieval 1）")
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--start_epoch", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False

    cfg = load_config(args.config)
    cfg.data.out_dir = args.out_dir

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(message)s",
                        handlers=[logging.FileHandler("log_rag_b2_v2_train.log"),
                                  logging.StreamHandler()])
    logger = logging.getLogger("train_rag_b2_v2")

    device = torch.device(args.device)
    time_step = int(cfg.data.time_step)
    forecast_step = int(cfg.data.forecast_step)
    batch_size = args.batch_size or int(cfg.train.batch_size)
    epochs = args.epochs if args.epochs is not None else int(cfg.train.epochs)
    lr_schedule = [tuple(v) for v in cfg.train.lr_schedule]

    want_ids = None
    if args.basin_ids:
        want_ids = set(int(b) for b in args.basin_ids.split(",") if b.strip())
    records = prepare_basins_v2(cfg, time_step, forecast_step, batch_size, basin_ids=want_ids)
    if args.limit:
        records = records[: args.limit]
    logger.info(f"Prepared {len(records)} basins")

    model = EpsModel_RAG_B2(input_size=cfg.model_b2.input_size,
                            static_attr_len=cfg.model_b2.static_attr_len,
                            hidden_size=cfg.model_b2.hidden_size,
                            emb_dim=cfg.model_b2.emb_dim,
                            future_step=cfg.model_b2.future_step,
                            forecast_step=cfg.model_b2.forecast_step,
                            forecast_emb_dim=cfg.model_b2.forecast_emb_dim,
                            n_heads=cfg.model_b2.n_heads).to(device)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device))
        logger.info(f"Resumed from {args.resume} (start_epoch={args.start_epoch})")
    else:
        pretrained = torch.load(cfg.data.pretrained_conditional, map_location=device)
        model = load_rag_b2_from_pretrained(model, pretrained)
    freeze_encoder_b2(model, freeze_mode=cfg.train.freeze_mode)

    diffusion = Diffusion(eps_model=model, n_steps=int(cfg.train.n_steps), device=device)

    lib_path = args.library_path or os.path.join(args.out_dir, "retrieval_library_full.pt")
    library = load_library_full(lib_path)
    logger.info(f"Loaded FULL retrieval library from {lib_path} "
                f"({len(library.dis)} basins)")

    os.makedirs(args.save_dir, exist_ok=True)
    train_rag_b2_v2(cfg, records, model, diffusion, library, args.save_dir, device, epochs,
                    lr_schedule, args.tau, logger, start_epoch=args.start_epoch,
                    ref_dropout=args.ref_dropout,
                    random_retrieval=bool(args.random_retrieval))


if __name__ == "__main__":
    main()
