"""实验二：RAG-DRUM-B2 训练脚本（1~7 天预见期，真实降雨）。

与实验一（train_rag_b.py）的区别：
  - 数据：每条样本 (X[365,15], X_f[7], Y[7])，X_f 为未来 7 天降水预报；
  - 模型：EpsModel_RAG_B2（future_step=7 + forecast 分支）；
  - 检索：RetrievalLibraryB2（参考 = 洪峰后 7 天径流序列），全程软加权；
  - 冻结：encoder_only（仅冻结编码器，decoder/forecast/检索可训练）。

损失：DRUM 噪声预测 MSE（逆方差加权 1/q_std^2），7 维输出端到端训练。

用法（工作目录 = repo 根目录，逐行执行）：
  python -m codes.train_rag_b2 --limit 8 --epochs 1              # 冒烟：前 8 流域，1 epoch
  python -m codes.train_rag_b2 --retrieval_mode no_retrieval ... # DRUM 实验二基线
  python -m codes.train_rag_b2 --retrieval_mode soft ...         # RAG-B2（软检索）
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
from codes.precompute_library_b2 import load_library_b2

_FORCING_SOURCES = {
    "daymet": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
    "nldas": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
    "maurer": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
}


def prepare_basins_b2(cfg, time_step, forecast_step, batch_size):
    """实验二训练数据：每条样本 (X[365,15], X_f[7], Y[7][, target_date])。

    返回 list[dict]，每项含 basin/loader/static/std。
    target_date 为预报发布时刻（窗口最后一天），用于检索无未来泄漏排除。
    """
    camels_path = Path(cfg.data.camels_path)
    basin_list = np.loadtxt(cfg.data.basin_list, dtype=str, encoding="utf-8").tolist()
    path_attribute = camels_path / "camels_attributes"
    normal_attribute = get_normal_attribute(basin_list, path_attribute)
    mean_std_values = get_mean_std_values(dict(cfg.data.date_ranges))

    data_dir = camels_path / "usgs_streamflow"
    records = []
    for basin in basin_list:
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
            discharge = load_discharge(camels_path, basin, area, is_train=True, is_valid=False,
                                       date_ranges=adjusted)
        except (RuntimeError, FileNotFoundError) as e:
            print(f"[skip] basin {basin}: {e}")
            continue

        Y = np.array(create_Y_seq(discharge, time_step, forecast_step))        # [N,7]
        n = len(Y)
        if n == 0:
            print(f"[skip] basin {basin}: 训练期天数不足（<{time_step + forecast_step}天）")
            continue
        # 实验二窗口比实验一少 forecast_step 个（需预留未来 7 天），X/Xf 截断到与 Y 对齐
        X = np.array(create_X(forcing, time_step))[:n]                          # [N,365,15]
        Xf = np.array(create_X_forecast(forcing, time_step, forecast_step, prcp_col=0))[:n]  # [N,7]
        if len(X) != n or len(Xf) != n:
            raise ValueError(f"basin {basin}: forcing/discharge 长度不一致 X={len(X)} Xf={len(Xf)} Y={n}")

        daily_dates = pd.date_range(start=pd.Timestamp(adjusted["train_start"][:10]),
                                    periods=len(discharge), freq="D")
        target_dates = daily_dates[time_step - 1: time_step - 1 + n].strftime("%Y-%m-%d").to_numpy()

        bad = (Y < 0).any(axis=1) | np.isnan(Y).any(axis=1)
        if bad.any():
            X = np.delete(X, np.where(bad)[0], axis=0)
            Xf = np.delete(Xf, np.where(bad)[0], axis=0)
            Y = np.delete(Y, np.where(bad)[0], axis=0)
            target_dates = np.delete(target_dates, np.where(bad)[0], axis=0)
        if len(Y) == 0:
            print(f"[skip] basin {basin}: no valid samples")
            continue

        loader = torch.utils.data.DataLoader(
            ForecastDataset(X, Xf, Y, target_dates.tolist()),
            batch_size=batch_size, shuffle=True, drop_last=True)

        static = torch.tensor(load_attribute(basin, normal_attribute), dtype=torch.float32)

        records.append({
            "basin": basin,
            "loader": loader,
            "static": static,
            "std": float(np.std(discharge)),
        })

    return records


def rag_b2_loss(model, diffusion, library, basin, x0, forecast, c, xs, q_std,
                tau, retrieval_mode, target_dates):
    """实验二条件损失：7 维噪声预测 MSE（可选软检索增强）。"""
    device = x0.device
    B = x0.shape[0]
    t = torch.randint(0, diffusion.n_steps, (B,), dtype=torch.long, device=device)
    noise = torch.randn_like(x0)
    xt = diffusion.q_sample(x0, t, eps=noise)

    t_emb = model.time_embedding(t / float(diffusion.n_steps))
    xd_emb, xs_emb = model.encode(c, xs)                     # 历史 365 天上下文

    history_dis = None
    if retrieval_mode == "soft":
        q_ctx = model.forecast_ctx(c[:, -31:, :], xs, forecast)   # [B,384]
        q_dis = model.q_dis_proj(q_ctx)                            # [B,4]
        history_dis, _ = library.soft_retrieve(basin, q_dis,
                                               target_dates=target_dates, tau=tau)

    eps_theta = model.decode(xt, t_emb, xd_emb, xs_emb, forecast, history_dis=history_dis)

    weight = 1.0 / (q_std + 1e-8) ** 2
    loss = (weight * (noise - eps_theta) ** 2).mean()
    return loss


def train_rag_b2(cfg, records, model, diffusion, library, save_dir, device,
                 epochs, lr_schedule, tau, retrieval_mode, logger, start_epoch=0):
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable, lr=cfg.train.lr, betas=(0.9, 0.999), eps=1e-8,
                            weight_decay=0.01)

    # 续训时先把 lr 对齐到 schedule 中 start_epoch 所处区间的值
    for schedule_epoch, new_lr in lr_schedule:
        if start_epoch >= schedule_epoch:
            for pg in optimizer.param_groups:
                pg["lr"] = new_lr

    train_loss = []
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
            for rain, xf, runoff, tdates in rec["loader"]:
                optimizer.zero_grad()
                rain = rain.to(device)
                xf = xf.to(device)
                runoff = runoff.to(device)
                xs = rec["static"].to(device).unsqueeze(0).expand(runoff.shape[0], -1)
                target_dates = tdates if retrieval_mode == "soft" else None

                loss = rag_b2_loss(model, diffusion, library, basin, runoff, xf, rain,
                                   xs, q_std, tau, retrieval_mode, target_dates)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                optimizer.step()
                epoch_loss.append(loss.item())

        avg = float(np.mean(epoch_loss))
        train_loss.append(avg)
        ckpt_path = os.path.join(save_dir, f"eps_rag_b2_epoch_{epoch + 1}.pt")
        torch.save(model.state_dict(), ckpt_path)
        logger.info(f"Epoch {epoch + 1}/{epochs}, loss={avg:.6f}, "
                    f"lr={optimizer.param_groups[0]['lr']:.1e}, saved={ckpt_path}")

    return train_loss


def main():
    ap = argparse.ArgumentParser(description="RAG-DRUM-B2 实验二训练")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="rag_data")
    ap.add_argument("--library_path", type=str, default=None)
    ap.add_argument("--save_dir", type=str, default="epsmodel/rag_b2")
    ap.add_argument("--limit", type=int, default=0, help=">0 时仅用前 N 个流域（冒烟）")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--retrieval_mode", type=str, default="soft",
                    choices=["soft", "no_retrieval"],
                    help="soft=全程软加权检索；no_retrieval=DRUM 实验二基线")
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", type=str, default=None,
                    help="断点续训 checkpoint 路径（如 epsmodel/rag_b2_soft/eps_rag_b2_epoch_87.pt）")
    ap.add_argument("--start_epoch", type=int, default=0,
                    help="续训起始 epoch（0-based，87 表示从第 88 轮开始）")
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
                        handlers=[logging.FileHandler("log_rag_b2_train.log"),
                                  logging.StreamHandler()])
    logger = logging.getLogger("train_rag_b2")

    device = torch.device(args.device)
    time_step = int(cfg.data.time_step)
    forecast_step = int(cfg.data.forecast_step)
    batch_size = args.batch_size or int(cfg.train.batch_size)
    epochs = args.epochs if args.epochs is not None else int(cfg.train.epochs)
    lr_schedule = [tuple(v) for v in cfg.train.lr_schedule]
    tau = args.tau if args.tau is not None else float(cfg.retrieval.tau)

    records = prepare_basins_b2(cfg, time_step, forecast_step, batch_size)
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
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"decoder_in={model.decoder_in}, future_step={model.future_step}, "
                f"trainable params={n_trainable}")

    diffusion = Diffusion(eps_model=model, n_steps=int(cfg.train.n_steps), device=device)

    library = None
    if args.retrieval_mode != "no_retrieval":
        lib_path = args.library_path or os.path.join(args.out_dir, "retrieval_library_b2.pt")
        library = load_library_b2(lib_path)
        logger.info(f"Loaded retrieval library B2 from {lib_path}")

    os.makedirs(args.save_dir, exist_ok=True)
    train_rag_b2(cfg, records, model, diffusion, library, args.save_dir, device, epochs,
                 lr_schedule, tau, args.retrieval_mode, logger, start_epoch=args.start_epoch)


if __name__ == "__main__":
    main()
