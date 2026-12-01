"""阶段三 (3.2)：方案A RAG-DRUM 分阶段训练脚本。

阶段一（precompute_library.py）已冻结编码器并预计算检索库 c_i。
阶段二（本脚本）从 DRUM 预训练 checkpoint 初始化解码器，仅训练 decoder_lstm / MLP / fc。

损失：DRUM 噪声预测 MSE（逆方差加权，1/q_std^2）；
可选：对洪峰径流超过该流域 Q95 的样本赋予 extreme_loss_weight 权重（消融点）。

用法（工作目录 = repo 根目录，逐行执行）：
  python -m codes.train_rag --limit 8                # 冒烟：前 8 个流域，1 个 epoch
  python -m codes.train_rag --epochs 200             # 全量 531 流域分阶段训练
"""
import argparse
import json
import logging
import os
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from pathlib import Path
from tqdm import tqdm

from codes.rag_config import load_config, REPO_ROOT
from codes.create_data import create_X, create_Y, TimeseriesDataset
from codes.load_forcing import load_forcing
from codes.load_discharge import load_discharge
from codes.load_attribute import load_attribute
from codes.get_normal_attribute import get_normal_attribute
from codes.check_basin_start_date import check_basin_start_date
from codes.predefined_stats import get_mean_std_values
from codes.diffusion import Diffusion
from codes.epsilon_conditional_rag import EpsModel_RAG, load_rag_from_pretrained, freeze_encoder
from codes.precompute_library import load_library

_FORCING_SOURCES = {
    "daymet": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
    "nldas": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
    "maurer": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
}

_C_RET_DIM = 384


def prepare_basins(cfg, time_step, batch_size, include_target_dates=False):
    """镜像 DRUM 的 pre_data 数据加载，但返回与 DataLoader 一一对齐的流域元数据。

    返回 list[dict]，每项含：
      basin          : 流域 ID
      loader         : DataLoader（(forcing[B,T,15], runoff[B,1])；
                       include_target_dates=True 时额外返回目标日期）
      static         : 静态属性 [27]（CPU）
      std            : 径流标准差（逆方差加权 q_std）
      std_threshold  : daymet prcp 的标准化 Q90 阈值（用于 φ_ext）
      q_dis95        : 径流 Q95（用于极端样本损失加权）
    """
    camels_path = Path(cfg.data.camels_path)
    basin_list = np.loadtxt(cfg.data.basin_list, dtype=str, encoding="utf-8").tolist()
    path_attribute = camels_path / "camels_attributes"
    normal_attribute = get_normal_attribute(basin_list, path_attribute)
    mean_std_values = get_mean_std_values(dict(cfg.data.date_ranges))

    ms_daymet_prcp = mean_std_values["daymet"]["prcp(mm/day)"]
    prcp_mean, prcp_std = ms_daymet_prcp["mean"], ms_daymet_prcp["std"]

    thresholds = json.load(open(Path(cfg.data.out_dir) / "basin_thresholds.json", encoding="utf-8"))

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

        X = np.array(create_X(forcing, time_step))
        Y = np.array(create_Y(discharge, time_step))
        # create_Y 使用窗口最后一天作为目标，因此目标日期有相同的 time_step-1 天偏移。
        daily_dates = pd.date_range(start=pd.Timestamp(adjusted["train_start"][:10]),
                                    periods=len(discharge), freq="D")
        target_dates = daily_dates[time_step - 1:].strftime("%Y-%m-%d").to_numpy()
        if len(target_dates) != len(Y):
            raise ValueError(f"basin {basin}: target dates and labels are not aligned")

        neg_idx = np.where(Y < 0)[0]
        if len(neg_idx) > 0:
            X = np.delete(X, neg_idx, axis=0)
            Y = np.delete(Y, neg_idx, axis=0)
            target_dates = np.delete(target_dates, neg_idx, axis=0)
        nan_idx = np.where(np.isnan(Y))[0]
        if len(nan_idx) > 0:
            X = np.delete(X, nan_idx, axis=0)
            Y = np.delete(Y, nan_idx, axis=0)
            target_dates = np.delete(target_dates, nan_idx, axis=0)
        if len(Y) == 0:
            print(f"[skip] basin {basin}: no valid samples")
            continue

        dates_for_dataset = target_dates.tolist() if include_target_dates else None
        loader = torch.utils.data.DataLoader(
            TimeseriesDataset(X, Y, dates_for_dataset),
            batch_size=batch_size, shuffle=True, drop_last=True)

        static = torch.tensor(load_attribute(basin, normal_attribute), dtype=torch.float32)

        th = thresholds.get(basin, {})
        q_rain90 = th.get("q_rain90", float("nan"))
        q_dis95 = th.get("q_dis95", float("nan"))
        if not np.isfinite(q_rain90):
            std_threshold = float("inf")
        else:
            std_threshold = (q_rain90 - prcp_mean) / prcp_std
        if not np.isfinite(q_dis95):
            q_dis95 = float("inf")

        records.append({
            "basin": basin,
            "loader": loader,
            "static": static,
            "std": float(np.std(Y)),
            "std_threshold": float(std_threshold),
            "q_dis95": float(q_dis95),
        })

    return records


def _safe_retrieve(library, basin, q_emb, q_phi, top_k, tau, random=False,
                   random_seed=0, query_window_len=365):
    """带兜底的检索：流域不在候选池或无事件时返回零 c_ret。"""
    device = q_emb.device
    B = q_emb.shape[0]
    c_ret = torch.zeros(B, _C_RET_DIM, device=device)
    if basin not in library.pools:
        return c_ret
    n_events = sum(int(library.c[s].shape[0]) for s in library.pools[basin] if s in library.c)
    if n_events == 0:
        return c_ret
    eff_k = min(int(top_k), n_events)
    c_ret, _, _ = library.retrieve(basin, q_emb, q_phi, eff_k, tau, random=random,
                                   random_seed=random_seed, query_window_len=query_window_len)
    return c_ret


def rag_loss(model, diffusion, library, basin, x0, c, xs, q_std, std_threshold,
             q_dis95, top_k, tau, extreme_weight, random_retrieval):
    """方案A 条件损失：检索增强的噪声预测 MSE（可选极端样本加权）。"""
    device = x0.device
    B = x0.shape[0]
    n_steps = diffusion.n_steps
    t = torch.randint(0, n_steps, (B,), dtype=torch.long, device=device)
    noise = torch.randn_like(x0)
    xt = diffusion.q_sample(x0, t, eps=noise)

    t_emb = model.time_embedding(t / float(n_steps))
    xd_emb, xs_emb = model.encode(c, xs)
    q_emb = torch.cat([xd_emb, xs_emb], dim=1)          # [B, 384]
    q_phi = (c[:, :, 0] > std_threshold).sum(dim=1).float().unsqueeze(1)  # [B,1] φ_ext

    c_ret = _safe_retrieve(library, basin, q_emb, q_phi, top_k, tau, random=random_retrieval)

    eps_theta = model.decode(xt, t_emb, xd_emb, xs_emb, c_ret)

    weight = 1.0 / (q_std + 1e-8) ** 2
    sample_weight = torch.where(x0[:, 0] > q_dis95, extreme_weight, 1.0).unsqueeze(1)
    loss = (weight * sample_weight * (noise - eps_theta) ** 2).mean()
    return loss


def train_rag(cfg, records, model, diffusion, library, save_dir, device,
              epochs, lr_schedule, top_k, tau, extreme_weight, random_retrieval, logger):
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable, lr=cfg.train.lr, betas=(0.9, 0.999), eps=1e-8,
                            weight_decay=0.01)

    train_loss = []
    for epoch in range(epochs):
        for schedule_epoch, new_lr in lr_schedule:
            if epoch == schedule_epoch:
                for pg in optimizer.param_groups:
                    pg["lr"] = new_lr
                logger.info(f"Epoch {epoch + 1}/{epochs}: LR -> {new_lr:.1e}")
                break

        epoch_loss = []
        for rec in tqdm(records, desc=f"Train Epoch {epoch + 1}/{epochs}"):
            basin = rec["basin"]
            std_threshold = rec["std_threshold"]
            q_dis95 = rec["q_dis95"]
            q_std = rec["std"]
            for rain, runoff in rec["loader"]:
                optimizer.zero_grad()
                rain = rain.to(device)
                runoff = runoff.to(device)
                xs = rec["static"].to(device).unsqueeze(0).expand(runoff.shape[0], -1)

                loss = rag_loss(model, diffusion, library, basin, runoff, rain, xs, q_std,
                                std_threshold, q_dis95, top_k, tau, extreme_weight,
                                random_retrieval)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                optimizer.step()
                epoch_loss.append(loss.item())

        avg = float(np.mean(epoch_loss))
        train_loss.append(avg)
        ckpt_path = os.path.join(save_dir, f"eps_rag_epoch_{epoch + 1}.pt")
        torch.save(model.state_dict(), ckpt_path)
        logger.info(f"Epoch {epoch + 1}/{epochs}, loss={avg:.6f}, "
                    f"lr={optimizer.param_groups[0]['lr']:.1e}, saved={ckpt_path}")

    return train_loss


def main():
    ap = argparse.ArgumentParser(description="RAG-DRUM 分阶段训练")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="rag_data")
    ap.add_argument("--library_path", type=str, default=None)
    ap.add_argument("--save_dir", type=str, default="epsmodel/rag")
    ap.add_argument("--limit", type=int, default=0, help=">0 时仅用前 N 个流域（冒烟）")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--extreme_weight", type=float, default=None)
    ap.add_argument("--random_retrieval", action="store_true", help="消融1：候选池内随机 k 采样")
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = load_config(args.config)
    # 让 prepare_basins 能定位阈值文件
    cfg.data.out_dir = args.out_dir

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(message)s",
                        handlers=[logging.FileHandler("log_rag_train.log"),
                                  logging.StreamHandler()])
    logger = logging.getLogger("train_rag")

    device = torch.device(args.device)
    time_step = int(cfg.data.time_step)
    batch_size = args.batch_size or int(cfg.train.batch_size)
    epochs = args.epochs if args.epochs is not None else int(cfg.train.epochs)
    lr_schedule = [tuple(v) for v in cfg.train.lr_schedule]
    top_k = args.k if args.k is not None else int(cfg.retrieval.top_k)
    tau = args.tau if args.tau is not None else float(cfg.retrieval.tau)
    extreme_weight = args.extreme_weight if args.extreme_weight is not None \
        else float(cfg.train.extreme_loss_weight)

    # 1) 数据
    records = prepare_basins(cfg, time_step, batch_size)
    if args.limit:
        records = records[: args.limit]
    logger.info(f"Prepared {len(records)} basins")

    # 2) 模型（冻结编码器 + 从预训练初始化解码器）
    model = EpsModel_RAG(input_size=cfg.model_a.input_size,
                         static_attr_len=cfg.model_a.static_attr_len,
                         hidden_size=cfg.model_a.hidden_size,
                         emb_dim=cfg.model_a.emb_dim,
                         c_ret_dim=cfg.model_a.c_ret_dim,
                         reduced_dim=cfg.model_a.reduced_dim).to(device)
    pretrained = torch.load(cfg.data.pretrained_conditional, map_location=device)
    model = load_rag_from_pretrained(model, pretrained)
    freeze_encoder(model)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"decoder_in={model.decoder_in}, trainable params={n_trainable}")

    diffusion = Diffusion(eps_model=model, n_steps=int(cfg.train.n_steps), device=device)

    # 3) 检索库
    lib_path = args.library_path or os.path.join(args.out_dir, "retrieval_library.pt")
    library = load_library(lib_path)
    logger.info(f"Loaded retrieval library from {lib_path}")

    # 4) 训练
    os.makedirs(args.save_dir, exist_ok=True)
    train_rag(cfg, records, model, diffusion, library, args.save_dir, device, epochs,
              lr_schedule, top_k, tau, extreme_weight, args.random_retrieval, logger)


if __name__ == "__main__":
    main()