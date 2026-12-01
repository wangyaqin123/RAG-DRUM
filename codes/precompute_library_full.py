"""RAG-B2-v2 全量库预计算（库 = 训练期每天一个条目，含普通日）。

与 v1（precompute_library_b2.py，仅洪峰事件）的差异：
  - 不依赖 events.json / 洪峰挑选——训练期每天都入库
  - key   : [过去31天标准化径流(31) + 发布后7天标准化降雨(7)]（38 维，入库前 L2 归一化）
  - value : 发布日后 7 天真实径流（标准化，与预测目标 [T+1,T+7] 同口径）
  - 降雨标准化口径与训练端 Xf 完全一致（load_forcing 的 mean_std_values，daymet prcp 列 0）

条目发布日索引 t（0 = train_start）：
  key   径流 = discharge_z[t-30 : t+1]，key 降雨 = prcp_z[t+1 : t+8]
  value     = discharge_z[t+1 : t+8]
  条目范围  : t ∈ [30, L-8]（key 回看与 value 前看均不越界）

产物（out_dir）：
  - retrieval_library_full.pt : {"per_basin": {basin: {"dis","keys","dates","r_mean","r_std"}}}

用法：
  python -m codes.precompute_library_full --config config/rag_config_b2_drum.yaml
"""
import argparse
import os
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from codes.rag_config import load_config
from codes.load_forcing import load_forcing
from codes.load_discharge import load_discharge
from codes.check_basin_start_date import check_basin_start_date
from codes.predefined_stats import get_mean_std_values
from codes.retrieval_full import (RetrievalLibraryFull, KEY_DIM, VAL_LEN,
                                  KEY_LOOKBACK)

_FORCING_SOURCES = {
    "daymet": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
    "nldas": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
    "maurer": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
}


def build_basin_entries(discharge: np.ndarray, prcp_z: np.ndarray):
    """一个流域的全量库条目。返回 (dis [n,7], keys [n,38], t_idx [n])。"""
    L = len(discharge)
    r_mean = float(np.mean(discharge))
    r_std = float(np.std(discharge)) + 1e-8
    dis_z = (discharge - r_mean) / r_std

    t0 = KEY_LOOKBACK - 1                       # t-30 >= 0
    t1 = L - VAL_LEN - 1                        # t+7 <= L-1
    if t1 < t0:
        return (torch.zeros(0, VAL_LEN), torch.zeros(0, KEY_DIM),
                np.zeros(0, dtype=np.int64), r_mean, r_std)

    ts = np.arange(t0, t1 + 1)
    # value [n,7]：发布后 7 天径流
    dis = np.stack([dis_z[t + 1: t + 1 + VAL_LEN] for t in ts])
    # key [n,38]：过去31天径流 + 发布后7天降雨
    keys = np.stack([np.concatenate([dis_z[t - KEY_LOOKBACK + 1: t + 1],
                                     prcp_z[t + 1: t + 1 + VAL_LEN]])
                     for t in ts])
    return (torch.tensor(dis, dtype=torch.float32),
            torch.tensor(keys, dtype=torch.float32), ts, r_mean, r_std)


def precompute_library_full(cfg, out_dir: Path) -> str:
    camels_path = Path(cfg.data.camels_path)
    basin_list = np.loadtxt(cfg.data.basin_list, dtype=str, encoding="utf-8").tolist()
    data_dir = camels_path / "usgs_streamflow"
    mean_std_values = None

    per_basin = {}
    mean_std_values = get_mean_std_values(dict(cfg.data.date_ranges))
    for k, basin in enumerate(basin_list):
        start_date = check_basin_start_date(basin, data_dir)
        if start_date is None:
            continue
        adjusted = dict(cfg.data.date_ranges)
        if start_date != pd.Timestamp("1980-01-01"):
            adjusted["train_start"] = start_date.strftime("%Y-%m-%dT00:00:00")
        try:
            # 降雨标准化口径与训练端一致（get_mean_std_values + load_forcing）
            forcing, area = load_forcing(
                camels_path, basin, is_train=True, is_valid=False,
                date_ranges=adjusted, forcing_sources=_FORCING_SOURCES,
                mean_std_values=mean_std_values)
            discharge = load_discharge(
                camels_path, basin, area, is_train=True, is_valid=False,
                date_ranges=adjusted)
        except (RuntimeError, FileNotFoundError) as e:
            print(f"[skip] {basin}: {e}")
            continue

        L = len(discharge)
        prcp_z = np.asarray(forcing)[:, 0]        # daymet prcp（标准化）
        if len(prcp_z) != L:
            print(f"[skip] {basin}: forcing/discharge 长度不一致 {len(prcp_z)}/{L}")
            continue

        dis, keys, ts, r_mean, r_std = build_basin_entries(
            np.asarray(discharge, dtype=np.float64), prcp_z)
        # 发布日历日期（daily_dates[t] = train_start + t）
        train_start = pd.Timestamp(adjusted["train_start"][:10])
        dates = (train_start + pd.to_timedelta(ts, unit="D")).values.astype("datetime64[D]")

        per_basin[basin] = {"dis": dis, "keys": keys, "dates": dates,
                            "r_mean": r_mean, "r_std": r_std}
        if (k + 1) % 50 == 0:
            print(f"  ... {k + 1}/{len(basin_list)} 流域完成")

    save_path = out_dir / "retrieval_library_full.pt"
    torch.save({"per_basin": per_basin}, save_path)
    n_ev = sum(int(v["dis"].shape[0]) for v in per_basin.values())
    print(f"Library FULL saved -> {save_path}")
    print(f"basins={len(per_basin)}, total entries={n_ev}")
    return str(save_path)


def load_library_full(path: str) -> RetrievalLibraryFull:
    data = torch.load(path, map_location="cpu", weights_only=False)
    lib = RetrievalLibraryFull()
    for basin, v in data["per_basin"].items():
        if v["dis"].shape[0] > 0:
            lib.add_basin(basin, v["dis"], v["keys"], v["dates"],
                         v["r_mean"], v["r_std"])
    return lib


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Precompute FULL retrieval library (v2)")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="rag_data")
    args = ap.parse_args()

    cfg = load_config(args.config)
    precompute_library_full(cfg, Path(args.out_dir))
