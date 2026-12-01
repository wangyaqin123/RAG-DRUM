"""实验二：预计算检索库（参考 = 洪峰后 7 天径流序列）。

与实验一（precompute_library_b.py）的区别：
  实验一需跑冻结编码器得到每个事件的 LSTM 隐藏状态 [31,256]；
  实验二参考内容就是"洪峰后 7 天径流轨迹"本身（[7]），无需编码器，
  直接标准化后存储，检索时由模型 dis_proj 投影到隐藏空间。

产物（out_dir）：
  - retrieval_library_b2.pt : {"per_basin": {basin: {"dis":(n,7), "dis_key":(n,4), "meta":[...]}}}
"""
import json
import os
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from typing import Dict, List, Optional

from codes.rag_config import load_config
from codes.extreme_events import load_basin_daily
from codes.retrieval_b2 import RetrievalLibraryB2, REF_LEN
from codes.retrieval_b import compute_discharge_shape


def precompute_library_b2(cfg, out_dir: Path, events: Optional[List[dict]] = None) -> str:
    os.makedirs(out_dir, exist_ok=True)
    if events is None:
        events = json.load(open(out_dir / "events.json", encoding="utf-8"))

    camels_path = Path(cfg.data.camels_path)
    basin_list = np.loadtxt(cfg.data.basin_list, dtype=str, encoding="utf-8").tolist()
    dr = dict(cfg.data.date_ranges)

    events_by_basin: Dict[str, List[dict]] = {}
    for ev in events:
        events_by_basin.setdefault(ev["basin"], []).append(ev)

    per_basin = {}
    for basin, evs in events_by_basin.items():
        try:
            raw_df = load_basin_daily(camels_path, basin)
        except (FileNotFoundError, KeyError) as e:
            print(f"[skip precompute_b2] {basin}: {e}")
            continue

        runoff_train = raw_df[dr["train_start"][:10]: dr["train_end"][:10]]["runoff"].values
        if len(runoff_train) == 0:
            per_basin[basin] = {"dis": torch.zeros(0, REF_LEN),
                                "dis_key": torch.zeros(0, 4), "meta": []}
            continue
        runoff_mean = float(np.mean(runoff_train))
        runoff_std = float(np.std(runoff_train)) + 1e-8

        dis_windows, metas = [], []
        for ev in evs:
            peak = pd.Timestamp(ev["peak_date"])
            lo, hi = peak, peak + pd.Timedelta(days=REF_LEN - 1)
            d = raw_df.loc[lo:hi, "runoff"].values.astype(np.float32)
            if d.shape[0] != REF_LEN:
                continue
            dis_windows.append((d - runoff_mean) / runoff_std)   # 标准化 7 天径流轨迹
            metas.append({"basin": basin, "peak_date": ev["peak_date"],
                          "peak_value": ev.get("peak_value")})

        if not dis_windows:
            per_basin[basin] = {"dis": torch.zeros(0, REF_LEN),
                                "dis_key": torch.zeros(0, 4), "meta": []}
            continue

        dis = torch.tensor(np.stack(dis_windows), dtype=torch.float32)   # (n,7)
        dis_key = compute_discharge_shape(dis)                           # (n,4)
        per_basin[basin] = {"dis": dis.float(), "dis_key": dis_key.float(), "meta": metas}

    save_path = out_dir / "retrieval_library_b2.pt"
    torch.save({"per_basin": per_basin}, save_path)
    n_basins = len(per_basin)
    n_events = sum(int(v["dis"].shape[0]) for v in per_basin.values())
    print(f"Library B2 saved -> {save_path}")
    print(f"basins={n_basins}, total events embedded={n_events}")
    return str(save_path)


def load_library_b2(path: str) -> RetrievalLibraryB2:
    """从保存文件重建 RetrievalLibraryB2。

    空事件流域直接跳过（不 add_basin）：soft_retrieve 对库外流域
    返回全零参考 [B,7]，与旧实现"塞一个假零事件"注入的全零参考等价，
    且不会触发 _valid_mask 的 meta 数量不一致异常。
    """
    data = torch.load(path, map_location="cpu")
    lib = RetrievalLibraryB2()
    for basin, v in data["per_basin"].items():
        if v["dis"].shape[0] > 0:
            lib.add_basin(basin, v["dis"], v["meta"], v.get("dis_key"))
    return lib


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Precompute retrieval library (scheme B2 / exp2)")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="rag_data")
    ap.add_argument("--limit", type=int, default=0, help="仅预计算前 N 个流域（冒烟测试）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.out_dir)

    events = None
    if args.limit:
        basins = np.loadtxt(cfg.data.basin_list, dtype=str, encoding="utf-8").tolist()[: args.limit]
        basin_set = set(basins)
        all_events = json.load(open(out_dir / "events.json", encoding="utf-8"))
        events = [e for e in all_events if e["basin"] in basin_set]

    precompute_library_b2(cfg, out_dir, events=events)
