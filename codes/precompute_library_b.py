"""方案B 阶段一/三：预计算本流域极端事件检索库（保留完整时序）。

冻结 DRUM 编码器，对每个流域自身的历史极端事件片段（31 天）计算：
  - seq : 完整 LSTM 逐时间步隐藏状态 [n, 31, 256]（交叉注意力的 Key/Value）
  - key : 池化后的 LSTM 末隐状态 [n, 256]（检索排序用）
只存本流域，无需相似性矩阵与跨流域候选池。

产物（out_dir）：
  - retrieval_library_b.pt : {"per_basin": {basin: {"seq":(n,31,256), "key":(n,256), "meta":[...]}}}
"""
import json
import os
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from typing import Dict, List, Optional

from codes.rag_config import load_config
from codes.predefined_stats import get_mean_std_values
from codes.extreme_events import load_basin_daily, _find_file, _read_area_from_forcing
from codes.precompute_library import load_std_forcing_df
from codes.epsilon_conditional import EpsModel
from codes.get_normal_attribute import get_normal_attribute
from codes.load_attribute import load_attribute
from codes.retrieval_b import RetrievalLibraryB, compute_discharge_shape, DIS_KEY_DIM


@torch.no_grad()
def precompute_library_b(cfg, out_dir: Path, device: torch.device,
                         events: Optional[List[dict]] = None) -> str:
    os.makedirs(out_dir, exist_ok=True)
    if events is None:
        events = json.load(open(out_dir / "events.json", encoding="utf-8"))
    thresholds = json.load(open(out_dir / "basin_thresholds.json", encoding="utf-8"))

    camels_path = Path(cfg.data.camels_path)
    basin_list = np.loadtxt(cfg.data.basin_list, dtype=str, encoding="utf-8").tolist()
    path_attribute = camels_path / "camels_attributes"
    normal_attribute = get_normal_attribute(basin_list, path_attribute)
    mean_std_values = get_mean_std_values(dict(cfg.data.date_ranges))
    dr = dict(cfg.data.date_ranges)

    # 冻结编码器（用基础 EpsModel，与预训练 checkpoint 严格对齐）
    model = EpsModel(input_size=cfg.model_b.input_size,
                     static_attr_len=cfg.model_b.static_attr_len,
                     hidden_size=cfg.model_b.hidden_size,
                     emb_dim=cfg.model_b.emb_dim).to(device)
    sd = torch.load(cfg.data.pretrained_conditional, map_location=device)
    model.load_state_dict(sd)
    model.eval()

    events_by_basin: Dict[str, List[dict]] = {}
    for ev in events:
        events_by_basin.setdefault(ev["basin"], []).append(ev)

    per_basin = {}
    pre, post = cfg.extreme_events.pre_days, cfg.extreme_events.post_days
    hidden = cfg.model_b.hidden_size

    for basin, evs in events_by_basin.items():
        try:
            xs = torch.tensor(load_attribute(basin, normal_attribute), dtype=torch.float32).to(device)
            std_df = load_std_forcing_df(camels_path, basin, dr, mean_std_values)
            raw_df = load_basin_daily(camels_path, basin)
            raw_df = raw_df[dr["train_start"][:10]: dr["train_end"][:10]]
        except (FileNotFoundError, KeyError) as e:
            print(f"[skip precompute_b] {basin}: {e}")
            continue

        runoff_train = raw_df["runoff"].values.astype(np.float32)
        runoff_mean = float(np.mean(runoff_train))
        runoff_std = float(np.std(runoff_train)) + 1e-8

        windows, dis_windows, metas = [], [], []
        for ev in evs:
            peak = pd.Timestamp(ev["peak_date"])
            lo, hi = peak - pd.Timedelta(days=pre), peak + pd.Timedelta(days=post)
            w = std_df.loc[lo:hi].values
            d = raw_df.loc[lo:hi, "runoff"].values.astype(np.float32)
            if w.shape[0] != (pre + post + 1) or d.shape[0] != (pre + post + 1):
                continue
            windows.append(w)
            dis_windows.append((d - runoff_mean) / runoff_std)   # 标准化径流轨迹（含洪峰形态）
            metas.append({"basin": basin, "peak_date": ev["peak_date"],
                          "peak_value": ev.get("peak_value")})

        if not windows:
            per_basin[basin] = {"seq": torch.zeros(0, 31, hidden),
                                "dis": torch.zeros(0, 31),
                                "key": torch.zeros(0, hidden),
                                "dis_key": torch.zeros(0, DIS_KEY_DIM), "meta": []}
            continue

        xd = torch.tensor(np.stack(windows), dtype=torch.float32).to(device)   # (n,31,15)
        dis = torch.tensor(np.stack(dis_windows), dtype=torch.float32)         # (n,31)
        xs_batch = xs.unsqueeze(0).expand(xd.shape[0], -1)                     # (n,27)

        xs_emb = model.static_mlp(xs_batch)                                    # (n,128)
        xs_emb_expanded = xs_emb.unsqueeze(1).expand(xd.shape[0], 31, -1)
        xd_combined = torch.cat((xd, xs_emb_expanded), dim=2)                  # (n,31,143)

        lstm_out, (h_n, c_n) = model.forcing_embedding.lstm(xd_combined)       # (n,31,256)
        seq = lstm_out.detach().cpu()                                          # (n,31,256)
        key = h_n[-1].detach().cpu()                                           # (n,256)
        dis_key = compute_discharge_shape(dis)                                  # (n,4) 径流形态键

        per_basin[basin] = {"seq": seq.float(), "dis": dis.float(),
                            "key": key.float(), "dis_key": dis_key.float(),
                            "meta": metas}

    save_path = out_dir / "retrieval_library_b.pt"
    torch.save({"per_basin": per_basin}, save_path)
    n_basins = len(per_basin)
    n_events = sum(int(v["seq"].shape[0]) for v in per_basin.values())
    print(f"Library B saved -> {save_path}")
    print(f"basins={n_basins}, total events embedded={n_events}")
    return str(save_path)


def load_library_b(path: str) -> RetrievalLibraryB:
    """从保存文件重建 RetrievalLibraryB。"""
    data = torch.load(path, map_location="cpu")
    lib = RetrievalLibraryB()
    for basin, v in data["per_basin"].items():
        if v["seq"].shape[0] == 0:
            lib.add_basin(basin, torch.zeros(1, 31, v["seq"].shape[2]),
                          torch.zeros(1, v["key"].shape[1]),
                          torch.zeros(1, v["dis"].shape[1]), v["meta"],
                          v.get("dis_key"))
        else:
            lib.add_basin(basin, v["seq"], v["key"], v["dis"], v["meta"],
                          v.get("dis_key"))
    return lib


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Precompute retrieval library (scheme B)")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="rag_data")
    ap.add_argument("--limit", type=int, default=0, help="仅预计算前 N 个流域（冒烟测试）")
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.out_dir)

    events = None
    if args.limit:
        basins = np.loadtxt(cfg.data.basin_list, dtype=str, encoding="utf-8").tolist()[: args.limit]
        basin_set = set(basins)
        all_events = json.load(open(out_dir / "events.json", encoding="utf-8"))
        events = [e for e in all_events if e["basin"] in basin_set]

    precompute_library_b(cfg, out_dir, torch.device(args.device), events=events)
