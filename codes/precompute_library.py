"""阶段三 (3.1 阶段一)：预计算检索库。

冻结 DRUM 编码器（ForcingEmbedding + static_mlp），在训练开始前一次性计算所有
历史极端事件片段的条件嵌入 c_i = [xd_emb(i), xs_emb(i)] ∈ R^384，按目标流域
（候选池）组织为静态库。训练过程中不参与梯度更新。

产物（out_dir）：
  - retrieval_library.pt : {"pools": {target: [sources]},
                            "per_basin": {basin: {"c": (n,384), "phi": (n,1), "meta": [...]}}}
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
from codes.extreme_events import load_basin_daily, _read_area_from_forcing, _find_file
from codes.epsilon_conditional_rag import EpsModel_RAG, load_rag_from_pretrained
from codes.retrieval import RetrievalLibrary, compute_phi_ext
from codes.get_normal_attribute import get_normal_attribute
from codes.load_attribute import load_attribute

_FORCING_SOURCES = {
    "daymet": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
    "nldas": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
    "maurer": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
}
_FORCING_COLS = ["Year", "Mnth", "Day", "Hr", "dayl(s)", "prcp(mm/day)", "srad(W/m2)",
                 "swe(mm)", "tmax(C)", "tmin(C)", "vp(Pa)"]


def load_std_forcing_df(camels_path: Path, basin: str, date_ranges: dict,
                        mean_std_values: dict) -> pd.DataFrame:
    """加载 3 源标准化强迫（15 列），返回带日期索引的 DataFrame。

    标准化与训练一致（对各源各变量用训练期 mean/std）。
    """
    frames = []
    for source, variables in _FORCING_SOURCES.items():
        base = camels_path / "basin_mean_forcing" / source
        file = _find_file(base, basin, "_forcing_leap.txt")
        df = pd.read_csv(file, sep=r"\s+", header=3, names=_FORCING_COLS)
        df["date"] = pd.to_datetime(dict(year=df["Year"], month=df["Mnth"], day=df["Day"]))
        df = df.set_index("date")
        df = df[date_ranges["train_start"][:10]: date_ranges["train_end"][:10]]
        ms = mean_std_values[source]
        cols = {}
        for var in variables:
            cols[f"{source}_{var}"] = (df[var].values - ms[var]["mean"]) / ms[var]["std"]
        frames.append(pd.DataFrame(cols, index=df.index))
    return pd.concat(frames, axis=1)


@torch.no_grad()
def precompute_library(cfg, out_dir: Path, device: torch.device,
                       events: Optional[List[dict]] = None,
                       pools: Optional[Dict[str, List[str]]] = None) -> str:
    """预计算检索库并保存，返回保存路径。"""
    os.makedirs(out_dir, exist_ok=True)
    if events is None:
        events = json.load(open(out_dir / "events.json", encoding="utf-8"))
    if pools is None:
        pools = json.load(open(out_dir / "candidate_pools.json", encoding="utf-8"))
    thresholds = json.load(open(out_dir / "basin_thresholds.json", encoding="utf-8"))

    camels_path = Path(cfg.data.camels_path)
    basin_list = np.loadtxt(cfg.data.basin_list, dtype=str, encoding="utf-8").tolist()
    path_attribute = camels_path / "camels_attributes"
    normal_attribute = get_normal_attribute(basin_list, path_attribute)
    mean_std_values = get_mean_std_values(dict(cfg.data.date_ranges))
    dr = dict(cfg.data.date_ranges)

    # 冻结编码器
    model = EpsModel_RAG(input_size=cfg.model_a.input_size,
                         static_attr_len=cfg.model_a.static_attr_len,
                         hidden_size=cfg.model_a.hidden_size,
                         emb_dim=cfg.model_a.emb_dim,
                         c_ret_dim=cfg.model_a.c_ret_dim,
                         reduced_dim=cfg.model_a.reduced_dim).to(device)
    sd = torch.load(cfg.data.pretrained_conditional, map_location=device)
    model = load_rag_from_pretrained(model, sd)
    model.eval()

    # 按流域分组事件
    events_by_basin: Dict[str, List[dict]] = {}
    for ev in events:
        events_by_basin.setdefault(ev["basin"], []).append(ev)

    per_basin = {}
    pre, post = cfg.extreme_events.pre_days, cfg.extreme_events.post_days

    for basin, evs in events_by_basin.items():
        try:
            xs = torch.tensor(
                load_attribute(basin, normal_attribute), dtype=torch.float32).to(device)  # [27]
            std_df = load_std_forcing_df(camels_path, basin, dr, mean_std_values)
            raw_df = load_basin_daily(camels_path, basin)
            raw_df = raw_df[dr["train_start"][:10]: dr["train_end"][:10]]
        except (FileNotFoundError, KeyError) as e:
            print(f"[skip precompute] {basin}: {e}")
            continue

        q_rain90 = thresholds.get(basin, {}).get("q_rain90", float("nan"))

        windows, phis, metas = [], [], []
        for ev in evs:
            peak = pd.Timestamp(ev["peak_date"])
            lo, hi = peak - pd.Timedelta(days=pre), peak + pd.Timedelta(days=post)
            w = std_df.loc[lo:hi].values
            if w.shape[0] != (pre + post + 1):
                continue
            raw_rain = raw_df.loc[lo:hi, "rainfall"].values
            if len(raw_rain) != (pre + post + 1):
                continue
            windows.append(w)                       # (31, 15)
            phis.append(compute_phi_ext(raw_rain, q_rain90))
            metas.append({"basin": basin, "peak_date": ev["peak_date"],
                          "peak_value": ev.get("peak_value")})

        if not windows:
            per_basin[basin] = {"c": torch.zeros(0, 384), "phi": torch.zeros(0, 1),
                                "meta": []}
            continue

        xd = torch.tensor(np.stack(windows), dtype=torch.float32).to(device)  # (n,31,15)
        xs_batch = xs.unsqueeze(0).expand(xd.shape[0], -1)                      # (n,27)
        xd_emb, xs_emb = model.encode(xd, xs_batch)                             # (n,256),(n,128)
        c = torch.cat([xd_emb.detach().cpu(), xs_emb.detach().cpu()], dim=1)    # (n,384)
        phi = torch.tensor(phis, dtype=torch.float32).view(-1).cpu()
        per_basin[basin] = {"c": c.float(), "phi": phi.float(), "meta": metas}

    save_path = out_dir / "retrieval_library.pt"
    torch.save({"pools": pools, "per_basin": per_basin}, save_path)
    n_basins = len(per_basin)
    n_events = sum(int(v["c"].shape[0]) for v in per_basin.values())
    print(f"Library saved -> {save_path}")
    print(f"basins={n_basins}, total events embedded={n_events}")
    return str(save_path)


def load_library(path: str) -> RetrievalLibrary:
    """从保存文件重建 RetrievalLibrary。"""
    data = torch.load(path, map_location="cpu")
    lib = RetrievalLibrary(data["pools"])
    for basin, v in data["per_basin"].items():
        if v["c"].shape[0] == 0:
            # 占位，避免 pool_tensor 出错
            lib.add_basin(basin, torch.zeros(1, 384), torch.zeros(1), v["meta"])
        else:
            lib.add_basin(basin, v["c"], v["phi"], v["meta"])
    return lib


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Precompute retrieval library")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="rag_data")
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = load_config(args.config)
    precompute_library(cfg, Path(args.out_dir), torch.device(args.device))