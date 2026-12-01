"""阶段一 (1.2)：流域相似性矩阵。

以流量情势 (flow regime) 相似性为核心度量，流域签名为两维：
  1. FDC 斜率：对数变换后流量历时曲线在 33% 与 66% 分位之间的斜率
     slope = (log10(Q66) - log10(Q33)) / (0.66 - 0.33)
  2. BFI（基流指数）：长期基流与总径流的比值，基流用 Lyne-Hollick 递归数字滤波分离。

对两个特征标准化后，构造 531×531 欧氏距离矩阵。

产物：
  - basin_signatures.csv    : 每个流域的原始签名 (fdc_slope, bfi)
  - similarity_matrix.npy   : 标准化后的欧氏距离矩阵 (N×N)
  - basin_order.txt         : 矩阵行列对应的流域 ID 顺序
"""
import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Optional, Tuple

from codes.extreme_events import load_basin_daily


def fdc_slope(runoff: np.ndarray, low_exceedance: float = 0.33,
              high_exceedance: float = 0.66) -> float:
    """计算对数空间 FDC 在 low/high 分位之间的斜率。"""
    q = np.asarray(runoff, dtype=np.float64)
    q = q[~np.isnan(q)]
    q = np.sort(q)[::-1]  # 降序：rank 1 = 最大
    n = len(q)
    if n < 10:
        return np.nan
    # exceedance probability: p = rank / (n+1), rank 从 1 开始
    ranks = np.arange(1, n + 1)
    exceed = ranks / (n + 1)
    q_low = np.interp(low_exceedance, exceed, q)
    q_high = np.interp(high_exceedance, exceed, q)
    log_low, log_high = np.log10(max(q_low, 1e-8)), np.log10(max(q_high, 1e-8))
    return float((log_high - log_low) / (high_exceedance - low_exceedance))


def baseflow_index(runoff: np.ndarray, alpha: float = 0.925) -> float:
    """用 Lyne-Hollick 递归数字滤波计算基流指数 BFI。"""
    q = np.asarray(runoff, dtype=np.float64)
    q = q[~np.isnan(q)]
    if len(q) < 2:
        return np.nan
    bf = np.zeros_like(q)
    bf[0] = q[0] * 0.5
    for i in range(1, len(q)):
        bf[i] = alpha * bf[i - 1] + (1 - alpha) / 2.0 * (q[i] + q[i - 1])
        bf[i] = min(max(bf[i], 0.0), q[i])
    total = q.sum()
    if total <= 0:
        return np.nan
    return float(bf.sum() / total)


def compute_basin_signatures(camels_path: Path, basin_list: List[str],
                             start_date=None, end_date=None,
                             fdc_low: float = 0.33, fdc_high: float = 0.66,
                             bfi_alpha: float = 0.925) -> pd.DataFrame:
    """计算全部流域的 FDC 斜率与 BFI 签名。"""
    rows = []
    for basin in basin_list:
        try:
            df = load_basin_daily(camels_path, basin)
        except FileNotFoundError:
            print(f"[skip signature] {basin}: data not found")
            continue
        if start_date is not None:
            df = df[df.index >= start_date]
        if end_date is not None:
            df = df[df.index <= end_date]
        runoff = df["runoff"].values
        rows.append({
            "basin": basin,
            "fdc_slope": fdc_slope(runoff, fdc_low, fdc_high),
            "bfi": baseflow_index(runoff, bfi_alpha),
        })
    return pd.DataFrame(rows).set_index("basin")


def build_similarity_matrix(signatures: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """对签名标准化后构造欧氏距离矩阵。

    返回 (distance_matrix (N×N), basin_order (list[str]))。
    """
    feats = signatures[["fdc_slope", "bfi"]].copy()
    feats = feats.dropna()
    # 标准化 (z-score)
    z = (feats - feats.mean()) / feats.std(ddof=0)
    basins = list(z.index)
    z_arr = z.values.astype(np.float64)
    # 欧氏距离矩阵
    diff = z_arr[:, None, :] - z_arr[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    return dist, basins


def save_similarity(signatures: pd.DataFrame, out_dir: Path) -> Tuple[np.ndarray, List[str]]:
    os.makedirs(out_dir, exist_ok=True)
    signatures.to_csv(out_dir / "basin_signatures.csv")
    dist, order = build_similarity_matrix(signatures)
    np.save(out_dir / "similarity_matrix.npy", dist)
    with open(out_dir / "basin_order.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(order))
    return dist, order


if __name__ == "__main__":
    import argparse
    from codes.rag_config import load_config

    ap = argparse.ArgumentParser(description="Basin similarity matrix (FDC slope + BFI)")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="rag_data")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    basins = np.loadtxt(cfg.data.basin_list, dtype=str, encoding="utf-8").tolist()
    if args.limit:
        basins = basins[: args.limit]

    dr = cfg.data.date_ranges
    start = pd.Timestamp(dr.train_start[:10])
    end = pd.Timestamp(dr.train_end[:10])

    sig = compute_basin_signatures(Path(cfg.data.camels_path), basins,
                                   start_date=start, end_date=end)
    dist, order = save_similarity(sig, Path(args.out_dir))
    print(f"Signatures computed for {len(sig)} basins")
    print(f"Distance matrix shape: {dist.shape}")
    print(sig.describe())