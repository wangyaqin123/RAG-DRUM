"""阶段一 (1.2)：分层候选池生成。

对每个目标流域，按流域相似性距离从近到远逐步纳入源流域，直到候选池内所有
源流域的极端事件总数不少于 ``min_events`` 个片段。源流域数量 M 为动态值：
湿润流域群通常 5-10，干旱/雪主导流域通常 20-30。

产物：
  - candidate_pools.json       : {target_basin: [source_basins...]}
  - candidate_pool_report.csv  : 每个目标流域的 M 与事件总数（论文汇报 M 分布用）
"""
import json
import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List


def _event_counts_per_basin(events: List[dict]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for ev in events:
        counts[ev["basin"]] = counts.get(ev["basin"], 0) + 1
    return counts


def build_candidate_pools(distance_matrix: np.ndarray, basin_order: List[str],
                          event_counts: Dict[str, int], min_events: int = 60) -> Dict[str, List[str]]:
    """按相似性距离序构建候选池。

    :param distance_matrix: N×N 欧氏距离（行 i = 目标流域 i 到各源流域距离）
    :param basin_order: 距离矩阵行列对应的流域 ID 顺序
    :param event_counts: 每个流域的极端事件数量
    :param min_events: 候选池最少事件片段数
    :return: {target: [source...]}
    """
    order2idx = {b: i for i, b in enumerate(basin_order)}
    pools: Dict[str, List[str]] = {}
    for i, target in enumerate(basin_order):
        # 源流域按距离升序（距离 0 即自身排在最前）
        sorted_idx = np.argsort(distance_matrix[i])
        sources, total = [], 0
        for j in sorted_idx:
            src = basin_order[j]
            sources.append(src)
            total += event_counts.get(src, 0)
            if total >= min_events:
                break
        pools[target] = sources
    return pools


def save_candidate_pools(pools: Dict[str, List[str]], out_dir: Path) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(out_dir / "candidate_pools.json", "w", encoding="utf-8") as f:
        json.dump(pools, f, indent=1)

    rows = [{"basin": t, "M": len(s), "n_sources": len(s)} for t, s in pools.items()]
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "candidate_pool_report.csv", index=False)
    m = df["M"].astype(float)
    print(f"Candidate pool M — median={m.median():.1f}, min={m.min()}, max={m.max()}, "
          f"mean={m.mean():.2f}")


if __name__ == "__main__":
    import argparse
    from codes.rag_config import load_config

    ap = argparse.ArgumentParser(description="Build hierarchical candidate pools")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="rag_data")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.out_dir)

    dist = np.load(out_dir / "similarity_matrix.npy")
    order = np.loadtxt(out_dir / "basin_order.txt", dtype=str, encoding="utf-8").tolist()
    events = json.load(open(out_dir / "events.json", encoding="utf-8"))
    counts = _event_counts_per_basin(events)

    min_events = int(cfg.candidate_pool.min_events)
    pools = build_candidate_pools(dist, order, counts, min_events)
    save_candidate_pools(pools, out_dir)