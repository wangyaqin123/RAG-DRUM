"""筛选测试期含极端洪水事件的流域池（用于实验二扩测）。

背景：8 流域上 T>=10 重现期事件总数过少（T=20 仅 5 流域有事件、T=50 仅 4 流域，
n_days=35~49），事件窗口条件 CRPS 的 +8~11% 结论统计功效不足。本脚本遍历全部
531 流域，按与 evaluate_fig5.py 完全相同的口径（LP3 矩法阈值 + 去聚类事件
提取）统计测试期各重现期事件数，输出极端流域池清单。

用法（工作目录 = repo 根目录）：
  python -m codes.select_extreme_basins --config config/rag_config_b2_drum.yaml
"""
import argparse
import os

import numpy as np
import pandas as pd
from pathlib import Path

from codes.rag_config import load_config
from codes.extreme_events import load_basin_daily
from codes.evaluate_fig5 import compute_lp3_thresholds, extract_flood_events_windows


def main():
    ap = argparse.ArgumentParser(description="筛选测试期含 T>=10 事件的流域池")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--min_return_period", type=int, default=10,
                    help="极端池最低重现期（含 T>=min_return_period 事件的流域入选）")
    ap.add_argument("--out_csv", type=str, default="rag_results_b2_final_8basins/basin_extreme_pool.csv")
    args = ap.parse_args()

    cfg = load_config(args.config)
    camels_path = Path(cfg.data.camels_path)
    basin_list = np.loadtxt(cfg.data.basin_list, dtype=str, encoding="utf-8").tolist()
    dr = dict(cfg.data.date_ranges)
    test_start = pd.Timestamp(dr["test_start"][:10])
    test_end = pd.Timestamp(dr["test_end"][:10])
    time_step = int(cfg.data.time_step)

    rows = []
    for basin in basin_list:
        try:
            df = load_basin_daily(camels_path, basin)
        except (FileNotFoundError, KeyError) as e:
            print(f"[skip] {basin}: {e}")
            continue
        annual_max = df["runoff"].groupby(df.index.year).max().values
        thresholds = compute_lp3_thresholds(annual_max)
        if thresholds is None:
            continue
        obs_test = df.loc[test_start:test_end, "runoff"].values
        obs_series = obs_test[time_step:]
        row = {"Basin": basin, "test_days": len(obs_series)}
        n_extreme = 0
        for T in sorted(thresholds):
            events = extract_flood_events_windows(obs_series, thresholds[T])
            row[f"n_ev_T{T}"] = len(events)
            if T >= args.min_return_period:
                n_extreme += len(events)
        row["n_ev_extreme"] = n_extreme
        rows.append(row)

    df_out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    df_out.to_csv(args.out_csv, index=False)

    pool = df_out[df_out.n_ev_extreme > 0].sort_values("n_ev_extreme", ascending=False)
    print(f"\n共 {len(df_out)} 流域完成统计，{len(pool)} 个流域测试期含 T>={args.min_return_period} 事件")
    print(f"事件数合计：T2={df_out.n_ev_T2.sum()}, T5={df_out.n_ev_T5.sum()}, "
          f"T10={df_out.n_ev_T10.sum()}, T20={df_out.n_ev_T20.sum()}, T50={df_out.n_ev_T50.sum()}")
    print(f"\n极端流域池（T>={args.min_return_period}，按事件数降序）：")
    print(pool[["Basin", "n_ev_T10", "n_ev_T20", "n_ev_T50", "n_ev_extreme"]].to_string(index=False))
    ids = [str(int(b)) for b in pool.Basin.tolist()]
    print(f"\n--basin_ids 共 {len(ids)} 个（逗号分隔，可直接粘贴）：")
    print(",".join(ids))
    print(f"\nSaved -> {args.out_csv}")


if __name__ == "__main__":
    main()
