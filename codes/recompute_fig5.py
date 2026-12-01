"""离线重算图五指标：直接读取已落盘的 .npy 预测样本，不重新采样、不占用 GPU。

用途：当指标定义/触发口径/聚合方式变更时，无需重跑昂贵的扩散采样（100×120 步），
只需：
    python -m codes.recompute_fig5 --result_dir <已有结果目录> --prefix RAG-DRUM-B2

依赖：result_dir 下有 preds/<basin>/{preds,obs,obs_series}.npy + thresholds.json，
以及 meta.json（forecast_step 等）。这些由 evaluate_fig5.py 在 --save_preds=1 时产出。

注意：本脚本复用 evaluate_fig5.py 里的全部指标函数（同口径），因此重算结果与
当次采样口径完全一致；若改了 evaluate_fig5.py 的指标逻辑，重算即得到新逻辑结果。
"""
import argparse
import json
import os
import numpy as np
import pandas as pd

from codes.evaluate_fig5 import (
    LEAD_TIMES, PERCENTS, TRIGGER_STATS,
    crps_matrix, quantile_crps_rows, flood_metrics,
    event_day_mask, event_window_crps_rows, spread_coverage_by_lead,
)


def _vec_crps(obs, preds):
    """向量化经验 CRPS，与 evaluate_fig5.crps_matrix 数值等价（逐样本排序后加权）。"""
    obs = np.asarray(obs, dtype=np.float64)
    preds = np.asarray(preds, dtype=np.float64)
    t1 = np.abs(preds - obs[..., None]).mean(axis=-1)
    xs = np.sort(preds, axis=-1)
    S = xs.shape[-1]
    w = 2.0 * np.arange(S) - S + 1.0
    t2 = (xs * w).sum(axis=-1) / (S * (S - 1) / 2.0)
    return t1 - 0.5 * t2


def load_basin_dump(preds_dir, basin):
    d = os.path.join(preds_dir, str(basin))
    if not os.path.isdir(d):
        # evaluate_fig5 落盘时用 8 位补零目录名（如 01557500）
        d = os.path.join(preds_dir, f"{basin:08d}")
    if not os.path.isdir(d):
        return None
    preds = np.load(os.path.join(d, "preds.npy"))
    obs = np.load(os.path.join(d, "obs.npy"))
    obs_series = np.load(os.path.join(d, "obs_series.npy"))
    with open(os.path.join(d, "thresholds.json")) as f:
        thr_raw = json.load(f)
    thresholds = {int(float(k)): float(v) for k, v in thr_raw.items()}
    return obs, preds, obs_series, thresholds


def main():
    ap = argparse.ArgumentParser(description="图五指标离线重算（不采样 / 不用 GPU）")
    ap.add_argument("--result_dir", required=True, help="含 preds/ 与 meta.json 的结果目录")
    ap.add_argument("--prefix", required=True,
                    help="CSV 文件名前缀：RAG-DRUM-B2（soft）或 DRUM-B2（no_retrieval）")
    ap.add_argument("--basin_ids", type=str, default=None,
                    help="只重算指定流域（逗号分隔）；默认重算 preds/ 下全部流域")
    ap.add_argument("--forecast_step", type=int, default=None,
                    help="默认读 meta.json；若目录无 meta.json 则需显式给出")
    ap.add_argument("--spread_inflate", type=float, default=1.0,
                    help="对集合做围绕自身均值的方差膨胀 x'=mu+k*(x-mu)，k>1 修正欠分散，默认 1.0")
    ap.add_argument("--out_dir", type=str, default=None,
                    help="CSV 输出目录，默认写回 result_dir；指定其它目录可避免覆盖原始结果")
    args = ap.parse_args()

    result_dir = args.result_dir
    preds_dir = os.path.join(result_dir, "preds")
    assert os.path.isdir(preds_dir), f"未找到 {preds_dir}（需先用 --save_preds=1 跑过评估）"

    meta_path = os.path.join(result_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        forecast_step = args.forecast_step or int(meta["forecast_step"])
    else:
        assert args.forecast_step is not None, "目录无 meta.json，需用 --forecast_step 指定"
        forecast_step = args.forecast_step

    # 决定要重算的流域
    if args.basin_ids:
        basins = [int(b) for b in args.basin_ids.split(",") if b.strip()]
    else:
        basins = sorted(int(x) for x in os.listdir(preds_dir)
                        if os.path.isdir(os.path.join(preds_dir, x)) and x.isdigit())
    print(f"将离线重算 {len(basins)} 个流域，forecast_step={forecast_step}")

    lead_rows, lead_time_rows, crps_rows = [], [], []
    quantile_rows, event_crps_rows, spread_rows = [], [], []
    n_done = 0
    for basin in basins:
        dump = load_basin_dump(preds_dir, basin)
        if dump is None:
            print(f"[skip] {basin}: 无 npy 落盘")
            continue
        obs, preds, obs_series, thresholds = dump
        if args.spread_inflate != 1.0:
            mu = preds.mean(axis=-1, keepdims=True)
            preds = (mu + args.spread_inflate * (preds - mu)).astype(np.float32)
        N = preds.shape[0]
        cmat = _vec_crps(obs, preds)

        # 1) 分预见期逐流域 CRPS
        crps_rows.append({"Basin": basin,
                          **{f"crps_l{l}": float(cmat[:, j].mean())
                             for j, l in enumerate(LEAD_TIMES)}})
        # 1b) 分位尾部 CRPS
        for r in quantile_crps_rows(obs, cmat):
            quantile_rows.append({"Basin": basin, **r})

        # 2) 事件检测（多口径触发）
        for trigger_stat in TRIGGER_STATS:
            metrics = flood_metrics(obs_series, preds, thresholds, forecast_step,
                                    trigger_stat=trigger_stat)
            for T, m in metrics.items():
                lead_time_rows.append({"Basin": basin, "ReturnPeriod": T,
                                       "Trigger": trigger_stat,
                                       "mean_lead_time": m["mean_lead_time"],
                                       "n_events": m["n_events"]})
                for lead, p in m["per_lead"].items():
                    lead_rows.append({"Basin": basin, "ReturnPeriod": T,
                                      "Trigger": trigger_stat, "Lead": lead, **p})

        # 3) 事件窗口条件 CRPS + 事件切片 spread/coverage
        if obs.shape[0] == N and len(obs_series) >= N + forecast_step - 1:
            aligned = all(np.allclose(obs[:, j], obs_series[j:j + N])
                          for j in range(forecast_step))
        else:
            aligned = False
        if aligned:
            for T in sorted(thresholds):
                mask = event_day_mask(obs_series, thresholds[T])
                if not mask.any():
                    continue
                for r in event_window_crps_rows(cmat, mask):
                    event_crps_rows.append({"Basin": basin, "ReturnPeriod": T, **r})
                for l, s_ in spread_coverage_by_lead(obs, preds, mask).items():
                    spread_rows.append({"Basin": basin, "Slice": f"event_T{T}",
                                        "Lead": l, **s_})
        # 4) 全样本 spread / coverage
        for l, s_ in spread_coverage_by_lead(obs, preds, None).items():
            spread_rows.append({"Basin": basin, "Slice": "all", "Lead": l, **s_})
        n_done += 1

    prefix = args.prefix
    out_dir = args.out_dir or result_dir
    os.makedirs(out_dir, exist_ok=True)
    df_lead = pd.DataFrame(lead_rows)
    df_lt = pd.DataFrame(lead_time_rows)
    df_crps = pd.DataFrame(crps_rows)
    df_q = pd.DataFrame(quantile_rows)
    df_ev = pd.DataFrame(event_crps_rows)
    df_sc = pd.DataFrame(spread_rows)

    if not df_lead.empty:
        df_lead.to_csv(os.path.join(out_dir, f"{prefix}_fig5_lead_metrics.csv"), index=False)
    if not df_lt.empty:
        df_lt.to_csv(os.path.join(out_dir, f"{prefix}_fig5_mean_lead_time.csv"), index=False)
    if not df_crps.empty:
        df_crps.to_csv(os.path.join(out_dir, f"{prefix}_lead_crps.csv"), index=False)
    if not df_q.empty:
        df_q.to_csv(os.path.join(out_dir, f"{prefix}_fig5_quantile_crps.csv"), index=False)
    if not df_ev.empty:
        df_ev.to_csv(os.path.join(out_dir, f"{prefix}_fig5_event_crps.csv"), index=False)
    if not df_sc.empty:
        df_sc.to_csv(os.path.join(out_dir, f"{prefix}_fig5_spread_coverage.csv"), index=False)

    print(f"\n完成重算 {n_done} 个流域 → {out_dir}（{prefix}_*.csv）")
    if not df_lead.empty:
        print("\n跨流域 F1（分重现期、分触发口径）：")
        print(df_lead.pivot_table(index="ReturnPeriod", columns="Trigger", values="f1")
              .round(3).to_string())


if __name__ == "__main__":
    main()
