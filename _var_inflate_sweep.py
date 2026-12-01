"""离线方差校正扫描（不采样、不用 GPU、不重训）。

对 RAG 已采样集合做围绕自身均值的 spread 膨胀：
    x' = mu + k * (x - mu)       # k=1 即原始
评估 k ∈ {1.0,1.1,1.2,1.3,1.5} 下的：
  - 全期/分 lead CRPS（逐流域配对 vs DRUM）
  - 尾部分位 CRPS
  - 90% 覆盖率（全样本 / 事件 T10 切片）
  - 事件检测（trigger=p75，均值口径对方差不变故不重复算）
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from codes.evaluate_fig5 import (
    LEAD_TIMES, PERCENTS, quantile_crps_rows, flood_metrics, event_day_mask,
)

RAG = "rag_results_b2_v2ep400_531"
DRUM = "rag_results_b2_drum_531"
KS = [1.0, 1.1, 1.2, 1.3, 1.5]
DET_KS = [1.2, 1.5]          # 需要重算检测的膨胀系数
FS = 7


def basins_of(d):
    p = os.path.join(d, "preds")
    return {x for x in os.listdir(p)
            if os.path.isdir(os.path.join(p, x)) and x.isdigit()}


def load(d, b):
    dd = os.path.join(d, "preds", b)
    preds = np.load(os.path.join(dd, "preds.npy")).astype(np.float64)
    obs = np.load(os.path.join(dd, "obs.npy")).astype(np.float64)
    series = np.load(os.path.join(dd, "obs_series.npy"))
    with open(os.path.join(dd, "thresholds.json")) as f:
        thr = {int(float(k)): float(v) for k, v in json.load(f).items()}
    return obs, preds, series, thr


def vec_crps(obs, preds):
    t1 = np.abs(preds - obs[..., None]).mean(axis=-1)
    xs = np.sort(preds, axis=-1)
    S = xs.shape[-1]
    w = (2.0 * np.arange(S) - S + 1.0)
    t2 = (xs * w).sum(axis=-1) / (S * (S - 1) / 2.0)
    return t1 - 0.5 * t2


def cov_from_base(obs, preds, k, mask=None):
    """基于一次原始集合的分位，按 k 缩放后算覆盖率。mask: [N] 布尔（按事件目标日近似）。"""
    m = preds.mean(axis=-1, keepdims=True)
    lo = np.percentile(preds, 5, axis=-1, keepdims=True)
    hi = np.percentile(preds, 95, axis=-1, keepdims=True)
    lo_k, hi_k = m + k * (lo - m), m + k * (hi - m)
    inside = (obs[..., None] >= lo_k) & (obs[..., None] <= hi_k)
    inside = inside[..., 0]
    if mask is None:
        return float(inside.mean())
    return float(inside[mask].mean()) if mask.any() else float("nan")


def p75_trigger_det(series, preds_k, thr):
    return flood_metrics(series, preds_k, thr, FS, trigger_stat="p75")


def main():
    inter = sorted(basins_of(RAG) & basins_of(DRUM), key=lambda x: int(x))
    print(f"交集 {len(inter)} 个流域，扫描 k={KS}")

    per = {k: {} for k in KS}          # k -> basin -> {overall, lead_j}
    qrows = {k: [] for k in KS}
    cov_all = {k: {} for k in KS}
    cov_ev = {k: {} for k in KS}
    drum_over, drum_lead = {}, {}
    det_acc = {}                        # (k, T) -> [tp,nobs,npred]

    for ii, b in enumerate(inter):
        if ii % 50 == 0:
            print(f"  ...{ii}/{len(inter)}", flush=True)
        obs_r, pred_r, ser_r, thr_r = load(RAG, b)
        obs_d, pred_d, _, _ = load(DRUM, b)
        n = min(len(obs_r), len(obs_d))
        obs_r, pred_r, ser_r = obs_r[:n], pred_r[:n], ser_r
        obs_d, pred_d = obs_d[:n], pred_d[:n]

        cr_d = vec_crps(obs_d, pred_d)
        drum_over[b] = float(cr_d.mean())
        drum_lead[b] = [float(cr_d[:, j].mean()) for j in range(cr_d.shape[1])]

        mu = pred_r.mean(axis=-1, keepdims=True)
        mask10 = None
        if 10 in thr_r:
            mk = event_day_mask(ser_r, thr_r[10])
            # 目标日 i+j 落在事件窗口，用 lead1 近似事件切片（够用即可比较 k 趋势）
            mask10 = mk[:n] if mk.any() else None

        for k in KS:
            pr = mu + k * (pred_r - mu)
            cr = vec_crps(obs_r, pr)
            d = {"overall": float(cr.mean())}
            for j, l in enumerate(LEAD_TIMES):
                d[f"lead{l}"] = float(cr[:, j].mean())
            per[k][b] = d
            for r in quantile_crps_rows(obs_r, cr):
                qrows[k].append({"Basin": b, **r})
            cov_all[k][b] = cov_from_base(obs_r, pred_r, k, None)
            cov_ev[k][b] = cov_from_base(obs_r, pred_r, k, mask10)

        # 检测：只对部分 k 重算 p75
        for k in DET_KS:
            pr = mu + k * (pred_r - mu)
            m = p75_trigger_det(ser_r, pr, thr_r)
            for T, mm in m.items():
                a = det_acc.setdefault((k, T), [0, 0, 0])
                for lead, x in mm["per_lead"].items():
                    a[0] += x["tp"]; a[1] += x["n_obs"]; a[2] += x["n_pred"]

    dv = pd.Series(drum_over)
    print("\n" + "=" * 74)
    print("全期 CRPS（逐流域配对 vs DRUM，负=更好）")
    print(f"  {'k':<5}{'RAG均值':>10}{'DRUM':>10}{'差异%':>9}{'胜出':>9}{'p':>12}")
    for k in KS:
        a = pd.Series({b: per[k][b]["overall"] for b in inter})
        idx = a.index.intersection(dv.index)
        a2, d2 = a[idx], dv[idx]
        try:
            _, pv = wilcoxon(a2.values, d2.values)
        except Exception:
            pv = float("nan")
        print(f"  {k:<5}{a2.mean():>10.4f}{d2.mean():>10.4f}"
              f"{100*(a2.mean()-d2.mean())/d2.mean():>+8.2f}%{(a2<d2).sum():>6}/{len(idx):<3}{pv:>12.2e}")

    print("\n尾部分位 CRPS（跨流域均值，S-C%）")
    print(f"  {'k':<5}" + "".join(f"{('top'+str(p)):>10}" for p in PERCENTS))
    base_q = None
    for k in KS:
        q = pd.DataFrame(qrows[k]).groupby("Percent")["crps"].mean()
        if base_q is None:
            base_q = q.reindex(PERCENTS)
        line = f"  {k:<5}"
        for p in PERCENTS:
            line += f"{q.get(p, np.nan):>10.3f}"
        print(line)
    # 与 k=1 相比的相对变化
    q1 = pd.DataFrame(qrows[1.0]).groupby("Percent")["crps"].mean()
    print("\n相对 k=1.0 的变化%：")
    for k in KS[1:]:
        q = pd.DataFrame(qrows[k]).groupby("Percent")["crps"].mean()
        line = f"  k={k:<4}"
        for p in PERCENTS:
            line += f"{100*(q.get(p)-q1.get(p))/q1.get(p):>+8.2f}%"
        print(line)

    print("\n90% 覆盖率（越高越好；目标 0.90）")
    print(f"  {'k':<5}{'全样本':>10}{'事件T10':>10}")
    for k in KS:
        ca = np.nanmean(list(cov_all[k].values()))
        ce = np.nanmean(list(cov_ev[k].values()))
        print(f"  {k:<5}{ca:>10.3f}{ce:>10.3f}")

    # DRUM p75 基线从 CSV 取（不重算）
    ddf = pd.read_csv(os.path.join(DRUM, "DRUM-B2_fig5_lead_metrics.csv"))
    ddf = ddf[ddf["Trigger"] == "p75"] if "Trigger" in ddf.columns else ddf
    print("\n事件检测 recall/precision/F1（trigger=p75）——DRUM 取自 CSV，RAG 为膨胀后重算")
    print(f"  {'T':<5}{'k':>5}{'Recall':>9}{'Prec':>9}{'F1':>8}   |  DRUM R/P/F1")
    for T in sorted({kk[1] for kk in det_acc}):
        g = ddf[ddf["ReturnPeriod"] == T]
        tp, nobs, npred = g["tp"].sum(), g["n_obs"].sum(), g["n_pred"].sum()
        dr = tp / nobs if nobs else 0
        dp = tp / npred if npred else 0
        df_ = 2 * dr * dp / (dr + dp) if (dr + dp) else 0
        for k in DET_KS:
            tp, nobs, npred = det_acc[(k, T)]
            r = tp / nobs if nobs else 0
            p = tp / npred if npred else 0
            f = 2 * r * p / (r + p) if (r + p) else 0
            print(f"  {T:<5}{k:>5}{r:>9.3f}{p:>9.3f}{f:>8.3f}   |  {dr:.3f}/{dp:.3f}/{df_:.3f}")


if __name__ == "__main__":
    main()
