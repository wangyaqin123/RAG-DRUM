"""典型极端事件筛选：找 RAG 明显比 DRUM 更贴住洪峰的大洪水事件。
第一步：用 obs_series + thresholds.json（便宜）扫全部流域的 T20+ 事件
第二步：仅对候选事件加载两边 preds，算各预见期峰值误差/覆盖率
"""
import json
from pathlib import Path

import numpy as np

RAG = Path("rag_results_b2_v2ep400_531/preds")
DRUM = Path("rag_results_b2_drum_531/preds")
LEADS = [0, 3, 6]          # lead 1/4/7（天）


def events_above(series, thr, min_sep=15):
    """局部极大超阈值事件，返回 [(peak_idx, peak_val)]。"""
    out, last = [], -10**9
    for i in range(1, len(series) - 1):
        if series[i] >= thr and series[i] >= series[i - 1] and series[i] >= series[i + 1]:
            if i - last >= min_sep:
                out.append((i, float(series[i])))
                last = i
    return out


# ---- 第一步：扫事件（只读 obs_series，便宜） ----
cands = []
for d in sorted(DRUM.iterdir()):
    b = d.name
    try:
        obs = np.load(d / "obs_series.npy")
        thr = json.loads((d / "thresholds.json").read_text())
    except Exception:
        continue
    t20 = float(thr.get("20", thr.get(20, np.inf)))
    mean_q = float(obs.mean())
    for pk, pv in events_above(obs, t20):
        if pv > t20 * 1.3 and pv / max(mean_q, 1e-6) > 8:   # 又大又陡的事件
            cands.append((b, pk, pv, pv / mean_q))
cands.sort(key=lambda x: -x[2])
cands = cands[:40]
print(f"候选事件 {len(cands)} 个，示例: {cands[:5]}")

# ---- 第二步：加载候选 preds，算峰值表现 ----
rows = []
for b, pk, pv, ratio in cands:
    try:
        pr = np.load(RAG / b / "preds.npy")
        pdd = np.load(DRUM / b / "preds.npy")
        obs = np.load(DRUM / b / "obs_series.npy")
    except Exception:
        continue
    ov = obs[pk]
    rec = dict(basin=b, pk=pk, peak=ov, ratio=ratio, leads={})
    for j in LEADS:
        i = pk - j
        if i < 0:
            continue
        er = abs(np.median(pr[i, j]) - ov) / ov
        ed = abs(np.median(pdd[i, j]) - ov) / ov
        cov_r = np.percentile(pr[i, j], 5) <= ov <= np.percentile(pr[i, j], 95)
        cov_d = np.percentile(pdd[i, j], 5) <= ov <= np.percentile(pdd[i, j], 95)
        rec["leads"][j + 1] = (er, ed, cov_r, cov_d)
    if len(rec["leads"]) < 3:
        continue
    # 评分：DRUM 误差 - RAG 误差（越大 RAG 越好），取三 lead 平均
    diff = np.mean([ed_ - er_ for er_, ed_, _, _ in rec["leads"].values()])
    rec["diff"] = diff
    rows.append(rec)

rows.sort(key=lambda r: -r["diff"])
print("\nTop 8 事件（diff = DRUM峰值误差 - RAG峰值误差，>0 表示 RAG 更好）:")
for r in rows[:8]:
    ls = " | ".join(f"L{k}: err {v[0]*100:.1f}% vs {v[1]*100:.1f}%"
                    f"{' Ⓡ' if v[2] else ''}{' Ⓓ' if v[3] else ''}"
                    for k, v in r["leads"].items())
    print(f"{r['basin']} peak={r['peak']:.0f} ratio={r['ratio']:.0f}x diff={r['diff']*100:+.1f}%  {ls}")
