"""全 531 流域对比：v2模型ep400+v2全量库(tau0.03) vs DRUM无检索基线。
  S = rag_results_b2_v2ep400_531  (RAG-DRUM-B2)
  C = rag_results_b2_drum_531     (DRUM-B2)
同 531 流域、100x120、seed42，基于官方 CSV 直接配对检验。
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

S = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("rag_results_b2_v2ep400_531")
C = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("rag_results_b2_drum_531")
SKIP_NSE = "--no-nse" in sys.argv
SP, CP = "RAG-DRUM-B2", "DRUM-B2"


def read(f):
    df = pd.read_csv(f)
    df["Basin"] = df["Basin"].astype(str).str.zfill(8)
    return df


def overall(prefix, d):
    df = read(d / f"{prefix}_lead_crps.csv")
    ser = pd.Series(df.drop(columns=["Basin"]).mean(axis=1).values, index=df["Basin"].values)
    return float(ser.mean()), ser


def lead_by_lead(prefix, d):
    return read(d / f"{prefix}_lead_crps.csv").drop(columns=["Basin"]).mean()


def quantile(prefix, d):
    return read(d / f"{prefix}_fig5_quantile_crps.csv").groupby("Percent")["crps"].mean()


def event_crps(prefix, d):
    df = read(d / f"{prefix}_fig5_event_crps.csv")
    df = df[df["n_days"] > 0]
    return df.groupby("ReturnPeriod").apply(
        lambda g: (g["crps"] * g["n_days"]).sum() / g["n_days"].sum(), include_groups=False)


def det(prefix, d, trigger="mean"):
    df = read(d / f"{prefix}_fig5_lead_metrics.csv")
    if "Trigger" in df.columns:
        df = df[df["Trigger"] == trigger]
    out = {}
    for rp, g in df.groupby("ReturnPeriod"):
        tp, nobs, npred = g["tp"].sum(), g["n_obs"].sum(), g["n_pred"].sum()
        if nobs == 0:
            continue
        rec = tp / nobs
        pre = tp / npred if npred > 0 else 0.0
        out[rp] = dict(recall=rec, precision=pre,
                       f1=2 * rec * pre / (rec + pre) if (rec + pre) > 0 else 0.0,
                       n_obs=int(nobs))
    return out


def lead_time(prefix, d):
    df = read(d / f"{prefix}_fig5_mean_lead_time.csv")
    if "Trigger" in df.columns:
        df = df[df["Trigger"] == "mean"]
    df = df[df["n_events"] > 0]
    return df.groupby("ReturnPeriod").apply(
        lambda g: (g["mean_lead_time"] * g["n_events"]).sum() / g["n_events"].sum(),
        include_groups=False)


def cov(prefix, d):
    df = read(d / f"{prefix}_fig5_spread_coverage.csv")
    df = df[df["n"] > 0]
    return df.groupby("Slice").apply(lambda g: pd.Series({
        "spread": (g["spread_mean"] * g["n"]).sum() / g["n"].sum(),
        "cov90": (g["coverage90"] * g["n"]).sum() / g["n"].sum()}), include_groups=False)


def nse_per_basin(d):
    """每流域每 lead 的 NSE，返回 DataFrame [Basin, Lead1..7]。"""
    rows = {}
    for bdir in sorted((d / "preds").iterdir()):
        pf, of = bdir / "preds.npy", bdir / "obs.npy"
        if not (pf.exists() and of.exists()):
            continue
        p = np.load(pf).astype(np.float64)
        o = np.load(of).astype(np.float64)
        m = p.mean(axis=-1)
        rec = {}
        for k in range(o.shape[1]):
            e = o[:, k]
            denom = ((e - e.mean()) ** 2).sum()
            rec[f"Lead{k+1}"] = (1 - ((m[:, k] - e) ** 2).sum() / denom) if denom > 0 else np.nan
        rows[bdir.name.zfill(8)] = rec
    return pd.DataFrame(rows).T


def ptest(a, b, name):
    idx = a.index.intersection(b.index)
    a, b = a[idx].dropna(), b[idx].dropna()
    idx = a.index.intersection(b.index)
    a, b = a[idx], b[idx]
    try:
        _, pv = wilcoxon(a.values, b.values)
    except Exception:
        pv = float("nan")
    print(f"    {name:<12} 胜出={(a<b).sum():>3}/{len(idx):<3} 中位S-C={(a-b).median():+.4f}  p={pv:.3e}")


s_over, s_per = overall(SP, S)
c_over, c_per = overall(CP, C)
print("=" * 84)
print("[0] 全期 CRPS（531 流域均值）")
print(f"  S RAG v2ep400+v2库 : {s_over:.4f}")
print(f"  C DRUM 无检索      : {c_over:.4f}   (S vs C {100*(s_over-c_over)/c_over:+.2f}%)")
common = s_per.index.intersection(c_per.index)
diff = s_per[common] - c_per[common]
try:
    _, p = wilcoxon(s_per[common].values, c_per[common].values)
    print(f"  配对Wilcoxon: p={p:.3e}  中位差值={diff.median():+.4f}")
except Exception as ex:
    print(f"  Wilcoxon失败: {ex}")
print(f"  逐流域胜出: {(diff < 0).sum()}/{len(common)}")

ls, lc = lead_by_lead(SP, S), lead_by_lead(CP, C)
print("\n[1] 分预见期 CRPS        S        C      S-C%")
for i in range(len(ls)):
    print(f"  Lead{i+1}:          {ls.iloc[i]:>8.4f}{lc.iloc[i]:>9.4f}{100*(ls.iloc[i]-lc.iloc[i])/lc.iloc[i]:>8.2f}%")

gs, gc = quantile(SP, S), quantile(CP, C)
print("\n[2] 分位尾部 CRPS        S        C      S-C%")
for p in sorted(gs.index, reverse=True):
    print(f"  top{p:<5}         {gs[p]:>8.3f}{gc[p]:>9.3f}{100*(gs[p]-gc[p])/gc[p]:>8.2f}%")

es, ec = event_crps(SP, S), event_crps(CP, C)
print("\n[3] 事件窗口条件 CRPS    S        C      S-C%")
for rp in sorted(es.index):
    c_ = ec.get(rp, np.nan)
    print(f"  T={rp:<4}          {es[rp]:>8.3f}{c_:>9.3f}{100*(es[rp]-c_)/c_:>8.2f}%")

ds, dc = det(SP, S), det(CP, C)
print("\n[4] 事件检测（Trigger=mean, tp 汇总）")
print(f"  {'RP':<5}{'指标':<11}{'S':>8}{'C':>8}{'S-C%':>9}{'n_obs':>8}")
for rp in sorted(ds):
    for m in ["recall", "precision", "f1"]:
        s_, c_ = ds[rp][m], dc.get(rp, {}).get(m, np.nan)
        print(f"  T{rp:<4}{m:<11}{s_:>8.3f}{c_:>8.3f}{(100*(s_-c_)/c_ if c_ else float('nan')):>8.1f}%{ds[rp]['n_obs']:>8}")

ts, tc = lead_time(SP, S), lead_time(CP, C)
print("\n[5] 平均提前天数（Trigger=mean）")
for rp in sorted(ts.index):
    print(f"  T={rp:<4}  S={ts[rp]:.2f}  C={tc.get(rp, float('nan')):.2f}")

cs, cc = cov(SP, S), cov(CP, C)
print("\n[6] 5% spread / 90% 覆盖率（n 加权）")
print(f"  {'Slice':<14}{'S spread':>10}{'S cov':>8}{'C spread':>10}{'C cov':>8}")
for sl in cs.index:
    if sl in cc.index:
        print(f"  {sl:<14}{cs.loc[sl,'spread']:>10.2f}{cs.loc[sl,'cov90']:>8.3f}"
              f"{cc.loc[sl,'spread']:>10.2f}{cc.loc[sl,'cov90']:>8.3f}")


def paired_quantile():
    def piv(d, prefix):
        df = read(d / f"{prefix}_fig5_quantile_crps.csv")
        return df.pivot_table(index="Basin", columns="Percent", values="crps", aggfunc="mean")
    return piv(S, SP), piv(C, CP)


def paired_event():
    def piv(d, prefix):
        df = read(d / f"{prefix}_fig5_event_crps.csv")
        df = df[df["n_days"] > 0]
        return df.pivot_table(index="Basin", columns="ReturnPeriod", values="crps", aggfunc="mean")
    return piv(S, SP), piv(C, CP)


print("\n[7] 逐流域配对检验（Wilcoxon）")
qs, qc = paired_quantile()
print("  尾部分位 CRPS:")
for p in sorted(qs.columns, reverse=True):
    ptest(qs[p].dropna(), qc[p].dropna(), f"top{p}")

evs, evc = paired_event()
print("  事件窗口 CRPS:")
for rp in sorted(evs.columns):
    ptest(evs[rp].dropna(), evc[rp].dropna(), f"T{rp}")

if not SKIP_NSE:
    print("\n[8] NSE（由缓存 npy 计算，531 流域均值 + 配对）")
    ns, nc = nse_per_basin(S), nse_per_basin(C)
    for k in ns.columns:
        a, b = ns[k].dropna(), nc[k].dropna()
        idx = a.index.intersection(b.index)
        a, b = a[idx], b[idx]
        try:
            _, pv = wilcoxon(a.values, b.values)
        except Exception:
            pv = float("nan")
        print(f"  {k}:  S={a.mean():.4f}  C={b.mean():.4f}  diff={a.mean()-b.mean():+.4f}  "
              f"胜出={(a>b).sum()}/{len(idx)}  p={pv:.3e}")
