import pandas as pd
import numpy as np

def load(d, prefix):
    L = pd.read_csv(f"{d}/{prefix}_fig5_lead_metrics.csv")
    LT = pd.read_csv(f"{d}/{prefix}_fig5_mean_lead_time.csv")
    return L, LT

RL, RLT = load("rag_results_b2_trig_tau005", "RAG-DRUM-B2")
DL, DLT = load("rag_results_b2_trig_drum", "DRUM-B2")

hdr = f"{'T':>2} {'trg':>5} | {'RAG recall':>10} {'RAG prec':>8} {'RAG F1':>7} || {'DRUM recall':>10} {'DRUM prec':>8} {'DRUM F1':>7}"
print(hdr)
for T in [2, 5, 10, 20, 50]:
    for tr in ["p50", "mean", "p75", "p90"]:
        rp = RL[(RL.ReturnPeriod == T) & (RL.Trigger == tr)]
        dp = DL[(DL.ReturnPeriod == T) & (DL.Trigger == tr)]
        rr = rp.tp.sum() / rp.n_obs.sum() if rp.n_obs.sum() else 0
        rprec = rp.tp.sum() / rp.n_pred.sum() if rp.n_pred.sum() else 0
        rf = 2 * rr * rprec / (rr + rprec) if rr + rprec else 0
        dr = dp.tp.sum() / dp.n_obs.sum() if dp.n_obs.sum() else 0
        dprec = dp.tp.sum() / dp.n_pred.sum() if dp.n_pred.sum() else 0
        df = 2 * dr * dprec / (dr + dprec) if dr + dprec else 0
        print(f"{T:>2} {tr:>5} | {rr:>10.3f} {rprec:>8.3f} {rf:>7.3f} || {dr:>10.3f} {dprec:>8.3f} {df:>7.3f}")
    print("-" * 72)

print("\n=== 平均提前天数 ===")
for T in [2, 5, 10, 20, 50]:
    line = f"T{T:<3}"
    for tr in ["p50", "mean", "p75", "p90"]:
        rs = RLT[(RLT.ReturnPeriod == T) & (RLT.Trigger == tr)]
        ds = DLT[(DLT.ReturnPeriod == T) & (DLT.Trigger == tr)]
        a = rs.mean_lead_time.mean() if len(rs) else float("nan")
        b = ds.mean_lead_time.mean() if len(ds) else float("nan")
        line += f"  {tr}: R{a:.2f}/D{b:.2f}"
    print(line)
