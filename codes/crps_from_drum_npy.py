"""从 DRUM_results_full531 的逐流域 npy 计算实验一分位 CRPS（同口径：DDIM, 100样本, 逐流域分位）。

用法：python -m codes.crps_from_drum_npy
输出：DRUM_results_full531/crps_top/DRUM_DDIM_top{n}.csv（列：Basin,CRPS）
"""
import os
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm

from codes.evaluate_rag import empirical_crps

PERCENTS = [10, 5, 2, 1, 0.5, 0.2, 0.1]
NUM_SAMPLES = 100  # 对齐 RAG-B 评估的 num_samples=100（DRUM npy 本身存了 100 样本）

ROOT = "DRUM_results_full531"
OUT = os.path.join(ROOT, "crps_top")
os.makedirs(OUT, exist_ok=True)


def percentile_crps(obs, preds):
    out = {}
    for p in PERCENTS:
        thr = float(np.percentile(obs, 100.0 - p))
        idx = np.where(obs >= thr)[0]
        if len(idx) == 0:
            out[str(p)] = np.nan
            continue
        crps_vals = np.array([empirical_crps(preds[i], obs[i]) for i in idx])
        out[str(p)] = float(crps_vals.mean())
    return out


def main():
    basins = [os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "*"))
              if os.path.isdir(p)]
    basins = sorted(b for b in basins if b.isdigit())
    print(f"found {len(basins)} basins")

    rows = {str(p): [] for p in PERCENTS}

    for b in tqdm(basins):
        d = os.path.join(ROOT, b, b)
        true_p = os.path.join(d, "true.npy")
        samp_p = os.path.join(d, "sample.npy")
        if not (os.path.exists(true_p) and os.path.exists(samp_p)):
            continue
        obs = np.load(true_p).astype(np.float64)
        preds = np.load(samp_p).astype(np.float64)
        if preds.shape[1] > NUM_SAMPLES:
            preds = preds[:, :NUM_SAMPLES]
        pc = percentile_crps(obs, preds)
        for p in PERCENTS:
            rows[str(p)].append({"Basin": int(b), "CRPS": pc[str(p)]})

    for p in PERCENTS:
        df = pd.DataFrame(rows[str(p)])
        out_p = os.path.join(OUT, f"DRUM_DDIM_top{p}.csv")
        df.to_csv(out_p, index=False)
        print(f"top{p}: n={len(df)}, mean={df['CRPS'].mean():.4f}")

    print("done ->", OUT)


if __name__ == "__main__":
    main()
