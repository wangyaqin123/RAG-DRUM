"""实验一：单步径流 nowcasting 逐流域 CRPS 分位评估（对齐论文图 2a/2b）。

复现论文（Ou et al., GRL 2025）"Experiment 1" 的核心指标：
  对每个流域在测试期逐日做 0 天前导的径流 nowcasting，得到 obs[N] 与 preds[N,50]，
  再按该流域日流量大小排名，切出 top N%（10/5/2/1/0.5/0.2/0.1%）最高流量日，
  每档计算逐流域平均 CRPS，输出 {MODEL}_top{n}.csv（列：Basin,CRPS）。

产物格式与 plot_data/CRPS/{DRUM,LSTM_p,LSTM_d}_top{n}.csv 完全一致，
可直接被 plot_figure2.ipynb 读取，与 LSTM-p/LSTM-d 排进同一张图（图 2a/2b）。

测试期默认采用论文口径 1995-10-01 ~ 2005-09-30（仓库原配置为 2000 结束），
以保证与 plot_data 中 LSTM 基线同口径。

用法（工作目录 = repo 根，逐行）：
  # DRUM 基线（冒烟：前 3 个流域）
  python -m codes.evaluate_experiment1 --model drum --config config/rag_config.yaml \
      --out_dir rag_data --drum_ckpt final_models/eps_conditional_model.pt \
      --result_dir rag_results_experiment1 --limit 3

  # DRUM 基线（全量 531 流域）
  python -m codes.evaluate_experiment1 --model drum --config config/rag_config.yaml \
      --out_dir rag_data --drum_ckpt final_models/eps_conditional_model.pt \
      --result_dir rag_results_experiment1

  # RAG-DRUM（方案A）
  python -m codes.evaluate_experiment1 --model rag --config config/rag_config.yaml \
      --out_dir rag_data --ckpt <rag.pt> --result_dir rag_results_experiment1
"""
import argparse
import json
import os
import random
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from codes.rag_config import load_config
from codes.epsilon_conditional import EpsModel
from codes.epsilon_conditional_rag import EpsModel_RAG
from codes.epsilon_conditional_rag_b import EpsModel_RAG_B
from codes.precompute_library import load_library
from codes.precompute_library_b import load_library_b
from codes.evaluate_rag import (
    prepare_test_basins, evaluate_basin, empirical_crps, ddim_sample, ddpm_sample)
from codes.evaluate_rag_b import evaluate_basin_b

# 论文图 2a 的 7 档 top 百分位（%）
PERCENTS = [10, 5, 2, 1, 0.5, 0.2, 0.1]


@torch.no_grad()
def evaluate_basin_drum(model, rec, cfg, device, sampler="ddim"):
    """DRUM 基线评估（优化：每 batch 只编码一次，采样复用编码结果）。"""
    if sampler not in {"ddim", "ddpm"}:
        raise ValueError(f"未知采样器: {sampler}")
    obs_list, pred_blocks = [], []
    sampling_steps = int(cfg.evaluate.sampling_steps)
    num_samples = int(cfg.evaluate.num_samples)
    n_steps = int(cfg.train.n_steps)

    for X, Y in rec["loader"]:
        X = X.to(device)
        B = X.shape[0]
        xs = rec["static"].to(device).unsqueeze(0).expand(B, -1)
        xd_emb, xs_emb = model.encode(X, xs)  # 一次编码

        def predict_fn(x, t_norm, _xd_emb=xd_emb, _xs_emb=xs_emb):
            t_emb = model.time_embedding(torch.full((x.shape[0],), t_norm, device=device))
            return model.decode(x, t_emb, _xd_emb, _xs_emb)

        per_batch = []
        for _ in range(num_samples):
            if sampler == "ddim":
                x = ddim_sample(predict_fn, B, n_steps, sampling_steps, device, out_dim=1)
            else:
                x = ddpm_sample(predict_fn, B, n_steps, device, out_dim=1)
            per_batch.append(x.cpu().numpy().flatten())
        pred_blocks.append(np.array(per_batch).T)  # [B, num_samples]
        obs_list.append(Y.numpy().flatten())

    return np.concatenate(obs_list), np.concatenate(pred_blocks, axis=0)


def percentile_crps(obs, preds):
    """obs [N], preds [N, S]。按 obs 分位切 top N%，返回 {level_str: (n, crps_mean)}。"""
    out = {}
    for p in PERCENTS:
        thr = float(np.percentile(obs, 100.0 - p))
        idx = np.where(obs >= thr)[0]
        if len(idx) == 0:
            out[str(p)] = (0, float("nan"))
            continue
        crps_vals = np.array([empirical_crps(preds[i], obs[i]) for i in idx])
        out[str(p)] = (int(len(idx)), float(crps_vals.mean()))
    return out


def dump_basin(dump_dir, basin, obs, preds):
    """保存单流域样本：predict.npy[T,S] / sample.npy[S,T] / true.npy[T]，返回 all_results 行。"""
    sub = os.path.join(dump_dir, f"{int(basin):08d}")
    os.makedirs(sub, exist_ok=True)
    np.save(os.path.join(sub, "predict.npy"), preds)   # 对齐 DRUM 格式 [T,S]
    np.save(os.path.join(sub, "sample.npy"), preds.T)  # 对齐 LSTM-p 格式 [S,T]
    np.save(os.path.join(sub, "true.npy"), obs)
    return pd.DataFrame({"Basin": int(basin), "y_pred": preds.mean(axis=1), "y_true": obs})


def main():
    ap = argparse.ArgumentParser(description="实验一：逐流域 CRPS 分位评估")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="rag_data")
    ap.add_argument("--model", type=str, required=True, choices=["drum", "rag", "rag_b"])
    ap.add_argument("--ckpt", type=str, default=None, help="RAG checkpoint（model=rag 时必填）")
    ap.add_argument("--drum_ckpt", type=str, default=None, help="DRUM 基线 checkpoint（model=drum 时必填）")
    ap.add_argument("--library_path", type=str, default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--test_start", type=str, default=None,
                    help="测试期开始（None=沿用配置；对齐 DRUM 用 1995-06-26）")
    ap.add_argument("--test_end", type=str, default="2005-09-30T00:00:00",
                    help="测试期结束（论文口径 2005，仓库默认 2000）")
    ap.add_argument("--result_dir", type=str, default="rag_results_experiment1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--basin_start", type=int, default=0, help="起始流域下标（多 GPU 分片用）")
    ap.add_argument("--basin_end", type=int, default=-1, help="结束流域下标（不含，-1=全部；多 GPU 分片用）")
    ap.add_argument("--basin_ids", type=str, default=None,
                    help="只评指定流域，逗号分隔 ID（如前导零可省略），优先于 start/end")
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--num_samples", type=int, default=None)
    ap.add_argument("--sampling_steps", type=int, default=None)
    ap.add_argument("--sampler", type=str, default="ddim", choices=["ddim", "ddpm"],
                    help="采样器；ddpm 固定完整执行 train.n_steps 步（drum/rag_b 支持）")
    ap.add_argument("--dump_dir", type=str, default=None,
                    help="保存逐流域 predict.npy[T,S]/sample.npy[S,T]/true.npy 与 all_results.csv（图2c-j 用）")
    ap.add_argument("--guide_w_ret", type=float, default=0.1,
                    help="采样引导强度（0=关闭；每步把 pred_x0 向 top-1 历史峰值拉近该比例）")
    ap.add_argument("--mode", type=str, default="main",
                    choices=["main", "topk", "random", "shuffle_time", "zero", "no_retrieval"],
                    help="RAG-B 检索模式：main=原测试检索；topk=与topk训练一致的Top-k硬检索；"
                         "random=随机事件；shuffle_time=打乱31天径流顺序；zero=可学习空记忆")
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.sampler == "ddpm" and args.model not in ("rag_b", "drum"):
        ap.error("--sampler ddpm 目前仅支持 --model drum 或 rag_b")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg = load_config(args.config)
    cfg.data.out_dir = args.out_dir
    # 覆盖测试期结束日期：论文口径 2005，仓库原默认 2000
    if args.test_start:
        cfg.data.date_ranges["test_start"] = args.test_start
    cfg.data.date_ranges["test_end"] = args.test_end

    device = torch.device(args.device)
    time_step = int(cfg.data.time_step)
    batch_size = args.batch_size or int(cfg.train.batch_size)
    if args.num_samples:
        cfg.evaluate.num_samples = args.num_samples
    if args.sampling_steps:
        cfg.evaluate.sampling_steps = args.sampling_steps
    os.makedirs(args.result_dir, exist_ok=True)

    records = prepare_test_basins(cfg, time_step, batch_size)
    if args.basin_ids:
        want = set(int(b) for b in args.basin_ids.split(",") if b.strip())
        records = [r for r in records if int(r["basin"]) in want]
    if args.basin_end > 0:
        records = records[args.basin_start: args.basin_end]
    elif args.basin_start > 0:
        records = records[args.basin_start:]
    if args.limit:
        records = records[: args.limit]
    print(f"Prepared {len(records)} test basins (test_end={args.test_end})")

    dump_rows = []
    if args.model == "drum":
        assert args.drum_ckpt, "--drum_ckpt required for model=drum"
        model = EpsModel(input_size=cfg.model_a.input_size,
                         static_attr_len=cfg.model_a.static_attr_len,
                         hidden_size=cfg.model_a.hidden_size,
                         emb_dim=cfg.model_a.emb_dim).to(device)
        model.load_state_dict(torch.load(args.drum_ckpt, map_location=device))
        model.eval()

        rows = []
        for rec in tqdm(records, desc="DRUM"):
            obs, preds = evaluate_basin_drum(model, rec, cfg, device, sampler=args.sampler)
            if args.dump_dir:
                dump_rows.append(dump_basin(args.dump_dir, rec["basin"], obs, preds))
            pc = percentile_crps(obs, preds)
            row = {"Basin": rec["basin"]}
            for p in PERCENTS:
                row[f"top{p}"] = pc[str(p)][1]
            rows.append(row)
        prefix = "DRUM"
    elif args.model == "rag":  # rag（方案A，池化拼接）
        assert args.ckpt, "--ckpt required for model=rag"
        tau = args.tau if args.tau is not None else float(cfg.retrieval.tau)
        k = args.k if args.k is not None else int(cfg.retrieval.top_k)
        model = EpsModel_RAG(input_size=cfg.model_a.input_size,
                             static_attr_len=cfg.model_a.static_attr_len,
                             hidden_size=cfg.model_a.hidden_size,
                             emb_dim=cfg.model_a.emb_dim,
                             c_ret_dim=cfg.model_a.c_ret_dim,
                             reduced_dim=cfg.model_a.reduced_dim).to(device)
        model.load_state_dict(torch.load(args.ckpt, map_location=device))
        model.eval()
        lib_path = args.library_path or os.path.join(args.out_dir, "retrieval_library.pt")
        library = load_library(lib_path)

        rows = []
        for rec in tqdm(records, desc="RAG"):
            obs, preds = evaluate_basin(model, library, rec, cfg, k, tau, "main", device)
            if args.dump_dir:
                dump_rows.append(dump_basin(args.dump_dir, rec["basin"], obs, preds))
            pc = percentile_crps(obs, preds)
            row = {"Basin": rec["basin"]}
            for p in PERCENTS:
                row[f"top{p}"] = pc[str(p)][1]
            rows.append(row)
        prefix = "RAG-DRUM"

    elif args.model == "rag_b":
        # 方案B（交叉注意力 + 径流形态键），配置取自 config/rag_config_b.yaml
        assert args.ckpt, "--ckpt required for model=rag_b"
        k = args.k if args.k is not None else int(cfg.retrieval.top_k)
        model = EpsModel_RAG_B(input_size=cfg.model_b.input_size,
                               static_attr_len=cfg.model_b.static_attr_len,
                               hidden_size=cfg.model_b.hidden_size,
                               emb_dim=cfg.model_b.emb_dim,
                               n_heads=cfg.model_b.n_heads).to(device)
        model.load_state_dict(torch.load(args.ckpt, map_location=device))
        model.eval()
        lib_path = args.library_path or os.path.join(args.out_dir, "retrieval_library_b.pt")
        library = load_library_b(lib_path)

        rows = []
        for rec in tqdm(records, desc="RAG-B"):
            obs, preds, _ = evaluate_basin_b(model, library, rec, cfg, k, device, args.mode,
                                             guide_w_ret=args.guide_w_ret, sampler=args.sampler)
            if args.dump_dir:
                dump_rows.append(dump_basin(args.dump_dir, rec["basin"], obs, preds))
            pc = percentile_crps(obs, preds)
            row = {"Basin": rec["basin"]}
            for p in PERCENTS:
                row[f"top{p}"] = pc[str(p)][1]
            rows.append(row)
        prefix = "RAG-DRUM-B"

    df = pd.DataFrame(rows)
    # 每个分位单独写一个 CSV（列 Basin,CRPS），对齐 plot_data 格式
    for p in PERCENTS:
        sub = df[["Basin", f"top{p}"]].rename(columns={f"top{p}": "CRPS"})
        sub.to_csv(os.path.join(args.result_dir, f"{prefix}_top{p}.csv"), index=False)

    summary = {"model": prefix, "mode": args.mode, "sampler": args.sampler,
               "test_end": args.test_end, "num_samples": int(cfg.evaluate.num_samples),
               "seed": args.seed, "n_basins": int(len(df))}
    for p in PERCENTS:
        summary[f"crps_top{p}_mean"] = float(df[f"top{p}"].mean())
    with open(os.path.join(args.result_dir, f"summary_{prefix}_experiment1.json"), "w") as f:
        json.dump(summary, f, indent=1)

    if args.dump_dir and dump_rows:
        pd.concat(dump_rows, ignore_index=True).to_csv(
            os.path.join(args.dump_dir, "all_results.csv"), index=False)
        print(f"Dumped {len(dump_rows)} basins -> {args.dump_dir}/{{basin:08d}}/ + all_results.csv")

    print("\n跨流域 CRPS 均值（各 top 分位）：")
    print(df[[f"top{p}" for p in PERCENTS]].describe().to_string())
    print(f"\nSaved {len(PERCENTS)} CSVs -> {args.result_dir}/{prefix}_top*.csv")


if __name__ == "__main__":
    main()
