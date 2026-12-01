"""阶段四：方案B RAG-DRUM-B 尾部评估、消融与注意力可视化。

核心评估（在测试集 runoff > Q95 的子集上）：
  - 尾部锐度：洪峰相对误差的中位数与 90 分位绝对值
  - 尾部概率校准：CRPS、90%/95% 区间覆盖率

消融（--mode）：
  main         本流域库 + 真实检索（默认）
  random       检索特异性消融：本流域库内随机 k 事件采样
  no_retrieval 无检索（history=None，交叉注意力被跳过，等价于微调后的 DRUM 解码器）
  k_grid       k 值敏感性：k ∈ {1,3,5,8} 的尾部 CRPS 曲线
  attn         注意力可视化：输出交叉注意力权重 Heatmap（PNG + NPY）

用法（逐行）：
  python -m codes.evaluate_rag_b --mode main --ckpt <ckpt.pt> --limit 8
  python -m codes.evaluate_rag_b --mode attn  --ckpt <ckpt.pt> --limit 3
"""
import argparse
import json
import os
import random
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from codes.rag_config import load_config
from codes.evaluate_rag import prepare_test_basins, tail_metrics
from codes.epsilon_conditional_rag_b import EpsModel_RAG_B
from codes.precompute_library_b import load_library_b


# --------------------------------------------------------------------------- #
# 采样
# --------------------------------------------------------------------------- #
@torch.no_grad()
def ddim_sample_b(model, xd_emb, xs_emb, history, B, n_steps, sampling_steps,
                  device, collect_attn=False, y_ret=None, guide_w_ret=0.0):
    """方案B DDIM 采样（guide_w=0，确定性）。history: [B,K,31,256] 或 None。

    collect_attn=True 时返回 (x [B,1], attn_list)，attn_list 为长度 sampling_steps
    的列表，每项 [B,H,1,N]，按「早期高噪声 → 晚期低噪声」排列。
    """
    x = torch.randn(B, 1, device=device)
    beta = torch.linspace(0.0001, 0.02, n_steps, device=device)
    alpha = 1.0 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)
    stride = n_steps // sampling_steps
    attn_list = []

    for i in range(sampling_steps - 1, -1, -1):
        t_train = i * stride
        t_norm = t_train / float(n_steps)
        t_emb = model.time_embedding(torch.full((B,), t_norm, device=device))
        if collect_attn:
            eps, attn = model.decode(x, t_emb, xd_emb, xs_emb, history, return_attn=True)
            attn_list.append(attn.cpu())          # [B,H,1,N]
        else:
            eps = model.decode(x, t_emb, xd_emb, xs_emb, history)

        ab_t = alpha_bar[t_train]
        ab_prev = torch.tensor(1.0, device=device) if i == 0 else alpha_bar[(i - 1) * stride]
        pred_x0 = (x - torch.sqrt(1.0 - ab_t) * eps) / (torch.sqrt(ab_t) + 1e-8)
        if y_ret is not None and guide_w_ret != 0.0:
            pred_x0 = pred_x0 + guide_w_ret * (y_ret - pred_x0)
        x = torch.sqrt(ab_prev) * pred_x0 + torch.sqrt(1.0 - ab_prev) * eps

    x = x.clamp(min=0.0)
    if collect_attn:
        return x, attn_list
    return x


@torch.no_grad()
def ddpm_sample_b(model, xd_emb, xs_emb, history, B, n_steps,
                  device, collect_attn=False, y_ret=None, guide_w_ret=0.0):
    """方案B DDPM 祖先采样：完整执行 n_steps 步，t>0 时加入后验噪声。"""
    x = torch.randn(B, 1, device=device)
    beta = torch.linspace(0.0001, 0.02, n_steps, device=device)
    alpha = 1.0 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)
    attn_list = []

    for t in range(n_steps - 1, -1, -1):
        t_norm = t / float(n_steps)
        t_emb = model.time_embedding(torch.full((B,), t_norm, device=device))
        if collect_attn:
            eps, attn = model.decode(x, t_emb, xd_emb, xs_emb, history, return_attn=True)
            attn_list.append(attn.cpu())
        else:
            eps = model.decode(x, t_emb, xd_emb, xs_emb, history)

        ab_t = alpha_bar[t]
        ab_prev = torch.tensor(1.0, device=device) if t == 0 else alpha_bar[t - 1]
        pred_x0 = (x - torch.sqrt(1.0 - ab_t) * eps) / (torch.sqrt(ab_t) + 1e-8)
        if y_ret is not None and guide_w_ret != 0.0:
            pred_x0 = pred_x0 + guide_w_ret * (y_ret - pred_x0)

        # q(x_{t-1} | x_t, x0) 的后验均值与方差。
        mean_coef_x0 = beta[t] * torch.sqrt(ab_prev) / (1.0 - ab_t)
        mean_coef_xt = (1.0 - ab_prev) * torch.sqrt(alpha[t]) / (1.0 - ab_t)
        mean = mean_coef_x0 * pred_x0 + mean_coef_xt * x
        if t > 0:
            posterior_var = beta[t] * (1.0 - ab_prev) / (1.0 - ab_t)
            x = mean + torch.sqrt(posterior_var) * torch.randn_like(x)
        else:
            x = mean

    x = x.clamp(min=0.0)
    if collect_attn:
        return x, attn_list
    return x


# --------------------------------------------------------------------------- #
# 单流域评估
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate_basin_b(model, library, rec, cfg, k, device, mode,
                     collect_attn=False, max_attn=1, guide_w_ret=0.0, sampler="ddim"):
    if sampler not in {"ddim", "ddpm"}:
        raise ValueError(f"未知采样器: {sampler}")
    basin = rec["basin"]
    obs_list, pred_blocks = [], []
    attn_records = []
    sampling_steps = int(cfg.evaluate.sampling_steps)
    num_samples = int(cfg.evaluate.num_samples)
    n_steps = int(cfg.train.n_steps)

    for X, Y in rec["loader"]:
        X = X.to(device)
        B = X.shape[0]
        xs = rec["static"].to(device).unsqueeze(0).expand(B, -1)

        xd_emb, xs_emb = model.encode(X, xs)
        y_ret = None
        if mode == "no_retrieval":
            history = None
            indices = None
        else:
            # 检索查询键：最近 31 天强迫编码 + q_dis_proj 预测的径流形态键（含洪峰形态排序）
            q_emb, _ = model.encode(X[:, -31:, :], xs)
            q_dis = model.q_dis_proj(q_emb)               # [B, DIS_KEY_DIM]
            history_seq, history_dis, indices = library.retrieve(
                basin, q_emb, k, q_dis=q_dis, random=(mode == "random"))
            if mode == "zero":
                history_seq = torch.zeros_like(history_seq)
                history_dis = torch.zeros_like(history_dis)
            elif mode == "shuffle_time":
                perm = torch.randperm(history_dis.shape[-1], device=history_dis.device)
                history_seq = history_seq[:, :, perm, :]
                history_dis = history_dis[:, :, perm]
            history = (history_seq, history_dis)
            # 采样引导目标：top-1 最相似历史事件的标准化洪峰峰值（与 x0 同尺度）
            if history_dis.numel() > 0:
                y_ret = history_dis[:, 0, :].max(dim=1, keepdim=True).values   # [B,1]

        def run_sampler(return_attn=False):
            if sampler == "ddim":
                return ddim_sample_b(model, xd_emb, xs_emb, history, B, n_steps,
                                     sampling_steps, device, collect_attn=return_attn,
                                     y_ret=y_ret, guide_w_ret=guide_w_ret)
            return ddpm_sample_b(model, xd_emb, xs_emb, history, B, n_steps,
                                 device, collect_attn=return_attn,
                                 y_ret=y_ret, guide_w_ret=guide_w_ret)

        per_batch = []
        for s in range(num_samples):
            if collect_attn and s < max_attn and history is not None and history[0].numel() > 0:
                x, attn_list = run_sampler(return_attn=True)
                attn_records.append((indices, attn_list))
            else:
                x = run_sampler()
            per_batch.append(x.cpu().numpy().flatten())
        pred_blocks.append(np.array(per_batch).T)         # [B, num_samples]
        obs_list.append(Y.numpy().flatten())

    obs = np.concatenate(obs_list)
    preds = np.concatenate(pred_blocks, axis=0)          # [N, num_samples]
    return obs, preds, attn_records


# --------------------------------------------------------------------------- #
# 注意力可视化
# --------------------------------------------------------------------------- #
def save_attention_heatmap(attn_np, indices, basin, k, out_dir):
    """attn_np: [steps, N]（N=k*31）；indices: [K] 检索到的事件库内序号。"""
    steps, N = attn_np.shape
    fig, ax = plt.subplots(figsize=(max(8, N * 0.12), 6))
    im = ax.imshow(attn_np, aspect="auto", cmap="viridis", origin="upper",
                   interpolation="nearest")
    ax.set_xlabel(f"检索事件时间步（{k} 个事件 × 31 天）")
    ax.set_ylabel("去噪步骤（早期高噪声 → 晚期低噪声）")
    ax.set_title(f"交叉注意力权重 — basin {basin}")

    xtick_pos, xtick_lab = [], []
    for e in range(k):
        base = e * 31
        xtick_pos += [base, base + 15, base + 30]
        xtick_lab += [f"E{e}\n-15", f"E{e}\npeak", f"E{e}\n+15"]
    ax.set_xticks(xtick_pos)
    ax.set_xticklabels(xtick_lab, fontsize=7)
    for e in range(1, k):
        ax.axvline(e * 31 - 0.5, color="white", linestyle="--", linewidth=1)

    fig.colorbar(im, ax=ax, label="attention")
    path = os.path.join(out_dir, f"attn_{basin}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    np.save(os.path.join(out_dir, f"attn_{basin}.npy"), attn_np)
    return path


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="RAG-DRUM-B 尾部评估、消融与注意力可视化")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="rag_data")
    ap.add_argument("--library_path", type=str, default=None)
    ap.add_argument("--ckpt", type=str, required=True, help="RAG-B checkpoint（.pt）")
    ap.add_argument("--mode", type=str, default="main",
                    choices=["main", "topk", "random", "shuffle_time", "zero", "no_retrieval", "k_grid", "attn"],
                    help="topk=与topk训练一致的Top-k硬检索；其余检索模式沿用原定义")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--camels_path", type=str, default=None, help="覆盖 CAMELS 数据根目录")
    ap.add_argument("--basin_list", type=str, default=None, help="覆盖流域清单文件")
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--num_samples", type=int, default=None)
    ap.add_argument("--sampling_steps", type=int, default=None)
    ap.add_argument("--guide_w_ret", type=float, default=0.1,
                    help="采样引导强度（0=关闭；每步把 pred_x0 向 top-1 历史峰值拉近该比例）")
    ap.add_argument("--result_dir", type=str, default="rag_results_b")
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（保证 DDIM 采样可复现）")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg = load_config(args.config)
    cfg.data.out_dir = args.out_dir
    if args.camels_path:
        cfg.data.camels_path = args.camels_path
    if args.basin_list:
        cfg.data.basin_list = args.basin_list
    device = torch.device(args.device)
    time_step = int(cfg.data.time_step)
    batch_size = args.batch_size or int(cfg.train.batch_size)
    k = args.k if args.k is not None else int(cfg.retrieval.top_k)
    if args.num_samples:
        cfg.evaluate.num_samples = args.num_samples
    if args.sampling_steps:
        cfg.evaluate.sampling_steps = args.sampling_steps
    os.makedirs(args.result_dir, exist_ok=True)

    records = prepare_test_basins(cfg, time_step, batch_size)
    if args.limit:
        records = records[: args.limit]
    print(f"Prepared {len(records)} test basins")

    model = EpsModel_RAG_B(input_size=cfg.model_b.input_size,
                           static_attr_len=cfg.model_b.static_attr_len,
                           hidden_size=cfg.model_b.hidden_size,
                           emb_dim=cfg.model_b.emb_dim,
                           n_heads=cfg.model_b.n_heads).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    lib_path = args.library_path or os.path.join(args.out_dir, "retrieval_library_b.pt")
    library = load_library_b(lib_path)

    # ---- 注意力可视化 ----
    if args.mode == "attn":
        for rec in tqdm(records, desc="attention viz"):
            _, _, attn_records = evaluate_basin_b(model, library, rec, cfg, k, device, "main",
                                                  collect_attn=True, max_attn=1,
                                                  guide_w_ret=args.guide_w_ret)
            if not attn_records:
                continue
            indices, attn_list = attn_records[0]
            attn = torch.stack([a[0] for a in attn_list], dim=0)   # [steps,H,1,N]
            attn = attn.mean(dim=1).squeeze(1)                      # [steps,N]
            path = save_attention_heatmap(attn.cpu().numpy(), indices[0], rec["basin"], k,
                                          args.result_dir)
            print(f"[attn] {rec['basin']}: {path}")
        return

    # ---- k 值敏感性 ----
    if args.mode == "k_grid":
        k_rows = []
        for kk in cfg.ablations.k_grid:
            rows = []
            for rec in tqdm(records, desc=f"k={kk}"):
                obs, preds, _ = evaluate_basin_b(model, library, rec, cfg, kk, device, "main",
                                                 guide_w_ret=args.guide_w_ret)
                rows.append({"basin": rec["basin"], **tail_metrics(obs, preds, rec["q_dis95"])})
            agg = pd.DataFrame(rows)
            out = {"k": int(kk), "crps_mean": float(agg["crps_mean"].mean()),
                   "crps_median": float(agg["crps_median"].mean()),
                   "rel_err_median": float(agg["rel_err_median"].mean()),
                   "rel_err_q90": float(agg["rel_err_q90"].mean()),
                   "n_tail": int(agg["n_tail"].sum())}
            print(f"k={kk}: {out}")
            k_rows.append(out)
        kdf = pd.DataFrame(k_rows)
        kdf.to_csv(os.path.join(args.result_dir, "tail_crps_k_grid.csv"), index=False)
        print(kdf.to_string(index=False))
        return

    # ---- 常规评估（main / random / no_retrieval）----
    rows = []
    for rec in tqdm(records, desc=f"mode={args.mode}"):
        obs, preds, _ = evaluate_basin_b(model, library, rec, cfg, k, device, args.mode,
                                         guide_w_ret=args.guide_w_ret)
        rows.append({"basin": rec["basin"], **tail_metrics(obs, preds, rec["q_dis95"])})

    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.result_dir, f"tail_{args.mode}.csv")
    df.to_csv(out_csv, index=False)
    summary = {
        "mode": args.mode, "k": k, "seed": args.seed,
        "n_tail_total": int(df["n_tail"].sum()),
        "crps_mean": float(df["crps_mean"].mean()),
        "rel_err_median": float(df["rel_err_median"].mean()),
        "rel_err_q90": float(df["rel_err_q90"].mean()),
        "coverage_90": float(df["coverage_90"].mean()),
        "coverage_95": float(df["coverage_95"].mean()),
    }
    with open(os.path.join(args.result_dir, f"summary_{args.mode}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    print(df.describe().to_string())


if __name__ == "__main__":
    main()
