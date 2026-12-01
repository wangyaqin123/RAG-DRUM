"""阶段三：方案B RAG-DRUM-B 分阶段训练脚本（交叉注意力引导的去噪器）。

与方案A (train_rag.py) 的区别：
  - 模型为 EpsModel_RAG_B：decoder 输入维度保持 513，插入多头交叉注意力；
  - 检索库为 RetrievalLibraryB：存完整时序 [n,31,256]，检索用池化键；
  - 损失中传给 decode 的是 history [B,K,31,256]（而非方案A的 c_ret [B,384]）。

流程：
  1. 加载 DRUM 预训练 EpsModel → 构建 EpsModel_RAG_B → 完整复制权重 → 冻结编码器；
  2. 从 retrieval_library_b.pt 加载本流域检索库；
  3. 训练循环：encode → retrieve(history) → decode → 噪声 MSE（可选极端样本加权 2.0）。

用法（工作目录 = repo 根目录，逐行执行）：
  python -m codes.train_rag_b --limit 8                    # 冒烟：前 8 个流域，1 个 epoch
  python -m codes.train_rag_b --epochs 200                 # 全量 531 流域分阶段训练
"""
import argparse
import logging
import os
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from pathlib import Path
from tqdm import tqdm

from codes.rag_config import load_config
from codes.train_rag import prepare_basins
from codes.diffusion import Diffusion
from codes.epsilon_conditional_rag_b import (
    EpsModel_RAG_B, load_rag_b_from_pretrained, freeze_encoder_b)
from codes.precompute_library_b import load_library_b


def rag_b_loss(model, diffusion, library, basin, x0, c, xs, q_std, q_dis95,
               top_k, extreme_weight, retrieval_mode="main", tau=0.1,
               target_dates=None, gumbel_tau=0.5, gumbel_generator=None):
    """方案B 条件损失：交叉注意力增强的噪声预测 MSE。

    main     使用可微软检索；
    topk     使用与测试一致的 Top-k 硬检索（不可微，需冻结 q_dis_proj）；
    gumbel_topk 使用 Gumbel-softmax + STE 的可微硬 Top-k（前向与测试一致，
               q_dis_proj 可训练）。
    topk / gumbel_topk 训练都会先排除窗口覆盖目标日期的当前/重叠事件，
    避免直接看到答案。
    """
    device = x0.device
    B = x0.shape[0]
    t = torch.randint(0, diffusion.n_steps, (B,), dtype=torch.long, device=device)
    noise = torch.randn_like(x0)
    xt = diffusion.q_sample(x0, t, eps=noise)

    t_emb = model.time_embedding(t / float(diffusion.n_steps))
    xd_emb, xs_emb = model.encode(c, xs)          # xd_emb: [B,256]（decode 用，365 天上下文）
    # 检索查询键：最近 31 天强迫编码 + 预测的径流形态键
    q_emb, _ = model.encode(c[:, -31:, :], xs)
    q_dis = model.q_dis_proj(q_emb)               # [B, DIS_KEY_DIM]
    if retrieval_mode == "topk":
        if target_dates is None:
            raise ValueError("topk 训练必须提供 target_dates 以排除当前及重叠事件")
        history_seq, history_dis, indices = library.retrieve(
            basin, q_emb, top_k, q_dis=q_dis, target_dates=target_dates)
        history_mask = indices >= 0
    elif retrieval_mode == "gumbel_topk":
        if target_dates is None:
            raise ValueError("gumbel_topk 训练必须提供 target_dates 以排除当前及重叠事件")
        history_seq, history_dis, indices = library.gumbel_topk(
            basin, q_emb, q_dis, top_k, tau=gumbel_tau,
            target_dates=target_dates, generator=gumbel_generator)
        history_mask = indices >= 0
    else:
        history_seq, history_dis = library.soft_retrieve(
            basin, q_emb, q_dis, tau=tau, random=(retrieval_mode == "random"))
        history_mask = None
    if retrieval_mode == "zero":
        # 可学习空记忆：保留相同的注意力模块和训练步数，但不提供任何检索内容。
        history_seq = torch.zeros_like(history_seq)
        history_dis = torch.zeros_like(history_dis)
    elif retrieval_mode == "shuffle_time":
        # 保持检索事件及其数值分布，只破坏 31 天径流过程的时间顺序。
        perm = torch.randperm(history_dis.shape[1], device=history_dis.device)
        history_seq = history_seq[:, perm, :]
        history_dis = history_dis[:, perm]

    history = ((history_seq, history_dis) if history_mask is None else
               (history_seq, history_dis, history_mask))
    eps_theta = model.decode(xt, t_emb, xd_emb, xs_emb, history)

    weight = 1.0 / (q_std + 1e-8) ** 2
    sample_weight = torch.where(x0[:, 0] > q_dis95, extreme_weight, 1.0).unsqueeze(1)
    loss = (weight * sample_weight * (noise - eps_theta) ** 2).mean()
    return loss


def train_rag_b(cfg, records, model, diffusion, library, save_dir, device,
                epochs, lr_schedule, top_k, extreme_weight, retrieval_mode, logger,
                gumbel_tau=0.5):
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable, lr=cfg.train.lr, betas=(0.9, 0.999), eps=1e-8,
                            weight_decay=0.01)

    # Gumbel-TopK 使用独立随机数发生器，避免污染扩散采样的全局随机数。
    gumbel_generator = None
    if retrieval_mode == "gumbel_topk":
        gumbel_generator = torch.Generator(device=device)

    train_loss = []
    for epoch in range(epochs):
        for schedule_epoch, new_lr in lr_schedule:
            if epoch == schedule_epoch:
                for pg in optimizer.param_groups:
                    pg["lr"] = new_lr
                logger.info(f"Epoch {epoch + 1}/{epochs}: LR -> {new_lr:.1e}")
                break

        epoch_loss = []
        for rec in tqdm(records, desc=f"Train Epoch {epoch + 1}/{epochs}"):
            basin = rec["basin"]
            q_dis95 = rec["q_dis95"]
            q_std = rec["std"]
            for rain, runoff, target_dates in rec["loader"]:
                optimizer.zero_grad()
                rain = rain.to(device)
                runoff = runoff.to(device)
                xs = rec["static"].to(device).unsqueeze(0).expand(runoff.shape[0], -1)

                loss = rag_b_loss(model, diffusion, library, basin, runoff, rain, xs,
                                  q_std, q_dis95, top_k, extreme_weight, retrieval_mode,
                                  target_dates=target_dates, gumbel_tau=gumbel_tau,
                                  gumbel_generator=gumbel_generator)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                optimizer.step()
                epoch_loss.append(loss.item())

        avg = float(np.mean(epoch_loss))
        train_loss.append(avg)
        ckpt_path = os.path.join(save_dir, f"eps_rag_b_epoch_{epoch + 1}.pt")
        torch.save(model.state_dict(), ckpt_path)
        logger.info(f"Epoch {epoch + 1}/{epochs}, loss={avg:.6f}, "
                    f"lr={optimizer.param_groups[0]['lr']:.1e}, saved={ckpt_path}")

    return train_loss


def main():
    ap = argparse.ArgumentParser(description="RAG-DRUM-B 分阶段训练（交叉注意力）")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="rag_data")
    ap.add_argument("--library_path", type=str, default=None)
    ap.add_argument("--save_dir", type=str, default="epsmodel/rag_b")
    ap.add_argument("--limit", type=int, default=0, help=">0 时仅用前 N 个流域（冒烟）")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--extreme_weight", type=float, default=None)
    ap.add_argument("--retrieval_mode", type=str, default="main",
                    choices=["main", "topk", "gumbel_topk", "random", "shuffle_time", "zero"],
                    help="main=软检索；topk=训练/测试一致的Top-k硬检索(冻结q_dis_proj)；"
                         "gumbel_topk=可微硬Top-k(Gumbel+STE,q_dis_proj可训)；random=随机检索；"
                         "shuffle_time=打乱检索径流时间顺序；zero=可学习空记忆（无检索对照）")
    ap.add_argument("--gumbel_tau", type=float, default=0.5,
                    help="gumbel_topk 模式的 Gumbel 温度（越大软、越小硬）")
    ap.add_argument("--init_rag_ckpt", type=str, default=None,
                    help="已有 RAG-B 权重；topk 模式必填，用于初始化并冻结已训练的 q_dis_proj")
    ap.add_argument("--freeze_mode", type=str, default=None,
                    choices=["attn_only", "no_decoder_lstm", "encoder_only"],
                    help="冻结策略：attn_only(仅训cross_attn+dis_proj) 推荐；"
                         "no_decoder_lstm(训cross_attn+dis_proj+mlp+fc)；"
                         "encoder_only(仅冻编码器，原始设置)")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（保证训练可复现）")
    ap.add_argument("--shuffle_basins", action="store_true",
                    help="按 DRUM 训练脚本做法，seed 后 np.random.shuffle 流域顺序")
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.retrieval_mode == "topk" and not args.init_rag_ckpt:
        ap.error("--retrieval_mode topk 必须通过 --init_rag_ckpt 提供已有 RAG-B 权重")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cfg = load_config(args.config)
    cfg.data.out_dir = args.out_dir

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(message)s",
                        handlers=[logging.FileHandler("log_rag_b_train.log"),
                                  logging.StreamHandler()])
    logger = logging.getLogger("train_rag_b")

    device = torch.device(args.device)
    time_step = int(cfg.data.time_step)
    batch_size = args.batch_size or int(cfg.train.batch_size)
    epochs = args.epochs if args.epochs is not None else int(cfg.train.epochs)
    lr_schedule = [tuple(v) for v in cfg.train.lr_schedule]
    top_k = args.k if args.k is not None else int(cfg.retrieval.top_k)
    extreme_weight = args.extreme_weight if args.extreme_weight is not None \
        else float(cfg.train.extreme_loss_weight)

    # 1) 数据
    records = prepare_basins(cfg, time_step, batch_size, include_target_dates=True)
    if args.shuffle_basins:
        # 复刻 DRUM train_conditional_nowcast.ipynb：seed 后立即 np.random.shuffle(basin_list)
        np.random.seed(args.seed)
        np.random.shuffle(records)
    if args.limit:
        records = records[: args.limit]
    logger.info(f"Prepared {len(records)} basins")

    # 2) 模型（完整复制预训练权重 + 冻结编码器）
    model = EpsModel_RAG_B(input_size=cfg.model_b.input_size,
                           static_attr_len=cfg.model_b.static_attr_len,
                           hidden_size=cfg.model_b.hidden_size,
                           emb_dim=cfg.model_b.emb_dim,
                           n_heads=cfg.model_b.n_heads).to(device)
    pretrained = torch.load(cfg.data.pretrained_conditional, map_location=device)
    model = load_rag_b_from_pretrained(model, pretrained)
    if args.init_rag_ckpt:
        model.load_state_dict(torch.load(args.init_rag_ckpt, map_location=device))
        logger.info(f"Loaded RAG-B initialization weights from {args.init_rag_ckpt}")
    freeze_mode = args.freeze_mode or str(cfg.train.get("freeze_mode", "attn_only"))
    if args.retrieval_mode in ("topk", "gumbel_topk") and freeze_mode != "attn_only":
        raise ValueError(f"{args.retrieval_mode} 模式仅支持 --freeze_mode attn_only")
    freeze_encoder_b(model, freeze_mode=freeze_mode)
    if args.retrieval_mode == "topk":
        # Top-k 选择不可微，沿用已学好的查询投影，仅训练参考信息使用模块。
        model.q_dis_proj.requires_grad_(False)
        model.q_dis_proj.eval()
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"decoder_in={model.decoder_in}, n_heads={model.n_heads}, "
                f"freeze_mode={freeze_mode}, trainable params={n_trainable}")

    diffusion = Diffusion(eps_model=model, n_steps=int(cfg.train.n_steps), device=device)

    # 3) 检索库
    lib_path = args.library_path or os.path.join(args.out_dir, "retrieval_library_b.pt")
    library = load_library_b(lib_path)
    logger.info(f"Loaded retrieval library B from {lib_path}")

    # 4) 训练
    os.makedirs(args.save_dir, exist_ok=True)
    logger.info(f"Retrieval mode: {args.retrieval_mode}")
    train_rag_b(cfg, records, model, diffusion, library, args.save_dir, device, epochs,
                lr_schedule, top_k, extreme_weight, args.retrieval_mode, logger,
                gumbel_tau=args.gumbel_tau)


if __name__ == "__main__":
    main()
