"""方案B：本流域极端事件检索库（保留完整时序维度）。

与方案A（retrieval.py）的本质区别：
  方案A 只存池化后的 xd_emb ∈ R^384，检索后压缩成 c_ret 向量；
  方案B 存每个事件的完整 LSTM 逐时间步隐藏状态 [31, 256] 作为 Key/Value，
  供交叉注意力动态“对话”。检索排序只用池化键（pooled xd_emb），命中后取完整序列。

本方案只做本流域检索，候选池恒为 {basin: [basin]}，无需相似性矩阵。

检索键（v4 起）：
  检索键 = concat(强迫池化键 [256], 径流形态键 [DIS_KEY_DIM])。
  径流形态键从 31 天真实径流轨迹的形态统计（峰值/涨速/退速/洪量）得到，
  让“选对事件”真正按洪峰形态相似度排序。
  Query 端没有径流，径流形态键由模型内可训练投影 q_dis_proj 预测。
"""
import numpy as np
import torch
from typing import Dict, List, Tuple, Optional

# 径流形态键维度：峰值 / 涨速 / 退速 / 洪量
DIS_KEY_DIM = 4


def l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    return x / (x.norm(2, dim=dim, keepdim=True) + eps)


def compute_discharge_shape(dis: torch.Tensor) -> torch.Tensor:
    """从 31 天标准化径流轨迹提取径流形态键。

    dis: [N, 31]（标准化径流，峰值日在第 15 天附近）
    返回 [N, DIS_KEY_DIM]：峰值、最大涨速、最大退速、平均水位（洪量代理）。
    """
    peak = dis.max(dim=1).values                       # [N]
    diff = dis[:, 1:] - dis[:, :-1]                    # [N,30]
    rise = diff.clamp(min=0).max(dim=1).values         # 最大日涨幅
    fall = (-diff).clamp(min=0).max(dim=1).values      # 最大日跌幅
    volume = dis.mean(dim=1)                           # 平均水位
    return torch.stack([peak, rise, fall, volume], dim=1)


def _sample_gumbel(shape, generator, device, eps=1e-8):
    """从 Gumbel(0,1) 采样。用独立 generator，避免污染全局随机数（影响扩散采样）。"""
    u = torch.rand(shape, generator=generator, device=device)
    return -torch.log(-torch.log(u + eps) + eps)


class _TopKGumbelSTE(torch.autograd.Function):
    """可微硬 Top-k 检索（Gumbel-softmax + Straight-Through Estimator）。

    前向：真实硬选 Top-k，gather 出 k 场独立序列（与测试端 retrieve 完全一致）；
    反向：把梯度按"软加权"方式映射回 soft_w，从而流回 q_dis（让 q_dis_proj 可训练）。
    """

    @staticmethod
    def forward(ctx, seq, dis, soft_w, k):
        idx = soft_w.topk(k, dim=-1).indices          # [B,k]
        ctx.save_for_backward(soft_w, idx, seq, dis)
        ctx.k = k
        return seq[idx], dis[idx], idx                # [B,k,31,256] / [B,k,31] / [B,k]

    @staticmethod
    def backward(ctx, g_seq, g_dis, g_idx):
        soft_w, idx, seq, dis = ctx.saved_tensors
        B, n = soft_w.shape
        g_w = soft_w.new_zeros(B, n)
        sel_seq = seq[idx]                            # [B,k,31,256]
        sel_dis = dis[idx]                            # [B,k,31]
        # 直通：软加权反向的梯度投影 (g_seq·sel_seq + g_dis·sel_dis) scatter 回被选中列
        proj = (g_seq * sel_seq).sum(dim=(-1, -2)) + (g_dis * sel_dis).sum(dim=-1)  # [B,k]
        g_w.scatter_add_(1, idx, proj)
        return None, None, g_w, None


class RetrievalLibraryB:
    """方案B 静态检索库。

    attributes:
        seq     : {basin: Tensor[n_events, 31, 256]}  完整 LSTM 逐时间步隐藏状态（Key）
        dis     : {basin: Tensor[n_events, 31]}       31 天真实径流轨迹（标准化，Value 参照）
        key     : {basin: Tensor[n_events, 256]}      池化后的 L2 归一化强迫检索键
        dis_key : {basin: Tensor[n_events, DIS_KEY_DIM]} 径流形态键（检索排序额外分量）
        meta    : {basin: List[dict]}                 事件元数据（peak_date/peak_value）
    """

    def __init__(self):
        self.seq: Dict[str, torch.Tensor] = {}
        self.dis: Dict[str, torch.Tensor] = {}
        self.key: Dict[str, torch.Tensor] = {}
        self.dis_key: Dict[str, torch.Tensor] = {}
        self.meta: Dict[str, List[dict]] = {}

    def add_basin(self, basin: str, seq: torch.Tensor, key: torch.Tensor,
                  dis: torch.Tensor, meta: List[dict],
                  dis_key: Optional[torch.Tensor] = None):
        self.seq[basin] = seq.float()
        self.dis[basin] = dis.float()
        self.key[basin] = l2_normalize(key.float(), dim=-1)
        if dis_key is None:
            dis_key = compute_discharge_shape(dis.float())
        self.dis_key[basin] = dis_key.float()
        self.meta[basin] = meta

    def _shape_key(self, basin: str, q_dis: torch.Tensor):
        """检索键 = 径流形态键（只用 dis_key，让检索按洪峰形态相似度排序）。

        返回 (q_full [B,D], key_full [n,D])，各自 L2 归一化。
        """
        dk = self.dis_key[basin].to(q_dis.device)       # [n,D]
        key_full = l2_normalize(dk, dim=-1)
        q_full = l2_normalize(q_dis, dim=-1)
        return q_full, key_full

    def retrieve(self, basin: str, q_key: torch.Tensor, top_k: int = 3,
                 q_dis: Optional[torch.Tensor] = None,
                 random: bool = False, random_seed: int = 0,
                 target_dates=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """在本流域库内硬检索 Top-k，返回 (history_seq, history_dis, indices)。

        history_seq : [B,K,31,256]  完整 LSTM 逐时间步隐藏状态（Key）
        history_dis : [B,K,31]      31 天真实径流轨迹（Value 参照）
        indices     : [B,K]；训练排除事件后，无效位置为 -1

        q_key: [B, 256]（池化强迫键，未归一化也可，内部会归一化）
        q_dis: [B, DIS_KEY_DIM] 可选，径流形态键（由模型 q_dis_proj 预测）。
               为 None 时退化为纯强迫检索（兼容旧逻辑）。
        target_dates: 训练样本目标日期。提供时，先在候选阶段排除31天窗口
                      覆盖目标日期的事件，再执行 Top-k；测试阶段不传。
        """
        if random and target_dates is not None:
            raise ValueError("random 检索不支持 target_dates 排除")
        if basin not in self.seq:
            B = q_key.shape[0]
            d = self.seq[next(iter(self.seq))].shape[-1]
            return (torch.zeros(B, 0, 31, d, device=q_key.device),
                    torch.zeros(B, 0, 31, device=q_key.device),
                    torch.zeros(B, 0, dtype=torch.long, device=q_key.device))

        seq = self.seq[basin].to(q_key.device)     # [n,31,256]
        dis = self.dis[basin].to(q_key.device)     # [n,31]
        n = seq.shape[0]
        B = q_key.shape[0]

        if q_dis is None:
            q_dis = torch.zeros(q_key.shape[0], DIS_KEY_DIM, device=q_key.device)
        qn, key_full = self._shape_key(basin, q_dis)

        if random:
            g = torch.Generator(device=q_key.device).manual_seed(random_seed)
            eff_k = min(int(top_k), n)
            idx = torch.stack([torch.randperm(n, generator=g, device=q_key.device)[:eff_k]
                               for _ in range(B)], dim=0)
        else:
            scores = qn @ key_full.T                    # [B,n]
            candidate_valid = None
            if target_dates is not None:
                targets = np.asarray(target_dates, dtype="datetime64[D]")
                if targets.ndim != 1 or len(targets) != B:
                    raise ValueError("target_dates 必须与训练 batch 一一对应")
                metas = self.meta[basin]
                if len(metas) == n:
                    peaks = np.asarray([m["peak_date"] for m in metas], dtype="datetime64[D]")
                    starts = peaks - np.timedelta64(15, "D")
                    ends = peaks + np.timedelta64(15, "D")
                    overlap = ((targets[:, None] >= starts[None, :]) &
                               (targets[:, None] <= ends[None, :]))
                    candidate_valid = torch.as_tensor(~overlap, dtype=torch.bool,
                                                      device=q_key.device)
                elif len(metas) == 0:
                    # load_library_b 对空事件库保留一个零占位事件，训练时不应使用它。
                    candidate_valid = torch.zeros(B, n, dtype=torch.bool, device=q_key.device)
                else:
                    raise ValueError(f"basin {basin}: 事件元数据与检索库数量不一致")
                scores = scores.masked_fill(~candidate_valid, torch.finfo(scores.dtype).min)

            idx = scores.topk(min(int(top_k), n), dim=-1).indices
            if candidate_valid is not None:
                selected_valid = candidate_valid.gather(1, idx)
                idx = torch.where(selected_valid, idx, torch.full_like(idx, -1))

        safe_idx = idx.clamp(min=0)
        history_seq = seq[safe_idx]                     # [B,K,31,256]
        history_dis = dis[safe_idx]                     # [B,K,31]
        if target_dates is not None:
            selected_valid = idx >= 0
            history_seq = history_seq * selected_valid[:, :, None, None]
            history_dis = history_dis * selected_valid[:, :, None]
        return history_seq, history_dis, idx

    def soft_retrieve(self, basin: str, q_key: torch.Tensor, q_dis: torch.Tensor,
                      tau: float = 0.1, random: bool = False
                      ) -> Tuple[torch.Tensor, torch.Tensor]:
        """软检索：所有事件 softmax 加权，梯度可流回 q_dis（训练用，端到端）。

        Query/Key 用 concat(强迫键, 径流形态键)，相似度除温度 tau 后 softmax，
        得到软权重对完整时序做加权，得到一个“最可能的 31 天形态”。

        返回 (history_seq [B,31,256], history_dis [B,31])。
        """
        if basin not in self.seq:
            B = q_key.shape[0]
            d = self.seq[next(iter(self.seq))].shape[-1]
            return (torch.zeros(B, 31, d, device=q_key.device),
                    torch.zeros(B, 31, device=q_key.device))

        seq = self.seq[basin].to(q_key.device)     # [n,31,256]
        dis = self.dis[basin].to(q_key.device)     # [n,31]

        qn, key_full = self._shape_key(basin, q_dis)
        if random:
            scores = torch.randn(qn.shape[0], key_full.shape[0], device=qn.device) / tau
        else:
            scores = qn @ key_full.T / tau         # [B,n]
        w = torch.softmax(scores, dim=-1)          # [B,n]

        history_seq = torch.einsum("bn,nth->bth", w, seq)   # [B,31,256]
        history_dis = torch.einsum("bn,nt->bt", w, dis)     # [B,31]
        return history_seq, history_dis

    def gumbel_topk(self, basin: str, q_key: torch.Tensor, q_dis: torch.Tensor,
                    top_k: int = 3, tau: float = 0.5,
                    target_dates=None, generator=None
                    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """可微硬 Top-k 检索（训练用，前向与测试端 retrieve 完全一致）。

        对相似度分数加 Gumbel 噪声后 softmax 得到软权重 soft_w，前向按软权重硬选
        Top-k 并 gather 出 k 场独立序列 [B,k,31,256]；反向经 Straight-Through 估计
        把梯度传回 soft_w，使 q_dis_proj 可训练。

        返回 (history_seq [B,k,31,256], history_dis [B,k,31], indices [B,k])。
        target_dates 提供时，先排除31天窗口覆盖目标日期的事件（避免自检索捷径）。
        """
        if basin not in self.seq:
            B = q_key.shape[0]
            d = self.seq[next(iter(self.seq))].shape[-1]
            return (torch.zeros(B, 0, 31, d, device=q_key.device),
                    torch.zeros(B, 0, 31, device=q_key.device),
                    torch.zeros(B, 0, dtype=torch.long, device=q_key.device))

        seq = self.seq[basin].to(q_key.device)     # [n,31,256]
        dis = self.dis[basin].to(q_key.device)     # [n,31]
        n = seq.shape[0]
        B = q_key.shape[0]

        if q_dis is None:
            q_dis = torch.zeros(B, DIS_KEY_DIM, device=q_key.device)
        qn, key_full = self._shape_key(basin, q_dis)
        scores = qn @ key_full.T                   # [B,n]

        candidate_valid = None
        if target_dates is not None:
            targets = np.asarray(target_dates, dtype="datetime64[D]")
            if targets.ndim != 1 or len(targets) != B:
                raise ValueError("target_dates 必须与训练 batch 一一对应")
            metas = self.meta[basin]
            if len(metas) == n:
                peaks = np.asarray([m["peak_date"] for m in metas], dtype="datetime64[D]")
                starts = peaks - np.timedelta64(15, "D")
                ends = peaks + np.timedelta64(15, "D")
                overlap = ((targets[:, None] >= starts[None, :]) &
                           (targets[:, None] <= ends[None, :]))
                candidate_valid = torch.as_tensor(~overlap, dtype=torch.bool,
                                                  device=q_key.device)
            elif len(metas) == 0:
                candidate_valid = torch.zeros(B, n, dtype=torch.bool, device=q_key.device)
            else:
                raise ValueError(f"basin {basin}: 事件元数据与检索库数量不一致")
            scores = scores.masked_fill(~candidate_valid, torch.finfo(scores.dtype).min)

        # Gumbel 噪声 + 软权重（可微）
        if generator is None:
            generator = torch.Generator(device=q_key.device)
        gumbel = _sample_gumbel(scores.shape, generator, q_key.device)
        soft_w = torch.softmax((scores + gumbel * tau) / tau, dim=-1)   # [B,n]

        k = min(int(top_k), n)
        history_seq, history_dis, idx = _TopKGumbelSTE.apply(seq, dis, soft_w, k)

        # 排除事件后可能不足 k 场：把无效位置内容清零并标 -1（与 retrieve 一致）
        if candidate_valid is not None:
            selected_valid = candidate_valid.gather(1, idx)
            history_seq = history_seq * selected_valid[:, :, None, None]
            history_dis = history_dis * selected_valid[:, :, None]
            idx = torch.where(selected_valid, idx, torch.full_like(idx, -1))

        return history_seq, history_dis, idx
