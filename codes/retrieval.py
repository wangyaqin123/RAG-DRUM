"""阶段一 (1.3) 与阶段二 (2.1)：检索键构造、Top-k 检索与注意力加权池化。

设计说明（与规范唯一需要解释之处——维度对齐）：
  - 候选事件的条件嵌入 c_i = [xd_emb(i), xs_emb(i)] ∈ R^384（规范 2.1 明确为 384 维）。
  - 查询向量 q = [Pool(xd_emb), Pool(xs_emb), φ_ext]（规范 1.3）。其中 Pool(xd_emb)/Pool(xs_emb)
    拼接为 384 维的"嵌入部分" q_emb，φ_ext 为 1 维极端性标量。
  - 由于 c_i 为 384 维而 q 含 φ_ext 后为 385 维，二者直接点积维度不匹配。本实现约定：
      * 检索排序（1.3）用 385 维键：
          query key = L2norm( concat(L2norm(q_emb),  φ_ext / 31) )
          cand  key = L2norm( concat(L2norm(c_i),     φ_ext(i) / 31) )
        余弦相似度 = 嵌入余弦 + φ项，使检索天然偏向"极端程度相近"的候选事件。
      * 注意力权重（2.1）用 384 维嵌入部分：
          α_i = softmax( cos(q_emb, c_i) / τ )
      * 池化条件（2.1）：c_ret = Σ α_i c_i ∈ R^384（对原始 c_i，非归一化）。
  检索模块不引入任何可训练参数（α_i 直接由相似度计算）。
"""
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple


def compute_phi_ext(rainfall_window: np.ndarray, rain_q90: float) -> float:
    """极端性标量 φ_ext = 窗口内逐日降雨超过该流域历史降雨 Q90 的天数。"""
    return float(np.sum(np.asarray(rainfall_window) > rain_q90))


def l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    return x / (x.norm(2, dim=dim, keepdim=True) + eps)


def build_query_keys(q_emb: torch.Tensor, q_phi: torch.Tensor, window_len: int = 365) -> torch.Tensor:
    """构造 385 维检索键：concat(L2norm(q_emb), φ/window_len)，再 L2 归一化。

    将 φ_ext（窗口内超 Q90 降雨天数）除以窗口长度，使查询（365 天）与候选
    （31 天）的极端性项处于同一 [0,1] 尺度，保证余弦相似度可比。

    q_emb: [*, 384]  q_phi: [*, 1]  -> [*, 385]
    """
    emb = l2_normalize(q_emb, dim=-1)
    phi = (q_phi / float(window_len)).to(emb.dtype)
    key = torch.cat([emb, phi], dim=-1)
    return l2_normalize(key, dim=-1)


def build_candidate_keys(c: torch.Tensor, phi: torch.Tensor, window_len: int = 31) -> torch.Tensor:
    """构造候选 385 维检索键。c: [N, 384], phi: [N, 1] -> [N, 385]"""
    emb = l2_normalize(c, dim=-1)
    phi_s = (phi / float(window_len)).to(emb.dtype)
    key = torch.cat([emb, phi_s], dim=-1)
    return l2_normalize(key, dim=-1)


def attention_pool(q_emb: torch.Tensor, c_top: torch.Tensor, tau: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """注意力加权池化（不可学习）。

    q_emb: [B, 384]  c_top: [B, K, 384]
    返回 (c_ret [B, 384], alpha [B, K])。
    """
    qn = l2_normalize(q_emb, dim=-1)
    cn = l2_normalize(c_top, dim=-1)
    logits = torch.einsum("bd,bkd->bk", qn, cn) / tau
    alpha = torch.softmax(logits, dim=-1)
    c_ret = torch.einsum("bk,bkd->bd", alpha, c_top)
    return c_ret, alpha


class RetrievalLibrary:
    """静态检索库：按目标流域组织候选事件嵌入，训练过程中无梯度。

    attributes:
        c:      {basin: Tensor[n_events, 384]}   原始条件嵌入
        keys:   {basin: Tensor[n_events, 385]}   L2 归一化检索键（含 φ 项）
        phi:    {basin: Tensor[n_events, 1]}     各事件 φ_ext
        meta:   {basin: List[(peak_date, peak_value)]}
        pools:  {target: List[source]}
    """

    def __init__(self, pools: Dict[str, List[str]]):
        self.pools = pools
        self.c: Dict[str, torch.Tensor] = {}
        self.keys: Dict[str, torch.Tensor] = {}
        self.phi: Dict[str, torch.Tensor] = {}
        self.meta: Dict[str, List[dict]] = {}
        self._pool_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def add_basin(self, basin: str, c: torch.Tensor, phi: torch.Tensor, meta: List[dict]):
        self.c[basin] = c.float()
        self.phi[basin] = phi.float().view(-1, 1)
        self.keys[basin] = build_candidate_keys(self.c[basin], self.phi[basin])
        self.meta[basin] = meta

    def pool_tensor(self, target: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回目标流域候选池的 (c [N,384], keys [N,385], phi [N,1])，带缓存。"""
        if target in self._pool_cache:
            return self._pool_cache[target]
        sources = self.pools[target]
        cs = [self.c[s] for s in sources if s in self.c]
        ks = [self.keys[s] for s in sources if s in self.c]
        ps = [self.phi[s] for s in sources if s in self.c]
        cat = (torch.cat(cs, dim=0), torch.cat(ks, dim=0), torch.cat(ps, dim=0))
        self._pool_cache[target] = cat
        return cat

    def retrieve(self, target: str, q_emb: torch.Tensor, q_phi: torch.Tensor,
                 top_k: int = 5, tau: float = 1.0, random: bool = False,
                 random_seed: int = 0, query_window_len: int = 365) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """在目标流域候选池内检索并注意力池化。

        返回 (c_ret [B,384], alpha [B,K], indices [B,K])。

        :param random: True 表示候选池内随机采样 k 个事件（消融 1：检索特异性）。
        :param query_window_len: 查询样本窗口长度，用于 φ_ext 归一化（训练常为 365）。
        """
        c, keys, phi = self.pool_tensor(target)
        n = c.shape[0]
        B = q_emb.shape[0]
        device = q_emb.device
        keys = keys.to(device)
        c = c.to(device)

        if random:
            g = torch.Generator(device=device).manual_seed(random_seed)
            idx = torch.stack([torch.randperm(n, generator=g, device=device)[:top_k]
                               for _ in range(B)], dim=0)
        else:
            qkeys = build_query_keys(q_emb, q_phi, window_len=query_window_len)  # [B,385]
            scores = qkeys @ keys.T                  # [B,N] 余弦相似度
            idx = scores.topk(top_k, dim=-1).indices  # [B,K]

        # attention pooling 使用 384 维嵌入余弦
        c_top = c[idx]                                # [B,K,384]
        c_ret, alpha = attention_pool(q_emb, c_top, tau)
        return c_ret, alpha, idx

    def leave_out(self, target: str, exclude_per_basin: Dict[str, set]) -> None:
        """消融 5 辅助：从候选池中排除指定事件（仅清空按目标流域的缓存）。"""
        self._pool_cache.pop(target, None)


class RetrievalLibraryBuilder(object):
    """由 precompute 阶段填充的检索库构造器（见 precompute_library.py）。"""