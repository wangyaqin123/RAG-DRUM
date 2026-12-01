"""方案B 核心：多头交叉注意力 (Multi-Head Cross-Attention)。

与方案A的本质区别：
  方案A 把检索结果压成 [384] 向量拼在输入端（信息被稀释）；
  方案B 让解码器在每个去噪步都能与检索到的历史序列“对话”。

这里 Query 是解码器 LSTM 当前隐藏状态 h_t ∈ R^256（代表此刻正在修正的径流状态），
Key/Value 是检索到的 Top-k 个本流域历史极端事件的完整时序表示 [B, K*31, 256]。

计算：
  h'_t = h_t + CrossAttn(h_t, History)

注意力权重可返回（return_attn=True），用于阶段四的注意力可视化（Heatmap）。
"""
import torch
import torch.nn as nn


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self._init_weights()

    def _init_weights(self):
        for proj in (self.wq, self.wk, self.wv, self.out_proj):
            nn.init.xavier_uniform_(proj.weight)
            nn.init.zeros_(proj.bias)

    def forward(self, query: torch.Tensor, history: torch.Tensor,
                return_attn: bool = False, history_mask: torch.Tensor = None):
        """交叉注意力。

        query   : [B, d_model]           当前解码器隐藏状态
        history : [B, N, d_model]        检索到的历史时序（N = K * 31）
        history_mask : [B, N] 可选，True 表示有效历史时间步
        return_attn=True 时返回 (out [B,d_model], attn [B,H,1,N])
        """
        B = query.shape[0]
        N = history.shape[1]
        if history_mask is not None and history_mask.shape != (B, N):
            raise ValueError("history_mask 必须为 [B,N]")
        valid = history_mask.bool() if history_mask is not None else None

        Q = self.wq(query).view(B, self.n_heads, 1, self.d_head)      # [B,H,1,dh]
        K = self.wk(history).view(B, self.n_heads, N, self.d_head)    # [B,H,N,dh]
        V = self.wv(history).view(B, self.n_heads, N, self.d_head)    # [B,H,N,dh]

        scores = torch.einsum("bhqd,bhnd->bhqn", Q, K) / (self.d_head ** 0.5)  # [B,H,1,N]
        if valid is not None:
            scores = scores.masked_fill(~valid[:, None, None, :],
                                        torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1)                            # [B,H,1,N]
        if valid is not None:
            attn = attn.masked_fill(~valid[:, None, None, :], 0.0)
        attn = self.dropout(attn)

        out = torch.einsum("bhqn,bhnd->bhqd", attn, V)                 # [B,H,1,dh]
        out = out.reshape(B, self.d_model)
        out = self.out_proj(out)
        if valid is not None:
            # 没有有效候选的样本等价于无检索，避免 out_proj 偏置引入伪历史信息。
            out = out * valid.any(dim=1, keepdim=True).to(out.dtype)

        if return_attn:
            return out, attn
        return out
