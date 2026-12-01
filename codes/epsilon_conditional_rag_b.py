"""方案B：检索增强 DRUM 条件模型 EpsModel_RAG_B（交叉注意力注入）。

与方案A（EpsModel_RAG）的本质区别：
  方案A 把检索结果压成 c_ret ∈ R^384 拼在 decoder 输入端（combined_input 513->897）；
  方案B 保持 decoder 输入维度 513 不变，改在 decoder_lstm 输出隐藏状态 h_t 后插入
  多头交叉注意力，让 h_t 动态“询问”检索到的 k 个历史事件完整时序 [B,K,31,256]：
      h'_t = h_t + CrossAttn(h_t, History)

优点：
  - decoder_lstm / MLP / fc 维度与基础 DRUM 完全一致，可完整加载预训练权重（无需部分复制）；
  - 只有交叉注意力层（wq/wk/wv/out_proj）是全新可训练参数。

编码器（time_embedding/static_mlp/forcing_embedding）冻结。
"""
import torch
import torch.nn as nn

from codes.time_embedding import TimeEmbedding
from codes.forcing_embedding import ForcingEmbedding
from codes.mlp_conditional import MLP
from codes.cross_attention import MultiHeadCrossAttention
from codes.retrieval_b import DIS_KEY_DIM


class EpsModel_RAG_B(nn.Module):
    def __init__(self, input_size=15, static_attr_len=27, hidden_size=256, emb_dim=128,
                 future_step=1, num_layers=1, n_heads=8):
        super().__init__()

        self.hidden_size = hidden_size
        self.emb_dim = emb_dim
        self.future_step = future_step
        self.num_layers = num_layers
        self.n_heads = n_heads

        # ---- 编码器（冻结）----
        self.time_embedding = TimeEmbedding(emb_dim)
        self.static_mlp = nn.Sequential(
            nn.Linear(static_attr_len, 64),
            nn.GELU(),
            nn.Linear(64, 128)
        )
        self.forcing_embedding = ForcingEmbedding(input_size + 128, hidden_size, num_layers)

        # ---- 解码器（可训练，维度与基础 DRUM 完全一致）----
        decoder_in = 1 + emb_dim + hidden_size + 128  # 513
        self.decoder_in = decoder_in

        self.mlp = MLP(decoder_in, hidden_size, emb_dim=emb_dim, xs_dim=128)

        self.decoder_lstm = nn.LSTM(
            input_size=decoder_in,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bias=True
        )

        self.fc = nn.Sequential(
            nn.Linear(self.hidden_size * 2, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, hidden_size // 8),
            nn.GELU(),
            nn.Linear(hidden_size // 8, self.future_step)
        )

        # ---- 方案B 核心：交叉注意力层（全新参数，从头学）----
        self.cross_attn = MultiHeadCrossAttention(d_model=hidden_size, n_heads=n_heads)
        # 径流轨迹投影：把 31 天真实径流 [B,N,1] 投影到隐藏空间 [B,N,256]，
        # 与强迫隐藏态相加后作为交叉注意力的 Value（让"内容"真正包含洪峰形态）。
        self.dis_proj = nn.Linear(1, hidden_size)
        # 检索查询端的径流形态键投影：从强迫编码 q_emb [B,256] 预测径流形态键 [B,DIS_KEY_DIM]，
        # 用于在预测时刻（无径流可用）参与检索排序，让"选对事件"按洪峰形态相似度进行。
        self.q_dis_proj = nn.Linear(hidden_size, DIS_KEY_DIM)

        self._init_weights()

    def _init_weights(self):
        for name, param in self.decoder_lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
                if 'bias_ih' in name:
                    param.data[self.hidden_size:2 * self.hidden_size].fill_(1.0)

    # ---- 编码器（冻结，前向仅推理）----
    def encode(self, xd, xs):
        batch_size, seq_len, _ = xd.size()
        xs_emb = self.static_mlp(xs)
        xs_emb_expanded = xs_emb.unsqueeze(1).expand(batch_size, seq_len, -1)
        xd_combined = torch.cat((xd, xs_emb_expanded), dim=2)
        xd_emb = self.forcing_embedding(xd_combined)
        return xd_emb, xs_emb

    # ---- 解码器（可训练）----
    def decode(self, xt, t_emb, xd_emb, xs_emb, history, return_attn=False):
        """history: (history_seq, history_dis[, history_mask]) 或 None（无检索时）。

        history_seq  : [B, K, 31, 256] 强迫 LSTM 逐时间步隐藏状态（Key）
        history_dis  : [B, K, 31]      31 天真实径流轨迹（Value 参照）
        history_mask : [B, K] 可选，False 表示训练时已排除的候选事件

        return_attn=True 时返回 (out [B,1], attn [B,H,1,N])。
        """
        batch_size = xt.size(0)

        combined_emb = torch.cat((t_emb, xd_emb, xs_emb), dim=1)           # [B,512]
        combined_input = torch.cat((xt, t_emb, xd_emb, xs_emb), dim=1)     # [B,513]
        decoder_input = combined_input.unsqueeze(1)

        H = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(xt.device)
        C = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(xt.device)

        out, _ = self.decoder_lstm(decoder_input, (H, C))
        h = out.squeeze(1)                                                  # [B,256]

        attn = None
        if history is not None:
            history_seq, history_dis = history[:2]
            history_mask = history[2] if len(history) > 2 else None
            if history_seq.numel() > 0:
                dis_flat = history_dis.reshape(batch_size, -1, 1)                 # [B,K*31,1]
                # 径流轨迹投影 → 交叉注意力的 Key/Value（内容即洪水形态本身）
                hist_flat = self.dis_proj(dis_flat)                               # [B,K*31,256]
                attn_mask = None
                if history_mask is not None:
                    attn_mask = (history_mask.unsqueeze(-1)
                                 .expand(-1, -1, history_dis.shape[-1])
                                 .reshape(batch_size, -1))
                if return_attn:
                    att_out, attn = self.cross_attn(
                        h, hist_flat, return_attn=True, history_mask=attn_mask)
                else:
                    att_out = self.cross_attn(h, hist_flat, history_mask=attn_mask)
                h = h + att_out                                                  # 残差连接

        mlp_output = self.mlp(combined_input, combined_emb)
        combined_out = torch.cat((h, mlp_output), dim=1)
        out = self.fc(combined_out)

        if return_attn:
            return out, attn
        return out

    def forward(self, xt, t, xd, xs, history, return_attn=False):
        t_emb = self.time_embedding(t)
        xd_emb, xs_emb = self.encode(xd, xs)
        return self.decode(xt, t_emb, xd_emb, xs_emb, history, return_attn=return_attn)


def load_rag_b_from_pretrained(rag_b: EpsModel_RAG_B, state_dict: dict) -> EpsModel_RAG_B:
    """从预训练 EpsModel state_dict 初始化 EpsModel_RAG_B。

    由于 decoder_lstm/MLP/fc 维度与基础 DRUM 完全一致，直接逐键复制全部可复用参数；
    交叉注意力层（cross_attn.*）在预训练中不存在，保持随机初始化。
    """
    sd = rag_b.state_dict()
    for k, v in state_dict.items():
        if k in sd and sd[k].shape == v.shape:
            sd[k].copy_(v)
    rag_b.load_state_dict(sd)
    return rag_b


def freeze_encoder_b(rag_b: EpsModel_RAG_B, freeze_mode: str = "attn_only"):
    """统一冻结策略，让交叉注意力成为"纯增量"。

    freeze_mode 取值：
      "attn_only"   : 编码器 + decoder_lstm + mlp + fc 全部冻结；
                      仅 cross_attn + dis_proj 可训练。【推荐】
                      期望 no_retrieval 稳定在 DRUM_base 的 ~5.04，
                      main 相对 DRUM 的降幅直接反映交叉注意力的增量贡献。
      "no_decoder_lstm" : 编码器 + decoder_lstm 冻结；
                      cross_attn + dis_proj + mlp + fc 可训练（v2 设置）。
      "encoder_only": 仅编码器冻结；decoder 全部可训练（原始设置）。

    同时将被冻结子模块切换到 eval()，防止 dropout 等随机算子在
    训练态向可训练分支注入噪声。
    """
    all_prefixes = {
        "encoder": ("time_embedding.", "static_mlp.", "forcing_embedding."),
        "decoder_lstm": ("decoder_lstm.",),
        "mlp": ("mlp.",),
        "fc": ("fc.",),
    }
    if freeze_mode == "attn_only":
        freeze_groups = ["encoder", "decoder_lstm", "mlp", "fc"]
    elif freeze_mode == "no_decoder_lstm":
        freeze_groups = ["encoder", "decoder_lstm"]
    elif freeze_mode == "encoder_only":
        freeze_groups = ["encoder"]
    else:
        raise ValueError(f"unknown freeze_mode: {freeze_mode}")

    freeze_prefixes = tuple(
        p for g in freeze_groups for p in all_prefixes[g]
    )
    for name, p in rag_b.named_parameters():
        p.requires_grad_(not name.startswith(freeze_prefixes))

    # 被冻结的子模块切 eval() 关 dropout
    module_map = {
        "encoder": ("time_embedding", "static_mlp", "forcing_embedding"),
        "decoder_lstm": ("decoder_lstm",),
        "mlp": ("mlp",),
        "fc": ("fc",),
    }
    for g in freeze_groups:
        for mod_name in module_map[g]:
            sub = getattr(rag_b, mod_name, None)
            if sub is not None:
                sub.eval()
