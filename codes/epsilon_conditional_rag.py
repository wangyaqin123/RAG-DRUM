"""阶段二 (2.2)：方案A 检索增强 DRUM 条件模型 EpsModel_RAG。

在标准 EpsModel 基础上，将解码器输入由 513 维扩展为
    combined_input_A = [xt, t_emb, xd_emb, xs_emb, c_ret]  (897 维)
其中 c_ret 为检索模块输出的注意力池化条件向量 (384 维)。

- 编码器（time_embedding/static_mlp/forcing_embedding）：冻结，加载预训练权重。
- 解码器（decoder_lstm/MLP/fc）：输入维度从 513 改为 897，其余超参不变。
- 可选简化变体：reduced_dim=64 时用线性层把 c_ret 384->64，输入降为 577。
"""
import torch
import torch.nn as nn

from codes.time_embedding import TimeEmbedding
from codes.forcing_embedding import ForcingEmbedding
from codes.mlp_conditional import MLP


class EpsModel_RAG(nn.Module):
    def __init__(self, input_size=15, static_attr_len=27, hidden_size=256, emb_dim=128,
                 future_step=1, num_layers=1, c_ret_dim=384, reduced_dim=0):
        super(EpsModel_RAG, self).__init__()

        self.hidden_size = hidden_size
        self.emb_dim = emb_dim
        self.future_step = future_step
        self.num_layers = num_layers
        self.c_ret_dim = c_ret_dim
        self.reduced_dim = reduced_dim

        # ---- 编码器（冻结）----
        self.time_embedding = TimeEmbedding(emb_dim)
        self.static_mlp = nn.Sequential(
            nn.Linear(static_attr_len, 64),
            nn.GELU(),
            nn.Linear(64, 128)
        )
        self.forcing_embedding = ForcingEmbedding(input_size + 128, hidden_size, num_layers)

        # ---- c_ret 降维（可选简化变体）----
        if reduced_dim and reduced_dim > 0:
            self.c_ret_proj = nn.Linear(c_ret_dim, reduced_dim)
            c_ret_effective = reduced_dim
        else:
            self.c_ret_proj = None
            c_ret_effective = c_ret_dim

        # ---- 解码器（可训练）----
        decoder_in = 1 + emb_dim + hidden_size + 128 + c_ret_effective  # 897 或 577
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
        if self.c_ret_proj is not None:
            nn.init.xavier_uniform_(self.c_ret_proj.weight)
            nn.init.zeros_(self.c_ret_proj.bias)

    # ---- 编码器（冻结，前向仅推理）----
    def encode(self, xd, xs):
        batch_size, seq_len, _ = xd.size()
        xs_emb = self.static_mlp(xs)
        xs_emb_expanded = xs_emb.unsqueeze(1).expand(batch_size, seq_len, -1)
        xd_combined = torch.cat((xd, xs_emb_expanded), dim=2)
        xd_emb = self.forcing_embedding(xd_combined)
        return xd_emb, xs_emb

    # ---- 解码器（可训练）----
    def decode(self, xt, t_emb, xd_emb, xs_emb, c_ret):
        batch_size = xt.size(0)
        if self.c_ret_proj is not None:
            c_ret = self.c_ret_proj(c_ret)

        combined_emb = torch.cat((t_emb, xd_emb, xs_emb), dim=1)          # [B,512]
        combined_input = torch.cat((xt, t_emb, xd_emb, xs_emb, c_ret), dim=1)  # [B,897]
        decoder_input = combined_input.unsqueeze(1)

        H = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(xt.device)
        C = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(xt.device)

        out, _ = self.decoder_lstm(decoder_input, (H, C))
        lstm_output = out.squeeze(1)
        mlp_output = self.mlp(combined_input, combined_emb)
        combined_out = torch.cat((lstm_output, mlp_output), dim=1)
        out = self.fc(combined_out)
        return out

    def forward(self, xt, t, xd, xs, c_ret):
        t_emb = self.time_embedding(t)
        xd_emb, xs_emb = self.encode(xd, xs)
        return self.decode(xt, t_emb, xd_emb, xs_emb, c_ret)


def load_rag_from_pretrained(rag_model: EpsModel_RAG, state_dict: dict) -> EpsModel_RAG:
    """从预训练 EpsModel state_dict 初始化 EpsModel_RAG。

    - 编码器参数逐键复制（冻结）。
    - decoder_lstm / mlp 首层输入维度 513->897，仅复制前 513 列权重，新增 c_ret
      对应的 384 列用缩放后的正态分布初始化，避免破坏预训练表征。
    - 与输入维度无关的参数（hidden->hidden、bias、fc）逐键复制。
    """
    with torch.no_grad():
        sd = rag_model.state_dict()

        # 1) 编码器 + 复用参数逐键复制
        frozen_prefixes = ("time_embedding.", "static_mlp.", "forcing_embedding.")
        for k, v in state_dict.items():
            # decoder 首层输入维度变化，跳过
            if k == "decoder_lstm.weight_ih_l0" or k == "mlp.layers.0.weight":
                continue
            if k.startswith(frozen_prefixes):
                sd[k].copy_(v)
            elif k.startswith("decoder_lstm.") or k.startswith("mlp.") or k.startswith("fc."):
                sd[k].copy_(v)

        # 2) decoder_lstm.weight_ih_l0: [1024, 513] -> [1024, 897]
        old_w = state_dict["decoder_lstm.weight_ih_l0"]
        new_w = sd["decoder_lstm.weight_ih_l0"]
        new_w[:, : old_w.shape[1]].copy_(old_w)
        _init_extra_cols(new_w[:, old_w.shape[1]:])

        # 3) mlp.layers.0.weight: [256, 513] -> [256, 897]
        old_m = state_dict["mlp.layers.0.weight"]
        new_m = sd["mlp.layers.0.weight"]
        new_m[:, : old_m.shape[1]].copy_(old_m)
        _init_extra_cols(new_m[:, old_m.shape[1]:])

    rag_model.load_state_dict(sd)
    return rag_model


def _init_extra_cols(w: torch.Tensor):
    """对新增加的 c_ret 列做缩放初始化（正态，按输入维度缩放方差）。"""
    import math
    fan_in = w.shape[1]
    std = 1.0 / math.sqrt(fan_in)
    nn.init.normal_(w, mean=0.0, std=std)


def freeze_encoder(rag_model: EpsModel_RAG):
    """冻结编码器，仅保留解码器可训练。"""
    for name, p in rag_model.named_parameters():
        if name.startswith(("time_embedding.", "static_mlp.", "forcing_embedding.")):
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)