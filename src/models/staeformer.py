"""STAEformer: Spatio-Temporal Adaptive Embedding Transformer (Liu et al., CIKM 2023).

Vanilla Transformer encoder along temporal and spatial axes augmented with learned spatio-temporal adaptive
embeddings. Uses PyTorch F.scaled_dot_product_attention for Flash / memory-efficient attention on GPU.
Follows the repository model contract:
  Input:  x (B, n_in, N, C) normalised features (ch 0 = speed, ch 1 = tod, optional ch 2..8 = dow, optional ch 9+ = exog)
  Output: (B, n_out, N) normalised speed
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.models.layers import resolve_channel_layout


class _AttentionLayer(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: (M, L, d_model)
        M, L, D = x.shape
        qkv = self.qkv(x).reshape(M, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        attn = attn.transpose(1, 2).reshape(M, L, D)
        x = self.norm1(x + self.drop(self.out_proj(attn)))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x


class STAEformer(nn.Module):
    def __init__(
        self,
        n_nodes: int,
        c_in: int,
        n_in: int = 12,
        n_out: int = 12,
        input_dim: int = 24,
        tod_dim: int = 24,
        dow_dim: int = 24,
        adp_dim: int = 80,
        ffn_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
        steps_per_day: int = 288,
        channels: tuple[str, ...] | list[str] | None = None,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.n_in = n_in
        self.n_out = n_out
        self.steps_per_day = steps_per_day
        tod_idx, dow_slice, exog_indices = resolve_channel_layout(c_in, channels)
        self.tod_idx = tod_idx
        self.dow_slice = dow_slice
        self.exog_indices = exog_indices
        self.has_tod = self.tod_idx is not None
        self.has_dow = self.dow_slice is not None
        self.c_cont = 1 + len(self.exog_indices)

        self.input_proj = nn.Linear(self.c_cont, input_dim)
        d_model = input_dim
        if self.has_tod:
            self.tod_emb = nn.Embedding(steps_per_day, tod_dim)
            d_model += tod_dim
        if self.has_dow:
            self.dow_emb = nn.Embedding(7, dow_dim)
            d_model += dow_dim
        self.adp_emb = nn.Parameter(torch.empty(n_in, n_nodes, adp_dim))
        nn.init.xavier_uniform_(self.adp_emb)
        d_model += adp_dim

        self.d_model = d_model
        self.t_layers = nn.ModuleList([_AttentionLayer(d_model, ffn_dim, num_heads, dropout) for _ in range(num_layers)])
        self.s_layers = nn.ModuleList([_AttentionLayer(d_model, ffn_dim, num_heads, dropout) for _ in range(num_layers)])
        self.out_proj = nn.Linear(n_in * d_model, n_out)

    def forward(self, x: Tensor, graph: dict | None = None) -> Tensor:
        B, T, N, C = x.shape
        if self.exog_indices:
            cont = torch.cat([x[..., :1], x[..., self.exog_indices]], dim=-1)
        else:
            cont = x[..., :1]
        feats = [self.input_proj(cont)]
        if self.has_tod:
            tod_idx = torch.round(x[..., self.tod_idx] * self.steps_per_day).long().clamp(0, self.steps_per_day - 1)
            feats.append(self.tod_emb(tod_idx))
        if self.has_dow:
            d0, d1 = self.dow_slice
            dow_idx = x[..., d0:d1].argmax(dim=-1)
            feats.append(self.dow_emb(dow_idx))
        feats.append(self.adp_emb.unsqueeze(0).expand(B, -1, -1, -1))

        h = torch.cat(feats, dim=-1)                     # (B, T, N, D)
        D = self.d_model

        # Temporal attention along T
        ht = h.transpose(1, 2).reshape(B * N, T, D)
        for layer in self.t_layers:
            ht = layer(ht)
        h = ht.reshape(B, N, T, D).transpose(1, 2)       # (B, T, N, D)

        # Spatial attention along N
        hs = h.reshape(B * T, N, D)
        for layer in self.s_layers:
            hs = layer(hs)
        h = hs.reshape(B, T, N, D)                       # (B, T, N, D)

        out = h.transpose(1, 2).reshape(B, N, T * D)
        return self.out_proj(out).permute(0, 2, 1)       # (B, n_out, N)
