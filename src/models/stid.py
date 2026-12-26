"""STID: Spatial-Temporal Identity (Shao et al., CIKM 2022).

Simple MLP baseline augmented with learned spatial (sensor) and temporal (time-of-day, day-of-week) identity
embeddings. Follows the repository model contract:
  Input:  x (B, n_in, N, C) normalised features (ch 0 = speed, ch 1 = tod in [0,1), optional ch 2..8 = dow one-hot)
  Output: (B, n_out, N) normalised speed
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from src.models.layers import resolve_channel_layout


class _ResMLP(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.fc2(self.drop(self.act(self.fc1(x))))


class STID(nn.Module):
    def __init__(
        self,
        n_nodes: int,
        c_in: int,
        n_in: int = 12,
        n_out: int = 12,
        embed_dim: int = 32,
        node_dim: int = 32,
        temp_dim: int = 32,
        num_layers: int = 3,
        dropout: float = 0.15,
        use_tod: bool = True,
        use_dow: bool = True,
        steps_per_day: int = 288,
        channels: tuple[str, ...] | list[str] | None = None,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.n_in = n_in
        self.n_out = n_out
        self.steps_per_day = steps_per_day
        tod_idx, dow_slice, _ = resolve_channel_layout(c_in, channels)
        self.tod_idx = tod_idx if use_tod else None
        self.dow_slice = dow_slice if use_dow else None
        self.has_tod = self.tod_idx is not None
        self.has_dow = self.dow_slice is not None

        self.ts_proj = nn.Linear(n_in * c_in, embed_dim)
        self.node_emb = nn.Parameter(torch.empty(n_nodes, node_dim))
        nn.init.xavier_uniform_(self.node_emb)

        h_dim = embed_dim + node_dim
        if self.has_tod:
            self.tod_emb = nn.Embedding(steps_per_day, temp_dim)
            nn.init.xavier_uniform_(self.tod_emb.weight)
            h_dim += temp_dim
        if self.has_dow:
            self.dow_emb = nn.Embedding(7, temp_dim)
            nn.init.xavier_uniform_(self.dow_emb.weight)
            h_dim += temp_dim

        self.encoder = nn.Sequential(*[_ResMLP(h_dim, dropout=dropout) for _ in range(num_layers)])
        self.head = nn.Linear(h_dim, n_out)

    def forward(self, x: Tensor, graph: dict | None = None) -> Tensor:
        B, T, N, C = x.shape
        x_flat = x.permute(0, 2, 1, 3).reshape(B, N, T * C)
        feats = [self.ts_proj(x_flat), self.node_emb.unsqueeze(0).expand(B, -1, -1)]
        if self.has_tod:
            tod_idx = torch.round(x[:, -1, :, self.tod_idx] * self.steps_per_day).long().clamp(0, self.steps_per_day - 1)
            feats.append(self.tod_emb(tod_idx))
        if self.has_dow:
            d0, d1 = self.dow_slice
            dow_idx = x[:, -1, :, d0:d1].argmax(dim=-1)
            feats.append(self.dow_emb(dow_idx))
        h = self.encoder(torch.cat(feats, dim=-1))   # (B, N, h_dim)
        return self.head(h).permute(0, 2, 1)         # (B, n_out, N)
