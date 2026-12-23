"""STGCN with a 12-step head (blueprint 11.6): two ST-Conv blocks (12 -> 8 -> 4 steps), an output temporal
convolution spanning the remaining steps, LayerNorm, and a per-node linear head to 12 horizons.
Input (B, 12, N, C) normalised; output (B, 12, N) normalised speed.
"""
from __future__ import annotations

from torch import Tensor, nn

from src.models.layers import STConvBlock, TemporalGatedConv


class STGCN(nn.Module):
    def __init__(self, n_nodes: int, c_in: int, n_in: int = 12, n_out: int = 12, channels=(64, 16, 64), kt: int = 3,
                 K: int = 3, gate: str = "glu", dropout: float = 0.0, backend: str = "dense"):
        super().__init__()
        self.b1 = STConvBlock(n_nodes, c_in, tuple(channels), kt, K, gate, dropout, backend)
        self.b2 = STConvBlock(n_nodes, channels[2], tuple(channels), kt, K, gate, dropout, backend)
        t_left = n_in - 4 * (kt - 1)
        if t_left < 1:
            raise ValueError("window too short for two ST-Conv blocks")
        self.out_t = TemporalGatedConv(channels[2], channels[2], kt=t_left, gate=gate)  # spans remaining steps
        self.out_norm = nn.LayerNorm([n_nodes, channels[2]])
        self.head = nn.Sequential(nn.Linear(channels[2], channels[2]), nn.ReLU(), nn.Linear(channels[2], n_out))

    def forward(self, x: Tensor, graph: dict) -> Tensor:
        h = self.b2(self.b1(x, graph), graph)        # (B, 4, N, 64)
        h = self.out_norm(self.out_t(h))             # (B, 1, N, 64)
        return self.head(h[:, 0]).permute(0, 2, 1)   # (B, 12, N)
