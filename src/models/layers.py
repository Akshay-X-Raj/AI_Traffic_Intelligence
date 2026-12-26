"""STGCN building blocks (Yu, Yin, Zhu, IJCAI 2018), written for this project; blueprint 11.4-11.6.

Tensors are (B, T, N, C) throughout.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class Align(nn.Module):
    """Residual alignment of channels: 1x1 projection when c_in != c_out (paper uses padding/convolution)."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.proj = nn.Linear(c_in, c_out, bias=False) if c_in != c_out else None

    def forward(self, x: Tensor) -> Tensor:
        return x if self.proj is None else self.proj(x)


class TemporalGatedConv(nn.Module):
    """1-D convolution along time (kernel kt, no padding) -> 2*c_out channels -> gate.
    glu: (P + residual) * sigmoid(Q)  (STGCN);  gtu: tanh(P + residual) * sigmoid(Q)  (Graph WaveNet style,
    the synopsis's variant). (B, T, N, c_in) -> (B, T-kt+1, N, c_out)."""

    def __init__(self, c_in: int, c_out: int, kt: int = 3, gate: str = "glu"):
        super().__init__()
        if gate not in ("glu", "gtu"):
            raise ValueError(gate)
        self.kt, self.gate, self.c_out = kt, gate, c_out
        self.conv = nn.Conv2d(c_in, 2 * c_out, kernel_size=(kt, 1))
        self.align = Align(c_in, c_out)

    def forward(self, x: Tensor) -> Tensor:
        res = self.align(x)[:, self.kt - 1:]                       # (B, T', N, c_out)
        h = self.conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)   # (B, T', N, 2c_out)
        p, q = h[..., : self.c_out], h[..., self.c_out:]
        if self.gate == "glu":
            return (p + res) * torch.sigmoid(q)
        return torch.tanh(p + res) * torch.sigmoid(q)


class ChebGraphConv(nn.Module):
    """sum_k T_k(L~) X Theta_k applied to every frame. backend='dense' contracts a precomputed (K, N, N)
    Chebyshev stack; backend='pyg' uses torch_geometric ChebConv (reference; equivalence tested)."""

    def __init__(self, c_in: int, c_out: int, K: int = 3, backend: str = "dense"):
        super().__init__()
        self.K, self.backend = K, backend
        self.theta = nn.Parameter(torch.empty(K, c_in, c_out))
        self.bias = nn.Parameter(torch.zeros(c_out))
        nn.init.xavier_uniform_(self.theta.view(K * c_in, c_out))

    def forward(self, x: Tensor, graph: dict) -> Tensor:
        if self.backend == "dense":
            cheb = graph["cheb"][: self.K]
            # project channels first, then propagate: same sum as einsum("knm,btmc,kco->btno"), ~3x faster
            xp = torch.einsum("btmc,kco->kbtmo", x, self.theta)
            return torch.einsum("knm,kbtmo->btno", cheb, xp) + self.bias
        return self._pyg(x, graph)

    def _pyg(self, x: Tensor, graph: dict) -> Tensor:
        from torch_geometric.nn import ChebConv
        if not hasattr(self, "_conv"):
            self._conv = ChebConv(self.theta.shape[1], self.theta.shape[2], K=self.K, normalization="sym", bias=False).to(x.device)
        for k, lin in enumerate(self._conv.lins):  # share weights with the dense parameters
            lin.weight = nn.Parameter(self.theta[k].T.contiguous(), requires_grad=False)
        B, T, N, C = x.shape
        flat = x.reshape(B * T, N, C)
        ei, ew = graph["edge_index"], graph["edge_weight"]
        outs = [self._conv(f, ei, ew, lambda_max=torch.tensor(graph["lambda_max"], device=x.device)) for f in flat]
        return torch.stack(outs).reshape(B, T, N, -1) + self.bias


class STConvBlock(nn.Module):
    """Temporal gated conv -> Chebyshev graph conv (+ReLU) -> temporal gated conv -> LayerNorm -> dropout.
    (B, T, N, c_in) -> (B, T - 2(kt-1), N, channels[2])."""

    def __init__(self, n_nodes: int, c_in: int, channels: tuple[int, int, int] = (64, 16, 64), kt: int = 3, K: int = 3,
                 gate: str = "glu", dropout: float = 0.0, backend: str = "dense"):
        super().__init__()
        c0, c1, c2 = channels
        self.t1 = TemporalGatedConv(c_in, c0, kt, gate)
        self.g = ChebGraphConv(c0, c1, K, backend)
        self.g_align = Align(c0, c1)
        self.t2 = TemporalGatedConv(c1, c2, kt, gate)
        self.norm = nn.LayerNorm([n_nodes, c2])
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, graph: dict) -> Tensor:
        h = self.t1(x)
        h = torch.relu(self.g(h, graph) + self.g_align(h))
        h = self.t2(h)
        return self.drop(self.norm(h))


def resolve_channel_layout(
    c_in: int,
    channels: tuple[str, ...] | list[str] | None = None,
) -> tuple[int | None, tuple[int, int] | None, list[int]]:
    """Return (tod_idx, dow_slice, exog_indices) matching src.data.windows.TrafficData channel order.

    When `channels` is omitted, falls back to the legacy positional layout (0=speed, 1=tod, 2:9=dow, 9:=exog).
    """
    if channels is None:
        tod_idx = 1 if c_in >= 2 else None
        dow_slice = (2, 9) if c_in >= 9 else None
        exog_indices = list(range(9, c_in)) if c_in > 9 else (list(range(2, c_in)) if 2 < c_in < 9 else [])
        return tod_idx, dow_slice, exog_indices

    ch = list(channels)
    if not ch or ch[0] != "speed":
        raise ValueError(f"Expected 'speed' as the first input channel, got {ch!r}")
    pos = 0
    tod_idx: int | None = None
    dow_slice: tuple[int, int] | None = None
    exog_indices: list[int] = []
    for name in ch:
        if name == "speed":
            width = 1
        elif name == "tod":
            if tod_idx is not None:
                raise ValueError(f"Duplicate 'tod' channel in {ch!r}")
            tod_idx = pos
            width = 1
        elif name == "dow":
            if dow_slice is not None:
                raise ValueError(f"Duplicate 'dow' channel in {ch!r}")
            dow_slice = (pos, pos + 7)
            width = 7
        elif name == "weather":
            width = 3
            exog_indices.extend(range(pos, pos + width))
        elif name == "inc_flag":
            width = 1
            exog_indices.extend(range(pos, pos + width))
        elif name.startswith("inc_"):
            width = 9
            exog_indices.extend(range(pos, pos + width))
        else:
            raise ValueError(f"Unknown channel {name!r} in {ch!r}")
        pos += width
    if pos != c_in:
        raise ValueError(f"Channel layout {ch!r} has width {pos}, expected c_in={c_in}")
    return tod_idx, dow_slice, exog_indices
