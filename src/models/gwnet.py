"""Graph WaveNet (Wu et al., IJCAI 2019).

Combines gated dilated causal temporal convolutions with diffusion graph convolution over forward/backward
directed random-walk supports plus a learned adaptive adjacency matrix.
Follows the repository model contract:
  Input:  x (B, n_in, N, C) normalised features
  Output: (B, n_out, N) normalised speed
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class _DiffusionGCN(nn.Module):
    def __init__(self, c_in: int, c_out: int, n_supports: int, K: int = 2, dropout: float = 0.3):
        super().__init__()
        self.K = K
        self.proj = nn.Conv2d((1 + n_supports * K) * c_in, c_out, kernel_size=(1, 1))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, supports: list[Tensor]) -> Tensor:
        # x: (B, C, N, T)
        out = [x]
        for A in supports:
            x1 = torch.einsum("ncvl,vw->ncwl", x, A)
            out.append(x1)
            for _ in range(2, self.K + 1):
                x2 = torch.einsum("ncvl,vw->ncwl", x1, A)
                out.append(x2)
                x1 = x2
        h = self.proj(torch.cat(out, dim=1))
        return self.drop(h)


class GraphWaveNet(nn.Module):
    def __init__(
        self,
        n_nodes: int,
        c_in: int,
        n_in: int = 12,
        n_out: int = 12,
        residual_channels: int = 32,
        dilation_channels: int = 32,
        skip_channels: int = 128,
        end_channels: int = 256,
        blocks: int = 4,
        layers_per_block: int = 2,
        kernel_size: int = 2,
        apt_dim: int = 10,
        K: int = 2,
        dropout: float = 0.3,
        use_adaptive_adj: bool = True,
        use_fixed_adj: bool = True,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.n_out = n_out
        self.use_adaptive_adj = use_adaptive_adj
        self.use_fixed_adj = use_fixed_adj

        if use_adaptive_adj:
            self.nodevec1 = nn.Parameter(torch.randn(n_nodes, apt_dim) * 0.1)
            self.nodevec2 = nn.Parameter(torch.randn(apt_dim, n_nodes) * 0.1)
        else:
            self.nodevec1 = None
            self.nodevec2 = None

        n_supports = (2 if use_fixed_adj else 0) + (1 if use_adaptive_adj else 0)
        self.start_conv = nn.Conv2d(c_in, residual_channels, kernel_size=(1, 1))

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.gconvs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.pads = []

        for _ in range(blocks):
            dilation = 1
            for _ in range(layers_per_block):
                self.filter_convs.append(
                    nn.Conv2d(residual_channels, dilation_channels, kernel_size=(1, kernel_size), dilation=(1, dilation))
                )
                self.gate_convs.append(
                    nn.Conv2d(residual_channels, dilation_channels, kernel_size=(1, kernel_size), dilation=(1, dilation))
                )
                self.skip_convs.append(nn.Conv2d(dilation_channels, skip_channels, kernel_size=(1, 1)))
                self.gconvs.append(_DiffusionGCN(dilation_channels, residual_channels, n_supports=n_supports, K=K, dropout=dropout))
                self.bns.append(nn.BatchNorm2d(residual_channels))
                self.pads.append(dilation * (kernel_size - 1))
                dilation *= 2

        self.end_conv_1 = nn.Conv2d(skip_channels, end_channels, kernel_size=(1, 1))
        self.end_conv_2 = nn.Conv2d(end_channels, n_out, kernel_size=(1, 1))

    def _supports(self, graph: dict | None, x: Tensor) -> list[Tensor]:
        supports: list[Tensor] = []
        if self.use_fixed_adj:
            if graph is not None and "P_fwd" in graph and "P_bwd" in graph:
                supports.extend([graph["P_fwd"], graph["P_bwd"]])
            else:
                eye = torch.eye(self.n_nodes, device=x.device, dtype=x.dtype)
                supports.extend([eye, eye])
        if self.use_adaptive_adj and self.nodevec1 is not None and self.nodevec2 is not None:
            adp = F.softmax(F.relu(self.nodevec1 @ self.nodevec2), dim=1)
            supports.append(adp)
        return supports

    def forward(self, x: Tensor, graph: dict | None = None) -> Tensor:
        # x: (B, T, N, C) -> (B, C, N, T)
        z = self.start_conv(x.permute(0, 3, 2, 1))
        supports = self._supports(graph, z)
        skip = torch.zeros(z.shape[0], self.end_conv_1.in_channels, z.shape[2], z.shape[3], device=z.device, dtype=z.dtype)

        for pad, fc, gc, sc, gcn, bn in zip(
            self.pads, self.filter_convs, self.gate_convs, self.skip_convs, self.gconvs, self.bns
        ):
            residual = z
            zp = F.pad(z, (pad, 0, 0, 0))
            h = torch.tanh(fc(zp)) * torch.sigmoid(gc(zp))
            skip = skip + sc(h)
            z = gcn(h, supports) + residual
            z = bn(z)

        out = F.relu(skip[:, :, :, -1:])
        out = F.relu(self.end_conv_1(out))
        out = self.end_conv_2(out)          # (B, n_out, N, 1)
        return out.squeeze(-1)              # (B, n_out, N)
