"""STAEformer with Gated FiLM Incident Fusion (Phase 2B).

Extends STAEformer (Liu et al., CIKM 2023) with a strictly causal, sparsity-gated FiLM (Feature-wise Linear
Modulation) block driven by exogenous incident channels (x[..., 9:]).

Design properties:
  - Traffic stream uses channels 0 (speed), 1 (tod), 2:9 (dow one-hot), and learned adaptive embeddings.
  - Exogenous incident stream e = x[..., 9:] never pollutes the base traffic input projection.
  - Fusion sits between temporal attention and spatial attention so an active incident shock modulates the
    node's temporal representation and then propagates spatially to neighboring sensors.
  - Hard sparsity gate: active_mask = (|e|.sum(-1) > 0), guaranteeing ZERO modulation on inactive cells
    (~99.7% of spatio-temporal cells in PeMS-BAY).
  - Zero-initialized FiLM output projection so epoch 0 starts functionally identical to base STAEformer.

Model contract:
  Input:  x (B, n_in, N, C) normalised features (ch 0 = speed, ch 1 = tod, ch 2..8 = dow, ch 9+ = exog)
  Output: (B, n_out, N) normalised speed
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from src.models.layers import resolve_channel_layout
from src.models.staeformer import _AttentionLayer


class GatedFiLNFusion(nn.Module):
    """Sparsity-gated Feature-wise Linear Modulation (FiLM) block for rare incident events."""

    def __init__(self, c_exog: int, d_model: int, inc_dim: int = 32, dropout: float = 0.1):
        super().__init__()
        self.inc_mlp = nn.Sequential(
            nn.Linear(c_exog, inc_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(inc_dim, 2 * d_model),
        )
        # Zero-init final projection so epoch 0 is an exact identity transform.
        nn.init.zeros_(self.inc_mlp[-1].weight)
        nn.init.zeros_(self.inc_mlp[-1].bias)
        self.gate_proj = nn.Linear(c_exog, d_model)

    def forward(self, h: Tensor, e: Tensor) -> Tensor:
        # h: (B, T, N, D), e: (B, T, N, c_exog)
        active = (e.abs().sum(dim=-1, keepdim=True) > 0).to(h.dtype)
        gb = self.inc_mlp(e)
        delta_gamma, beta = gb.chunk(2, dim=-1)
        gate = active * torch.sigmoid(self.gate_proj(e))
        return h + gate * (torch.tanh(delta_gamma) * h + beta)


# Alias with correct spelling while keeping clean export
GatedFiLMFusion = GatedFiLNFusion


class STAEformerFiLM(nn.Module):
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
        inc_dim: int = 32,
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
        self.c_exog = len(self.exog_indices)

        self.input_proj = nn.Linear(1, input_dim)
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
        self.inc_fusion = GatedFiLMFusion(self.c_exog, d_model, inc_dim, dropout) if self.c_exog > 0 else None
        self.s_layers = nn.ModuleList([_AttentionLayer(d_model, ffn_dim, num_heads, dropout) for _ in range(num_layers)])
        self.out_proj = nn.Linear(n_in * d_model, n_out)

    def forward(self, x: Tensor, graph: dict | None = None) -> Tensor:
        B, T, N, C = x.shape
        feats = [self.input_proj(x[..., :1])]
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

        # Gated FiLM incident fusion (zero-op when no incident channels or all inactive)
        if self.inc_fusion is not None and self.exog_indices:
            h = self.inc_fusion(h, x[..., self.exog_indices])

        # Spatial attention along N (propagates incident modulation across sensors)
        hs = h.reshape(B * T, N, D)
        for layer in self.s_layers:
            hs = layer(hs)
        h = hs.reshape(B, T, N, D)                       # (B, T, N, D)

        out = h.transpose(1, 2).reshape(B, N, T * D)
        return self.out_proj(out).permute(0, 2, 1)       # (B, n_out, N)
