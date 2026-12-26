"""PatchSTG: Efficient Large-Scale Traffic Forecasting with KD-Tree Spatial Patching (Fang et al., AAAI 2025).

Uses recursive spatial KD-tree bisection to group sensors into balanced patches, then alternates intra-patch
(Depth) and inter-patch (Breadth) Transformer attention over temporal patches — avoiding O(N^2) spatial attention.
Follows the repository model contract:
  Input:  x (B, n_in, N, C) normalised features (n_in divisible by patch_len=3; default 12 -> 4 temporal patches)
  Output: (B, n_out, N) normalised speed
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.models.layers import resolve_channel_layout


def kdtree_partition(coords: np.ndarray | None, n_nodes: int, depth: int = 4):
    """Partition n_nodes into P = 2**eff_depth balanced spatial leaves padded to uniform width M.
    Returns (order_padded (P, M) int64 with dummy index == n_nodes, pad_mask (P, M) bool True=valid, inv_index (N,) int64, P, M).
    """
    max_patches = max(2, n_nodes // 2)
    eff_depth = 1
    while (2 ** (eff_depth + 1)) <= max_patches and eff_depth < depth:
        eff_depth += 1

    if coords is None:
        idx_all = np.arange(n_nodes, dtype=np.int64)
        leaves = [arr for arr in np.array_split(idx_all, 2 ** eff_depth) if len(arr) > 0]
    else:
        c = np.asarray(coords, dtype=np.float64)
        assert c.shape == (n_nodes, 2), c.shape
        leaves = [np.arange(n_nodes, dtype=np.int64)]
        for lvl in range(eff_depth):
            axis = lvl % 2
            nxt = []
            for leaf in leaves:
                if len(leaf) <= 1:
                    nxt.append(leaf)
                    continue
                order = leaf[np.argsort(c[leaf, axis], kind="mergesort")]
                mid = len(order) // 2
                nxt.append(order[:mid])
                nxt.append(order[mid:])
            leaves = nxt

    P = len(leaves)
    M = max(len(lf) for lf in leaves)
    order_padded = np.full((P, M), n_nodes, dtype=np.int64)
    pad_mask = np.zeros((P, M), dtype=bool)
    inv_index = np.empty(n_nodes, dtype=np.int64)
    for p, lf in enumerate(leaves):
        order_padded[p, : len(lf)] = lf
        pad_mask[p, : len(lf)] = True
        for m, node_id in enumerate(lf):
            inv_index[int(node_id)] = p * M + m
    return order_padded, pad_mask, inv_index, P, M


class _MHA(nn.Module):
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

    def forward(self, x: Tensor, valid_mask: Tensor | None = None) -> Tensor:
        # x: (B_seq, L, D); valid_mask: optional (B_seq, L) bool (True = keep)
        B_seq, L, D = x.shape
        qkv = self.qkv(x).reshape(B_seq, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_mask = None
        if valid_mask is not None and not bool(valid_mask.all()):
            attn_mask = valid_mask[:, None, None, :]     # broadcast (B_seq, 1, 1, L)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0)
        attn = attn.transpose(1, 2).reshape(B_seq, L, D)
        x = self.norm1(x + self.drop(self.out_proj(attn)))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x


class PatchSTG(nn.Module):
    def __init__(
        self,
        n_nodes: int,
        c_in: int,
        n_in: int = 12,
        n_out: int = 12,
        d_model: int = 64,
        node_dim: int = 32,
        temp_dim: int = 32,
        tree_depth: int = 4,
        num_heads: int = 4,
        num_layers: int = 3,
        patch_len: int = 3,
        dropout: float = 0.1,
        steps_per_day: int = 288,
        coords=None,
        channels: tuple[str, ...] | list[str] | None = None,
    ):
        super().__init__()
        if n_in % patch_len != 0:
            raise ValueError(f"n_in ({n_in}) must be divisible by patch_len ({patch_len})")
        self.n_nodes = n_nodes
        self.n_in = n_in
        self.n_out = n_out
        self.patch_len = patch_len
        self.n_tpatch = n_in // patch_len
        self.steps_per_day = steps_per_day
        tod_idx, dow_slice, exog_indices = resolve_channel_layout(c_in, channels)
        self.tod_idx = tod_idx
        self.dow_slice = dow_slice
        self.exog_indices = exog_indices
        self.has_tod = self.tod_idx is not None
        self.has_dow = self.dow_slice is not None
        self.c_cont = 1 + len(self.exog_indices)

        coords_np = None
        if coords is not None:
            coords_np = coords.detach().cpu().numpy() if torch.is_tensor(coords) else np.asarray(coords)
        order_padded, pad_mask, inv_index, P, M = kdtree_partition(coords_np, n_nodes, depth=tree_depth)
        self.P, self.M = P, M
        self.register_buffer("order_padded", torch.from_numpy(order_padded.reshape(-1)).long())
        self.register_buffer("pad_mask", torch.from_numpy(pad_mask).bool())
        self.register_buffer("inv_index", torch.from_numpy(inv_index).long())

        self.patch_proj = nn.Linear(patch_len * self.c_cont, d_model)
        self.node_emb = nn.Parameter(torch.empty(n_nodes, node_dim))
        nn.init.xavier_uniform_(self.node_emb)

        emb_dim = d_model + node_dim
        if self.has_tod:
            self.tod_emb = nn.Embedding(steps_per_day, temp_dim)
            emb_dim += temp_dim
        if self.has_dow:
            self.dow_emb = nn.Embedding(7, temp_dim)
            emb_dim += temp_dim
        self.in_fuse = nn.Linear(emb_dim, d_model)

        ffn_dim = d_model * 4
        self.t_layer = _MHA(d_model, ffn_dim, num_heads, dropout)
        self.depth_layers = nn.ModuleList([_MHA(d_model, ffn_dim, num_heads, dropout) for _ in range(num_layers)])
        self.breadth_layers = nn.ModuleList([_MHA(d_model, ffn_dim, num_heads, dropout) for _ in range(num_layers)])
        self.head = nn.Sequential(
            nn.Linear(self.n_tpatch * d_model, d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, n_out),
        )

    def forward(self, x: Tensor, graph: dict | None = None) -> Tensor:
        B, T, N, C = x.shape
        Tp, pl = self.n_tpatch, self.patch_len
        cont = torch.cat([x[..., :1], x[..., self.exog_indices]], dim=-1) if self.exog_indices else x[..., :1]
        # (B, Tp, pl, N, c_cont) -> (B, Tp, N, pl * c_cont)
        cp = cont.reshape(B, Tp, pl, N, self.c_cont).permute(0, 1, 3, 2, 4).reshape(B, Tp, N, pl * self.c_cont)
        feats = [self.patch_proj(cp), self.node_emb.view(1, 1, N, -1).expand(B, Tp, -1, -1)]
        end_idx = torch.arange(pl - 1, T, pl, device=x.device)
        if self.has_tod:
            tod_idx = torch.round(x[:, end_idx, :, self.tod_idx] * self.steps_per_day).long().clamp(0, self.steps_per_day - 1)
            feats.append(self.tod_emb(tod_idx))
        if self.has_dow:
            d0, d1 = self.dow_slice
            dow_idx = x[:, end_idx, :, d0:d1].argmax(dim=-1)
            feats.append(self.dow_emb(dow_idx))

        h = self.in_fuse(torch.cat(feats, dim=-1))       # (B, Tp, N, D)
        D = h.shape[-1]

        # Lightweight temporal attention across the Tp patches
        ht = h.transpose(1, 2).reshape(B * N, Tp, D)
        ht = self.t_layer(ht)
        h = ht.reshape(B, N, Tp, D).transpose(1, 2)      # (B, Tp, N, D)

        # Pad node dim N -> P*M with a zero dummy slot at index N
        zeros = torch.zeros(B, Tp, 1, D, device=h.device, dtype=h.dtype)
        hp = torch.cat([h, zeros], dim=2)[:, :, self.order_padded, :].reshape(B, Tp, self.P, self.M, D)
        d_mask = self.pad_mask.unsqueeze(0).expand(B * Tp, -1, -1).reshape(B * Tp * self.P, self.M)
        b_mask = self.pad_mask.transpose(0, 1).unsqueeze(0).expand(B * Tp, -1, -1).reshape(B * Tp * self.M, self.P)

        for d_layer, b_layer in zip(self.depth_layers, self.breadth_layers):
            # Depth attention: intra-patch across M nodes
            hd = hp.reshape(B * Tp * self.P, self.M, D)
            hd = d_layer(hd, valid_mask=d_mask)
            hp = hd.reshape(B, Tp, self.P, self.M, D)
            # Breadth attention: inter-patch across P patches
            hb = hp.transpose(2, 3).reshape(B * Tp * self.M, self.P, D)
            hb = b_layer(hb, valid_mask=b_mask)
            hp = hb.reshape(B, Tp, self.M, self.P, D).transpose(2, 3)

        # Gather back real N nodes
        h_out = hp.reshape(B, Tp, self.P * self.M, D)[:, :, self.inv_index, :]   # (B, Tp, N, D)
        h_flat = h_out.transpose(1, 2).reshape(B, N, Tp * D)
        return self.head(h_flat).permute(0, 2, 1)                                # (B, n_out, N)
