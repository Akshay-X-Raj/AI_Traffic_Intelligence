"""Sensor graph utilities for STGCN (blueprint 11.2-11.4).

W_sym = max(W, W^T) from the DCRNN adjacency (directionality discarded for the spectral model),
L = I - D^-1/2 W D^-1/2, L~ = 2L/lambda_max - I, Chebyshev stack T_0..T_{K-1}(L~).
"""
from __future__ import annotations

import numpy as np
import torch

from src import PROC


def load_adjacency(name: str, symmetric: bool = True) -> np.ndarray:
    return np.load(PROC / name / ("adj_sym.npy" if symmetric else "adj_mx.npy")).astype(np.float64)


# Linear algebra is done in torch (float64): with Anaconda's MKL numpy, calling numpy LAPACK after torch is
# imported aborts the process (two OpenMP runtimes). torch avoids that without KMP_DUPLICATE_LIB_OK.
def scaled_laplacian(W: np.ndarray) -> tuple[np.ndarray, float]:
    Wt = torch.from_numpy(np.array(W, dtype=np.float64))
    Wt.fill_diagonal_(0.0)  # self-loops are carried by T_0 = I
    d = Wt.sum(1)
    dinv = torch.where(d > 0, d.clamp_min(1e-12).rsqrt(), torch.zeros_like(d))
    L = torch.eye(len(Wt), dtype=torch.float64) - dinv[:, None] * Wt * dinv[None, :]
    lam = float(torch.linalg.eigvalsh(L).max())
    return (2.0 * L / lam - torch.eye(len(Wt), dtype=torch.float64)).numpy(), lam


def chebyshev_stack(L_tilde: np.ndarray, K: int) -> np.ndarray:
    Lt = torch.from_numpy(np.asarray(L_tilde, dtype=np.float64))
    T = [torch.eye(len(Lt), dtype=torch.float64), Lt.clone()]
    for _ in range(2, K):
        T.append(2 * Lt @ T[-1] - T[-2])
    return torch.stack(T[:K]).float().numpy()


def _load_sensor_coords(name: str, n_nodes: int) -> np.ndarray | None:
    p = PROC / name / "sensors.parquet"
    if not p.exists():
        return None
    import pandas as pd

    df = pd.read_parquet(p)
    lat_col = "latitude" if "latitude" in df.columns else ("lat" if "lat" in df.columns else None)
    lon_col = "longitude" if "longitude" in df.columns else ("lon" if "lon" in df.columns else None)
    if lat_col is None or lon_col is None:
        return None
    if "node_idx" in df.columns:
        df = df.sort_values("node_idx")
    if len(df) != n_nodes:
        return None
    coords = df[[lat_col, lon_col]].to_numpy(dtype=np.float32)
    return coords if np.isfinite(coords).all() else None


def build_graph(name: str, K: int = 3, identity: bool = False, device: str = "cuda") -> dict:
    """Graph dict consumed by ChebGraphConv (STGCN), DiffusionGCN (Graph WaveNet), and KD-tree PatchSTG.
    identity=True gives the no-spatial ablation (L~ = 0 => T_k diagonal; P_fwd = P_bwd = I).
    """
    W = load_adjacency(name)
    N = len(W)
    if identity:
        Lt, lam = np.zeros((N, N)), float("nan")
        P_fwd = np.eye(N, dtype=np.float32)
        P_bwd = np.eye(N, dtype=np.float32)
    else:
        Lt, lam = scaled_laplacian(W)
        adj_mx_path = PROC / name / "adj_mx.npy"
        W_dir = load_adjacency(name, symmetric=False) if adj_mx_path.exists() else W.copy()
        W_dir = W_dir.copy()
        np.fill_diagonal(W_dir, 0.0)
        row_sum = W_dir.sum(axis=1, keepdims=True)
        P_fwd = np.where(row_sum > 0, W_dir / np.maximum(row_sum, 1e-12), 0.0).astype(np.float32)
        WT = W_dir.T
        col_sum = WT.sum(axis=1, keepdims=True)
        P_bwd = np.where(col_sum > 0, WT / np.maximum(col_sum, 1e-12), 0.0).astype(np.float32)
    cheb = chebyshev_stack(Lt, K)
    Wn = W.copy()
    np.fill_diagonal(Wn, 0.0)
    src, dst = np.nonzero(Wn)
    coords = _load_sensor_coords(name, N)
    return {"cheb": torch.from_numpy(cheb).to(device), "lambda_max": lam, "K": K, "N": N,
            "edge_index": torch.from_numpy(np.stack([src, dst])).long().to(device),
            "edge_weight": torch.from_numpy(Wn[src, dst].astype(np.float32)).to(device),
            "P_fwd": torch.from_numpy(P_fwd).to(device),
            "P_bwd": torch.from_numpy(P_bwd).to(device),
            "coords": torch.from_numpy(coords.copy()).to(device) if coords is not None else None}
