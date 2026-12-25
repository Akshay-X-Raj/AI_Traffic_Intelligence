"""The single implementation of the masked forecasting metrics (blueprint 10.1, 19.1).

Targets equal to 0 are missing and excluded everywhere. All metrics are computed on de-normalised mph values
at single horizon steps h (1-based): h=3 -> 15 min, h=6 -> 30 min, h=12 -> 60 min.
"""
from __future__ import annotations

import numpy as np

HORIZONS = {3: "15min", 6: "30min", 12: "60min"}


def horizon_label(h: int, step_min: int = 5) -> str:
    """Format a 1-based horizon step as minutes using the dataset's cadence."""
    return f"{int(h) * int(step_min)}min"


def masked_mae(y_hat, y, mask):
    """Torch masked MAE (training loss); torch tensors in, scalar tensor out."""
    import torch  # lazy: the ARIMA/HA path must not load torch (see tests/run_tests.py)
    m = mask.float()
    return (torch.abs(y_hat - y) * m).sum() / m.sum().clamp_min(1.0)


def masked_metrics(y_hat: np.ndarray, y: np.ndarray, mask: np.ndarray, steps=(3, 6, 12), subset: np.ndarray | None = None) -> dict:
    """y_hat, y, mask: (n, 12, N). subset: optional bool array of the same shape restricting the cells."""
    out = {}
    for h in steps:
        m = mask[:, h - 1].astype(bool)
        if subset is not None:
            m &= subset[:, h - 1]
        yt = y[:, h - 1][m].astype(np.float64)
        yp = y_hat[:, h - 1][m].astype(np.float64)
        e = yp - yt
        sst = ((yt - yt.mean()) ** 2).sum()
        r2 = float("nan") if sst == 0 else float(1 - (e ** 2).sum() / sst)
        out[h] = {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
                  "MAPE": float(100 * np.abs(e / yt).mean()), "R2": r2,
                  "n_cells": int(m.sum())}
    return out
