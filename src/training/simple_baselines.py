"""Strong simple baselines requested in the external review (19 Nov 2026): persistence and ridge.

Persistence: every horizon = the last observed (non-zero) speed at or before the window's anchor.
Ridge: one linear model per sensor and per horizon on [last 12 speeds, historical average at the target time, 1].
  - Missing readings in the 12 inputs are forward-filled with the last earlier observation (past values only);
    leading gaps use the sensor's training mean.
  - The historical average is the time-of-week profile fitted on training rows (same as the HA baseline).
  - Fitted on training windows with observed targets; one regularisation strength alpha per dataset, chosen
    from {0.1 ... 1e6} by validation masked MAE averaged over the 12 steps. Test touched once.
Both are deterministic (no seeds). numpy only — this module must not import torch (see tests/run_tests.py).
Usage: python -m src.training.simple_baselines --dataset metr_la
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src import PROC, RESULTS
from src.models.historical_average import HistoricalAverage
from src.training.metrics import masked_metrics
from src.training.results import append_rows, save_predictions, write_json

ALPHAS = (0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6)  # widened after a first run selected the 1e3 grid edge


def load(ds):
    d = PROC / ds
    speed, mask, ts = np.load(d / "speed.npy").astype(np.float64), np.load(d / "mask.npy"), np.load(d / "timestamps.npy")
    sc = json.loads((d / "scaler.json").read_text())
    anchors = {k: np.load(d / f"anchors_{k}.npy").astype(np.int64) for k in ("train", "val", "test")}
    return speed, mask, ts, anchors, sc["fit_rows"][1]


def ffill(speed, mask, train_end):
    """Forward-fill missing readings with the last earlier observation; leading gaps -> training mean."""
    df = pd.DataFrame(np.where(mask, speed, np.nan)).ffill()
    tr_mean = np.nanmean(np.where(mask[: train_end + 1], speed[: train_end + 1], np.nan), axis=0)
    return df.fillna(pd.Series(tr_mean)).to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    speed, mask, ts, anchors, train_end = load(a.dataset)
    T, N = speed.shape
    filled = ffill(speed, mask, train_end)
    ha = HistoricalAverage().fit(speed.astype(np.float32), mask, ts, train_end + 1)
    ha_all = ha.predict(ts).astype(np.float64)                       # (T, N): HA at every row
    lag_off, out_off = np.arange(-11, 1), np.arange(1, 13)

    def targets(anc):
        idx = anc[:, None] + out_off
        return speed[idx], mask[idx]

    # ---- persistence ----
    te = anchors["test"]
    pers = np.repeat(filled[te][:, None, :], 12, axis=1)
    Y, M = targets(te)
    met_p = masked_metrics(pers, Y, M)
    p = save_predictions(a.dataset, "persistence", pers.astype(np.float32), te)
    append_rows(a.dataset, "Persistence", "last observed value", "-", "test", met_p, p,
                notes="univariate; repeats the last observed (forward-filled) speed at the anchor")
    print("Persistence", {h: round(v["MAE"], 3) for h, v in met_p.items()})

    # ---- ridge ----
    def design(anc, h):
        lags = filled[anc[:, None] + lag_off]                       # (n, 12, N)
        hav = ha_all[anc + h]                                       # (n, N)
        return lags, hav

    def fit_predict(alpha, fit_anc, pred_anc):
        out = np.empty((len(pred_anc), 12, N))
        for h in range(1, 13):
            Lf, Hf = design(fit_anc, h)
            Lp, Hp = design(pred_anc, h)
            yf, mf = speed[fit_anc + h], mask[fit_anc + h]
            for i in range(N):
                X = np.column_stack([Lf[:, :, i], Hf[:, i], np.ones(len(fit_anc))])[mf[:, i]]
                y = yf[mf[:, i], i]
                A = X.T @ X + alpha * np.diag(np.r_[np.ones(13), 0.0])  # intercept not penalised
                beta = np.linalg.solve(A, X.T @ y)
                out[:, h - 1, i] = np.column_stack([Lp[:, :, i], Hp[:, i], np.ones(len(pred_anc))]) @ beta
        return out

    tr, va = anchors["train"], anchors["val"]
    Yv, Mv = targets(va)
    val_scores = {}
    for alpha in ALPHAS:
        pv = fit_predict(alpha, tr, va)
        val_scores[alpha] = float(np.abs(pv - Yv)[Mv].mean())
        print(f"ridge alpha={alpha}: validation MAE (12-step mean) {val_scores[alpha]:.4f}")
    best = min(val_scores, key=val_scores.get)
    pred = fit_predict(best, tr, te)
    met_r = masked_metrics(pred, Y, M)
    p = save_predictions(a.dataset, "ridge", pred.astype(np.float32), te)
    append_rows(a.dataset, "Ridge (12 lags + HA)", f"alpha={best}", "-", "test", met_r, p,
                notes="per sensor and horizon; inputs: 12 forward-filled lags + time-of-week HA at target + intercept; "
                      f"alpha chosen on validation from {list(ALPHAS)}")
    write_json(RESULTS / "logs" / f"{a.dataset}_ridge.json", {"validation_mae_by_alpha": val_scores, "selected_alpha": best,
                                                             "test": met_r})
    print("Ridge", {h: round(v["MAE"], 3) for h, v in met_r.items()}, "alpha", best)


if __name__ == "__main__":
    main()
