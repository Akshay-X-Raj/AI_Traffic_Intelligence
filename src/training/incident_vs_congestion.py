"""Incident or ordinary congestion? A speed-only classifier for congestion onsets (improvement work, 27 Nov 2026;
PeMS-BAY only, because METR-LA has no incident data).

Events: every congestion onset at every sensor, i.e. a bin t where the observed speed is below 0.7 x the historical
average (time of week, training rows) at t and t+1 while no bin in the 30 minutes before t was below it. The onset is
detected at t+1, so every feature uses rows <= t+1 only.
Labels (from the mapped US Accidents incidents): incident = an incident was reported at this sensor (primary sensor)
within +-30 min of t; congestion = no incident reported at this sensor within +-2 h. Onsets in between are left out.
Unreported incidents become "congestion" labels, so precision is a lower bound.
Features (all known at t+1): hour (sin/cos), weekend, typical speed here at this time / free-flow (recurrent
congestion is expected when it is low), speed / historical average at t+1, drop size over the last 15 min (mph and
ratio), steadiness of the hour before (std), share of downstream and upstream neighbours (directed road graph) that
are also below 0.7 x their historical average at t+1, and the mean speed ratio of the downstream neighbours
(an incident typically leaves free flow downstream and a queue upstream).
Split by onset time with the forecasting splits: fit on training rows, report on test rows (validation unused, no
tuning: fixed default hyper-parameters). Models: logistic regression, histogram gradient boosting, and a
time-only baseline (hour, weekend, typical speed). Metrics: average precision (area under the precision-recall
curve), ROC AUC, precision at 25 / 50 % recall; base rate = share of incident onsets.
Outputs: results/incident/incident_vs_congestion.md, .csv (test predictions per onset).
    python -m src.training.incident_vs_congestion
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import PROC, RESULTS
from src.models.historical_average import HistoricalAverage

RATIO, QUIET, NEAR, FAR = 0.7, 6, 6, 24
OUT = RESULTS / "incident"
FEATS = ["hour_sin", "hour_cos", "weekend", "typical_vs_free", "ratio_now", "drop_mph_15", "drop_ratio_15",
         "std_prev_hour", "down_low_share", "up_low_share", "down_ratio"]
TIME_ONLY = ["hour_sin", "hour_cos", "weekend", "typical_vs_free"]


def main() -> None:
    d = PROC / "pems_bay"
    speed, mask, ts = np.load(d / "speed.npy").astype(np.float32), np.load(d / "mask.npy"), np.load(d / "timestamps.npy")
    T, N = speed.shape
    split = json.loads((d / "split.json").read_text())
    tr_end = json.loads((d / "scaler.json").read_text())["fit_rows"][1]
    ha = HistoricalAverage().fit(speed, mask, ts, tr_end + 1).predict(ts).astype(np.float32)
    free = np.nanpercentile(np.where(mask[: tr_end + 1], speed[: tr_end + 1], np.nan), 85, axis=0)
    low = (speed < RATIO * ha) & mask
    sus = np.zeros_like(low)
    sus[:-1] = low[:-1] & low[1:]
    c = np.vstack([np.zeros((1, N), int), np.cumsum(low, 0)])
    prev_low = np.zeros_like(low)
    prev_low[QUIET:] = (c[QUIET:T] - c[: T - QUIET]) > 0          # any low bin in [t-6, t-1]
    onset = sus & ~prev_low
    onset[:12] = False
    onset[-2:] = False
    t_idx, n_idx = np.nonzero(onset)

    # labels
    inc = PROC / "incidents_bay_2017"
    tb = pd.read_parquet(inc / "incident_time_bins.parquet", columns=["ID", "start_bin"])
    mp = pd.read_parquet(inc / "incident_sensor_mapping.parquet")
    p = mp[mp.primary][["ID", "node_idx"]].merge(tb, on="ID")
    near, far = np.zeros((T, N), bool), np.zeros((T, N), bool)
    for k in range(-FAR, FAR + 1):
        r = p.start_bin.to_numpy() + k
        ok = (r >= 0) & (r < T)
        far[r[ok], p.node_idx.to_numpy()[ok]] = True
        if abs(k) <= NEAR:
            near[r[ok], p.node_idx.to_numpy()[ok]] = True
    y = np.where(near[t_idx, n_idx], 1, np.where(far[t_idx, n_idx], -1, 0))
    keep = y >= 0
    t_idx, n_idx, y = t_idx[keep], n_idx[keep], y[keep]

    # features (rows <= t+1)
    adj = np.load(d / "adj_mx.npy")
    A = (adj > 0) & ~np.eye(N, dtype=bool)                          # A[i, j]: j is downstream of i (DCRNN convention)
    t1 = t_idx + 1
    hours = pd.DatetimeIndex(ts[t1]).hour + pd.DatetimeIndex(ts[t1]).minute / 60
    prev = np.stack([speed[t_idx - k, n_idx] for k in range(1, 13)], 1)
    prev_m = np.stack([mask[t_idx - k, n_idx] for k in range(1, 13)], 1)
    prev_std = np.nanstd(np.where(prev_m, prev, np.nan), 1)
    s15 = np.where(mask[t_idx - 2, n_idx], speed[t_idx - 2, n_idx], np.nanmean(np.where(prev_m, prev, np.nan), 1))
    low1, ratio1 = low[t1], np.where(mask[t1], speed[t1] / ha[t1], np.nan)
    down_n, up_n = A[n_idx], A[:, n_idx].T
    def share(nb, val):
        cnt = nb.sum(1)
        return np.where(cnt > 0, (nb * val).sum(1) / np.maximum(cnt, 1), np.nan)
    X = pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * hours / 24), "hour_cos": np.cos(2 * np.pi * hours / 24),
        "weekend": (pd.DatetimeIndex(ts[t1]).dayofweek >= 5).astype(float),
        "typical_vs_free": ha[t1, n_idx] / free[n_idx], "ratio_now": speed[t1, n_idx] / ha[t1, n_idx],
        "drop_mph_15": s15 - speed[t1, n_idx], "drop_ratio_15": speed[t1, n_idx] / np.maximum(s15, 1),
        "std_prev_hour": prev_std, "down_low_share": share(down_n, low1), "up_low_share": share(up_n, low1),
        "down_ratio": np.nanmean(np.where(down_n, ratio1, np.nan), 1),
    })
    tr = t1 <= split["train"]["last_anchor"]
    te = t_idx >= split["test"]["first_anchor"]
    Xf = X.fillna(X[tr].median())

    models = {
        "time only (logistic)": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")), TIME_ONLY),
        "logistic regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")), FEATS),
        "gradient boosting": (HistGradientBoostingClassifier(random_state=0, class_weight="balanced"), FEATS),
    }
    rows, preds = [], pd.DataFrame({"t_idx": t_idx[te], "node_idx": n_idx[te], "label": y[te]})
    for name, (m, cols) in models.items():
        m.fit(Xf.loc[tr, cols], y[tr])
        s = m.predict_proba(Xf.loc[te, cols])[:, 1]
        preds[name] = s
        prec, rec, _ = precision_recall_curve(y[te], s)
        at = lambda r: float(prec[rec >= r].max())
        rows.append({"model": name, "average precision": average_precision_score(y[te], s), "ROC AUC": roc_auc_score(y[te], s),
                     "precision at 25 % recall": at(0.25), "precision at 50 % recall": at(0.5)})
        if name == "gradient boosting":
            imp = permutation_importance(m, Xf.loc[te, cols], y[te], scoring="average_precision", n_repeats=5, random_state=0)
            importance = pd.Series(imp.importances_mean, index=cols).sort_values(ascending=False)
    OUT.mkdir(parents=True, exist_ok=True)
    preds.to_csv(OUT / "incident_vs_congestion.csv", index=False)
    res = pd.DataFrame(rows).set_index("model").round(3)
    base = y[te].mean()
    desc = X.assign(label=np.where(y == 1, "incident", "congestion"))[tr].groupby("label")[FEATS].median().T.round(3)
    md = ["# Incident or ordinary congestion? Speed-only classifier of congestion onsets (PeMS-BAY)", "",
          "Generated by `src/training/incident_vs_congestion.py` (definitions in its docstring). Fitted on training-period "
          "onsets, evaluated once on test-period onsets; default hyper-parameters, no tuning.", "",
          f"Onsets: training {int(tr.sum())} ({int(y[tr].sum())} incident), test {int(te.sum())} ({int(y[te].sum())} incident); "
          f"test base rate {100 * base:.2f} % (a random ranking has average precision = base rate).", "",
          res.to_markdown(), "",
          "Permutation importance on the test onsets (drop in average precision when the feature is shuffled), gradient boosting:", "",
          importance.round(4).to_frame("importance").to_markdown(), "",
          "Median feature values on training onsets:", "", desc.to_markdown(), ""]
    (OUT / "incident_vs_congestion.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
