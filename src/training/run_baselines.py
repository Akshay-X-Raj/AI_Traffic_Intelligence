"""Non-neural baselines on the test windows: Historical Average and per-sensor ARIMA (blueprint 7.2, 10.2).

Usage: python -m src.training.run_baselines --dataset metr_la [--models ha arima612 arima301] [--fit-weeks 4] [--workers 16]
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src import PROC, RESULTS
from src.models.arima_baseline import fit_sensor_robust
from src.models.historical_average import HistoricalAverage
from src.training.metrics import masked_metrics
from src.training.results import append_rows, save_predictions, write_json

ORDERS = {"arima612": (6, 1, 2), "arima301": (3, 0, 1)}


def load(name):
    d = PROC / name
    speed, mask, ts = np.load(d / "speed.npy"), np.load(d / "mask.npy"), np.load(d / "timestamps.npy")
    anchors = np.load(d / "anchors_test.npy").astype(np.int64)
    sc = json.loads((d / "scaler.json").read_text())
    return speed, mask, ts, anchors, sc["fit_rows"][1]


def targets(speed, mask, anchors):
    idx = anchors[:, None] + np.arange(1, 13)
    return speed[idx], mask[idx]


def _arima_job(args):
    series, fit_slice, order, anchors = args
    t0 = time.time()
    f, status, msg = fit_sensor_robust(series, fit_slice, order, anchors)
    return f, status, time.time() - t0, msg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--models", nargs="+", default=["ha", "arima612", "arima301"])
    ap.add_argument("--fit-weeks", type=int, default=4)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--resave-only", action="store_true",
                    help="recompute and overwrite the prediction file (float32) only; verify metrics against the CSV; append no rows")
    a = ap.parse_args()
    if a.resave_only:
        import pandas as pd
        recorded = pd.read_csv(RESULTS / "forecasting_results.csv")
        recorded = recorded[(recorded.dataset == a.dataset) & (recorded.split == "test")]

    def finish(label, name, pred, met, record):
        if a.resave_only:
            ref = recorded[recorded.model == label].sort_values("run_utc").drop_duplicates("horizon", keep="last")
            for h, hz in ((3, "15min"), (6, "30min"), (12, "60min")):
                old = float(ref.loc[ref.horizon == hz, "MAE"].iloc[0])
                if abs(old - met[h]["MAE"]) > 1e-4:
                    raise SystemExit(f"{label} {hz}: recomputed MAE {met[h]['MAE']:.5f} != recorded {old:.5f}; not overwriting")
            save_predictions(a.dataset, name, pred, anchors)
            print(f"{label}: metrics reproduced exactly; predictions re-saved as float32")
            return False
        record()
        return True
    speed, mask, ts, anchors, train_end = load(a.dataset)
    Y, M = targets(speed, mask, anchors)
    N = speed.shape[1]

    if "ha" in a.models:
        ha = HistoricalAverage().fit(speed, mask, ts, train_end + 1)
        idx = anchors[:, None] + np.arange(1, 13)
        pred = ha.predict(ts[idx.ravel()]).reshape(len(anchors), 12, N)
        met = masked_metrics(pred, Y, M)
        finish("HA", "ha", pred, met, lambda: append_rows(
            a.dataset, "HA", "time-of-week mean, training rows", "-", "test", met, save_predictions(a.dataset, "ha", pred, anchors),
            notes="univariate; uses no recent observations"))
        print("HA", {h: round(v["MAE"], 3) for h, v in met.items()})

    fit_slice = slice(train_end + 1 - a.fit_weeks * 2016, train_end + 1)
    for name in [m for m in a.models if m in ORDERS]:
        order = ORDERS[name]
        t0 = time.time()
        jobs = [(speed[:, i].astype(np.float64), fit_slice, order, anchors) for i in range(N)]
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            res = list(ex.map(_arima_job, jobs, chunksize=4))
        status = [r[1] for r in res]
        fallback = [i for i, s in enumerate(status) if s == "fallback_persistence"]
        nonconv = [i for i, s in enumerate(status) if "nonconverged" in s]
        powell = [i for i, s in enumerate(status) if s.endswith("_powell")]
        pred = np.stack([r[0] for r in res], axis=2).astype(np.float32)   # (n, 12, N)
        met = masked_metrics(pred, Y, M)                                     # all cells, fallback included
        arima_only = np.ones_like(M); arima_only[:, :, fallback] = False
        met_fit = masked_metrics(pred, Y, M, subset=arima_only)              # sensors with a valid ARIMA fit
        if not finish(f"ARIMA{order}".replace(" ", ""), name, pred, met, lambda: None):
            continue
        p = save_predictions(a.dataset, name, pred, anchors)
        info = {"device": "cpu", "sec_per_epoch": round(time.time() - t0, 1)}
        notes = (f"order {order}; fit on last {a.fit_weeks} weeks of training rows {fit_slice.start}-{fit_slice.stop - 1}; "
                 f"persistence fallback on {len(fallback)} of {N} sensors {fallback}; powell refit {len(powell)}; "
                 f"non-converged {len(nonconv)}; MAE on fitted sensors only "
                 + ", ".join(f"h{h}={v['MAE']:.3f}" for h, v in met_fit.items()) + "; sec_per_epoch = total wall time")
        append_rows(a.dataset, f"ARIMA{order}".replace(" ", ""), f"fit_weeks={a.fit_weeks}", "-", "test", met, p, info, notes)
        write_json(RESULTS / "logs" / f"{a.dataset}_{name}.json",
                   {"order": order, "fit_rows": [fit_slice.start, fit_slice.stop - 1], "status": status,
                    "fallback_sensors": fallback, "messages": {i: res[i][3] for i in range(N) if res[i][3]},
                    "metrics_all_cells": met, "metrics_fitted_sensors_only": met_fit,
                    "fit_seconds_per_sensor": [round(r[2], 2) for r in res], "wall_seconds": round(time.time() - t0, 1)})
        print(name, {h: round(v["MAE"], 3) for h, v in met.items()}, "fallback", fallback, "powell", len(powell),
              "nonconv", len(nonconv), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
