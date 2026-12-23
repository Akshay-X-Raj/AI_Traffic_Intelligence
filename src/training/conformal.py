"""Prediction intervals for the forecasts by split conformal prediction (improvement work, 27 Nov 2026).

Calibration set: the validation split (results/predictions_val, written by src.training.predict_val). No model is
retrained, and the test split is used only to report coverage and width.
For a nominal level L the interval is  y_hat +- q,  where q is the finite-sample conformal quantile
(the ceil((n+1) L)-th smallest calibration score) of the absolute validation error.

Methods (how q is grouped):
  global       one q per horizon
  sensor       one q per sensor and horizon
  sensor_tod   one q per sensor, horizon and time-of-day block of the TARGET time
               (00-06, 06-10, 10-15, 15-19, 19-24 local time)               <- primary method, fixed before testing
  adaptive     score = |error| / (v + c), v = standard deviation of the sensor's observed speeds in the 12 input
               steps (known at forecast time), c = median v on validation; one q per sensor and horizon;
               interval y_hat +- q (v + c), so it widens when the recent input is unsteady
Groups with fewer than 30 calibration cells fall back to the sensor-level q.

Caveat: the splits are chronological (validation directly precedes test), so the exchangeability that conformal
guarantees assume holds only approximately; the reported test coverage is the empirical check.

Reported on the test split for 15 / 30 / 60 min and levels 80 / 90 / 95 %: coverage (share of observed target cells
inside the interval) and mean width (mph), for all cells and for subsets fixed by the target time / true speed:
peak (weekdays 07-10, 16-19), offpeak, weekend, congested (true speed < 0.6 x free-flow, as in subset_eval) and, for
PeMS-BAY, incident (an incident is active at the target sensor and time, full NLP channel file). Per-sensor
dispersion: the 5th percentile of per-sensor coverage. Neural models: mean and sd over every stored seed.
Outputs: results/uncertainty/conformal_test.csv, conformal.md, and the primary-method quantiles of STGCN seed 0
(quantiles_<dataset>.npz: q (levels, 12, blocks, N)) for the API.
    python -m src.training.conformal
numpy / pandas only - must not import torch (OpenMP conflict, see tests/run_tests.py).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import PROC, RESULTS

LEVELS = (0.8, 0.9, 0.95)
HZ = {3: "15min", 6: "30min", 12: "60min"}
BLOCKS = (0, 6, 10, 15, 19, 24)
METHODS = ("global", "sensor", "sensor_tod", "adaptive")
MIN_CELLS = 30
OUT = RESULTS / "uncertainty"
SELECTION = {"metr_la": "E1_metr_la", "pems_bay": "E2_pems_bay"}
LABEL = {"stgcn": "STGCN", "gru": "GRU (shared)", "lstm": "LSTM (shared)"}


def conf_q(score: np.ndarray, ok: np.ndarray, levels=LEVELS, axis: int = 0):
    """Finite-sample conformal quantiles along `axis` over the cells where ok, one per level; returns
    (q (len(levels), ...), n). Infinite when the group is too small for the level (n < 1/(1-L) - 1)."""
    s = np.sort(np.where(ok, score, np.inf), axis=axis)
    n = ok.sum(axis)
    out = []
    for lev in levels:
        k = np.ceil((n + 1) * lev).astype(np.int64) - 1
        q = np.take_along_axis(s, np.expand_dims(np.clip(k, 0, s.shape[axis] - 1), axis), axis).squeeze(axis)
        out.append(np.where(k < n, q, np.inf))
    return np.stack(out), n


def input_vol(speed, mask, anchors):
    """Std of the observed input speeds (12 steps up to the anchor) per window and sensor; NaN if < 2 observed."""
    idx = anchors[:, None] + np.arange(-11, 1)
    x, m = speed[idx], mask[idx]
    n = m.sum(1)
    mu = np.where(m, x, 0).sum(1) / np.maximum(n, 1)
    var = (np.where(m, (x - mu[:, None]) ** 2, 0)).sum(1) / np.maximum(n - 1, 1)
    return np.where(n >= 2, np.sqrt(var), np.nan).astype(np.float32)


class Calib:
    """Quantiles of one model for every method, level and horizon, fitted on its validation predictions."""

    def __init__(self, yv, Yv, Mv, blk_v, vol_v):
        r = np.abs(yv - Yv)
        self.c = float(np.nanmedian(vol_v))
        sv = r / (np.nan_to_num(vol_v, nan=self.c)[:, None, :] + self.c)
        L, N = len(LEVELS), Yv.shape[2]
        self.q = {"global": np.empty((L, 12)), "sensor": np.empty((L, 12, N)),
                  "sensor_tod": np.empty((L, 12, len(BLOCKS) - 1, N)), "adaptive": np.empty((L, 12, N))}
        for h in range(12):
            rh, mh = r[:, h], Mv[:, h]
            self.q["global"][:, h] = conf_q(rh.ravel(), mh.ravel())[0]
            qs, _ = conf_q(rh, mh)
            self.q["sensor"][:, h] = qs
            for b in range(len(BLOCKS) - 1):
                sel = blk_v[:, h] == b
                qb, nb = conf_q(rh[sel], mh[sel])
                self.q["sensor_tod"][:, h, b] = np.where(nb >= MIN_CELLS, qb, qs)
            self.q["adaptive"][:, h] = conf_q(sv[:, h], mh)[0]

    def half_width(self, method, li, h, blk_t, vol_t):
        """(n_test, N) half-widths at horizon index h (0-based)."""
        q = self.q[method][li, h]
        if method == "global":
            return np.full((len(blk_t), len(vol_t[0])), q)
        if method == "sensor":
            return np.broadcast_to(q, (len(blk_t), q.shape[0]))
        if method == "sensor_tod":
            return q[blk_t[:, h]]
        return q * (np.nan_to_num(vol_t, nan=self.c) + self.c)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in ("metr_la", "pems_bay"):
        d = PROC / ds
        speed, mask = np.load(d / "speed.npy").astype(np.float32), np.load(d / "mask.npy")
        ts = pd.DatetimeIndex(np.load(d / "timestamps.npy"))
        tr_end = json.loads((d / "scaler.json").read_text())["fit_rows"][1]
        free = np.nanpercentile(np.where(mask[: tr_end + 1], speed[: tr_end + 1], np.nan), 85, axis=0)
        blk_row = np.digitize(np.asarray(ts.hour), BLOCKS[1:-1])
        peak_row = np.asarray((ts.dayofweek < 5) & (((ts.hour >= 7) & (ts.hour < 10)) | ((ts.hour >= 16) & (ts.hour < 19))))
        wkend_row = np.asarray(ts.dayofweek >= 5)
        inc = None
        if ds == "pems_bay":
            sp = pd.read_parquet(PROC / "incidents_bay_2017" / "channels" / "full.parquet", columns=["t_idx", "node_idx", "incident_active"])
            sp = sp[sp["incident_active"] > 0]
            inc = np.zeros(speed.shape, bool)
            inc[sp["t_idx"].to_numpy(), sp["node_idx"].to_numpy()] = True
        av = np.load(d / "anchors_val.npy").astype(np.int64)
        at = np.load(d / "anchors_test.npy").astype(np.int64)
        off = np.arange(1, 13)
        Yv, Mv, blk_v = speed[av[:, None] + off], mask[av[:, None] + off], blk_row[av[:, None] + off]
        Yt, Mt, blk_t = speed[at[:, None] + off], mask[at[:, None] + off], blk_row[at[:, None] + off]
        vol_v, vol_t = input_vol(speed, mask, av), input_vol(speed, mask, at)

        def subsets(h):
            r = at + h
            yt = speed[r]
            s = {"all": np.ones_like(Mt[:, h - 1]), "peak": np.repeat(peak_row[r][:, None], yt.shape[1], 1)}
            s["offpeak"] = ~s["peak"]
            s["weekend"] = np.repeat(wkend_row[r][:, None], yt.shape[1], 1)
            s["congested"] = yt < 0.6 * free
            if inc is not None:
                s["incident"] = inc[r]
            return {k: v & Mt[:, h - 1] for k, v in s.items()}

        subs = {h: subsets(h) for h in HZ}
        sel = json.loads((RESULTS / "selection" / f"{SELECTION[ds]}.json").read_text())
        models = {"HA": ["ha"]}
        for m, s in sel.items():
            base = s["selected"]["run"].rsplit("_s", 1)[0]
            seeds = sorted(int(p.stem.rsplit("_s", 1)[1]) for p in (RESULTS / "predictions_val" / ds).glob(f"{base}_s*.npz")
                           if p.stem.rsplit("_s", 1)[0] == base)
            models[LABEL[m]] = [f"{base}_s{k}" for k in seeds]
        for label, names in models.items():
            for name in names:
                zv = np.load(RESULTS / "predictions_val" / ds / f"{name}.npz")
                zt = np.load(RESULTS / "predictions" / ds / f"{name}.npz")
                assert np.array_equal(zv["anchors"].astype(np.int64), av) and np.array_equal(zt["anchors"].astype(np.int64), at), name
                cal = Calib(zv["y_hat"].astype(np.float32), Yv, Mv, blk_v, vol_v)
                yt_hat = zt["y_hat"].astype(np.float32)
                if label == "STGCN" and name.endswith("_s0"):
                    np.savez_compressed(OUT / f"quantiles_{ds}.npz", q=cal.q["sensor_tod"].astype(np.float32),
                                        levels=np.array(LEVELS), blocks=np.array(BLOCKS), model=name)
                for h, hname in HZ.items():
                    err = np.abs(yt_hat[:, h - 1] - Yt[:, h - 1])
                    for li, lev in enumerate(LEVELS):
                        for meth in METHODS:
                            hw = cal.half_width(meth, li, h - 1, blk_t, vol_t)
                            cov = err <= hw
                            for sname, S in subs[h].items():
                                n = int(S.sum())
                                if n == 0:
                                    continue
                                row = {"dataset": ds, "model": label, "run": name, "horizon": hname, "level": lev,
                                       "method": meth, "subset": sname, "cells": n, "coverage": float(cov[S].mean()),
                                       "width": float(2 * hw[S].mean())}
                                if sname == "all":
                                    per_sensor = cov.sum(0, where=S) / np.maximum(S.sum(0), 1)
                                    row["sensor_cov_p05"] = float(np.percentile(per_sensor[S.sum(0) > 0], 5))
                                rows.append(row)
                print(f"{ds} {name} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "conformal_test.csv", index=False)
    write_md(df)


def write_md(df: pd.DataFrame) -> None:
    g = df.groupby(["dataset", "model", "horizon", "level", "method", "subset"])
    agg = g.agg(coverage=("coverage", "mean"), coverage_sd=("coverage", "std"), width=("width", "mean"),
                sensor_cov_p05=("sensor_cov_p05", "mean"), seeds=("run", "nunique"), cells=("cells", "first")).reset_index()
    agg.to_csv(OUT / "conformal_summary.csv", index=False)
    pct = lambda x: f"{100 * x:.1f}"
    lines = ["# Prediction intervals (split conformal, calibrated on validation)", "",
             "Generated by `src/training/conformal.py`. Coverage = share of observed test cells inside y_hat +- q (%); "
             "width = mean interval width (mph). Neural models: mean over seeds (sd in brackets). Primary method "
             "`sensor_tod` was fixed before the test results were looked at.", ""]
    main = agg[(agg.subset == "all") & (agg.level == 0.9)]
    for ds in ("metr_la", "pems_bay"):
        lines += [f"## {ds}: 90 % intervals, all test cells", "", "| model | method | " +
                  " | ".join(f"{h} coverage | {h} width" for h in HZ.values()) + " | 5th pct sensor coverage (60 min) |",
                  "|" + "---|" * (3 + 2 * len(HZ))]
        for (m, meth), x in main[main.dataset == ds].groupby(["model", "method"], sort=False):
            x = x.set_index("horizon")
            cells = []
            for h in HZ.values():
                sd = x.loc[h, "coverage_sd"]
                cells += [pct(x.loc[h, "coverage"]) + (f" ({pct(sd)})" if sd == sd else ""), f"{x.loc[h, 'width']:.2f}"]
            lines.append(f"| {m} | {meth} | " + " | ".join(cells) + f" | {pct(x.loc['60min', 'sensor_cov_p05'])} |")
        lines.append("")
        sub = agg[(agg.dataset == ds) & (agg.model == "STGCN") & (agg.method == "sensor_tod")]
        lines += [f"### {ds}: STGCN, primary method, coverage % (width mph) by subset", "",
                  "| subset | level | " + " | ".join(HZ.values()) + " |", "|" + "---|" * (2 + len(HZ))]
        for (s, lev), x in sub.groupby(["subset", "level"], sort=False):
            x = x.set_index("horizon")
            lines.append(f"| {s} | {int(lev * 100)} % | " + " | ".join(
                f"{pct(x.loc[h, 'coverage'])} ({x.loc[h, 'width']:.1f})" for h in HZ.values()) + " |")
        lines.append("")
    (OUT / "conformal.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
