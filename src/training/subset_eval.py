"""Peak-hour and congested-period MAE for Tables R1-R2 (blueprint 19.1), from the stored test predictions of E1 / E2.

Subsets of observed target cells (decided by the TARGET time / true speed, the same for every model):
  all        every observed target cell (reproduces Tables R1-R2)
  peak       weekdays 07:00-10:00 and 16:00-19:00 local time (project definition, blueprint 19.1 / Section 22)
  offpeak    every other observed cell
  congested  true target speed < 0.6 x the sensor's free-flow speed (85th percentile of its observed TRAINING speeds;
             same threshold as the onset measure in analysis.py)
Models: HA, Persistence, ARIMA(6,1,2), ARIMA(3,0,1), Ridge, and the selected LSTM / GRU / STGCN with every stored seed
(mean over seeds). STGCN improvement over each baseline = (MAE_base - MAE_STGCN) / MAE_base in %, with a 95 % interval
from 2,000 day-block bootstrap resamples of whole test days and the share of resamples in which STGCN is better.
Outputs: results/analysis/subset_mae.csv, subset_mae.md.
    python -m src.training.subset_eval [--n-boot 2000]
numpy / pandas only - must not import torch (OpenMP conflict).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src import PROC, RESULTS
from src.training.analysis import model_files

HZ = {3: "15min", 6: "30min", 12: "60min"}  # 60 min added 30 Nov 2026
ORDER = ["HA", "Persistence", "ARIMA(6,1,2)", "ARIMA(3,0,1)", "Ridge (12 lags + HA)", "LSTM (shared)", "GRU (shared)",
         "LSTM (shared, wide grid)", "GRU (shared, wide grid)", "STGCN"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    rows = []
    for ds in ("metr_la", "pems_bay"):
        d = PROC / ds
        speed, mask = np.load(d / "speed.npy").astype(np.float32), np.load(d / "mask.npy")
        ts = pd.DatetimeIndex(np.load(d / "timestamps.npy"))
        tr_end = json.loads((d / "scaler.json").read_text())["fit_rows"][1]
        thr = 0.6 * np.nanpercentile(np.where(mask[: tr_end + 1], speed[: tr_end + 1], np.nan), 85, axis=0)
        peak_row = np.asarray((ts.dayofweek < 5) & (((ts.hour >= 7) & (ts.hour < 10)) | ((ts.hour >= 16) & (ts.hour < 19))))
        files = model_files(ds)
        if (RESULTS / "predictions" / ds / "arima301.npz").exists():
            files["ARIMA(3,0,1)"] = ["arima301"]
        files = {k: files[k] for k in ORDER if k in files}
        anchors = np.load(RESULTS / "predictions" / ds / f"{files['HA'][0]}.npz")["anchors"].astype(np.int64)
        per_day = {}                     # (label, h, subset) -> list over seeds of (sum_abs[D], cnt[D])
        cells = {}
        for label, names in files.items():
            for name in names:
                z = np.load(RESULTS / "predictions" / ds / f"{name}.npz")
                assert np.array_equal(z["anchors"].astype(np.int64), anchors), f"{name}: anchors differ"
                yh = z["y_hat"]
                for h in HZ:
                    r = anchors + h
                    m, y = mask[r], speed[r]
                    e = np.abs(yh[:, h - 1].astype(np.float32) - y)
                    day = pd.factorize(ts[r].normalize())[0]
                    D = day.max() + 1
                    pk = peak_row[r][:, None]
                    subs = {"all": m, "peak": m & pk, "offpeak": m & ~pk, "congested": m & (y < thr)}
                    for sub, mm in subs.items():
                        cells[(h, sub)] = int(mm.sum())
                        per_day.setdefault((label, h, sub), []).append(
                            (np.bincount(day, np.where(mm, e, 0).sum(1), D), np.bincount(day, mm.sum(1), D)))
        D = next(iter(per_day.values()))[0][0].shape[0]
        boots = rng.integers(0, D, size=(a.n_boot, D))
        for h, hn in HZ.items():
            for sub in ("all", "peak", "offpeak", "congested"):
                def draws(label):
                    lst = per_day[(label, h, sub)]
                    return (np.mean([s[boots].sum(1) / c[boots].sum(1) for s, c in lst], axis=0),
                            float(np.mean([s.sum() / c.sum() for s, c in lst])))
                st_d, st_p = draws("STGCN")
                for label in files:
                    b_d, b_p = draws(label)
                    row = {"dataset": ds, "horizon": hn, "subset": sub, "cells": cells[(h, sub)], "test_days": D,
                           "model": label, "seeds": len(files[label]), "MAE": round(b_p, 4)}
                    if label != "STGCN":
                        imp = 100 * (b_d - st_d) / b_d
                        row.update({"STGCN_impr_pct": round(100 * (b_p - st_p) / b_p, 2),
                                    "ci_low": round(float(np.percentile(imp, 2.5)), 2),
                                    "ci_high": round(float(np.percentile(imp, 97.5)), 2),
                                    "share_STGCN_better": round(float((imp > 0).mean()), 4)})
                    rows.append(row)
        print(ds, "done", flush=True)
    df = pd.DataFrame(rows)
    out = RESULTS / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "subset_mae.csv", index=False)
    wide = df.pivot_table(index=["dataset", "model"], columns=["subset", "horizon"], values="MAE", sort=False)
    md = ["# Peak-hour and congested-period MAE (Tables R1-R2 subsets, blueprint 19.1)", "",
          f"Generated by `src/training/subset_eval.py`. Peak = weekdays 07-10 and 16-19; congested = true speed < 0.6 x "
          f"free-flow (85th percentile of training speeds). Neural models: mean over all stored seeds. "
          f"{a.n_boot} day-block bootstrap resamples.", "",
          "## Cell counts", "", df.drop_duplicates(["dataset", "horizon", "subset"])[["dataset", "horizon", "subset", "cells", "test_days"]]
          .to_markdown(index=False), "", "## MAE (mph)", "", wide.round(3).to_markdown(), "",
          "## STGCN improvement over each baseline", "",
          df[df.model != "STGCN"].drop(columns=["cells", "test_days"]).to_markdown(index=False), ""]
    (out / "subset_mae.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
