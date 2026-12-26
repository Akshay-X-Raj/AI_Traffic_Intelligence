"""Post-hoc analysis of stored test predictions (no retraining), added after the external review (19 Nov 2026).

1. Block-bootstrap confidence intervals over TEST DAYS: whole calendar days (by target time) are resampled with
   replacement (2,000 resamples). For each resample the masked MAE of every model is recomputed (neural models:
   MAE per seed, then the mean over seeds, as in the tables) and so is the relative improvement of STGCN over each
   baseline. Reported: point estimate and 95 % percentile interval. This captures day-to-day variation, which the
   seed standard deviation does not.
2. Congestion-onset precision / recall (project-defined, not a standard metric):
   - free-flow speed of a sensor = 85th percentile of its observed TRAINING speeds; congested = speed < 0.6 x free-flow;
   - actual onset at target row r: observed and congested at r, observed and NOT congested at r-1, r-2, r-3;
   - recall@h: share of actual onsets for which the h-step forecast for r-1, r or r+1 is below the threshold;
   - predicted onset: a forecast below the threshold issued when the last observed input (at the anchor) was not
     congested; precision@h: share of predicted onsets whose target r-1, r or r+1 is actually congested.
Outputs: results/analysis/bootstrap_ci.csv, onset.csv, analysis.md.
Usage: python -m src.training.analysis [--n-boot 2000] [--seed 0]
numpy only — must not import torch (OpenMP conflict, see tests/run_tests.py).
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

from src import PROC, RESULTS

HZ = {3: "15min", 6: "30min", 12: "60min"}  # 60 min added 30 Nov 2026
FIXED = {"HA": "ha", "ARIMA(6,1,2)": "arima612", "Persistence": "persistence", "Ridge (12 lags + HA)": "ridge"}
NEURAL = {"LSTM (shared)": "lstm", "GRU (shared)": "gru", "STGCN": "stgcn"}
# X1 (Nov 2026): wider grid + per-sensor embedding; selection in results/selection/X1_rnn_wide_<ds>.json
WIDE = {"LSTM (shared, wide grid)": "lstm", "GRU (shared, wide grid)": "gru"}


def model_files(ds, seeds=None):
    e = "E1_metr_la" if ds == "metr_la" else "E2_pems_bay"
    sel = json.loads((RESULTS / "selection" / f"{e}.json").read_text())
    wide_f = RESULTS / "selection" / f"X1_rnn_wide_{ds}.json"
    wide = json.loads(wide_f.read_text()) if wide_f.exists() else {}
    out = {k: [v] for k, v in FIXED.items() if (RESULTS / "predictions" / ds / f"{v}.npz").exists()}
    todo = [(lab, sel[k]) for lab, k in NEURAL.items()] + [(lab, wide[k]) for lab, k in WIDE.items() if k in wide]
    for label, s in todo:
        base = s["selected"]["run"].rsplit("_s", 1)[0]
        # exact match: "<base>_s*" would also catch ablation / incident runs named "<base>_speed-..._s0"
        files = sorted((p for p in (RESULTS / "predictions" / ds).glob(f"{base}_s*.npz") if re.fullmatch(re.escape(base) + r"_s\d+", p.stem)),
                       key=lambda p: int(p.stem.rsplit("_s", 1)[1]))
        out[label] = [p.stem for p in files if seeds is None or int(p.stem.rsplit("_s", 1)[1]) in seeds]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="*", help="restrict neural models to these seeds (default: all stored)")
    ap.add_argument("--out", default="analysis", help="output folder name under results/")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    ci_rows, onset_rows = [], []
    for ds in ("metr_la", "pems_bay"):
        d = PROC / ds
        speed, mask = np.load(d / "speed.npy").astype(np.float32), np.load(d / "mask.npy")
        ts = pd.DatetimeIndex(np.load(d / "timestamps.npy"))
        tr_end = json.loads((d / "scaler.json").read_text())["fit_rows"][1]
        files = model_files(ds, set(a.seeds) if a.seeds else None)
        anchors = np.load(RESULTS / "predictions" / ds / f"{files['HA'][0]}.npz")["anchors"].astype(np.int64)
        n_seeds = {k: len(v) for k, v in files.items()}

        # free-flow and congestion threshold per sensor (training rows only)
        tr = np.where(mask[: tr_end + 1], speed[: tr_end + 1], np.nan)
        thr = 0.6 * np.nanpercentile(tr, 85, axis=0)                       # (N,)
        cong = (speed < thr) & mask                                         # (T, N)
        free = (speed >= thr) & mask

        per_day = {}                                                        # (label, h) -> list over seeds of (sum_abs[D], cnt[D])
        for label, names in files.items():
            for name in names:
                z = np.load(RESULTS / "predictions" / ds / f"{name}.npz")
                yh = z["y_hat"].astype(np.float32)
                assert np.array_equal(z["anchors"].astype(np.int64), anchors), f"{name}: anchors differ"
                for h in HZ:
                    r = anchors + h
                    y, m = speed[r], mask[r]
                    day = pd.factorize(ts[r].normalize())[0]
                    err = np.where(m, np.abs(yh[:, h - 1] - y), 0.0).sum(1)
                    cnt = m.sum(1)
                    D = day.max() + 1
                    per_day.setdefault((label, h), []).append((np.bincount(day, err, D), np.bincount(day, cnt, D)))
                    # onset metrics for this prediction file
                    ph = yh[:, h - 1] < thr                                  # predicted congested at target r
                    act = np.zeros_like(m)
                    k = np.arange(len(anchors))
                    ok = (r - 3) >= 0
                    act[ok] = cong[r[ok]] & free[r[ok] - 1] & free[r[ok] - 2] & free[r[ok] - 3]
                    near_pred = ph.copy(); near_pred[1:] |= ph[:-1]; near_pred[:-1] |= ph[1:]     # forecast for r-1, r, r+1
                    near_act = cong[r].copy(); near_act[1:] |= cong[r[:-1]]; near_act[:-1] |= cong[r[1:]]
                    issued_free = free[anchors]                              # last input observed & free-flowing
                    pred_onset = ph & issued_free
                    onset_rows.append({"dataset": ds, "model": label, "file": name, "horizon": HZ[h],
                                       "actual_onsets": int(act.sum()), "caught": int((act & near_pred).sum()),
                                       "predicted_onsets": int(pred_onset.sum()),
                                       "correct_predicted": int((pred_onset & near_act).sum())})

        D = next(iter(per_day.values()))[0][0].shape[0]
        boots = rng.integers(0, D, size=(a.n_boot, D))
        for h in HZ:
            def mae_draws(label):
                out = []
                for s, c in per_day[(label, h)]:
                    out.append(s[boots].sum(1) / c[boots].sum(1))
                return np.mean(out, axis=0), np.mean([s.sum() / c.sum() for s, c in per_day[(label, h)]])
            st_draw, st_pt = mae_draws("STGCN")
            for label in files:
                b_draw, b_pt = mae_draws(label)
                row = {"dataset": ds, "horizon": HZ[h], "model": label, "seeds": n_seeds[label], "test_days": D,
                       "MAE": round(float(b_pt), 4), "MAE_ci_low": round(float(np.percentile(b_draw, 2.5)), 4),
                       "MAE_ci_high": round(float(np.percentile(b_draw, 97.5)), 4)}
                if label != "STGCN":
                    imp = 100 * (b_draw - st_draw) / b_draw
                    row.update({"STGCN_improvement_pct": round(float(100 * (b_pt - st_pt) / b_pt), 2),
                                "impr_ci_low": round(float(np.percentile(imp, 2.5)), 2),
                                "impr_ci_high": round(float(np.percentile(imp, 97.5)), 2),
                                "share_resamples_STGCN_better": round(float((imp > 0).mean()), 4)})
                ci_rows.append(row)

    out = RESULTS / a.out
    out.mkdir(parents=True, exist_ok=True)
    ci = pd.DataFrame(ci_rows)
    ci.to_csv(out / "bootstrap_ci.csv", index=False)
    on = pd.DataFrame(onset_rows)
    on.to_csv(out / "onset_per_file.csv", index=False)
    g = on.groupby(["dataset", "model", "horizon"], sort=False)
    agg = pd.DataFrame({"seeds": g.size(), "actual_onsets": g.actual_onsets.first(),
                        "recall": g.apply(lambda x: (x.caught / x.actual_onsets).mean(), include_groups=False),
                        # precision is undefined (NaN) when a model never issues an onset (Persistence, by construction)
                        "precision": g.apply(lambda x: (x.correct_predicted / x.predicted_onsets.where(x.predicted_onsets > 0)).mean(), include_groups=False),
                        "predicted_onsets": g.predicted_onsets.mean()}).reset_index()
    agg["F1"] = 2 * agg.precision * agg.recall / (agg.precision + agg.recall)
    agg = agg.round({"recall": 3, "precision": 3, "F1": 3, "predicted_onsets": 0})
    agg.to_csv(out / "onset.csv", index=False)
    md = ["# Post-hoc analysis of stored test predictions", "",
          f"Generated by `src/training/analysis.py` ({a.n_boot} day-block bootstrap resamples, seed {a.seed}). "
          "Neural models: mean over the seeds listed. Onset metrics are project-defined (see module docstring).", "",
          "## Bootstrap 95 % intervals over test days", "", ci.to_markdown(index=False), "",
          "## Congestion-onset recall / precision (tolerance ±1 step)", "",
          "Persistence repeats the last observed speed, so a forecast issued in free flow is never below the threshold: "
          "it issues no predicted onsets and its precision is undefined (nan). Its recall comes only from the ±1-step tolerance.", "",
          agg.to_markdown(index=False), ""]
    (out / "analysis.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
