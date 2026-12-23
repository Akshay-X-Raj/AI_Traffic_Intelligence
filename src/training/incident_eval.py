"""E4/E5 evaluation (blueprint 19.1, 19.4; Table R5): STGCN vs STGCN + incident channels on PeMS-BAY test predictions.

Subsets (blueprint 19.1), each at step 3 (15 min) and step 6 (30 min), masked:
  all       every observed node-time target cell
  affected  target cells (r, n) where n is a primary sensor of an incident (within 1 km, same freeway, direction not
            contradicted) and start_bin <= r <= start_bin + 12 (within 60 minutes after the start bin). Start times only,
            so the subset itself uses no look-ahead information; it is the same for every model.
  peak      weekdays 07:00-10:00 and 16:00-19:00 (local time of the target)
Models: the E2 STGCN (selected configuration) and every E4/E5 variant, matched seeds (those present for all models).
Per model: MAE / RMSE per seed, mean and std over seeds; relative MAE improvement over E2 STGCN
(MAE_B - MAE_A) / MAE_B; and a day-block bootstrap (resampling whole test days, 2,000 resamples) of that improvement on
the mean-over-seeds MAE, with the share of resamples in which the variant is better.
Outputs: results/incident/incident_eval.csv, incident_bootstrap.csv, incident_eval.md.
    python -m src.training.incident_eval [--n-boot 2000]
numpy / pandas only - must not import torch (OpenMP conflict).
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

from src import PROC, RESULTS

DS = "pems_bay"
HZ = {3: "15min", 6: "30min"}
BASE = "stgcn_lr0.001_batch32_dropout0.0_K3_kt3_gateglu"
VARIANTS = {  # file suffix -> label (order = table order)
    "": "STGCN (E2, speed + time of day)",
    "_speed-tod-inc_flag": "E4 + incident flag only",
    "_speed-tod-inc_full": "E4 + all 9 incident channels",
    "_speed-tod-inc_structured": "E5 control: structured fields only (no text)",
    "_speed-tod-inc_shuffled": "E5 control: shuffled incident times",
    "_speed-tod-inc_lookahead": "E5 upper bound: look-ahead (recorded end time)",
}


def affected_mask(T: int, N: int) -> np.ndarray:
    inc = PROC / "incidents_bay_2017"
    tb = pd.read_parquet(inc / "incident_time_bins.parquet", columns=["ID", "start_bin"])
    mp = pd.read_parquet(inc / "incident_sensor_mapping.parquet")
    p = mp[mp.primary][["ID", "node_idx"]].merge(tb, on="ID")
    m = np.zeros((T, N), bool)
    for k in range(13):                               # start_bin .. start_bin + 12 (60 minutes)
        r = p.start_bin.to_numpy() + k
        ok = r < T
        m[r[ok], p.node_idx.to_numpy()[ok]] = True
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = PROC / DS
    speed, mask = np.load(d / "speed.npy").astype(np.float32), np.load(d / "mask.npy")
    ts = pd.DatetimeIndex(np.load(d / "timestamps.npy"))
    T, N = speed.shape
    aff = affected_mask(T, N)
    peak_row = (ts.dayofweek < 5) & (((ts.hour >= 7) & (ts.hour < 10)) | ((ts.hour >= 16) & (ts.hour < 19)))
    pdir = RESULTS / "predictions" / DS

    # exact stem match: a plain glob "<BASE>_s*" would also catch "<BASE>_speed-tod-inc_..._s0" and silently swap the baseline
    pat = {suf: re.compile(re.escape(BASE + suf) + r"_s(\d+)") for suf in VARIANTS}
    files = {lab: {int(m.group(1)): p for p in pdir.glob(f"{BASE}*.npz") if (m := pat[suf].fullmatch(p.stem))}
             for suf, lab in VARIANTS.items()}
    files = {k: v for k, v in files.items() if v}
    seeds = sorted(set.intersection(*[set(v) for v in files.values()]))
    assert seeds and "STGCN (E2, speed + time of day)" in files, f"no matched seeds: { {k: sorted(v) for k, v in files.items()} }"
    print("models:", {k: sorted(v) for k, v in files.items()}, "| matched seeds:", seeds)

    rows, per_day = [], {}
    anchors = None
    for lab, by_seed in files.items():
        for s in seeds:
            z = np.load(by_seed[s])
            an = z["anchors"].astype(np.int64)
            if anchors is None:
                anchors = an
            assert np.array_equal(an, anchors), f"{by_seed[s].name}: anchors differ"
            yh = z["y_hat"]
            for h, hn in HZ.items():
                r = anchors + h
                y, m = speed[r], mask[r]
                e = np.abs(yh[:, h - 1] - y)
                day = pd.factorize(ts[r].normalize())[0]
                subsets = {"all": m, "affected": m & aff[r], "peak": m & peak_row[r][:, None]}
                for sub, mm in subsets.items():
                    n = int(mm.sum())
                    rows.append({"model": lab, "seed": s, "horizon": hn, "subset": sub, "cells": n,
                                 "MAE": float(e[mm].mean()), "RMSE": float(np.sqrt((e[mm] ** 2).mean()))})
                    per_day.setdefault((lab, hn, sub), []).append(
                        (np.bincount(day, np.where(mm, e, 0).sum(1), day.max() + 1), np.bincount(day, mm.sum(1), day.max() + 1)))

    df = pd.DataFrame(rows)
    out = RESULTS / "incident"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "incident_eval_per_seed.csv", index=False)
    g = df.groupby(["model", "horizon", "subset"], sort=False)
    summ = g.agg(cells=("cells", "first"), MAE=("MAE", "mean"), MAE_std=("MAE", "std"), RMSE=("RMSE", "mean")).reset_index()
    base_lab = "STGCN (E2, speed + time of day)"
    ref = summ[summ.model == base_lab].set_index(["horizon", "subset"]).MAE
    summ["impr_vs_E2_pct"] = [100 * (ref[(h, s)] - m) / ref[(h, s)] for h, s, m in zip(summ.horizon, summ.subset, summ.MAE)]

    rng = np.random.default_rng(a.seed)
    D = next(iter(per_day.values()))[0][0].shape[0]
    boots = rng.integers(0, D, size=(a.n_boot, D))

    def draws(key):
        return np.mean([s[boots].sum(1) / c[boots].sum(1) for s, c in per_day[key]], axis=0)

    brows = []
    for lab in files:
        if lab == base_lab:
            continue
        for hn in HZ.values():
            for sub in ("all", "affected", "peak"):
                b, v = draws((base_lab, hn, sub)), draws((lab, hn, sub))
                imp = 100 * (b - v) / b
                brows.append({"model": lab, "horizon": hn, "subset": sub,
                              "impr_ci_low": round(float(np.percentile(imp, 2.5)), 2),
                              "impr_ci_high": round(float(np.percentile(imp, 97.5)), 2),
                              "share_resamples_better": round(float((imp > 0).mean()), 3)})
    bt = pd.DataFrame(brows, columns=["model", "horizon", "subset", "impr_ci_low", "impr_ci_high", "share_resamples_better"])
    summ = summ.merge(bt, on=["model", "horizon", "subset"], how="left")
    summ = summ.round({"MAE": 4, "MAE_std": 4, "RMSE": 4, "impr_vs_E2_pct": 2})
    summ.to_csv(out / "incident_eval.csv", index=False)

    n_aff = int((aff[anchors[:, None] + np.array(list(HZ))[None]] ).sum())
    md = ["# E4/E5: incident-aware STGCN on PeMS-BAY (Table R5)", "",
          f"Generated by `src/training/incident_eval.py`. Seeds {seeds} for every model (mean over seeds; std in MAE_std). "
          f"Improvement = (MAE_E2 - MAE_model) / MAE_E2 in %; 95 % interval from {a.n_boot} day-block bootstrap resamples "
          f"over {D} test days. Affected subset: targets at an incident's primary sensors within 60 min after its start bin "
          "(blueprint 19.1); same cells for every model.", ""]
    for sub in ("all", "affected", "peak"):
        t = summ[summ.subset == sub].drop(columns="subset")
        md += [f"## Subset: {sub}", "", t.to_markdown(index=False), ""]
    (out / "incident_eval.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print("affected test cells (both horizons, before the observation mask):", n_aff)


if __name__ == "__main__":
    main()
