"""E3 architecture ablation (METR-LA) and E6 weather ablation (PeMS-BAY), blueprint 19.4, from stored test predictions.

Each variant is the selected STGCN of E1 / E2 with ONE change; it is compared with the unchanged STGCN on matched seeds
(those present for every model, normally 0-2). Masked MAE / RMSE at step 3 (15 min) and step 6 (30 min) on:
  all     every observed target cell
  peak    weekdays 07:00-10:00 and 16:00-19:00 (blueprint 19.1)
  rainy   (E6 only) target cells whose sensor's weather cell has precipitation > 0 at the target step; dry = the rest;
          the counts are reported (blueprint 19.4: "rainy steps reported separately with their count")
Change = (MAE_full - MAE_variant) / MAE_full in % (positive = the variant is better, i.e. the removed part was not
needed); 95 % interval from 2,000 day-block bootstrap resamples of whole test days; share of resamples with change > 0.
Outputs: results/ablation/{E3,E6}_eval.csv, {E3,E6}_per_seed.csv, ablation_eval.md.
    python -m src.training.ablation_eval [--n-boot 2000] [--only E3|E6]
numpy / pandas only - must not import torch (OpenMP conflict).
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

from src import CHECKPOINTS, PROC, RESULTS

HZ = {3: "15min", 6: "30min"}
SETS = {
    "E3": ("metr_la", "STGCN (E1, full)", {
        "stgcn_lr0.0005_batch32_dropout0.0_K3_kt3_gateglu": "STGCN (E1, full)",
        "stgcn_lr0.0005_batch32_dropout0.0_K3_kt3_gateglu_noadj": "No graph (identity adjacency)",
        "stgcn_lr0.0005_batch32_dropout0.0_K3_kt1_gateglu": "Temporal kernel 1",
        "stgcn_lr0.0005_batch32_dropout0.0_K3_kt3_gategtu": "tanh x sigmoid gate",
        "stgcn_lr0.0005_batch32_dropout0.0_K2_kt3_gateglu": "Chebyshev K = 2",
        "stgcn_lr0.0005_batch32_dropout0.0_K3_kt3_gateglu_speed": "No time-of-day input",
    }),
    "E6": ("pems_bay", "STGCN (E2, no weather)", {
        "stgcn_lr0.001_batch32_dropout0.0_K3_kt3_gateglu": "STGCN (E2, no weather)",
        "stgcn_lr0.001_batch32_dropout0.0_K3_kt3_gateglu_speed-tod-weather": "STGCN + weather (3 channels)",
    }),
}


def evaluate(exp: str, n_boot: int, seed: int):
    ds, base_lab, prefixes = SETS[exp]
    d = PROC / ds
    speed, mask = np.load(d / "speed.npy").astype(np.float32), np.load(d / "mask.npy")
    ts = pd.DatetimeIndex(np.load(d / "timestamps.npy"))
    peak_row = (ts.dayofweek < 5) & (((ts.hour >= 7) & (ts.hour < 10)) | ((ts.hour >= 16) & (ts.hour < 19)))
    rain = None
    if exp == "E6":
        order = json.loads((PROC / "weather" / "weather_summary.json").read_text())["channel_order"]
        rain = np.load(PROC / "weather" / "weather_5min.npy", mmap_mode="r")[..., order.index("precipitation")] > 0
    pdir = RESULTS / "predictions" / ds
    files = {}
    for pre, lab in prefixes.items():
        pat = re.compile(re.escape(pre) + r"_s(\d+)")
        files[lab] = {int(m.group(1)): p for p in pdir.glob(f"{pre}_s*.npz") if (m := pat.fullmatch(p.stem))}
    present = {k: v for k, v in files.items() if v}
    seeds = sorted(set.intersection(*[set(v) for k, v in present.items() if k != base_lab]) & set(present[base_lab])) \
        if len(present) > 1 else []
    missing = [k for k, v in files.items() if not v]
    print(f"{exp}: seeds per model {{{', '.join(f'{k}: {sorted(v)}' for k, v in files.items())}}}; matched {seeds}")
    if not seeds:
        return None, None, missing
    params = {}
    for pre, lab in prefixes.items():
        dj = CHECKPOINTS / ds / f"{pre}_s{seeds[0]}" / "done.json"
        if dj.exists():
            params[lab] = json.loads(dj.read_text())["params"]

    rows, per_day, anchors = [], {}, None
    for lab, by_seed in present.items():
        for s in seeds:
            z = np.load(by_seed[s])
            an = z["anchors"].astype(np.int64)
            anchors = an if anchors is None else anchors
            assert np.array_equal(an, anchors), f"{by_seed[s].name}: anchors differ"
            yh = z["y_hat"]
            for h, hn in HZ.items():
                r = anchors + h
                m = mask[r]
                e = np.abs(yh[:, h - 1] - speed[r])
                day = pd.factorize(ts[r].normalize())[0]
                subs = {"all": m, "peak": m & peak_row[r][:, None]}
                if rain is not None:
                    rr = rain[r]
                    subs.update({"rainy": m & rr, "dry": m & ~rr})
                for sub, mm in subs.items():
                    rows.append({"model": lab, "seed": s, "horizon": hn, "subset": sub, "cells": int(mm.sum()),
                                 "MAE": float(e[mm].mean()), "RMSE": float(np.sqrt((e[mm] ** 2).mean()))})
                    D = day.max() + 1
                    per_day.setdefault((lab, hn, sub), []).append(
                        (np.bincount(day, np.where(mm, e, 0).sum(1), D), np.bincount(day, mm.sum(1), D)))
    df = pd.DataFrame(rows)
    g = df.groupby(["model", "horizon", "subset"], sort=False)
    summ = g.agg(cells=("cells", "first"), MAE=("MAE", "mean"), MAE_std=("MAE", "std"), RMSE=("RMSE", "mean")).reset_index()
    summ.insert(1, "params", summ.model.map(params))
    ref = summ[summ.model == base_lab].set_index(["horizon", "subset"]).MAE
    summ["change_pct"] = [100 * (ref[(h, s)] - v) / ref[(h, s)] for h, s, v in zip(summ.horizon, summ.subset, summ.MAE)]
    rng = np.random.default_rng(seed)
    D = next(iter(per_day.values()))[0][0].shape[0]
    boots = rng.integers(0, D, size=(n_boot, D))
    draw = lambda k: np.mean([s_[boots].sum(1) / c_[boots].sum(1) for s_, c_ in per_day[k]], axis=0)
    ci = []
    for lab in present:
        if lab == base_lab:
            continue
        for hn in HZ.values():
            for sub in summ.subset.unique():
                b, v = draw((base_lab, hn, sub)), draw((lab, hn, sub))
                imp = 100 * (b - v) / b
                ci.append({"model": lab, "horizon": hn, "subset": sub, "ci_low": round(float(np.percentile(imp, 2.5)), 2),
                           "ci_high": round(float(np.percentile(imp, 97.5)), 2), "share_better": round(float((imp > 0).mean()), 3)})
    ci = pd.DataFrame(ci, columns=["model", "horizon", "subset", "ci_low", "ci_high", "share_better"])
    summ = summ.merge(ci, on=["model", "horizon", "subset"], how="left").round({"MAE": 4, "MAE_std": 4, "RMSE": 4, "change_pct": 2})
    out = RESULTS / "ablation"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{exp}_per_seed.csv", index=False)
    summ.to_csv(out / f"{exp}_eval.csv", index=False)
    return summ, (seeds, D), missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", choices=list(SETS))
    a = ap.parse_args()
    md = ["# Ablations E3 (METR-LA architecture) and E6 (PeMS-BAY weather)", "",
          f"Generated by `src/training/ablation_eval.py`. Change = (MAE_full - MAE_variant) / MAE_full in %, positive = "
          f"variant better; 95 % interval from {a.n_boot} day-block bootstrap resamples; neural rows are means over the matched seeds.", ""]
    for exp in ([a.only] if a.only else SETS):
        summ, info, missing = evaluate(exp, a.n_boot, a.seed)
        md += [f"## {exp} ({SETS[exp][0]})", ""]
        if summ is None:
            md += ["No variant predictions yet.", ""]
            continue
        md += [f"Seeds {info[0]}, {info[1]} test days." + (f" Not yet available: {', '.join(missing)}." if missing else ""), ""]
        for sub in summ.subset.unique():
            md += [f"### Subset: {sub}", "", summ[summ.subset == sub].drop(columns="subset").to_markdown(index=False), ""]
    (RESULTS / "ablation").mkdir(parents=True, exist_ok=True)
    (RESULTS / "ablation" / "ablation_eval.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
