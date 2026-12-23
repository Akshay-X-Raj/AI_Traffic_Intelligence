"""Does the incident report arrive before the speed drop? (H2 follow-up, improvement work 27 Nov 2026; PeMS-BAY only)

E4/E5 found no gain from incident channels. Text can only help a forecaster if the report is known before the speed
drop is visible in the sensor inputs. This script measures that timing and then evaluates the models exactly where
text could help.

Part 1, timing (data only, every incident with a primary sensor; all splits, no model involved):
  For each incident and each primary sensor, the speed drop is the first 5-min bin within +-2 h of the report bin
  (start_bin) where the observed speed is below 0.7 x the historical average for that sensor and time of week
  (training rows), for 2 consecutive bins. Per incident the earliest drop over its primary sensors is used.
  Categories: no drop within +-2 h | already low at -2 h | drop before or at the report | drop after the report.
  lead = drop bin - report bin (positive: the report came first).
  Placebo: the same sensors, the same time of week one week earlier and one week later (dropped if any incident is
  active at those sensors in that window). If incidents caused visible drops, real windows should show far more drops
  near the report time than placebo windows.
Part 2, forecasts (test incidents with lead >= 1 bin, seeds matched across models, as in incident_eval):
  Cells: the dropping sensor, forecasts issued after the report but before the drop (anchor in [report, drop - 1]),
  targets at 15 / 30 / 60 min. MAE of plain STGCN vs the E4/E5 incident variants; the change, with a 95 % interval
  from 2,000 bootstrap resamples of incidents.
Part 3, clearance (all splits): for incidents with a drop within +-30 min of the report (plausibly caused by it),
  recovery = first bin after the drop where the observed speed is back to >= 0.85 x historical average for 3
  consecutive bins (searched up to 4 h). Compared with the recorded End_Time bin: difference, rank correlation of the
  two durations, and how often speed falls again within 30 min of recovery (a clearance rule would have been early).
Outputs: results/incident/timing_incidents.csv, clearance.csv, timing.md.
    python -m src.training.incident_timing
numpy / pandas only - must not import torch.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from src import PROC, RESULTS
from src.models.historical_average import HistoricalAverage
from src.training.incident_eval import BASE, VARIANTS

W = 24            # +-2 h search window (5-min bins)
RATIO = 0.7       # drop: speed < RATIO x historical average
WEEK = 7 * 288
HZ = {3: "15min", 6: "30min", 12: "60min"}
OUT = RESULTS / "incident"


def first_drop(speed, mask, ha, s, nodes, T):
    """Earliest drop bin relative to s over the given sensors -> (category, lead or nan, node)."""
    lo, hi = s - W, s + W
    if lo < 0 or hi >= T:
        return "outside data", np.nan, -1
    best, node, start_low = None, -1, False
    for n in nodes:
        low = (speed[lo:hi + 1, n] < RATIO * ha[lo:hi + 1, n]) & mask[lo:hi + 1, n]
        idx = np.flatnonzero(low[:-1] & low[1:])
        if len(idx) == 0:
            continue
        if idx[0] == 0:
            start_low = True
            continue
        if best is None or idx[0] < best:
            best, node = idx[0], n
    if best is None:
        return ("already low at -2 h" if start_low else "no drop within 2 h"), np.nan, -1
    lead = lo + best - s
    return ("drop after report" if lead > 0 else "drop before or at report"), float(lead), node


def clearance(df, tb, speed, mask, ha, T) -> list:
    REC, RUN, MAXB = 0.85, 3, 48
    ev = df[(df.kind == "incident") & df.category.str.startswith("drop") & (df.lead_bins.abs() <= 6)].merge(
        tb[["ID", "recorded_end_bin"]], on="ID")
    rows = []
    for e in ev.itertuples():
        n, drop = e.drop_node, e.start_bin + int(e.lead_bins)
        hi = min(drop + MAXB, T - 1)
        ok = (speed[drop:hi + 1, n] >= REC * ha[drop:hi + 1, n]) & mask[drop:hi + 1, n]
        run = np.convolve(ok, np.ones(RUN, int), "valid") == RUN
        idx = np.flatnonzero(run)
        rec = drop + int(idx[0]) if len(idx) else -1
        relapse = False
        if rec >= 0:
            w = slice(rec + RUN, min(rec + RUN + 6, T))
            low = (speed[w, n] < RATIO * ha[w, n]) & mask[w, n]
            relapse = bool((low[:-1] & low[1:]).any())
        rows.append({"ID": e.ID, "split": e.split, "report_bin": e.start_bin, "drop_bin": drop, "recovery_bin": rec,
                     "recorded_end_bin": e.recorded_end_bin, "relapse_30min": relapse})
    src = pd.read_parquet(PROC / "incidents_bay_2017" / "incidents_bay_2017.parquet", columns=["ID", "Source", "start_local", "end_local"])
    src["recorded_min"] = (src.end_local - src.start_local).dt.total_seconds() / 60
    c = pd.DataFrame(rows).merge(src[["ID", "Source"]], on="ID", how="left")
    c.to_csv(OUT / "clearance.csv", index=False)
    r = c[c.recovery_bin >= 0]
    diff = (r.recovery_bin - r.recorded_end_bin) * 5
    dur_speed, dur_rec = (r.recovery_bin - r.report_bin) * 5, (r.recorded_end_bin - r.report_bin) * 5
    rho = pd.Series(dur_speed.to_numpy()).corr(pd.Series(dur_rec.to_numpy()), method="spearman")
    t = src[src.ID.isin(df.ID)]
    rec_tab = t.groupby("Source").recorded_min.agg(n="size", median="median",
                                                   at_360=lambda x: 100 * ((x - 360).abs() < 1).mean(),
                                                   at_25_35=lambda x: 100 * x.between(25, 35).mean()).round(1)
    by_src = r.assign(speed_min=dur_speed).groupby("Source").speed_min.agg(n="size", median="median").round(0)
    return ["## Part 3: clearance, speed recovery vs recorded End_Time", "",
            "Recorded duration (End_Time - Start_Time) by data source, all incidents with a primary sensor: it is a "
            "fixed default, not an observed clearance time.", "",
            rec_tab.rename(columns={"median": "median min", "at_360": "% exactly 360 min",
                                    "at_25_35": "% 25-35 min"}).to_markdown(), "",
            "Duration from report to speed recovery, by source (incidents with a linked drop that recovered):", "",
            by_src.rename(columns={"median": "median min"}).to_markdown(), "",
            f"Incidents with a drop within +-30 min of the report: {len(c)}; speed recovered (>= 0.85 x historical "
            f"average for 15 min) within 4 h of the drop: {len(r)} ({100 * len(r) / max(len(c), 1):.1f} %).", "",
            f"- recovery minus recorded end: median {diff.median():.0f} min, quartiles {diff.quantile(.25):.0f} / "
            f"{diff.quantile(.75):.0f} min; recovery before the recorded end in {100 * (diff < 0).mean():.1f} % of incidents",
            f"- duration from report, median: by speed recovery {dur_speed.median():.0f} min, by recorded End_Time "
            f"{dur_rec.median():.0f} min; Spearman rank correlation {rho:.2f}",
            f"- speed fell again within 30 min after recovery: {100 * r.relapse_30min.mean():.1f} %", ""]


def main() -> None:
    d = PROC / "pems_bay"
    speed, mask, ts = np.load(d / "speed.npy").astype(np.float32), np.load(d / "mask.npy"), np.load(d / "timestamps.npy")
    T, N = speed.shape
    tr_end = json.loads((d / "scaler.json").read_text())["fit_rows"][1]
    ha = HistoricalAverage().fit(speed, mask, ts, tr_end + 1).predict(ts)
    inc = PROC / "incidents_bay_2017"
    tb = pd.read_parquet(inc / "incident_time_bins.parquet")
    mp = pd.read_parquet(inc / "incident_sensor_mapping.parquet")
    prim = mp[mp.primary].groupby("ID").node_idx.apply(list)
    tb = tb[tb.ID.isin(prim.index)]
    active = np.zeros((T, N), bool)  # any incident active (start .. recorded end) at a primary sensor, for the placebo
    for r in tb.itertuples():
        active[r.start_bin: max(r.recorded_end_bin, r.start_bin + 1), prim[r.ID]] = True

    rows = []
    for r in tb.itertuples():
        cat, lead, node = first_drop(speed, mask, ha, r.start_bin, prim[r.ID], T)
        rows.append({"ID": r.ID, "split": r.split, "start_bin": r.start_bin, "kind": "incident", "category": cat,
                     "lead_bins": lead, "drop_node": node, "n_primary": len(prim[r.ID])})
        for off in (-WEEK, WEEK):
            s = r.start_bin + off
            if s - W < 0 or s + W >= T or active[s - W: s + W + 1, prim[r.ID]].any():
                continue
            cat, lead, node = first_drop(speed, mask, ha, s, prim[r.ID], T)
            rows.append({"ID": r.ID, "split": r.split, "start_bin": s, "kind": "placebo", "category": cat,
                         "lead_bins": lead, "drop_node": node, "n_primary": len(prim[r.ID])})
    df = pd.DataFrame(rows)
    df = df[df.category != "outside data"]
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "timing_incidents.csv", index=False)

    md = ["# Incident report vs speed drop (H2 follow-up, PeMS-BAY)", "",
          f"Generated by `src/training/incident_timing.py`. Drop = observed speed < {RATIO} x historical average for 2 "
          "consecutive 5-min bins at a primary sensor, searched within +-2 h of the report; lead = drop - report "
          "(positive: the report came first). Placebo = same sensors and time of week, one week earlier/later, no "
          "incident active.", "", "## Part 1: timing (all incidents with a primary sensor)", ""]
    cats = ["no drop within 2 h", "already low at -2 h", "drop before or at report", "drop after report"]
    tab = pd.crosstab(df.kind, df.category).reindex(columns=cats, fill_value=0)
    share = (100 * tab.div(tab.sum(axis=1), axis=0)).round(1)
    md += ["| | n | " + " | ".join(cats) + " |", "|" + "---|" * (2 + len(cats))]
    for k in tab.index:
        md.append(f"| {k} | {int(tab.loc[k].sum())} | " + " | ".join(f"{tab.loc[k, c]} ({share.loc[k, c]} %)" for c in cats) + " |")
    md.append("")
    for k in ("incident", "placebo"):
        x = df[(df.kind == k) & df.lead_bins.notna()].lead_bins * 5
        near = ((x >= -30) & (x <= 30)).mean() * 100
        md.append(f"- {k}: drops found {len(x)}, median lead {x.median():.0f} min, share of drops within +-30 min of "
                  f"the reference time {near:.1f} %")
    x = df[(df.kind == "incident") & (df.category == "drop after report")].lead_bins * 5
    md += [f"- incidents whose report precedes the drop: {len(x)} ({100 * len(x) / (df.kind == 'incident').sum():.1f} % of "
           f"incidents); lead median {x.median():.0f} min, quartiles {x.quantile(.25):.0f} / {x.quantile(.75):.0f} min", ""]
    hist = pd.crosstab(df.kind, pd.cut(df.lead_bins * 5, [-125, -60, -30, -10, 0, 10, 30, 60, 125]), normalize="index") * 100
    md += ["Distribution of drop time relative to the reference time (% of drops found):", "",
           hist.round(1).to_markdown(), ""]

    # ---- part 2: forecasts in the report-before-drop window, test incidents ----
    ev = df[(df.kind == "incident") & (df.split == "test") & (df.category == "drop after report")]
    pdir = RESULTS / "predictions" / "pems_bay"
    pat = {suf: re.compile(re.escape(BASE + suf) + r"_s(\d+)") for suf in VARIANTS}
    files = {lab: {int(m.group(1)): p for p in pdir.glob(f"{BASE}*.npz") if (m := pat[suf].fullmatch(p.stem))}
             for suf, lab in VARIANTS.items()}
    files = {k: v for k, v in files.items() if v}
    seeds = sorted(set.intersection(*[set(v) for v in files.values()]))
    base_lab = next(iter(VARIANTS.values()))
    first_anchor = int(np.load(d / "anchors_test.npy")[0])
    # per incident, per horizon: list of (anchor index, node) cells observed
    cells = {h: [] for h in HZ}
    for e in ev.itertuples():
        for a in range(e.start_bin, e.start_bin + int(e.lead_bins)):
            for h in HZ:
                if a + h < T and mask[a + h, e.drop_node] and a >= first_anchor:
                    cells[h].append((e.ID, a - first_anchor, a + h, e.drop_node))
    err = {}  # (label, h) -> per-cell abs error, mean over seeds
    for lab, by_seed in files.items():
        for h in HZ:
            c = np.array([x[1:] for x in cells[h]], dtype=np.int64).reshape(-1, 3)
            acc = np.zeros(len(c))
            for s in seeds:
                yh = np.load(by_seed[s], mmap_mode=None)["y_hat"]
                acc += np.abs(yh[c[:, 0], h - 1, c[:, 2]].astype(np.float32) - speed[c[:, 1], c[:, 2]])
            err[(lab, h)] = acc / len(seeds)
    rng = np.random.default_rng(0)
    md += ["## Part 2: forecasts issued after the report and before the drop (test incidents)", "",
           f"{len(ev)} test incidents; seeds {seeds} (mean over seeds); cells = forecasts at the dropping sensor with "
           "anchor in [report, drop - 1]. Change = (MAE STGCN - MAE variant) / MAE STGCN, positive = variant better; "
           "95 % interval from 2,000 bootstrap resamples of incidents.", "",
           "| model | " + " | ".join(f"{h} MAE | {h} change % [95 % CI]" for h in HZ.values()) + " |", "|" + "---|" * (1 + 2 * len(HZ))]
    ids = {h: np.array([x[0] for x in cells[h]]) for h in HZ}
    for lab in files:
        out = []
        for h in HZ:
            e_b, e_v = err[(base_lab, h)], err[(lab, h)]
            if lab == base_lab:
                out += [f"{e_b.mean():.3f}", "-"]
                continue
            u, inv = np.unique(ids[h], return_inverse=True)
            sb, sv, cnt = (np.bincount(inv, w, len(u)) for w in (e_b, e_v, np.ones(len(inv))))
            boot = []
            for _ in range(2000):
                k = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))
                boot.append(100 * (1 - (k @ sv) / (k @ sb)))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            out += [f"{e_v.mean():.3f}", f"{100 * (1 - e_v.mean() / e_b.mean()):+.1f} [{lo:+.1f}, {hi:+.1f}]"]
        md.append(f"| {lab} | " + " | ".join(out) + " |")
    md += ["", f"Cells per horizon: " + ", ".join(f"{HZ[h]} {len(cells[h])}" for h in HZ), ""]
    md += clearance(df, tb, speed, mask, ha, T)
    (OUT / "timing.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
