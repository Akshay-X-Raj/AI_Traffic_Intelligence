"""Build result Tables R1-R3 (blueprint 19.7) from results/forecasting_results.csv (project rows only) plus the
separately labelled published rows (lineage A: DCRNN Table 1, Graph WaveNet Table 2, DGCRN Table 3).
Writes results/tables/R1_metr_la.csv, R2_pems_bay.csv, R3_h1.csv and results/tables/tables.md.
Usage: python -m src.training.make_tables
"""
from __future__ import annotations

import pandas as pd

from src import RESULTS

# Published MAE / RMSE / MAPE(%) at 15, 30 and 60 min, lineage A, as collected in the blueprint (Section 5.3).
# All 12 60-min rows verified exact against DCRNN Table 1, Graph WaveNet Table 2 and DGCRN Table 3 (19 Dec 2026).
PUBLISHED = {
    "metr_la": {
        "HA (DCRNN T1)": {"15min": (4.16, 7.80, 13.0), "30min": (4.16, 7.80, 13.0), "60min": (4.16, 7.80, 13.0)},
        "ARIMA_Kal (DCRNN T1)": {"15min": (3.99, 8.21, 9.6), "30min": (5.15, 10.45, 12.7), "60min": (6.90, 13.23, 17.4)},
        "FC-LSTM (DCRNN T1)": {"15min": (3.44, 6.30, 9.6), "30min": (3.77, 7.23, 10.9), "60min": (4.37, 8.69, 13.2)},
        "STGCN (Graph WaveNet T2)": {"15min": (2.88, 5.74, 7.62), "30min": (3.47, 7.24, 9.57), "60min": (4.59, 9.40, 12.70)},
        "DCRNN (DCRNN T1)": {"15min": (2.77, 5.38, 7.3), "30min": (3.15, 6.45, 8.8), "60min": (3.60, 7.59, 10.5)},
        "DGCRN (DGCRN T3)": {"15min": (2.62, 5.01, 6.63), "30min": (2.99, 6.05, 8.02), "60min": (3.44, 7.19, 9.73)},
    },
    "pems_bay": {
        "HA (DCRNN T1)": {"15min": (2.88, 5.59, 6.8), "30min": (2.88, 5.59, 6.8), "60min": (2.88, 5.59, 6.8)},
        "ARIMA_Kal (DCRNN T1)": {"15min": (1.62, 3.30, 3.5), "30min": (2.33, 4.76, 5.4), "60min": (3.38, 6.50, 8.3)},
        "FC-LSTM (DCRNN T1)": {"15min": (2.05, 4.19, 4.8), "30min": (2.20, 4.55, 5.2), "60min": (2.37, 4.96, 5.7)},
        "STGCN (Graph WaveNet T2)": {"15min": (1.36, 2.96, 2.90), "30min": (1.81, 4.27, 4.17), "60min": (2.49, 5.69, 5.79)},
        "DCRNN (DCRNN T1)": {"15min": (1.38, 2.95, 2.9), "30min": (1.74, 3.97, 3.9), "60min": (2.07, 4.74, 4.9)},
        "DGCRN (DGCRN T3)": {"15min": (1.28, 2.69, 2.66), "30min": (1.59, 3.63, 3.55), "60min": (1.89, 4.42, 4.43)},
    },
}
HORIZONS = ("15min", "30min", "60min")  # 60 min added 27 Nov 2026 (long-horizon gap is largest)
ORDER = ["HA", "Persistence", "ARIMA(6,1,2)", "ARIMA(3,0,1)", "Ridge (12 lags + HA)", "LSTM (shared)", "GRU (shared)",
         "LSTM (shared, wide grid)", "GRU (shared, wide grid)", "STGCN", "STGCN + day of week"]
MODERN_ORDER = ["STID", "Graph WaveNet", "PatchSTG", "STAEformer", "STAEformer-FiLM",
                "STAEformer-FiLM (DeBERTa+NER)", "STAEformer-FiLM (flag)", "STAEformer-FiLM (shuffled)",
                "Chronos-Bolt (12w)", "Chronos-Bolt (288w)", "Chronos-Bolt"]
MODEL_INPUTS = {
    "HA": "tow",
    "Persistence": "speed",
    "ARIMA(6,1,2)": "speed",
    "ARIMA(3,0,1)": "speed",
    "Ridge (12 lags + HA)": "speed+tow",
    "LSTM (shared)": "speed+tod",
    "GRU (shared)": "speed+tod",
    "LSTM (shared, wide grid)": "speed+tod",
    "GRU (shared, wide grid)": "speed+tod",
    "STGCN": "speed+tod",
    "STGCN + day of week": "speed+tod+dow",
    "STID": "speed+tod+dow",
    "Graph WaveNet": "speed+tod+dow",
    "PatchSTG": "speed+tod+dow",
    "STAEformer": "speed+tod+dow",
    "STAEformer-FiLM": "speed+tod+dow+inc",
    "STAEformer-FiLM (DeBERTa+NER)": "speed+tod+dow+inc",
    "STAEformer-FiLM (flag)": "speed+tod+dow+inc",
    "STAEformer-FiLM (shuffled)": "speed+tod+dow+inc",
    "Chronos-Bolt (12w)": "speed (zero-shot, 1h)",
    "Chronos-Bolt (288w)": "speed (zero-shot, 24h)",
    "Chronos-Bolt": "speed (zero-shot)",
}
# "wide grid" = X1 (Nov 2026): wider lr / hidden grid plus a 16-d per-sensor embedding; the strongest RNN baselines


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df.horizon.isin(HORIZONS)]
    df = df.sort_values("run_utc").drop_duplicates(["dataset", "model", "seed", "horizon"], keep="last")
    g = df.groupby(["dataset", "model", "horizon"])
    out = g[["MAE", "RMSE", "MAPE", "R2"]].agg(["mean", "std", "count"])
    return out


def fmt(mean, std, n, d=3):
    return f"{mean:.{d}f}" if n <= 1 or pd.isna(std) else f"{mean:.{d}f} ± {std:.{d}f}"


def main() -> None:
    df = pd.read_csv(RESULTS / "forecasting_results.csv")
    df = df[df.split == "test"]
    s = summarise(df)
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    md = []
    for tid, ds, title in (("R1", "metr_la", "METR-LA"), ("R2", "pems_bay", "PeMS-BAY")):
        rows = []
        for model in ORDER + [m for m in MODERN_ORDER if any((ds, m, hz) in s.index for hz in HORIZONS)]:
            for hz in HORIZONS:
                if (ds, model, hz) not in s.index:
                    rows.append({"Model": model, "Inputs": MODEL_INPUTS.get(model, ""), "Horizon": hz, "MAE": "pending", "RMSE": "", "MAPE (%)": "", "R²": "", "Seeds": 0})
                    continue
                r = s.loc[(ds, model, hz)]
                n = int(r[("MAE", "count")])
                rows.append({"Model": model, "Inputs": MODEL_INPUTS.get(model, ""), "Horizon": hz, **{lab: fmt(r[(k, "mean")], r[(k, "std")], n, 2 if k == "MAPE" else 3)
                             for k, lab in (("MAE", "MAE"), ("RMSE", "RMSE"), ("MAPE", "MAPE (%)"), ("R2", "R²"))}, "Seeds": n})
        t = pd.DataFrame(rows)
        t.to_csv(RESULTS / "tables" / f"{tid}_{ds}.csv", index=False)
        pub = pd.DataFrame([{"Model (published, lineage A)": m, "Horizon": hz, "MAE": v[0], "RMSE": v[1], "MAPE (%)": v[2]}
                            for m, d in PUBLISHED[ds].items() for hz, v in d.items()])
        md += [f"### Table {tid} — {title} (project results, test split)", "",
               "All metric columns are means over seeds; ± is the standard deviation over seeds (neural models only). "
               "Compare Phase 2A `speed+tod+dow` models against `STGCN + day of week` (same 9 input channels; 3 seeds) "
               "as well as 2-channel `STGCN` (`speed+tod`, 10 seeds).", "",
               t.to_markdown(index=False), "",
               f"Published reference rows for {title} (not comparable row-by-row; different heads, losses and baselines):", "",
               pub.to_markdown(index=False), ""]
    h1 = []
    for ds, title in (("metr_la", "METR-LA"), ("pems_bay", "PeMS-BAY")):
        for hz in HORIZONS:
            if (ds, "STGCN", hz) not in s.index:
                continue
            a = s.loc[(ds, "STGCN", hz)][("MAE", "mean")]
            row = {"Dataset": title, "Horizon": hz}
            for b in ("HA", "Persistence", "ARIMA(6,1,2)", "Ridge (12 lags + HA)", "LSTM (shared)", "GRU (shared)",
                      "LSTM (shared, wide grid)", "GRU (shared, wide grid)"):
                if (ds, b, hz) in s.index:
                    mb = s.loc[(ds, b, hz)][("MAE", "mean")]
                    row[f"vs {b}"] = f"{100 * (mb - a) / mb:.1f}"
            h1.append(row)
    if h1:
        t = pd.DataFrame(h1)
        t.to_csv(RESULTS / "tables" / "R3_h1.csv", index=False)
        md += ["### Table R3 — relative MAE improvement of STGCN (%), (MAE_B - MAE_STGCN) / MAE_B", "", t.to_markdown(index=False), ""]
    (RESULTS / "tables" / "tables.md").write_text("\n".join(md), encoding="utf-8")
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    print("\n".join(md))


if __name__ == "__main__":
    main()
