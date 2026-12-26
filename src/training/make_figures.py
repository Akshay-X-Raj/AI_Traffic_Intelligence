"""Report figures from the stored test predictions (no model is re-run).

  results/figures/mae_by_horizon.png      masked MAE at every step 1..12 (5..60 min), both datasets
  results/figures/actual_vs_pred_<ds>.png true speed vs 15-min forecasts of every model for one sensor, one test day
Neural models: mean over all seeds of the selected configuration that have stored predictions. Usage: python -m src.training.make_figures
"""
from __future__ import annotations

import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import PROC, RESULTS

COLORS = {"HA": "#9aa5b8", "ARIMA(6,1,2)": "#b3261e", "ARIMA(3,0,1)": "#e08a7e", "LSTM (shared)": "#c77700",
          "GRU (shared)": "#e6b04a", "LSTM (shared, wide grid)": "#2e7d32", "GRU (shared, wide grid)": "#8bc34a",
          "STGCN": "#1f4e96"}


def runs(ds: str) -> dict[str, list]:
    sel = json.loads((RESULTS / "selection" / f"{'E1_metr_la' if ds == 'metr_la' else 'E2_pems_bay'}.json").read_text())
    out = {"HA": ["ha"], "ARIMA(6,1,2)": ["arima612"], "ARIMA(3,0,1)": ["arima301"]}
    for key, label in (("lstm", "LSTM (shared)"), ("gru", "GRU (shared)"), ("stgcn", "STGCN")):
        base = sel[key]["selected"]["run"].rsplit("_s", 1)[0]  # strip "_s<seed>"
        # every seed that has a stored test prediction (3 seeds originally, 10 after the extension)
        # exact match: "<base>_s*" would also catch ablation / incident runs named "<base>_speed-..._s0"
        files = sorted((p for p in (RESULTS / "predictions" / ds).glob(f"{base}_s*.npz") if re.fullmatch(re.escape(base) + r"_s\d+", p.stem)),
                       key=lambda p: int(p.stem.rsplit("_s", 1)[1]))
        out[label] = [p.stem for p in files]
    # X1 (Nov 2026): RNNs with a per-sensor embedding and a wider grid (results/selection/X1_rnn_wide_<ds>.json)
    wf = RESULTS / "selection" / f"X1_rnn_wide_{ds}.json"
    if wf.exists():
        wide = json.loads(wf.read_text())
        for key, label in (("lstm", "LSTM (shared, wide grid)"), ("gru", "GRU (shared, wide grid)")):
            base = wide[key]["selected"]["run"].rsplit("_s", 1)[0]
            files = sorted((p for p in (RESULTS / "predictions" / ds).glob(f"{base}_s*.npz") if re.fullmatch(re.escape(base) + r"_s\d+", p.stem)),
                           key=lambda p: int(p.stem.rsplit("_s", 1)[1]))
            if files:
                out[label] = [p.stem for p in files]
    out["STGCN"] = out.pop("STGCN")  # draw STGCN last (on top)
    return out


def load(ds: str, name: str):
    z = np.load(RESULTS / "predictions" / ds / f"{name}.npz")
    return z["y_hat"].astype(np.float32), z["anchors"]


def main() -> None:
    fig_dir = RESULTS / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    curves = {}
    for ax, ds, title in zip(axes, ("metr_la", "pems_bay"), ("METR-LA", "PeMS-BAY")):
        speed = np.load(PROC / ds / "speed.npy")
        curves[ds] = {}
        for label, names in runs(ds).items():
            maes = []
            for n in names:
                yh, a = load(ds, n)
                Y = speed[a[:, None] + np.arange(1, 13)]
                M = Y > 0
                maes.append([np.abs(yh[:, h] - Y[:, h])[M[:, h]].mean() for h in range(12)])
            m = np.mean(maes, axis=0)
            curves[ds][label] = m
            ax.plot(np.arange(5, 65, 5), m, marker="o", ms=3, lw=1.6, color=COLORS[label], ls="--" if "wide" in label else "-",
                    label=label.replace("shared, wide grid", "improved").replace("(shared)", "(original)"))
        ax.axvline(15, color="#888", lw=0.6, ls=":"); ax.axvline(30, color="#888", lw=0.6, ls=":")
        ax.set_title(title, loc="left", fontsize=10); ax.set_xlabel("forecast horizon (minutes)"); ax.set_ylabel("test MAE (mph)")
    axes[1].legend(fontsize=7.5, frameon=False)
    fig.tight_layout(); fig.savefig(fig_dir / "mae_by_horizon.png", dpi=170); plt.close(fig)
    pd.DataFrame({f"{ds}|{k}": v for ds in curves for k, v in curves[ds].items()}, index=range(5, 65, 5)).round(4).to_csv(
        fig_dir / "mae_by_horizon.csv", index_label="minutes")

    # Actual vs 15-min predicted for the most congested test day at the sensor with the largest speed range.
    for ds, title in (("metr_la", "METR-LA"), ("pems_bay", "PeMS-BAY")):
        speed = np.load(PROC / ds / "speed.npy")
        ts = pd.DatetimeIndex(np.load(PROC / ds / "timestamps.npy"))
        r = runs(ds)
        yh0, a = load(ds, r["STGCN"][0])
        truth = speed[a + 3]
        ok = truth > 0
        var = np.where(ok, truth, np.nan)
        sensor = int(np.nanargmax(np.nanpercentile(var, 95, axis=0) - np.nanpercentile(var, 5, axis=0)))
        days = pd.Series(np.where(ok[:, sensor], truth[:, sensor], np.nan), index=ts[a + 3])
        day = days.groupby(days.index.date).min().idxmin()
        sel = np.asarray(ts[a + 3].date == day)
        fig, ax = plt.subplots(figsize=(9.5, 3.4))
        t = ts[a + 3][sel]
        ax.plot(t, np.where(ok[sel, sensor], truth[sel, sensor], np.nan), color="black", lw=1.8, label="actual")
        for label in ("ARIMA(6,1,2)", "LSTM (shared)", "STGCN"):
            yh, _ = load(ds, r[label][0])
            ax.plot(t, yh[sel, 2, sensor], lw=1.1, color=COLORS[label], label=f"{label}, 15 min ahead")
        sid = pd.read_parquet(PROC / ds / "sensors.parquet").sensor_id[sensor]
        ax.set_title(f"{title}: sensor {sid}, {day} (test period) — seed 0 forecasts", loc="left", fontsize=10)
        ax.set_ylabel("speed (mph)"); ax.legend(fontsize=7.5, frameon=False, ncol=4, loc="lower left")
        fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(fig_dir / f"actual_vs_pred_{ds}.png", dpi=170); plt.close(fig)
        print(ds, "sensor", sid, "day", day)
    print("figures written to", fig_dir)


if __name__ == "__main__":
    main()
