"""Stored outputs: predictions (npz, float16 mph) and one CSV row per (dataset, model, config, seed, horizon).
Honest-reporting rule 1 (blueprint 19.6): no number is reported without its stored prediction file."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src import RESULTS
from src.training.metrics import horizon_label

CSV = RESULTS / "forecasting_results.csv"
FIELDS = ["run_utc", "dataset", "model", "config", "seed", "split", "horizon", "MAE", "RMSE", "MAPE", "R2", "n_cells",
          "params", "epochs", "best_epoch", "sec_per_epoch", "peak_gpu_mb", "device", "predictions", "notes"]


def save_predictions(dataset: str, run_name: str, y_hat: np.ndarray, anchors: np.ndarray) -> Path:
    p = RESULTS / "predictions" / dataset / f"{run_name}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    # float32 as the blueprint specifies (runs before 2026-11-19 stored float16; their reported metrics were
    # computed in float32 before saving, so only re-analysis of those older files is affected by rounding)
    np.savez_compressed(p, y_hat=y_hat.astype(np.float32), anchors=anchors.astype(np.int32))
    return p


def append_rows(dataset: str, model: str, config: str, seed, split: str, metrics: dict, pred_path: Path | None,
                info: dict | None = None, notes: str = "", step_min: int = 5) -> None:
    CSV.parent.mkdir(parents=True, exist_ok=True)
    new = not CSV.exists()
    info = info or {}
    with open(CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for h, m in metrics.items():
            h_lbl = horizon_label(h, step_min) if isinstance(h, (int, np.integer)) else h
            w.writerow({"run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "dataset": dataset,
                        "model": model, "config": config, "seed": seed, "split": split, "horizon": h_lbl,
                        **{k: round(m[k], 5) for k in ("MAE", "RMSE", "MAPE", "R2")}, "n_cells": m["n_cells"],
                        "params": info.get("params", ""), "epochs": info.get("epochs", ""), "best_epoch": info.get("best_epoch", ""),
                        "sec_per_epoch": info.get("sec_per_epoch", ""), "peak_gpu_mb": info.get("peak_gpu_mb", ""),
                        "device": info.get("device", ""),
                        "predictions": pred_path.relative_to(RESULTS.parent).as_posix() if pred_path else "", "notes": notes})


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
