"""Validation-split predictions for the final models (calibration data for prediction intervals, src.training.conformal).

The selected configurations (E1 METR-LA, E2 PeMS-BAY) of STGCN, GRU and LSTM, every seed that has a best.pt, plus the
historical-average baseline. The checkpoints are only loaded and run forward on the validation windows; nothing is
trained and the test split is not touched. Output: results/predictions_val/<dataset>/<run>.npz with the same layout
as the test files (y_hat float32 (n, 12, N) mph, anchors int32). Existing files are skipped.
Runs on the CPU in a few minutes. Usage: python -m src.training.predict_val [--dataset metr_la]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from src import CHECKPOINTS, PROC, RESULTS
from src.data.windows import TrafficData
from src.graph.adjacency import build_graph
from src.models.historical_average import HistoricalAverage
from src.training.metrics import masked_metrics
from src.training.train import build_model, predict

OUT = RESULTS / "predictions_val"
SELECTION = {"metr_la": "E1_metr_la", "pems_bay": "E2_pems_bay"}


def final_runs(ds: str) -> list:
    """Run folders of the selected configuration of every model (all seeds), from results/selection."""
    sel = json.loads((RESULTS / "selection" / f"{SELECTION[ds]}.json").read_text())
    runs = []
    for model, s in sel.items():
        base = s["selected"]["run"].rsplit("_s", 1)[0]
        runs += sorted((p for p in (CHECKPOINTS / ds).glob(f"{base}_s*") if p.name.rsplit("_s", 1)[0] == base),
                       key=lambda p: int(p.name.rsplit("_s", 1)[1]))
    return [r for r in runs if (r / "best.pt").exists()]


def save(ds: str, name: str, y_hat: np.ndarray, anchors: np.ndarray) -> None:
    p = OUT / ds / f"{name}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, y_hat=y_hat.astype(np.float32), anchors=anchors.astype(np.int32))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(SELECTION))
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    for ds in [a.dataset] if a.dataset else list(SELECTION):
        data = TrafficData(ds, ("speed", "tod"), "cpu")
        Y, M = data.targets("val")
        if not (OUT / ds / "ha.npz").exists():
            d = PROC / ds
            speed, mask, ts = np.load(d / "speed.npy").astype(np.float32), np.load(d / "mask.npy"), np.load(d / "timestamps.npy")
            train_end = json.loads((d / "scaler.json").read_text())["fit_rows"][1]
            ha = HistoricalAverage().fit(speed, mask, ts, train_end + 1).predict(ts)
            yh = ha[data.anchors["val"][:, None] + np.arange(1, 13)]
            save(ds, "ha", yh, data.anchors["val"])
            print(f"{ds} ha: val MAE h12 {masked_metrics(yh, Y, M)[12]['MAE']:.3f}")
        graphs = {}
        for rd in final_runs(ds):
            if (OUT / ds / f"{rd.name}.npz").exists():
                continue
            cfg = json.loads((rd / "config.json").read_text())
            assert cfg["inputs"] == ["speed", "tod"], rd
            t = time.time()
            if cfg["model"] == "stgcn" and cfg["K"] not in graphs:
                graphs[cfg["K"]] = build_graph(ds, cfg["K"], cfg["identity_graph"], "cpu")
            model = build_model(cfg, data)
            model.load_state_dict(torch.load(rd / "best.pt", map_location="cpu"))
            yh = predict(model, data, graphs.get(cfg["K"]) if cfg["model"] == "stgcn" else None, "val", batch=128)
            mae = float(np.abs(yh - Y)[M].mean())
            rec = json.loads((rd / "done.json").read_text())["best_val_mae"]
            assert abs(mae - rec) < 1e-3, f"{rd.name}: val MAE {mae:.5f} != recorded {rec:.5f}"
            save(ds, rd.name, yh, data.anchors["val"])
            print(f"{ds} {rd.name}: val MAE {mae:.4f} (recorded {rec:.4f}) {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
