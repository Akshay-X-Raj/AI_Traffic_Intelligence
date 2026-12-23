"""Re-save float16 neural prediction files as float32 (blueprint 16.1 specifies float32).

For every run whose stored predictions are float16, reload best.pt, predict the test split again and overwrite
the .npz with float32 values, but only if the recomputed metrics reproduce the run's recorded test_metrics.json
(tolerance: GPU vs CPU arithmetic, 0.005 mph). No result rows are appended. Runs on the CPU by default so it can
run next to GPU training. Usage: python -m src.training.resave_float32 [--device cpu] [--threads 6]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from src import CHECKPOINTS, RESULTS
from src.data.windows import TrafficData
from src.graph.adjacency import build_graph
from src.training.metrics import masked_metrics
from src.training.results import save_predictions
from src.training.train import build_model, predict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--tol", type=float, default=0.005)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    for ds in ("metr_la", "pems_bay"):
        data = None
        for f in sorted((RESULTS / "predictions" / ds).glob("*_s*.npz")):
            z = np.load(f)
            if z["y_hat"].dtype != np.float16:
                continue
            rd = CHECKPOINTS / ds / f.stem
            cfg = json.loads((rd / "config.json").read_text())
            ref = json.loads((rd / "test_metrics.json").read_text())
            data = data or TrafficData(ds, tuple(cfg["inputs"]), a.device)
            graph = build_graph(ds, cfg["K"], cfg["identity_graph"], a.device) if cfg["model"] == "stgcn" else None
            model = build_model(cfg, data).to(a.device)
            model.load_state_dict(torch.load(rd / "best.pt", map_location=a.device))
            pred = predict(model, data, graph, "test")
            Y, M = data.targets("test")
            met = masked_metrics(pred, Y, M)
            diffs = {h: abs(met[h]["MAE"] - ref[str(h)]["MAE"]) for h in (3, 6, 12)}
            if max(diffs.values()) > a.tol:
                print(f"SKIP {ds}/{f.stem}: recomputed MAE differs {diffs}")
                continue
            save_predictions(ds, f.stem, pred, data.anchors["test"])
            print(f"OK   {ds}/{f.stem}: max |dMAE| {max(diffs.values()):.5f} -> float32 saved")


if __name__ == "__main__":
    main()
