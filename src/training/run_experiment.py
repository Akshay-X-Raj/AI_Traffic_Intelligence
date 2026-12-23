"""Run a forecasting benchmark experiment from YAML (E1 / E2).

For each neural model: train every grid configuration with the tuning seed (validation only), pick the
configuration with the lowest validation masked MAE, train the remaining seeds with it, then evaluate the test
split once per final run (blueprint 7.3 rules 6-7). Completed runs are skipped, interrupted runs resume.
Usage: python -m src.training.run_experiment experiments/E1_metr_la.yaml [--models stgcn] [--stage tune|final|all]
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import sys

import torch
import yaml

from src import CHECKPOINTS, RESULTS, ROOT
from src.data.windows import TrafficData
from src.training.train import DEFAULTS, evaluate_test, run_name, train
from src.training.results import write_json


def setup_log(name):
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger(name)
    lg.setLevel(logging.INFO)
    if not lg.handlers:
        for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(RESULTS / "logs" / f"{name}.log", encoding="utf-8")):
            h.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
            lg.addHandler(h)
    return lg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--stage", choices=["tune", "final", "all"], default="all")
    a = ap.parse_args()
    exp = yaml.safe_load(open(ROOT / a.experiment, encoding="utf-8"))
    log = setup_log(exp["id"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and os.environ.get("TRAFFIC_REQUIRE_GPU") == "1":   # set by kaggle/kaggle_jobs.py (round 2 on)
        sys.exit("STOP: no CUDA GPU visible to this job; refusing to train on the CPU")
    ds = exp["dataset"]
    log.info(f"device: {torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu'}")
    data = TrafficData(ds, tuple(exp.get("inputs", ["speed", "tod"])), dev)
    summary_path = RESULTS / "selection" / f"{exp['id']}.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for mname, mcfg in exp["models"].items():
        if a.models and mname not in a.models:
            continue
        mcfg_clean = {k: v for k, v in mcfg.items() if k != "grid"}
        base = {**DEFAULTS, **exp.get("training", {}), **mcfg_clean, "dataset": ds, "inputs": exp.get("inputs", ["speed", "tod"])}
        grid = mcfg.get("grid", exp["grid"])
        keys = list(grid)
        tuned = []
        for vals in itertools.product(*[grid[k] for k in keys]):
            cfg = {**base, **dict(zip(keys, vals)), "seed": exp["tune_seed"]}
            if a.stage in ("tune", "all"):
                rd = train(cfg, data, log.info)
            else:
                rd = CHECKPOINTS / ds / run_name(cfg)
            if (rd / "done.json").exists():
                d = json.loads((rd / "done.json").read_text())
                tuned.append({"run": rd.name, **dict(zip(keys, vals)), "val_mae": d["best_val_mae"], "best_epoch": d["best_epoch"],
                              "sec_per_epoch": d["sec_per_epoch"]})
        if not tuned:
            continue
        best = min(tuned, key=lambda r: r["val_mae"])
        summary[mname] = {"grid": tuned, "selected": best}
        write_json(summary_path, summary)
        log.info(f"{mname}: selected {best}")
        if a.stage not in ("final", "all") or len(tuned) < len(list(itertools.product(*grid.values()))):
            continue
        sel = {k: best[k] for k in keys}
        label = exp.get("labels", {}).get(mname, mname.upper())
        conf_label = ", ".join(f"{k}={v}" for k, v in sel.items())
        for s in exp["seeds"]:
            cfg = {**base, **sel, "seed": s}
            rd = train(cfg, data, log.info)
            if not (rd / "test_metrics.json").exists():
                met = evaluate_test(rd, data, label, conf_label, save_val_pred=bool(exp.get("save_val_pred", False)))
                log.info(f"TEST {rd.name}: " + ", ".join(f"h{h} MAE {m['MAE']:.3f}" for h, m in met.items()))


if __name__ == "__main__":
    main()
