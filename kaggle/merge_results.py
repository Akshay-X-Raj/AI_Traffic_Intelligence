"""Verify a kaggle_results.zip from kaggle/kaggle_jobs.py and merge it into the project.

Checks (every one must pass before anything is written):
  1. Zip integrity (CRC of every member) and the manifest; lists every job's state.
  2. Every run folder has config.json, done.json and best.pt, and its config matches the folder name.
  3. Every tested run: the prediction file exists, its anchors equal the local test anchors, and the MAE / RMSE
     recomputed from it (local ground truth) equal test_metrics.json and the CSV rows (to 0.001 mph).
  4. No run folder or prediction file already exists locally (nothing is overwritten); no duplicate CSV row.
  5. Optional --check-val: reload best.pt on the CPU and recompute the validation MAE recorded in done.json.

Without --apply it only reports. With --apply it backs up results/forecasting_results.csv to
archive/csv_backups/, copies the runs, predictions and CSV rows in, and stores the logs and manifest under
results/logs/kaggle/round<r>_<package>/.
Usage: python kaggle/merge_results.py <kaggle_results.zip> [--apply] [--check-val]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.training.metrics import masked_metrics  # noqa: E402
from src.training.results import FIELDS  # noqa: E402

HOR = {"15min": 3, "30min": 6, "60min": 12}
TOL = 1e-3  # mph; new runs reproduce exactly, runs saved before 19 Nov (float16, re-saved) differ by < 1e-4


def truth(ds: str, cache: dict):
    if ds not in cache:
        d = ROOT / "datasets" / "processed" / ds
        speed, mask, a = np.load(d / "speed.npy"), np.load(d / "mask.npy"), np.load(d / "anchors_test.npy").astype(np.int64)
        yi = a[:, None] + np.arange(1, 13)
        cache[ds] = (speed[yi].astype(np.float32), mask[yi], a)
    return cache[ds]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--check-val", action="store_true")
    a = ap.parse_args()
    z = zipfile.ZipFile(a.zip)
    errors, notes = [], []
    bad = z.testzip()
    if bad:
        sys.exit(f"CRC error in {bad}: the download is damaged, ask for it again")
    man = json.loads(z.read("kaggle_logs/manifest.json"))
    if man.get("smoke"):
        sys.exit("this is a smoke-test zip, not real results")
    pkg, rnd = man["package"], man["round"]
    print(f"package {pkg}, round {rnd}, GPUs {man['gpus']}, {man['start_utc']} -> {man['end_utc']}")
    for s in man["jobs"]:
        print(f"  {s['state']:<28} {s.get('minutes', ''):>6} min  {s['job']}")
    names = z.namelist()
    runs = sorted({tuple(n.split("/")[:3]) for n in names if n.startswith("models/") and n.count("/") == 3})
    rows = list(csv.DictReader(io.StringIO(z.read("results/forecasting_results.csv").decode()))) \
        if "results/forecasting_results.csv" in names else []
    local_csv = ROOT / "results" / "forecasting_results.csv"
    local_keys = {(r["dataset"], r["model"], r["config"], r["seed"], r["split"], r["horizon"], r["predictions"])
                  for r in csv.DictReader(open(local_csv, encoding="utf-8"))}
    cache = {}
    for _, ds, run in runs:
        base = f"models/{ds}/{run}/"
        have = {n[len(base):] for n in names if n.startswith(base)}
        if not {"config.json", "done.json", "best.pt"} <= have:
            errors.append(f"{run}: missing {sorted({'config.json', 'done.json', 'best.pt'} - have)}"); continue
        cfg = json.loads(z.read(base + "config.json"))
        if not (cfg["dataset"] == ds and run.startswith(cfg["model"]) and run.endswith(f"_s{cfg['seed']}")):
            errors.append(f"{run}: config does not match the folder name")
        if (ROOT / "models" / ds / run / "done.json").exists():
            errors.append(f"{run}: already exists locally (not overwritten)")
        if "test_metrics.json" in have:
            pp = f"results/predictions/{ds}/{run}.npz"
            if pp not in names:
                errors.append(f"{run}: tested but no prediction file"); continue
            if (ROOT / pp).exists():
                errors.append(f"{pp}: already exists locally")
            npz = np.load(io.BytesIO(z.read(pp)))
            Y, M, anchors = truth(ds, cache)
            if not np.array_equal(npz["anchors"].astype(np.int64), anchors):
                errors.append(f"{run}: test anchors differ from the local test split"); continue
            met = masked_metrics(npz["y_hat"].astype(np.float32), Y, M)
            rec = json.loads(z.read(base + "test_metrics.json"))
            for h, m in met.items():
                r = rec[str(h)]
                for k in ("MAE", "RMSE"):
                    if abs(r[k] - m[k]) > TOL:
                        errors.append(f"{run} h{h}: recomputed {k} {m[k]:.5f} != recorded {r[k]:.5f}")
            mine = [r for r in rows if r["predictions"] == pp]
            if len(mine) != 3:
                errors.append(f"{run}: expected 3 CSV rows, found {len(mine)}")
            for r in mine:
                if abs(float(r["MAE"]) - met[HOR[r["horizon"]]]["MAE"]) > TOL:
                    errors.append(f"{run} {r['horizon']}: CSV MAE {r['MAE']} disagrees with the predictions")
            notes.append(f"{run}: test MAE 15/30/60 min {met[3]['MAE']:.3f} / {met[6]['MAE']:.3f} / {met[12]['MAE']:.3f} (verified)")
        if a.check_val:
            msg, ok = check_val(z, base, cfg)
            (notes if ok else errors).append(msg)
    for r in rows:
        if (r["dataset"], r["model"], r["config"], r["seed"], r["split"], r["horizon"], r["predictions"]) in local_keys:
            errors.append(f"duplicate CSV row: {r['predictions']} {r['horizon']}")
    print(f"\n{len(runs)} run folders, {sum('test_metrics.json' in n for n in names)} tested, {len(rows)} CSV rows")
    for n in notes:
        print("  " + n)
    if errors:
        print("\nPROBLEMS (nothing merged):", *errors, sep="\n  ")
        sys.exit(1)
    print("\nall checks passed")
    if not a.apply:
        print("dry run: re-run with --apply to merge")
        return
    bk = ROOT / "archive" / "csv_backups" / f"forecasting_results.before_round{rnd}_{pkg}.csv"
    bk.write_bytes(local_csv.read_bytes())
    for n in names:
        if n.startswith(("models/", "results/predictions/")) and not n.endswith("/"):
            (ROOT / n).parent.mkdir(parents=True, exist_ok=True)
            (ROOT / n).write_bytes(z.read(n))
    with open(local_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    logs = ROOT / "results" / "logs" / "kaggle" / f"round{rnd}_{pkg}"
    logs.mkdir(parents=True, exist_ok=True)
    for n in names:
        if n.startswith(("kaggle_logs/", "results/logs/", "results/selection/")) and not n.endswith("/"):
            (logs / Path(n).name).write_bytes(z.read(n))
    print(f"merged: CSV backup {bk.relative_to(ROOT)}, logs in {logs.relative_to(ROOT)}")


def check_val(z, base: str, cfg: dict) -> str:
    import torch
    from src.data.windows import TrafficData
    from src.graph.adjacency import build_graph
    from src.training.train import build_model, val_mae
    data = TrafficData(cfg["dataset"], tuple(cfg["inputs"]), "cpu")
    model = build_model(cfg, data)
    model.load_state_dict(torch.load(io.BytesIO(z.read(base + "best.pt")), map_location="cpu"))
    graph = build_graph(cfg["dataset"], cfg["K"], cfg["identity_graph"], "cpu") if cfg["model"] == "stgcn" else None
    v, rec = val_mae(model, data, graph), json.loads(z.read(base + "done.json"))["best_val_mae"]
    ok = abs(v - rec) < 1e-3
    return f"{base.split('/')[2]}: validation MAE recomputed {v:.4f}, recorded {rec:.4f} ({'ok' if ok else 'MISMATCH'})", ok


if __name__ == "__main__":
    main()
