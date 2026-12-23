"""Round 1 of the improvement work: build three Kaggle packages (A, B, C; one per team member's account, 2 x T4 each).

Jobs:
  X1 wider RNN tuning (validation only, seed 0): GRU and LSTM on both datasets, grid lr {0.002, 0.001} x hidden
     {64, 128, 256} x emb {0, 16} at batch 32, dropout 0; the point lr 0.001 / hidden 64 / emb 0 is the existing
     E1/E2 run, so 11 new runs per model and dataset (44 runs).
  X2 day-of-week STGCN, seeds 0-2 on both datasets, trained and tested (6 runs).
Run times are estimated from the recorded E1/E2 seconds per epoch (laptop RTX 3050; Kaggle T4 measured about the
same for these models on 19 Nov), about 65 epochs per RNN run, and a cost factor per hidden size. Jobs are spread
over the 6 GPUs longest-first so every notebook ends at about the same time.

Writes kaggle/plans/round1_<P>.json and kaggle/pkg_round1_<P>.zip (P = A, B, C).
Usage: python kaggle/make_round1.py
"""
import itertools
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEL = {ds: json.loads((ROOT / "results" / "selection" / f"E{i}_{ds}.json").read_text())
       for i, ds in ((1, "metr_la"), (2, "pems_bay"))}
HIDDEN_FACTOR = {64: 1.0, 128: 1.4, 256: 2.5}


def sec_per_epoch(ds, model):
    return SEL[ds][model]["selected"]["sec_per_epoch"]


jobs = []
for ds, model in itertools.product(("pems_bay", "metr_la"), ("lstm", "gru")):
    for lr, hidden, emb in itertools.product((0.002, 0.001), (64, 128, 256), (0, 16)):
        if (lr, hidden, emb) == (0.001, 64, 0):
            continue  # existing E1/E2 tuning run
        est = sec_per_epoch(ds, model) * 65 / 60 * HIDDEN_FACTOR[hidden] * (0.85 if lr == 0.002 else 1) * (1.05 if emb else 1)
        jobs.append({"exp": f"experiments/X1_rnn_wide_{ds}.yaml", "model": model, "stage": "tune", "seeds": [0],
                     "point": {"batch": 32, "lr": lr, "dropout": 0.0, "hidden": hidden, "emb": emb}, "est_min": round(est)})
for ds, lr, epochs in (("pems_bay", 0.001, 63), ("metr_la", 0.0005, 40)):
    for s in (0, 1, 2):
        est = sec_per_epoch(ds, "stgcn") * epochs / 60 * 1.05
        jobs.append({"exp": f"experiments/X2_dow_{ds}.yaml", "model": "stgcn", "stage": "all", "seeds": [s],
                     "point": {"batch": 32, "lr": lr, "dropout": 0.0}, "est_min": round(est)})

streams = [[] for _ in range(6)]
for j in sorted(jobs, key=lambda j: -j["est_min"]):
    min(streams, key=lambda s: sum(x["est_min"] for x in s)).append(j)

data_files = [p for ds in ("metr_la", "pems_bay") for p in (ROOT / "datasets" / "processed" / ds).iterdir() if p.is_file()]
code = sorted((ROOT / "src").rglob("*.py")) + [ROOT / "kaggle" / "kaggle_jobs.py"] + sorted((ROOT / "experiments").glob("X[12]_*.yaml"))
(ROOT / "kaggle" / "plans").mkdir(exist_ok=True)
total = 0
for i, pkg in enumerate("ABC"):
    plan = {"package": pkg, "round": 1, "gpus": [streams[2 * i], streams[2 * i + 1]]}
    (ROOT / "kaggle" / "plans" / f"round1_{pkg}.json").write_text(json.dumps(plan, indent=1))
    out = ROOT / "kaggle" / f"pkg_round1_{pkg}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in code + data_files:
            z.write(f, "AI_Traffic_Intelligence/" + f.relative_to(ROOT).as_posix())
        z.writestr("AI_Traffic_Intelligence/kaggle/plan.json", json.dumps(plan, indent=1))
    hours = [sum(j["est_min"] for j in g) / 60 for g in plan["gpus"]]
    total += sum(hours)
    lo, hi = round(max(hours)), round(max(hours) * 1.3)
    sheet = (ROOT / "kaggle" / "INSTRUCTIONS_TEMPLATE.md").read_text(encoding="utf-8")
    for k, v in {"{PKG_LOWER}": pkg.lower(), "{PKG}": pkg, "{ROUND}": "1", "{ZIP}": out.name, "{MB}": f"{out.stat().st_size / 1e6:.0f}",
                 "{HOURS}": f"{lo}-{min(hi, 11)}", "{NJOBS}": str(sum(map(len, plan["gpus"])))}.items():
        sheet = sheet.replace(k, v)
    (ROOT / "kaggle" / f"INSTRUCTIONS_round1_{pkg}.md").write_text(sheet, encoding="utf-8")
    print(f"{out.name}: {out.stat().st_size / 1e6:.0f} MB, jobs {[len(g) for g in plan['gpus']]}, "
          f"estimated hours per GPU {[round(h, 1) for h in hours]}")
print(f"{len(jobs)} jobs, {total:.1f} estimated GPU-hours")
