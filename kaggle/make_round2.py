"""Round 2 of the improvement work: three Kaggle packages (A, B, C; 2 x T4 each), built from the round 1 results.

Jobs, in priority order:
  1. the 9 METR-LA X1 tuning points round 1 did not reach (validation only, seed 0); round 3's METR-LA finals need them
  2. X2 day-of-week STGCN on METR-LA, seeds 0-2 (trained and tested)
  3. X1 finals on PeMS-BAY: the selected GRU and LSTM (results/selection/X1_rnn_wide_pems_bay.json), seeds 1-9, trained and
     tested (seed 0 is the tuning run; its test evaluation is done on the laptop)
Run times: MEASURED on Kaggle T4 in round 1 (results/logs/kaggle/round1_*/manifest.json) for the PeMS-BAY finals
(guard factor 1.1); METR-LA tuning points are estimated from their measured neighbours (guard 1.25).
Packing: each of the 6 GPU streams is filled in priority order (longest first within a priority) wherever the
job can still start under the worker's time guard (elapsed + guard x estimate <= 10.75 h). Jobs that fit nowhere are
written to kaggle/plans/round2_leftover.json for round 3.
Usage: python kaggle/make_round2.py
"""
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAP_MIN = 10.75 * 60
MANIFEST = {r["job"]: r for p in "ABC" for r in json.loads((ROOT / "results/logs/kaggle" / f"round1_{p}" / "manifest.json").read_text())["jobs"]}

jobs = []
METR_TUNE = [  # (model, lr, hidden, emb, estimate min)
    ("gru", 0.001, 256, 16, 60), ("gru", 0.001, 128, 16, 50), ("lstm", 0.001, 128, 16, 50), ("gru", 0.002, 256, 0, 40),
    ("gru", 0.002, 128, 16, 40), ("gru", 0.001, 64, 16, 25), ("gru", 0.002, 64, 16, 20), ("gru", 0.002, 64, 0, 20),
    ("lstm", 0.002, 64, 0, 20)]
for m, lr, h, e, est in METR_TUNE:
    jobs.append({"exp": "experiments/X1_rnn_wide_metr_la.yaml", "model": m, "stage": "tune", "seeds": [0], "prio": 1,
                 "point": {"batch": 32, "lr": lr, "dropout": 0.0, "hidden": h, "emb": e}, "est_min": est})
for s in (0, 1, 2):
    jobs.append({"exp": "experiments/X2_dow_metr_la.yaml", "model": "stgcn", "stage": "all", "seeds": [s], "prio": 2,
                 "point": {"batch": 32, "lr": 0.0005, "dropout": 0.0}, "est_min": 45})
sel = json.loads((ROOT / "results/selection/X1_rnn_wide_pems_bay.json").read_text())
for m in ("lstm", "gru"):
    best = sel[m]["selected"]
    point = {k: best[k] for k in ("batch", "lr", "dropout", "hidden", "emb")}
    key = f"X1_rnn_wide_pems_bay_{m}_" + "_".join(f"{k}{v}" for k, v in point.items()) + "_s0"
    measured = MANIFEST[key]["minutes"]
    for s in range(1, 10):
        jobs.append({"exp": "experiments/X1_rnn_wide_pems_bay.yaml", "model": m, "stage": "all", "seeds": [s], "prio": 3,
                     "point": point, "est_min": round(measured), "guard": 1.1})

streams, leftover = [[] for _ in range(6)], []
end = lambda st: sum(x["est_min"] for x in st)
for j in sorted(jobs, key=lambda j: (j["prio"], -j["est_min"])):
    ok = [st for st in streams if end(st) + j.get("guard", 1.25) * j["est_min"] <= CAP_MIN]
    if not ok:
        leftover.append(j)
        continue
    # priorities 1-2: spread over the streams (least loaded first); finals: best fit (most loaded stream that still fits)
    (min if j["prio"] < 3 else max)(ok, key=end).append(j)

data_files = [p for ds in ("metr_la", "pems_bay") for p in (ROOT / "datasets" / "processed" / ds).iterdir() if p.is_file()]
code = sorted((ROOT / "src").rglob("*.py")) + [ROOT / "kaggle" / "kaggle_jobs.py"] + sorted((ROOT / "experiments").glob("X[12]_*.yaml"))
(ROOT / "kaggle" / "plans").mkdir(exist_ok=True)
for i, pkg in enumerate("ABC"):
    plan = {"package": pkg, "round": 2, "gpus": [[{k: v for k, v in j.items() if k != "prio"} for j in streams[2 * i + g]] for g in (0, 1)]}
    (ROOT / "kaggle" / "plans" / f"round2_{pkg}.json").write_text(json.dumps(plan, indent=1))
    out = ROOT / "kaggle" / f"pkg_round2_{pkg}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in code + data_files:
            z.write(f, "AI_Traffic_Intelligence/" + f.relative_to(ROOT).as_posix())
        z.writestr("AI_Traffic_Intelligence/kaggle/plan.json", json.dumps(plan, indent=1))
    hours = [end(g) / 60 for g in plan["gpus"]]
    sheet = (ROOT / "kaggle" / "INSTRUCTIONS_TEMPLATE.md").read_text(encoding="utf-8")
    for k, v in {"{PKG_LOWER}": pkg.lower(), "{PKG}": pkg, "{ROUND}": "2", "{ZIP}": out.name, "{MB}": f"{out.stat().st_size / 1e6:.0f}",
                 "{HOURS}": f"{round(max(hours))}-11", "{NJOBS}": str(sum(map(len, plan["gpus"])))}.items():
        sheet = sheet.replace(k, v)
    (ROOT / "kaggle" / f"INSTRUCTIONS_round2_{pkg}.md").write_text(sheet, encoding="utf-8")
    print(f"{out.name}: {out.stat().st_size / 1e6:.0f} MB; per GPU: " +
          " | ".join(f"{len(g)} jobs {end(g) / 60:.1f} h ({', '.join(j['model'] + ('-' + j['exp'].split('_')[-2] if 'metr' in j['exp'] else '-pems') + '-s' + str(j['seeds'][0]) for j in g)})"
                     for g in plan["gpus"]))
(ROOT / "kaggle" / "plans" / "round2_leftover.json").write_text(json.dumps(leftover, indent=1))
print(f"{len(jobs) - len(leftover)} of {len(jobs)} jobs placed; leftover for round 3: " +
      ", ".join(f"{j['model']} {Path(j['exp']).stem} s{j['seeds'][0]}" for j in leftover))
