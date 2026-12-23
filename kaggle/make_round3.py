"""Round 3 of the improvement work: the last X1 final seeds, as three Kaggle packages (A, B, C; 2 x T4 each).

Jobs (all trained and tested; seed 0 of every selected point is the tuning run, test-evaluated on the laptop):
  1. PeMS-BAY: LSTM s2 and s4 (round 2 time limit) and GRU s5-s9 (round 2 leftover), selected point from
     results/selection/X1_rnn_wide_pems_bay.json
  2. METR-LA: the selected GRU and LSTM (results/selection/X1_rnn_wide_metr_la.json), seeds 1-9
Run times are MEASURED on Kaggle T4 in rounds 1-2 (results/logs/kaggle/round*/manifest.json); the estimate is a value near
the slow end of the measured range plus a time-guard factor. Packing: longest job first, onto the least-loaded of the
6 GPU streams where it still starts under the worker's time guard (elapsed + guard x estimate <= 10.75 h).
Usage: python kaggle/make_round3.py
"""
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAP_MIN = 10.75 * 60
# (dataset, model, seeds, estimate min, guard); measured T4 minutes in rounds 1-2:
#   PeMS-BAY GRU h256: 114-178;  PeMS-BAY LSTM h256: 152-252;  METR-LA GRU h128 tuning 26;  METR-LA LSTM h128 tuning 34
PLAN = [("pems_bay", "lstm", [2, 4], 215, 1.2), ("pems_bay", "gru", [5, 6, 7, 8, 9], 165, 1.15),
        ("metr_la", "lstm", list(range(1, 10)), 45, 1.5), ("metr_la", "gru", list(range(1, 10)), 35, 1.5)]

jobs = []
for ds, m, seeds, est, guard in PLAN:
    best = json.loads((ROOT / "results/selection" / f"X1_rnn_wide_{ds}.json").read_text())[m]["selected"]
    point = {k: best[k] for k in ("batch", "lr", "dropout", "hidden", "emb")}
    for s in seeds:
        jobs.append({"exp": f"experiments/X1_rnn_wide_{ds}.yaml", "model": m, "stage": "all", "seeds": [s],
                     "point": point, "est_min": est, "guard": guard})

streams, leftover = [[] for _ in range(6)], []
end = lambda st: sum(x["est_min"] for x in st)
for j in sorted(jobs, key=lambda j: -j["est_min"]):
    ok = [st for st in streams if end(st) + j["guard"] * j["est_min"] <= CAP_MIN]
    if not ok:
        leftover.append(j)
        continue
    min(ok, key=end).append(j)
assert not leftover, f"{len(leftover)} jobs do not fit"

data_files = [p for ds in ("metr_la", "pems_bay") for p in (ROOT / "datasets" / "processed" / ds).iterdir() if p.is_file()]
code = sorted((ROOT / "src").rglob("*.py")) + [ROOT / "kaggle" / "kaggle_jobs.py"] + sorted((ROOT / "experiments").glob("X[12]_*.yaml"))
(ROOT / "kaggle" / "plans").mkdir(exist_ok=True)
for i, pkg in enumerate("ABC"):
    plan = {"package": pkg, "round": 3, "gpus": [streams[2 * i + g] for g in (0, 1)]}
    (ROOT / "kaggle" / "plans" / f"round3_{pkg}.json").write_text(json.dumps(plan, indent=1))
    out = ROOT / "kaggle" / f"pkg_round3_{pkg}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in code + data_files:
            z.write(f, "AI_Traffic_Intelligence/" + f.relative_to(ROOT).as_posix())
        z.writestr("AI_Traffic_Intelligence/kaggle/plan.json", json.dumps(plan, indent=1))
    hours = [end(g) / 60 for g in plan["gpus"]]
    sheet = (ROOT / "kaggle" / "INSTRUCTIONS_TEMPLATE.md").read_text(encoding="utf-8")
    for k, v in {"{PKG_LOWER}": pkg.lower(), "{PKG}": pkg, "{ROUND}": "3", "{ZIP}": out.name, "{MB}": f"{out.stat().st_size / 1e6:.0f}",
                 "{HOURS}": f"{round(max(hours))}-{round(max(hours) * 1.3)}", "{NJOBS}": str(sum(map(len, plan["gpus"])))}.items():
        sheet = sheet.replace(k, v)
    (ROOT / "kaggle" / f"INSTRUCTIONS_round3_{pkg}.md").write_text(sheet, encoding="utf-8")
    print(f"{out.name}: {out.stat().st_size / 1e6:.0f} MB; per GPU: " +
          " | ".join(f"{len(g)} jobs {end(g) / 60:.1f} h ({', '.join(j['model'] + '-' + j['exp'].split('_')[-2] + '-s' + str(j['seeds'][0]) for j in g)})"
                     for g in plan["gpus"]))
print(f"{len(jobs)} jobs placed")
