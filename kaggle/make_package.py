"""Build kaggle/kaggle_package.zip: everything the Kaggle run of PeMS-BAY GRU/LSTM seeds 3-9 needs, nothing else.
Paths inside the zip use forward slashes (Kaggle extracts uploaded zips on Linux).
Usage: python kaggle/make_package.py
"""
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys

out = ROOT / "kaggle" / (sys.argv[1] if len(sys.argv) > 1 else "kaggle_package.zip")
files = [p for p in (ROOT / "src").rglob("*.py")]
files += [ROOT / "kaggle" / "kaggle_run.py"] + sorted((ROOT / "kaggle").glob("E2_pems_bay_kaggle*.yaml"))
files += [p for p in (ROOT / "datasets" / "processed" / "pems_bay").iterdir() if p.is_file()]
files += [p for d in (ROOT / "models" / "pems_bay").iterdir() for p in (d / "done.json", d / "config.json") if p.exists()]
files += [ROOT / "results" / "selection" / "E2_pems_bay.json"]

# check: the grid records in the package reproduce the recorded selection for GRU and LSTM
sel = json.loads((ROOT / "results" / "selection" / "E2_pems_bay.json").read_text())
for m in ("stgcn", "gru", "lstm"):
    runs = {d.name: json.loads((d / "done.json").read_text())["best_val_mae"]
            for d in (ROOT / "models" / "pems_bay").glob(f"{m}_*_s0")}
    assert len(runs) == 8, (m, len(runs))
    assert min(runs, key=runs.get) == sel[m]["selected"]["run"], m

with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, "AI_Traffic_Intelligence/" + f.relative_to(ROOT).as_posix())
print(f"{out}: {len(files)} files, {out.stat().st_size / 1e6:.1f} MB")
