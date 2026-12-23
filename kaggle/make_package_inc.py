"""Build kaggle/inc_package.zip for the E4/E5 incident-aware STGCN runs (kaggle_run.py modes inc1 / inc2):
source code, the runner, the five E4/E5 experiment files, processed PeMS-BAY and the incident channel variants.
No trained models are included (every E4/E5 run starts from scratch). Paths use forward slashes.
Usage: python kaggle/make_package_inc.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CH = ROOT / "datasets" / "processed" / "incidents_bay_2017" / "channels"
out = ROOT / "kaggle" / "inc_package.zip"

need = [CH / f"{v}.parquet" for v in ("full", "structured", "shuffled", "lookahead")]
missing = [p.name for p in need if not p.exists()]
assert not missing, f"channel files missing (run python -m src.nlp.build_incident_channels first): {missing}"

files = [p for p in (ROOT / "src").rglob("*.py")]
files += [ROOT / "kaggle" / "kaggle_run.py"]
files += sorted((ROOT / "experiments").glob("E4_inc_*.yaml")) + sorted((ROOT / "experiments").glob("E5_inc_*.yaml"))
files += [p for p in (ROOT / "datasets" / "processed" / "pems_bay").iterdir() if p.is_file()]
files += need + [CH / "channels_summary.json"]
assert len(list((ROOT / "experiments").glob("E[45]_inc_*.yaml"))) == 5

with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, "AI_Traffic_Intelligence/" + f.relative_to(ROOT).as_posix())
print(f"{out}: {len(files)} files, {out.stat().st_size / 1e6:.1f} MB")
