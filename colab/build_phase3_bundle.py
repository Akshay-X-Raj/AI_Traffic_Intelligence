"""Pack the self-contained Phase 3 severity bundle for Google Colab Pro.

Creates colab/phase3_severity_bundle.zip holding:
  - src/**/*.py (excluding __pycache__)
  - datasets/annotations/severity/bert/{train,val,test,test_masked,bay_incidents}.parquet + subsets.json
  - datasets/processed/incidents_bay_2017/{incidents_bay_2017,incident_time_bins}.parquet
  - results/severity/bert/{bert_s0,bert_s1,bert_s2,distilbert_s0,distilbert_s0_runC}/*

    .venv/bin/python colab/build_phase3_bundle.py
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "colab" / "phase3_severity_bundle.zip"
LEGACY_RUNS = ("bert_s0", "bert_s1", "bert_s2", "distilbert_s0", "distilbert_s0_runC")


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((ROOT / "src").rglob("*.py")):
            z.write(p, p.relative_to(ROOT).as_posix())
            count += 1
        sev_dir = ROOT / "datasets" / "annotations" / "severity" / "bert"
        for fn in ("train.parquet", "val.parquet", "test.parquet", "test_masked.parquet", "bay_incidents.parquet", "subsets.json"):
            fp = sev_dir / fn
            z.write(fp, fp.relative_to(ROOT).as_posix())
            count += 1
        inc_dir = ROOT / "datasets" / "processed" / "incidents_bay_2017"
        for fn in ("incidents_bay_2017.parquet", "incident_time_bins.parquet"):
            fp = inc_dir / fn
            z.write(fp, fp.relative_to(ROOT).as_posix())
            count += 1
        for run in LEGACY_RUNS:
            rdir = ROOT / "results" / "severity" / "bert" / run
            if rdir.exists():
                for fp in sorted(rdir.iterdir()):
                    if fp.is_file():
                        z.write(fp, fp.relative_to(ROOT).as_posix())
                        count += 1
    size_mb = OUT.stat().st_size / (1024 * 1024)
    print(f"Wrote {OUT} ({count} files, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
