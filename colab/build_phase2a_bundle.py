"""Pack the minimal self-contained Phase 2A code + data bundle for Google Colab Pro / Kaggle GPU.

Creates colab/phase2a_bundle.zip holding:
  - src/ (Python modules only, excluding __pycache__)
  - experiments/P2_modern_*.yaml
  - datasets/processed/{metr_la,pems_bay}/ minimal arrays + sensors.parquet

    .venv/bin/python colab/build_phase2a_bundle.py
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "colab" / "phase2a_bundle.zip"
DATA_FILES = (
    "speed.npy",
    "mask.npy",
    "time_of_day.npy",
    "day_of_week.npy",
    "timestamps.npy",
    "scaler.json",
    "adj_sym.npy",
    "adj_mx.npy",
    "anchors_train.npy",
    "anchors_val.npy",
    "anchors_test.npy",
    "sensors.parquet",
)


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((ROOT / "src").rglob("*.py")):
            z.write(p, p.relative_to(ROOT).as_posix())
            count += 1
        for p in sorted((ROOT / "experiments").glob("P2_*.yaml")):
            z.write(p, p.relative_to(ROOT).as_posix())
            count += 1
        for ds in ("metr_la", "pems_bay"):
            d = ROOT / "datasets" / "processed" / ds
            for fn in DATA_FILES:
                fp = d / fn
                if fp.exists():
                    z.write(fp, fp.relative_to(ROOT).as_posix())
                    count += 1
                else:
                    print(f"WARN: missing optional {fp.relative_to(ROOT)}")
    size_mb = OUT.stat().st_size / (1024 * 1024)
    print(f"Wrote {OUT} ({count} files, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
