"""Pack the self-contained Phase 2B code + PeMS-BAY (with DeBERTa incident channels) bundle for Kaggle T4 x2.

Creates colab/phase2b_bundle.zip holding:
  - src/ (Python modules only, excluding __pycache__)
  - experiments/P2B_*.yaml
  - datasets/processed/pems_bay/ (minimal arrays + sensors.parquet)
  - datasets/processed/incidents_bay_2017/channels/{full,shuffled,structured}.parquet + incident_tensor_metadata.json

    .venv/bin/python -m colab.build_phase2b_bundle
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "colab" / "phase2b_bundle.zip"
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
INC_FILES = (
    "incident_tensor_metadata.json",
    "channels/full.parquet",
    "channels/shuffled.parquet",
    "channels/structured.parquet",
    "channels/channels_summary.json",
)


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((ROOT / "src").rglob("*.py")):
            z.write(p, p.relative_to(ROOT).as_posix())
            count += 1
        for p in sorted((ROOT / "experiments").glob("P2B_*.yaml")):
            z.write(p, p.relative_to(ROOT).as_posix())
            count += 1
        d = ROOT / "datasets" / "processed" / "pems_bay"
        for fn in DATA_FILES:
            fp = d / fn
            if fp.exists():
                z.write(fp, fp.relative_to(ROOT).as_posix())
                count += 1
            else:
                print(f"WARN: missing optional {fp.relative_to(ROOT)}")
        inc_d = ROOT / "datasets" / "processed" / "incidents_bay_2017"
        for fn in INC_FILES:
            fp = inc_d / fn
            if fp.exists():
                z.write(fp, fp.relative_to(ROOT).as_posix())
                count += 1
            else:
                print(f"WARN: missing optional {fp.relative_to(ROOT)}")
    size_mb = OUT.stat().st_size / (1024 * 1024)
    print(f"Wrote {OUT} ({count} files, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
