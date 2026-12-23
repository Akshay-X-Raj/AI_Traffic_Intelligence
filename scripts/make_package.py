"""Build the shareable dataset package ZIP next to the project folder.

Excluded (regenerable, and too large to share sensibly): the 3.06 GB raw US Accidents CSV (download it from
Kaggle with download_datasets.py; CC BY-NC-SA 4.0) and processed/us_accidents_ca/ca_accidents.parquet
(rebuilt by preprocess_accidents.py). Also excluded: .venv, logs, caches.
Usage: python scripts/make_package.py
"""
import zipfile
from pathlib import Path

from common import ROOT, get_logger

log = get_logger("make_package")
EXCLUDE_PARTS = {".venv", "__pycache__", ".ipynb_checkpoints", "logs"}
EXCLUDE_FILES = {"datasets/raw/us_accidents/US_Accidents_March23.csv", "datasets/processed/us_accidents_ca/ca_accidents.parquet"}
NOTE = """AI Traffic Intelligence - dataset package
Not included (regenerate with the scripts):
  datasets/raw/us_accidents/US_Accidents_March23.csv  -> python scripts/download_datasets.py --only accidents
  datasets/processed/us_accidents_ca/ca_accidents.parquet -> python scripts/preprocess_accidents.py
Licences: US Accidents and every file derived from it are CC BY-NC-SA 4.0 (non-commercial, share-alike,
cite Moosavi et al. 2019). Open-Meteo data CC BY 4.0. OpenStreetMap data ODbL 1.0 (c) OpenStreetMap contributors.
METR-LA / PeMS-BAY from the DCRNN release (cite Li et al., ICLR 2018). See datasets/metadata/dataset_sources.csv.
Extract anywhere (e.g. right-click > Extract All on Windows), then follow datasets/metadata/dataset_readme.md.
"""


def main() -> None:
    out = ROOT.parent / "AI_Traffic_Intelligence_dataset_package.zip"
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("AI_Traffic_Intelligence/PACKAGE_NOTE.txt", NOTE)
        for p in sorted(ROOT.rglob("*")):
            rel = p.relative_to(ROOT).as_posix()
            if p.is_dir() or EXCLUDE_PARTS & set(p.relative_to(ROOT).parts) or rel in EXCLUDE_FILES:
                continue
            z.write(p, f"AI_Traffic_Intelligence/{rel}")
            n += 1
    log.info("wrote %s: %d files, %.1f MB", out, n, out.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
