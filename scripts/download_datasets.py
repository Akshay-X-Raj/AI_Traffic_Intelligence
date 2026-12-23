"""Download the raw datasets into datasets/raw/ (resumable, idempotent) and record them in the manifest.

Sources
- DCRNN repository (Li et al., ICLR 2018): sensor graph files from GitHub, verified against git blob SHA-1;
  metr-la.h5 / pems-bay.h5 from the Google Drive folder linked in the repository README.
- US Accidents (Moosavi et al.): Kaggle dataset sobhanmoosavi/us-accidents via the official kagglehub client.

Usage:  python scripts/download_datasets.py [--only dcrnn|accidents]
Weather and OpenStreetMap are collected by collect_weather.py and build_road_graph.py.
"""
from __future__ import annotations

import argparse
import os
import shutil
from datetime import datetime, timezone

import requests

from common import RAW, download, get_logger, git_blob_sha1, load_manifest, record, save_manifest

log = get_logger("download_datasets")

DCRNN_API = "https://api.github.com/repos/liyaguang/DCRNN/contents/data/sensor_graph"
DCRNN_DRIVE_FOLDER = "https://drive.google.com/drive/folders/10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX"
SENSOR_FILES = {
    "metr_la": ["graph_sensor_ids.txt", "graph_sensor_locations.csv", "distances_la_2012.csv", "adj_mx.pkl"],
    "pems_bay": ["graph_sensor_locations_bay.csv", "distances_bay_2017.csv", "adj_mx_bay.pkl"],
}
H5_FILES = {"metr-la.h5": "metr_la", "pems-bay.h5": "pems_bay"}
KAGGLE_DATASET = "sobhanmoosavi/us-accidents"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_dcrnn(m: dict) -> None:
    listing = {f["name"]: f for f in requests.get(DCRNN_API, timeout=60).json()}
    for sub, names in SENSOR_FILES.items():
        for name in names:
            meta = listing[name]
            dest = RAW / sub / name
            download(meta["download_url"], dest, log, expected_size=meta["size"])
            ok = git_blob_sha1(dest) == meta["sha"]
            if not ok:
                raise RuntimeError(f"git blob SHA mismatch for {name}")
            record(m, dest, source=meta["download_url"], git_blob_sha1=meta["sha"], integrity="git blob SHA-1 matches GitHub",
                   status="downloaded", retrieved_utc=now())
    save_manifest(m)

    import gdown  # imported lazily: only needed for the Drive folder
    missing = [n for n, sub in H5_FILES.items() if not (RAW / sub / n).exists()]
    if not missing:
        log.info("skip (already present): %s", ", ".join(H5_FILES))
    else:
        entries = gdown.download_folder(DCRNN_DRIVE_FOLDER, skip_download=True, quiet=True)
        by_name = {os.path.basename(e.path): e for e in entries}
        log.info("Drive folder lists: %s", sorted(by_name))
        for name in missing:
            sub = H5_FILES[name]
            dest = RAW / sub / name
            e = by_name[name]
            gdown.download(id=e.id, output=str(dest), quiet=False, resume=True)
            if not dest.exists() or dest.stat().st_size == 0:
                raise RuntimeError(f"Drive download produced no file for {name}")
    for name, sub in H5_FILES.items():
        dest = RAW / sub / name
        record(m, dest, source=DCRNN_DRIVE_FOLDER, integrity="no published checksum; SHA-256 recorded at download",
               status="downloaded", retrieved_utc=now())
    save_manifest(m)


def get_accidents(m: dict) -> None:
    dest_dir = RAW / "us_accidents"
    existing = sorted(dest_dir.glob("US_Accidents*.csv"))
    if existing:
        log.info("skip (already present): %s", existing[0].name)
    else:
        os.environ.setdefault("KAGGLEHUB_CACHE", str(dest_dir / "_kagglehub_cache"))
        import kagglehub
        path = kagglehub.dataset_download(KAGGLE_DATASET)
        log.info("kagglehub returned %s", path)
        for f in os.scandir(path):
            if f.name.lower().endswith((".csv", ".zip")):
                shutil.move(f.path, dest_dir / f.name)
        shutil.rmtree(dest_dir / "_kagglehub_cache", ignore_errors=True)
        existing = sorted(dest_dir.glob("US_Accidents*.csv"))
        if not existing:
            raise RuntimeError("no US_Accidents CSV found after download")
    for f in existing:
        record(m, f, source=f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}", license="CC BY-NC-SA 4.0",
               integrity="no published checksum; SHA-256 recorded at download", status="downloaded", retrieved_utc=now())
    save_manifest(m)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["dcrnn", "accidents"])
    a = ap.parse_args()
    m = load_manifest()
    if a.only in (None, "dcrnn"):
        get_dcrnn(m)
    if a.only in (None, "accidents"):
        try:
            get_accidents(m)
        except Exception as e:  # report clearly; never fabricate the file
            log.error("US Accidents download failed: %s", e)
            log.error("Manual route: sign in at kaggle.com, open https://www.kaggle.com/datasets/%s, click Download, "
                      "and place the CSV (or zip) in %s, then rerun this script.", KAGGLE_DATASET, RAW / "us_accidents")
            m["files"]["datasets/raw/us_accidents/US_Accidents_*.csv"] = {"status": "pending", "error": str(e)}
            save_manifest(m)
            raise SystemExit(1)


if __name__ == "__main__":
    main()
