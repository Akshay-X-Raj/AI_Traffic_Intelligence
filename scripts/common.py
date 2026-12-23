"""Shared helpers for the dataset scripts: project paths, logging, resumable downloads, hashing, manifest I/O."""
from __future__ import annotations

import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
RAW = DATA / "raw"
PROC = DATA / "processed"
ANN = DATA / "annotations"
META = DATA / "metadata"
LOGS = ROOT / "logs"
MANIFEST = META / "download_manifest.json"

USER_AGENT = "ai-traffic-intelligence-dataset-scripts/1.0 (academic project)"


def get_logger(name: str) -> logging.Logger:
    """Logger that writes to stdout and logs/<name>.log."""
    LOGS.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger(name)
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(LOGS / f"{name}.log", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def git_blob_sha1(path: Path) -> str:
    """SHA-1 of a file as git stores it (matches the GitHub contents-API 'sha')."""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def download(url: str, dest: Path, log: logging.Logger, expected_size: int | None = None,
             retries: int = 5, timeout: int = 60) -> Path:
    """Stream a URL to dest with HTTP Range resume; skip if already complete."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_size and dest.stat().st_size == expected_size:
        log.info("skip (already complete): %s", dest.name)
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            have = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": USER_AGENT}
            if have:
                headers["Range"] = f"bytes={have}-"
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as r:
                if r.status_code == 416:  # range beyond end: part is already complete
                    break
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                with open(part, mode) as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
            break
        except (requests.RequestException, OSError) as e:
            log.warning("download attempt %d/%d failed for %s: %s", attempt, retries, url, e)
            time.sleep(min(30, 2 ** attempt))
    else:
        raise RuntimeError(f"download failed after {retries} attempts: {url}")
    part.replace(dest)
    if expected_size and dest.stat().st_size != expected_size:
        raise RuntimeError(f"size mismatch for {dest.name}: {dest.stat().st_size} != {expected_size}")
    log.info("downloaded %s (%d bytes)", dest.name, dest.stat().st_size)
    return dest


def load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {"generated_by": "scripts/download_datasets.py", "files": {}}


def save_manifest(m: dict) -> None:
    META.mkdir(parents=True, exist_ok=True)
    m["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    MANIFEST.write_text(json.dumps(m, indent=2), encoding="utf-8")


def record(m: dict, path: Path, **info) -> None:
    """Add/overwrite a manifest entry for a local file (keyed by path relative to the project root)."""
    rel = path.relative_to(ROOT).as_posix()
    entry = {"bytes": path.stat().st_size, "sha256": sha256(path)} if path.exists() else {}
    entry.update(info)
    m["files"][rel] = entry


def read_dcrnn_h5(path: Path):
    """Read a DCRNN traffic file (pandas 0.15 'frame' HDF5 layout) without pandas.read_hdf.

    pandas >= 3 cannot parse these 2018-era files (attributes stored as bytes), so the fixed layout is read
    directly: /df/axis0 = sensor IDs (columns), /df/axis1 = timestamps as int64 ns (index),
    /df/block0_values = speeds (T, N). block0_items must equal axis0.
    """
    import h5py
    import numpy as np
    import pandas as pd
    dec = lambda a: [c.decode() if isinstance(c, bytes) else str(c) for c in a]
    with h5py.File(path, "r") as h:
        keys = list(h.keys())  # METR-LA stores the frame under "df", PeMS-BAY under "speed"
        if len(keys) != 1:
            raise ValueError(f"expected one frame group, found {keys}")
        g = h[keys[0]]
        cols = dec(g["axis0"][:])
        items = dec(g["block0_items"][:])
        if cols != items:
            raise ValueError("block0_items does not match axis0; unexpected multi-block file")
        idx = pd.to_datetime(g["axis1"][:].astype("int64"), unit="ns")
        vals = np.asarray(g["block0_values"][:], dtype="float64")
    if vals.shape != (len(idx), len(cols)):
        raise ValueError(f"unexpected shape {vals.shape}")
    return pd.DataFrame(vals, index=idx, columns=cols)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
