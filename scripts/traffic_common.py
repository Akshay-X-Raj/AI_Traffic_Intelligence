"""Shared traffic preprocessing for METR-LA and PeMS-BAY (blueprint Section 10.1).

Produces, in datasets/processed/<name>/:
  speed.npy           float32 (T, N)  raw speeds in mph exactly as stored (0 = missing reading)
  mask.npy            bool    (T, N)  True where a reading is observed (speed != 0)
  timestamps.npy      datetime64[ns] (T,)  naive local wall-clock time, as in the source file
  time_of_day.npy     float32 (T,)    fraction of day in [0, 1)  (channel 1)
  day_of_week.npy     int8    (T,)    Monday = 0
  sensors.parquet     sensor order used everywhere: node_idx, sensor_id, latitude, longitude
  adj_mx.npy          float32 (N, N)  DCRNN Gaussian-kernel adjacency, directed, as released
  adj_sym.npy         float32 (N, N)  max(W, W^T) for Chebyshev/spectral models (blueprint fix B7)
  anchors_{train,val,test}.npy int32  window anchor rows t: input rows t-11..t, targets t+1..t+12
  crosses_gap.npy     bool (T,)       anchor windows whose 24 rows are not consecutive 5-minute steps
  scaler.json         z-score mean/std over OBSERVED speeds in the training rows only
  split.json, preprocess_summary.json

Windows are not materialised (PeMS-BAY would need several GB); use `load_window` / `iter_windows`.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from common import PROC, RAW, read_dcrnn_h5, write_json

N_IN, N_OUT = 12, 12
HORIZONS = {"15min": 3, "30min": 6, "60min": 12}  # horizon step h -> target row t+h


def load_locations(path: Path) -> pd.DataFrame:
    """METR-LA file has a header (index,sensor_id,latitude,longitude); PeMS-BAY has none (id,lat,lon)."""
    first = path.read_text(encoding="utf-8").splitlines()[0]
    if first.lower().startswith("index"):
        df = pd.read_csv(path)[["sensor_id", "latitude", "longitude"]]
    else:
        df = pd.read_csv(path, header=None, names=["sensor_id", "latitude", "longitude"])
    df["sensor_id"] = df["sensor_id"].astype(str)
    return df


def split_anchors(T: int) -> dict[str, np.ndarray]:
    """DCRNN protocol: anchors t in [11, T-13]; first round(0.7n) train, last round(0.2n) test, rest val."""
    anchors = np.arange(N_IN - 1, T - N_OUT, dtype=np.int32)
    n = len(anchors)
    n_test, n_train = round(0.2 * n), round(0.7 * n)
    n_val = n - n_test - n_train
    return {"train": anchors[:n_train], "val": anchors[n_train:n_train + n_val], "test": anchors[n_train + n_val:]}


def prepare(name: str, h5: str, loc: str, adj: str, dist: str, log) -> dict:
    raw, out = RAW / name, PROC / name
    out.mkdir(parents=True, exist_ok=True)
    df = read_dcrnn_h5(raw / h5)
    T, N = df.shape
    ids = list(df.columns)
    log.info("%s: %d steps x %d sensors, %s -> %s", name, T, N, df.index[0], df.index[-1])

    # Sensor order: the HDF5 column order is the reference; adjacency and locations must agree with it.
    with open(raw / adj, "rb") as f:
        adj_ids, adj_map, W = pickle.load(f, encoding="latin1")
    adj_ids = [str(s) for s in adj_ids]
    if adj_ids != ids:
        raise ValueError(f"{adj} sensor order differs from {h5} columns")
    locs = load_locations(raw / loc)
    if set(locs.sensor_id) != set(ids) or len(locs) != N:
        raise ValueError(f"{loc} sensors do not match {h5}")
    loc_same_order = locs.sensor_id.tolist() == ids
    sensors = locs.set_index("sensor_id").loc[ids].reset_index()
    sensors.insert(0, "node_idx", np.arange(N))
    sensors.to_parquet(out / "sensors.parquet", index=False)

    speed = df.to_numpy(np.float32)
    mask = speed != 0
    ts = df.index.values
    np.save(out / "speed.npy", speed)
    np.save(out / "mask.npy", mask)
    np.save(out / "timestamps.npy", ts)
    tod = ((ts - ts.astype("datetime64[D]")) / np.timedelta64(1, "D")).astype(np.float32)
    np.save(out / "time_of_day.npy", tod)
    np.save(out / "day_of_week.npy", df.index.dayofweek.to_numpy(np.int8))
    W = W.astype(np.float32)
    np.save(out / "adj_mx.npy", W)
    np.save(out / "adj_sym.npy", np.maximum(W, W.T))

    # Gaps: a window is contiguous only if all of its 24 rows are 5 minutes apart.
    step_ok = np.r_[True, np.diff(ts) == np.timedelta64(5, "m")]
    bad_cum = np.cumsum(~step_ok)
    crosses = np.zeros(T, dtype=bool)
    lo, hi = np.arange(T) - (N_IN - 1), np.arange(T) + N_OUT
    valid = (lo >= 0) & (hi < T)
    crosses[valid] = bad_cum[hi[valid]] - bad_cum[lo[valid]] > 0
    np.save(out / "crosses_gap.npy", crosses)

    sp = split_anchors(T)
    for k, a in sp.items():
        np.save(out / f"anchors_{k}.npy", a)
    train_rows_end = int(sp["train"][-1])  # last row any training INPUT can see
    obs = speed[: train_rows_end + 1][mask[: train_rows_end + 1]]
    scaler = {"mean": float(obs.mean()), "std": float(obs.std()), "fit_rows": [0, train_rows_end],
              "fit_period": [str(ts[0]), str(ts[train_rows_end])], "observed_only": True, "unit": "mph"}
    write_json(out / "scaler.json", scaler)

    split = {k: {"n_windows": int(len(a)), "first_anchor": int(a[0]), "last_anchor": int(a[-1]),
                 "input_start": str(ts[a[0] - (N_IN - 1)]), "target_end": str(ts[a[-1] + N_OUT]),
                 "windows_crossing_gap": int(crosses[a].sum())} for k, a in sp.items()}
    split.update(protocol="DCRNN: 12 in / 12 out, chronological 70/10/20 by window count",
                 horizons=HORIZONS, note="targets at rows t+3 (15 min) and t+6 (30 min) are the project horizons")
    write_json(out / "split.json", split)

    diffs = pd.Series(np.diff(ts)).value_counts()
    gaps = [{"after": str(ts[i - 1]), "next": str(ts[i]), "missing_steps": int((ts[i] - ts[i - 1]) / np.timedelta64(5, "m")) - 1}
            for i in np.where(~step_ok)[0]]
    zero_rows = int((~mask).all(1).sum())
    summary = {
        "dataset": name, "T": T, "N": N, "start": str(ts[0]), "end": str(ts[-1]),
        "interval_counts": {str(k): int(v) for k, v in diffs.items()}, "gaps": gaps,
        "missing_zero_pct": float((~mask).mean() * 100), "nan_count": int(np.isnan(speed).sum()),
        "rows_all_sensors_zero": zero_rows, "duplicate_timestamps": int(df.index.duplicated().sum()),
        "speed_min_observed": float(speed[mask].min()), "speed_max": float(speed.max()),
        "per_sensor_missing_pct_max": float((~mask).mean(0).max() * 100),
        "locations_file_same_order_as_h5": loc_same_order,
        "lat_range": [float(sensors.latitude.min()), float(sensors.latitude.max())],
        "lon_range": [float(sensors.longitude.min()), float(sensors.longitude.max())],
        "adjacency": {"shape": list(W.shape), "nonzero": int((W > 0).sum()), "symmetric": bool(np.allclose(W, W.T)),
                      "diag_min": float(W.diagonal().min()), "min_positive": float(W[W > 0].min())},
        "scaler": scaler, "split": split,
    }
    # Directed road distances (DCRNN) as a consistency check for the adjacency.
    has_header = (raw / dist).open(encoding="utf-8").readline().lower().startswith("from")
    dd = pd.read_csv(raw / dist, header=0 if has_header else None, names=None if has_header else ["from", "to", "cost"],
                     dtype={"from": str, "to": str})
    summary["distances_csv"] = {"rows": len(dd), "has_header": has_header, "columns": dd.columns.tolist(),
                                "sensors_covered": int(len(set(dd["from"]) & set(ids))), "cost_max": float(dd["cost"].max())}
    write_json(out / "preprocess_summary.json", summary)
    log.info("%s summary: missing %.3f%%, gaps %d, windows %s", name, summary["missing_zero_pct"], len(gaps),
             {k: split[k]["n_windows"] for k in sp})
    return summary


# ---------- window loading (used by the model stage) ----------
def load_processed(name: str) -> dict:
    d = PROC / name
    z = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in ("speed", "mask", "time_of_day")}
    z["scaler"] = json.loads((d / "scaler.json").read_text())
    for k in ("train", "val", "test"):
        z[f"anchors_{k}"] = np.load(d / f"anchors_{k}.npy")
    return z


def load_window(z: dict, t: int, extra: np.ndarray | None = None):
    """Return X (12, N, C), Y (12, N) in mph, M (12, N) for anchor t. Channel 0 = z-scored speed with
    missing inputs left at 0 after scaling (blueprint 10.1); channel 1 = time of day; extra (T, N, k) appended."""
    rows_in, rows_out = slice(t - N_IN + 1, t + 1), slice(t + 1, t + 1 + N_OUT)
    sp, m = np.asarray(z["speed"][rows_in]), np.asarray(z["mask"][rows_in])
    x0 = np.where(m, (sp - z["scaler"]["mean"]) / z["scaler"]["std"], 0.0)
    tod = np.broadcast_to(np.asarray(z["time_of_day"][rows_in])[:, None], sp.shape)
    chans = [x0, tod] + ([np.asarray(extra[rows_in])] if extra is not None else [])
    X = np.concatenate([c[..., None] if c.ndim == 2 else c for c in chans], axis=-1).astype(np.float32)
    return X, np.asarray(z["speed"][rows_out]), np.asarray(z["mask"][rows_out])
