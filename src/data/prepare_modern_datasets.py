"""Prepare modern traffic forecasting datasets (LargeST-SD, Traffic24) for Phase 2B.

100% torch-free (NumPy / pandas only) so it can be run anywhere safely. Outputs the exact processed schema
expected by src.data.windows.TrafficData and src.graph.adjacency.build_graph:
  - speed.npy        (T, N) float32 (missing set to 0.0)
  - mask.npy         (T, N) bool    (True where finite and > 0)
  - time_of_day.npy  (T,)   float32 in [0, 1)
  - day_of_week.npy  (T,)   int8    in 0..6 (0 = Monday)
  - timestamps.npy   (T,)   datetime64[ns]
  - adj_mx.npy       (N, N) float32
  - adj_sym.npy      (N, N) float32 symmetric normalized D^-1/2 (A + I) D^-1/2
  - anchors_{train,val,test}.npy  int64
  - sensors.parquet  sensor_id, node_idx, latitude, longitude
  - scaler.json      mean, std (fitted on training split only), fit_rows, step_min, steps_per_day

Usage:
  python -m src.data.prepare_modern_datasets largest-sd --raw-dir /path/to/LargeST/SD --year 2019
  python -m src.data.prepare_modern_datasets traffic24 --speed-file /path/to/speed.h5 --meta-file /path/to/meta.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
N_IN, N_OUT = 12, 12


def _haversine_km_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    rad = np.pi / 180.0
    la, lo = lat * rad, lon * rad
    dlat = la[:, None] - la[None, :]
    dlon = lo[:, None] - lo[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(la[:, None]) * np.cos(la[None, :]) * np.sin(dlon / 2.0) ** 2
    return 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def build_gaussian_adj(lat: np.ndarray, lon: np.ndarray, sigma_km: float | None = None, threshold: float = 0.1) -> np.ndarray:
    dist = _haversine_km_matrix(np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64))
    if sigma_km is None:
        pos = dist[dist > 0]
        sigma_km = float(np.std(pos)) if pos.size else 1.0
    sigma_km = max(float(sigma_km), 1e-6)
    adj = np.exp(-((dist / sigma_km) ** 2))
    adj[adj < threshold] = 0.0
    np.fill_diagonal(adj, 1.0)
    return adj.astype(np.float32)


def normalize_adj_sym(adj: np.ndarray) -> np.ndarray:
    a = np.asarray(adj, dtype=np.float64).copy()
    np.fill_diagonal(a, 1.0)
    a = 0.5 * (a + a.T)
    d = np.maximum(a.sum(axis=1), 1e-8)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(d))
    return (d_inv_sqrt @ a @ d_inv_sqrt).astype(np.float32)


def write_processed_dataset(
    out_dir: Path,
    speed: np.ndarray,
    timestamps: pd.DatetimeIndex,
    sensors_df: pd.DataFrame,
    adj_mx: np.ndarray | None = None,
    train_frac: float = 0.7,
    val_frac: float = 0.1,
    sigma_km: float | None = None,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    speed = np.asarray(speed, dtype=np.float32)
    T, N = speed.shape
    ts = pd.DatetimeIndex(timestamps)
    if ts.tz is not None:
        ts = ts.tz_localize(None)
    assert len(ts) == T, f"timestamps length {len(ts)} != T {T}"
    assert len(sensors_df) == N, f"sensors length {len(sensors_df)} != N {N}"

    mask = np.isfinite(speed) & (speed > 0.0)
    clean_speed = np.where(mask, speed, 0.0).astype(np.float32)

    if T >= 2:
        diffs_min = (ts[1:] - ts[:-1]).total_seconds().to_numpy() / 60.0
        step_min = int(round(float(np.median(diffs_min))))
    else:
        step_min = 5
    step_min = max(step_min, 1)
    steps_per_day = max(1, 1440 // step_min)

    minutes_of_day = ts.hour.to_numpy() * 60 + ts.minute.to_numpy()
    tod = (minutes_of_day / 1440.0).astype(np.float32)
    dow = ts.dayofweek.to_numpy().astype(np.int8)

    tr_end = int(T * train_frac) - 1
    va_end = int(T * (train_frac + val_frac)) - 1
    tr_mask = mask[: tr_end + 1]
    tr_vals = clean_speed[: tr_end + 1][tr_mask]
    assert tr_vals.size > 0, "No valid observations in training split"
    mean = float(np.mean(tr_vals))
    std = float(np.std(tr_vals))
    if std < 1e-6:
        std = 1.0

    anchors_train = np.arange(N_IN - 1, tr_end - N_OUT + 1, dtype=np.int64)
    anchors_val = np.arange(tr_end + N_IN, va_end - N_OUT + 1, dtype=np.int64)
    anchors_test = np.arange(va_end + N_IN, T - N_OUT, dtype=np.int64)
    assert len(anchors_train) > 0 and len(anchors_val) > 0 and len(anchors_test) > 0, "Split too short for 12-in/12-out windows"

    s_out = sensors_df.copy().reset_index(drop=True)
    s_out["node_idx"] = np.arange(N, dtype=np.int64)
    for col in ("sensor_id", "latitude", "longitude"):
        if col not in s_out.columns:
            raise ValueError(f"sensors_df missing required column: {col}")
    s_out["sensor_id"] = s_out["sensor_id"].astype(str)
    s_out = s_out[["sensor_id", "node_idx", "latitude", "longitude"]]

    if adj_mx is None:
        adj_mx = build_gaussian_adj(s_out["latitude"].to_numpy(), s_out["longitude"].to_numpy(), sigma_km=sigma_km)
    else:
        adj_mx = np.asarray(adj_mx, dtype=np.float32)
        assert adj_mx.shape == (N, N), f"adj_mx shape {adj_mx.shape} != {(N, N)}"
    # Match scripts/traffic_common.py: store unnormalized symmetric adjacency so src/graph/adjacency.py normalizes once.
    adj_sym = np.maximum(adj_mx, adj_mx.T).astype(np.float32)

    np.save(out_dir / "speed.npy", clean_speed)
    np.save(out_dir / "mask.npy", mask)
    np.save(out_dir / "time_of_day.npy", tod)
    np.save(out_dir / "day_of_week.npy", dow)
    np.save(out_dir / "timestamps.npy", ts.to_numpy(dtype="datetime64[ns]"))
    np.save(out_dir / "adj_mx.npy", adj_mx)
    np.save(out_dir / "adj_sym.npy", adj_sym)
    np.save(out_dir / "anchors_train.npy", anchors_train)
    np.save(out_dir / "anchors_val.npy", anchors_val)
    np.save(out_dir / "anchors_test.npy", anchors_test)
    s_out.to_parquet(out_dir / "sensors.parquet", index=False)

    scaler = {
        "mean": mean,
        "std": std,
        "fit_rows": [0, int(tr_end)],
        "val_rows": [int(tr_end + 1), int(va_end)],
        "test_rows": [int(va_end + 1), int(T - 1)],
        "step_min": step_min,
        "steps_per_day": steps_per_day,
        "n_rows": int(T),
        "n_nodes": int(N),
        "obs_rate": round(float(mask.mean()), 4),
    }
    (out_dir / "scaler.json").write_text(json.dumps(scaler, indent=2) + "\n")
    return scaler


def _load_matrix_file(path: Path) -> tuple[np.ndarray, pd.DatetimeIndex | None]:
    suf = path.suffix.lower()
    if suf in (".h5", ".hdf5"):
        df = pd.read_hdf(path)
        return df.to_numpy(dtype=np.float32), pd.DatetimeIndex(df.index)
    if suf == ".parquet":
        df = pd.read_parquet(path)
        return df.to_numpy(dtype=np.float32), pd.DatetimeIndex(df.index)
    if suf == ".csv":
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        return df.to_numpy(dtype=np.float32), pd.DatetimeIndex(df.index)
    if suf == ".npz":
        z = np.load(path)
        arr = z["data"] if "data" in z else z[z.files[0]]
        ts = pd.DatetimeIndex(z["timestamps"]) if "timestamps" in z else None
        if arr.ndim == 3:
            arr = arr[..., 0]
        return arr.astype(np.float32), ts
    if suf == ".npy":
        arr = np.load(path)
        if arr.ndim == 3:
            arr = arr[..., 0]
        return arr.astype(np.float32), None
    raise ValueError(f"Unsupported matrix format: {path}")


def _standardize_meta(meta_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(meta_path) if meta_path.suffix.lower() == ".parquet" else pd.read_csv(meta_path)
    rename = {}
    for col in df.columns:
        low = col.lower()
        if low in ("id", "sensor_id", "station_id", "detector_id"):
            rename[col] = "sensor_id"
        elif low in ("lat", "latitude"):
            rename[col] = "latitude"
        elif low in ("lng", "lon", "longitude"):
            rename[col] = "longitude"
    df = df.rename(columns=rename)
    return df[["sensor_id", "latitude", "longitude"]].copy()


def prepare_largest_sd(raw_dir: Path, year: int, out_dir: Path) -> dict:
    raw_dir = Path(raw_dir)
    candidates = [raw_dir / f"sd_his_{year}.h5", raw_dir / f"sd_his_{year}.npz", raw_dir / f"sd_his_{year}.npy"]
    his_path = next((p for p in candidates if p.exists()), None)
    if his_path is None:
        raise FileNotFoundError(f"No sd_his_{year}.{{h5,npz,npy}} found in {raw_dir}")
    meta_path = next((p for p in (raw_dir / "sd_meta.csv", raw_dir / "sd_meta.parquet") if p.exists()), None)
    if meta_path is None:
        raise FileNotFoundError(f"No sd_meta.{{csv,parquet}} found in {raw_dir}")
    speed, ts = _load_matrix_file(his_path)
    if ts is None:
        ts = pd.date_range(f"{year}-01-01 00:00:00", periods=speed.shape[0], freq="15min")
    sensors_df = _standardize_meta(meta_path)
    adj_path = raw_dir / "sd_rn_adj.npy"
    adj = np.load(adj_path) if adj_path.exists() else None
    return write_processed_dataset(out_dir, speed, ts, sensors_df, adj_mx=adj)


def prepare_traffic24(speed_file: Path, meta_file: Path, out_dir: Path, start: str | None, end: str | None) -> dict:
    speed, ts = _load_matrix_file(Path(speed_file))
    if ts is None:
        raise ValueError("Traffic24 speed file must include timestamps index (.h5, .parquet, .csv, or .npz with 'timestamps').")
    if start is not None or end is not None:
        mask = np.ones(len(ts), dtype=bool)
        if start is not None:
            mask &= ts >= pd.Timestamp(start)
        if end is not None:
            mask &= ts <= pd.Timestamp(end)
        speed = speed[mask]
        ts = ts[mask]
    sensors_df = _standardize_meta(Path(meta_file))
    return write_processed_dataset(out_dir, speed, ts, sensors_df)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sd = sub.add_parser("largest-sd")
    p_sd.add_argument("--raw-dir", type=Path, required=True)
    p_sd.add_argument("--year", type=int, default=2019)
    p_sd.add_argument("--out", type=Path, default=ROOT / "datasets" / "processed" / "largest_sd")

    p_t24 = sub.add_parser("traffic24")
    p_t24.add_argument("--speed-file", type=Path, required=True)
    p_t24.add_argument("--meta-file", type=Path, required=True)
    p_t24.add_argument("--out", type=Path, default=ROOT / "datasets" / "processed" / "traffic24")
    p_t24.add_argument("--start", default="2024-01-01")
    p_t24.add_argument("--end", default="2025-12-31")

    a = ap.parse_args()
    if a.cmd == "largest-sd":
        info = prepare_largest_sd(a.raw_dir, a.year, a.out)
    else:
        info = prepare_traffic24(a.speed_file, a.meta_file, a.out, a.start, a.end)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
