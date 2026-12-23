"""Collect hourly historical weather for every PeMS-BAY sensor from the Open-Meteo archive API and align it
to the 5-minute traffic index without look-ahead (blueprint Sections 9.5 and 10.1, channels 2-4).

Grid cells are identified empirically: each sensor coordinate is requested, and the API returns the coordinate
of the model cell it actually used; sensors returning the same (lat, lon) share a cell and are deduplicated.

Units (requested explicitly): temperature_2m in deg C, precipitation in mm (sum over the PRECEDING hour),
wind_speed_10m in m/s. Times are requested in UTC and converted to America/Los_Angeles wall-clock time,
which is the convention of the PeMS-BAY index (its 2017-03-12 02:00-02:55 hour is absent).

No-leakage rule: the 5-minute step t uses the hourly record stamped floor_hour(t) - i.e. the last hour that
is complete at t (precipitation labelled H covers H-1..H). A step never sees a record stamped after it.

Outputs
  datasets/raw/weather/open_meteo_batch_*.json        API responses as received
  datasets/processed/weather/weather_cells.parquet     one row per grid cell (returned lat/lon/elevation)
  datasets/processed/weather/sensor_cell_map.parquet   sensor -> cell
  datasets/processed/weather/hourly_cells.parquet      hourly values per cell (UTC and local time)
  datasets/processed/weather/weather_5min.npy          float32 (T, N, 3) [precipitation, temperature, wind], raw units
  datasets/processed/weather/weather_scaler.json       training-period mean/std per variable
  datasets/processed/weather/weather_summary.json
Usage: python scripts/collect_weather.py
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import requests

from common import PROC, RAW, USER_AGENT, get_logger, write_json

log = get_logger("collect_weather")
API = "https://archive-api.open-meteo.com/v1/archive"
VARS = ["precipitation", "temperature_2m", "wind_speed_10m"]  # channel order 2, 3, 4 in the blueprint
BATCH = 50


def fetch(lats, lons, start, end, path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    params = {"latitude": ",".join(f"{x:.6f}" for x in lats), "longitude": ",".join(f"{x:.6f}" for x in lons),
              "start_date": start, "end_date": end, "hourly": ",".join(VARS), "timezone": "GMT",
              "temperature_unit": "celsius", "wind_speed_unit": "ms", "precipitation_unit": "mm"}
    for attempt in range(5):
        r = requests.get(API, params=params, headers={"User-Agent": USER_AGENT}, timeout=120)
        if r.status_code == 200:
            path.write_text(r.text, encoding="utf-8")
            return r.json()
        log.warning("HTTP %s: %s", r.status_code, r.text[:200])
        time.sleep(10 * (attempt + 1))
    raise RuntimeError("Open-Meteo request failed")


def main() -> None:
    raw, out = RAW / "weather", PROC / "weather"
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    s = pd.read_parquet(PROC / "pems_bay" / "sensors.parquet")
    ts = pd.DatetimeIndex(np.load(PROC / "pems_bay" / "timestamps.npy"))
    # Local range -> UTC dates with one day of padding on each side.
    start = (ts[0] - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    end = (ts[-1] + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    resp = []
    for b in range(0, len(s), BATCH):
        part = s.iloc[b:b + BATCH]
        js = fetch(part.latitude.tolist(), part.longitude.tolist(), start, end, raw / f"open_meteo_batch_{b // BATCH:02d}.json")
        resp.extend(js if isinstance(js, list) else [js])
        time.sleep(1)
    assert len(resp) == len(s)

    cell_key = [(round(r["latitude"], 5), round(r["longitude"], 5)) for r in resp]
    cells = (pd.DataFrame({"lat": [k[0] for k in cell_key], "lon": [k[1] for k in cell_key],
                           "elevation": [r.get("elevation") for r in resp]})
             .drop_duplicates(["lat", "lon"]).reset_index(drop=True))
    cells.insert(0, "cell_id", np.arange(len(cells)))
    cells.to_parquet(out / "weather_cells.parquet", index=False)
    cid = {(r.lat, r.lon): r.cell_id for r in cells.itertuples()}
    smap = s[["node_idx", "sensor_id", "latitude", "longitude"]].copy()
    smap["cell_id"] = [cid[k] for k in cell_key]
    smap.to_parquet(out / "sensor_cell_map.parquet", index=False)

    frames = []
    for k, r in zip(cell_key, resp):
        c = cid[k]
        if c in {f.cell_id.iloc[0] for f in frames}:
            continue
        h = pd.DataFrame(r["hourly"])
        h["cell_id"] = c
        frames.append(h)
    hourly = pd.concat(frames, ignore_index=True)
    hourly["time_utc"] = pd.to_datetime(hourly.pop("time"), utc=True)
    hourly["time_local"] = hourly.time_utc.dt.tz_convert("America/Los_Angeles").dt.tz_localize(None)
    hourly.to_parquet(out / "hourly_cells.parquet", index=False)
    units = resp[0].get("hourly_units", {})

    # Align: local wall-clock floor hour of each 5-minute step -> hourly record with the same local stamp.
    # Converting the UTC record to local time handles DST: on 2017-03-12 the local stamps jump 01:00 -> 03:00,
    # exactly as the traffic index does, so every traffic step has a matching record.
    T, N = len(ts), len(s)
    floor_h = ts.floor("h")
    W = np.full((T, N, 3), np.nan, dtype=np.float32)
    missing_steps = 0
    for c, g in hourly.groupby("cell_id"):
        g = g.drop_duplicates("time_local").set_index("time_local")[VARS]
        vals = g.reindex(floor_h).to_numpy(np.float32)  # (T, 3)
        missing_steps += int(np.isnan(vals).any(1).sum())
        nodes = smap.node_idx[smap.cell_id == c].to_numpy()
        W[:, nodes, :] = vals[:, None, :]
    np.save(out / "weather_5min.npy", W)

    split = json.loads((PROC / "pems_bay" / "scaler.json").read_text())
    last = split["fit_rows"][1]
    tr = W[: last + 1].reshape(-1, 3)
    scaler = {v: {"mean": float(np.nanmean(tr[:, i])), "std": float(np.nanstd(tr[:, i]))} for i, v in enumerate(VARS)}
    scaler["fit_rows"] = [0, last]
    write_json(out / "weather_scaler.json", scaler)

    rainy_steps = int((np.nanmax(W[:, :, 0], axis=1) > 0).sum())
    write_json(out / "weather_summary.json", {
        "source": "Open-Meteo Historical Weather API (archive-api.open-meteo.com/v1/archive), model 'best_match' "
                  "(ERA5 family reanalysis), CC BY 4.0 attribution required",
        "requested_dates_utc": [start, end], "variables": VARS, "units": units,
        "n_sensor_requests": len(resp), "n_unique_cells": len(cells),
        "cells": cells.to_dict("records"), "sensors_per_cell": smap.cell_id.value_counts().sort_index().to_dict(),
        "hourly_rows": len(hourly), "steps_without_weather": missing_steps,
        "tensor_shape": list(W.shape), "channel_order": VARS,
        "alignment": "step t uses the hourly record stamped floor_hour(t) in local time (last completed hour)",
        "steps_with_any_precipitation": rainy_steps, "share_rainy_steps": rainy_steps / T,
        "precip_mm_total_by_cell": hourly.groupby("cell_id").precipitation.sum().round(1).to_dict(),
        "temperature_range_c": [float(np.nanmin(W[:, :, 1])), float(np.nanmax(W[:, :, 1]))],
        "wind_range_ms": [float(np.nanmin(W[:, :, 2])), float(np.nanmax(W[:, :, 2]))],
        "limitations": ["Reanalysis grid values, not station observations; cells are kilometres wide, so neighbouring "
                        "sensors share identical series.", "Visibility is not available from this API (blueprint 9.5)."],
    })
    log.info("cells %d, rainy steps %d of %d, missing %d", len(cells), rainy_steps, T, missing_steps)


if __name__ == "__main__":
    main()
