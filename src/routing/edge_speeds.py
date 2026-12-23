"""Sensor speeds -> edge speeds on the freeway routing graph (blueprint 13.3, 13.6).

Edge classes (speed_source):
  0 sensored       mean of the sensors snapped to the edge (sensor_edges_directed.parquet)
  1 interpolated   mainline edge without a sensor: inverse-distance weighting of the nearest sensor upstream and the
                   nearest sensor downstream along the directed mainline network (edge midpoint), each within 5 km
  2 free-flow      ramps (links) without a sensor and mainline edges with no sensor within 5 km: OSM speed_kph
The mapping is linear, so edge speeds = W @ sensor speeds + c (W rows sum to 1 for classes 0-1; c = free-flow for 2).

Missing sensor readings (mask = 0) are filled before mapping: last valid reading within 3 steps (5-15 min), else the
historical time-of-week mean of that sensor (training rows), else its free-flow speed. Only past or training data are
used, so the fill does not leak the future. Free-flow speed of a sensor = 85th percentile of its observed training
speeds (as in the onset analysis). Speeds are mph throughout; travel time tau = length / (0.44704 * max(v, 5 mph)).
"""
from __future__ import annotations

import json
from functools import lru_cache

import networkx as nx
import numpy as np
import pandas as pd

from src import PROC
from src.routing.graph import GDIR, load_graph

V_MIN = 5.0
MPH = 0.44704           # m/s per mph
KPH_TO_MPH = 1 / 1.609344
RADIUS_M = 5000.0


def travel_time_s(length_m, speed_mph, v_min: float = V_MIN):
    return np.asarray(length_m) / (MPH * np.maximum(speed_mph, v_min))


@lru_cache(maxsize=1)
def mapping():
    """(W [E, S], c [E], source [E], sensor_ok [S]) for the PeMS-BAY sensors in processed order."""
    G, e, _ = load_graph()
    snap = pd.read_parquet(GDIR / "sensor_edges_directed.parquet")
    S, E = len(snap), len(e)
    W = np.zeros((E, S))
    src = np.full(E, 2, np.int8)
    on = snap[snap.eid >= 0]
    for eid, grp in on.groupby("eid"):
        W[int(eid), grp.node_idx.to_numpy()] = 1.0 / len(grp)
        src[int(eid)] = 0
    # mainline-only directed graph for interpolation
    M = nx.DiGraph()
    for i, r in enumerate(e.itertuples()):
        if r.mainline:
            if M.has_edge(r.u, r.v) and M[r.u][r.v]["length"] <= r.length:
                continue
            M.add_edge(r.u, r.v, length=r.length)
    Mr = M.reverse(copy=False)
    down = np.full((E, 2), np.inf)   # best (dist, sensor) with the sensor DOWNSTREAM of the edge midpoint
    up = np.full((E, 2), np.inf)
    mid = e.length.to_numpy() / 2
    for r in on.itertuples():
        L = e.length.iat[int(r.eid)]
        if e.u.iat[int(r.eid)] in Mr:      # edges upstream of the sensor: distance edge-mid -> sensor
            dn = nx.single_source_dijkstra_path_length(Mr, e.u.iat[int(r.eid)], cutoff=RADIUS_M, weight="length")
            for j in range(E):
                if src[j] == 0 or not e.mainline.iat[j]:
                    continue
                d0 = dn.get(e.v.iat[j])
                if d0 is not None:
                    d = mid[j] + d0 + r.frac * L
                    if d <= RADIUS_M and d < down[j, 0]:
                        down[j] = (d, r.node_idx)
        if e.v.iat[int(r.eid)] in M:       # edges downstream of the sensor: distance sensor -> edge-mid
            dn = nx.single_source_dijkstra_path_length(M, e.v.iat[int(r.eid)], cutoff=RADIUS_M, weight="length")
            for j in range(E):
                if src[j] == 0 or not e.mainline.iat[j]:
                    continue
                d0 = dn.get(e.u.iat[j])
                if d0 is not None:
                    d = (1 - r.frac) * L + d0 + mid[j]
                    if d <= RADIUS_M and d < up[j, 0]:
                        up[j] = (d, r.node_idx)
    for j in range(E):
        if src[j] == 0:
            continue
        w = {}
        for d, s in (down[j], up[j]):
            if np.isfinite(d):
                w[int(s)] = w.get(int(s), 0) + 1 / max(d, 1.0)
        if w:
            tot = sum(w.values())
            for s, v in w.items():
                W[j, s] = v / tot
            src[j] = 1
    c = np.where(src == 2, e.speed_kph.to_numpy() * KPH_TO_MPH, 0.0)
    return W, c, src


def edge_speeds(sensor_speeds: np.ndarray) -> np.ndarray:
    """sensor_speeds [..., S] (mph, already filled) -> edge speeds [..., E] (mph)."""
    W, c, _ = mapping()
    return sensor_speeds @ W.T + c


@lru_cache(maxsize=1)
def sensor_tables():
    """(filled speed [T, S], time-of-week mean [2016, S], free-flow [S]) for PeMS-BAY."""
    d = PROC / "pems_bay"
    speed, mask = np.load(d / "speed.npy").astype(np.float64), np.load(d / "mask.npy").astype(bool)
    ts = pd.DatetimeIndex(np.load(d / "timestamps.npy"))
    tr_end = json.loads((d / "scaler.json").read_text())["fit_rows"][1]
    tow = np.asarray(ts.dayofweek * 288 + ts.hour * 12 + ts.minute // 5)
    tr = slice(0, tr_end + 1)
    obs = np.where(mask[tr], speed[tr], np.nan)
    ff = np.nanpercentile(obs, 85, axis=0)
    ha = np.full((2016, speed.shape[1]), np.nan)
    df = pd.DataFrame(obs)
    df["tow"] = tow[tr]
    m = df.groupby("tow").mean()
    ha[m.index.to_numpy()] = m.to_numpy()
    ha = np.where(np.isnan(ha), ff, ha)
    filled = np.where(mask, speed, np.nan)
    last = pd.DataFrame(filled).ffill(limit=3).to_numpy()
    filled = np.where(np.isnan(last), ha[tow], last)
    return filled, ha, ff, tow


def edge_free_flow() -> np.ndarray:
    """Free-flow speed per edge (mph): sensor free-flow mapped through W; OSM free-flow for class 2."""
    _, _, ff, _ = sensor_tables()
    return edge_speeds(ff)


def main() -> None:
    W, c, src = mapping()
    _, e, _ = load_graph()
    L = e.length.to_numpy()
    out = {"edges": int(len(src)), **{k: {"edges": int((src == i).sum()), "km": round(float(L[src == i].sum() / 1000), 1)}
                                       for i, k in enumerate(("sensored", "interpolated", "free_flow"))}}
    out["free_flow_mainline_km"] = round(float(L[(src == 2) & e.mainline.to_numpy()].sum() / 1000), 1)
    print(json.dumps(out, indent=2))
    (GDIR / "edge_speed_mapping.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
