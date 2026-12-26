"""Map Bay-2017 US Accidents incidents to PeMS-BAY sensors and 5-minute bins (blueprint Section 12).

Spatial rule (12.2): candidate sensors within R of the incident's own Start_Lat/Start_Lng (BallTree, haversine);
primary R = 1 km with sensitivity at 0.5 and 2 km; keep candidates on the same freeway; drop candidates whose
travel direction is known to be opposite.
  - Incident road: parsed from `Street` (route numbers, or freeway names resolved through OSM name->ref pairs
    observed in the downloaded graph). Direction: trailing N/S/E/W in `Street` or "Northbound" etc. in text.
  - Sensor road: route keys of the snapped OSM edge. Sensor direction: the snapped edge is one-way and points in
    the direction of travel; for a route signed N/S (or E/W, learned from the incidents' own direction letters)
    the sign of the bearing's north (east) component gives the signed direction; within +-15 deg of the
    perpendicular it is 'uncertain'. This is a heuristic and must be hand-checked (blueprint 13.2).
Temporal rule (12.3): start bin = first traffic step at or after ceil_5min(Start_Time) by default (causal; `--binning floor` keeps the legacy floor rule); never shifted. Active window = [b_s, b_s + D) with D_default = median recorded duration of training-period
incidents, capped at 120 min. The recorded End_Time is stored only as metadata (look-ahead upper bound).

Outputs (datasets/processed/incidents_bay_2017/)
  incident_sensor_mapping.parquet   one row per (incident, sensor) pair within 2 km, with all filter flags
  incident_mapping_report.csv       one row per CA incident in the PeMS-BAY period: status and rejection reason
  incident_time_bins.parquet        one row per mapped incident: start/end bins and active window
  incident_features_sparse.parquet  (t_idx, node_idx) rows of the 9-channel tensor; NLP channels are NaN (pending)
  incident_tensor_metadata.json     channel definitions, D_default, how to densify to [T, N, 9]
  mapping_summary.json
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from common import PROC, get_logger, write_json

log = get_logger("map_incidents_to_sensors")
OUT = PROC / "incidents_bay_2017"
R_KM = (0.5, 1.0, 2.0)
R_PRIMARY = 1.0
SIGMA_KM = 1.0
D_MAX_MIN = 120
EARTH_KM = 6371.0088
CHANNELS = ["incident_active", "severity", "type_accident", "type_other", "lanes_blocked", "road_closed",
            "elapsed", "proximity", "n_active"]
NLP_CHANNELS = ["severity", "type_accident", "type_other", "lanes_blocked", "road_closed"]
ABBR = {r"\bfwy\b": "freeway", r"\bhwy\b": "highway", r"\bpkwy\b": "parkway", r"\bexpy\b": "expressway"}


def norm_name(s: str) -> str:
    s = s.lower()
    for a, b in ABBR.items():
        s = re.sub(a, b, s)
    s = re.sub(r"\b[nsew]\b$", "", s.strip())
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s).split())


def route_keys(text: str) -> set[str]:
    keys = set()
    for pre, num in re.findall(r"\b(I|US|CA|SR|STATE ROUTE)[- ]?(\d{1,3})\b", str(text).upper()):
        keys.add(("I" if pre == "I" else "US" if pre == "US" else "SR") + str(int(num)))
    return keys


def incident_direction(street: str, desc: str) -> str:
    m = re.search(r"\b([NSEW])$", str(street).strip())
    if m:
        return m.group(1)
    m = re.search(r"\b(North|South|East|West)bound\b", str(desc), re.I)
    return m.group(1)[0].upper() if m else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binning", choices=["ceil", "floor"], default="ceil",
                    help="causal timestamp-to-bin rule: ceil (no look-ahead, default) or floor (legacy)")
    args = ap.parse_args()

    sensors = pd.read_parquet(PROC / "pems_bay" / "sensors.parquet")
    snap = pd.read_parquet(PROC / "graph" / "sensor_snapping.parquet")
    edges = pd.read_parquet(PROC / "graph" / "edges.parquet")
    ts = pd.DatetimeIndex(np.load(PROC / "pems_bay" / "timestamps.npy"))
    scaler = json.loads((PROC / "pems_bay" / "scaler.json").read_text())
    train_end_bin = int(scaler["fit_rows"][1])
    val_end_bin = int(np.load(PROC / "pems_bay" / "anchors_val.npy")[-1])
    bay = pd.read_parquet(OUT / "incidents_bay_2017.parquet")
    cand = pd.read_parquet(OUT / "ca_period_candidates.parquet")

    # Freeway names -> route keys, learned from OSM edges carrying both a name and a ref.
    name2keys: dict[str, set] = {}
    for n, r in zip(edges["name"], edges["ref"]):
        ks = route_keys(r)
        for nm in str(n).split(";"):
            if nm and ks:
                name2keys.setdefault(norm_name(nm), set()).update(ks)

    def street_keys(street: str) -> set[str]:
        ks = route_keys(street)
        if not ks and isinstance(street, str):
            ks = set(name2keys.get(norm_name(street), set()))
        return ks

    snap = snap.merge(sensors[["node_idx", "latitude", "longitude"]], on="node_idx")
    snap["keys"] = snap["route_keys"].fillna("").map(lambda s: set(filter(None, s.split(";"))))
    for i, r in snap[snap["keys"].map(len) == 0].iterrows():  # unnamed ref: fall back to the edge name
        snap.at[i, "keys"] = set().union(*[name2keys.get(norm_name(n), set()) for n in str(r["name"]).split(";")] or [set()])

    bay["inc_keys"] = bay["Street"].map(street_keys)
    bay["inc_dir"] = [incident_direction(s, d) for s, d in zip(bay["Street"], bay["Description"])]
    # Signed axis of each route, learned from the incidents' own direction letters.
    axis = {}
    for k in set().union(*bay["inc_keys"]):
        dirs = bay.loc[bay["inc_keys"].map(lambda s: k in s), "inc_dir"].value_counts()
        ns, ew = dirs.get("N", 0) + dirs.get("S", 0), dirs.get("E", 0) + dirs.get("W", 0)
        axis[k] = "NS" if ns >= ew else "EW"

    def sensor_dir(keys: set, bearing: float) -> str:
        axes = {axis.get(k) for k in keys if k in axis}
        if len(axes) != 1 or np.isnan(bearing):
            return ""
        c = np.cos(np.radians(bearing)) if axes == {"NS"} else np.sin(np.radians(bearing))
        if abs(c) < np.sin(np.radians(15)):
            return "?"
        return ("N" if c > 0 else "S") if axes == {"NS"} else ("E" if c > 0 else "W")

    snap["sensor_dir"] = [sensor_dir(k, b) for k, b in zip(snap["keys"], snap["edge_bearing"])]

    # Spatial candidates within 2 km.
    tree = BallTree(np.radians(snap[["latitude", "longitude"]].to_numpy()), metric="haversine")
    pts = np.radians(bay[["Start_Lat", "Start_Lng"]].astype(float).to_numpy())
    idx, dist = tree.query_radius(pts, r=max(R_KM) / EARTH_KM, return_distance=True, sort_results=True)
    nn_d, _ = tree.query(pts, k=1)
    bay["nearest_sensor_km"] = nn_d[:, 0] * EARTH_KM

    # Temporal bins (local wall clock in both datasets; nothing is shifted).
    # Default "ceil" assigns each incident to the first traffic step strictly at or after start_local (causal).
    # Period membership still uses floor_5min so the 2,175 mapped IDs stay aligned with stored severity scores.
    period_fl = bay["start_local"].dt.floor("5min")
    bay["period_floor_bin"] = ts.searchsorted(period_fl, side="left")
    if args.binning == "ceil":
        t_start = bay["start_local"].dt.ceil("5min")
        t_end = bay["end_local"].dt.ceil("5min")
    else:
        t_start = period_fl
        t_end = bay["end_local"].dt.floor("5min")
    bay["start_bin"] = ts.searchsorted(t_start, side="left")
    bay["start_bin_exact"] = (bay["start_bin"] < len(ts)) & (ts[np.minimum(bay["start_bin"], len(ts) - 1)] == t_start)
    bay["recorded_end_bin"] = np.minimum(ts.searchsorted(t_end, side="left"), len(ts) - 1)

    rows = []
    for i, (ii, dd) in enumerate(zip(idx, dist)):
        b = bay.iloc[i]
        for j, d in zip(ii, dd * EARTH_KM):
            s = snap.iloc[j]
            same = bool(b.inc_keys & s["keys"])
            if not b.inc_dir or s.sensor_dir in ("", "?"):
                dstat = "unknown"
            else:
                dstat = "match" if b.inc_dir == s.sensor_dir else "mismatch"
            rows.append({"ID": b.ID, "node_idx": int(s.node_idx), "sensor_id": s.sensor_id, "distance_km": float(d),
                         "within_0_5km": d <= 0.5, "within_1km": d <= 1.0, "within_2km": d <= 2.0,
                         "incident_route": ";".join(sorted(b.inc_keys)), "sensor_route": ";".join(sorted(s["keys"])),
                         "same_road": same, "incident_dir": b.inc_dir, "sensor_dir": s.sensor_dir, "direction": dstat,
                         "sensor_carriageway_ambiguous": bool(s.opposite_carriageway_within_30m)})
    pairs = pd.DataFrame(rows)
    pairs["primary"] = pairs.within_1km & pairs.same_road & (pairs.direction != "mismatch")
    pairs.to_parquet(OUT / "incident_sensor_mapping.parquet", index=False)

    # Per-incident status and rejection reason (all CA incidents in the PeMS-BAY period).
    g = pairs.groupby("ID")
    agg = pd.DataFrame({
        "n_within_0_5km": g.within_0_5km.sum(), "n_within_1km": g.within_1km.sum(), "n_within_2km": g.within_2km.sum(),
        "n_same_road_1km": g.apply(lambda x: (x.within_1km & x.same_road).sum(), include_groups=False),
        "n_primary": g.primary.sum()})
    rep = bay[["ID", "Severity", "Source", "Start_Time", "Street", "Description", "nearest_sensor_km", "duplicate_of",
               "start_bin", "start_bin_exact", "period_floor_bin"]].copy()
    rep["incident_route"] = bay["inc_keys"].map(lambda s: ";".join(sorted(s)))
    rep["incident_dir"] = bay["inc_dir"]
    rep = rep.merge(agg, left_on="ID", right_index=True, how="left").fillna({c: 0 for c in agg.columns})
    reason = np.select(
        [rep.duplicate_of != "", rep.period_floor_bin >= len(ts), rep.n_within_2km == 0, rep.n_within_1km == 0,
         rep.incident_route == "", rep.n_same_road_1km == 0, rep.n_primary == 0],
        ["duplicate_record", "after_traffic_period", "no_sensor_within_2km", "no_sensor_within_1km",
         "road_not_a_sensor_freeway", "different_freeway_within_1km", "opposite_direction_only"], default="")
    rep = rep.drop(columns=["period_floor_bin"])
    rep["status"] = np.where(reason == "", "mapped", "rejected")
    rep["reason"] = reason
    out_of_area = cand[cand.reject_reason != ""][["ID", "Severity", "Source", "Start_Time", "Street", "Description", "reject_reason"]]
    out_of_area = out_of_area.rename(columns={"reject_reason": "reason"}).assign(status="rejected")
    report = pd.concat([rep, out_of_area], ignore_index=True)
    report.to_csv(OUT / "incident_mapping_report.csv", index=False, encoding="utf-8")

    mapped = rep[rep.status == "mapped"].merge(bay[["ID", "start_local", "end_local", "recorded_end_bin"]], on="ID")
    dur = (mapped.end_local - mapped.start_local).dt.total_seconds() / 60
    train_dur = dur[mapped.start_bin <= train_end_bin]
    d_default = int(min(D_MAX_MIN, np.ceil(train_dur.median() / 5) * 5))
    n_bins = d_default // 5
    mapped["active_start_bin"] = np.minimum(mapped.start_bin, len(ts))
    mapped["active_end_bin_excl"] = np.minimum(mapped.active_start_bin + n_bins, len(ts))
    mapped["split"] = np.select([mapped.start_bin <= train_end_bin, mapped.start_bin <= val_end_bin],
                                ["train", "val"], default="test")
    mapped[["ID", "Severity", "start_local", "end_local", "start_bin", "start_bin_exact", "recorded_end_bin",
            "active_start_bin", "active_end_bin_excl", "split"]].to_parquet(OUT / "incident_time_bins.parquet", index=False)

    # Sparse structured channels (1, 7, 8, 9). Channels 2-6 need the NER/BERT outputs: stored as NaN = pending.
    prim = pairs[pairs.primary & pairs.ID.isin(mapped.ID)].merge(mapped[["ID", "active_start_bin", "active_end_bin_excl"]], on="ID")
    recs = []
    for r in prim.itertuples():
        for t in range(r.active_start_bin, r.active_end_bin_excl):
            recs.append((t, r.node_idx, r.ID, (t - r.active_start_bin) * 5, r.distance_km, r.active_start_bin))
    act = pd.DataFrame(recs, columns=["t_idx", "node_idx", "ID", "elapsed_min", "distance_km", "start_bin"])
    act = act.sort_values(["t_idx", "node_idx", "start_bin"])
    gg = act.groupby(["t_idx", "node_idx"])
    feat = pd.DataFrame({
        "incident_active": 1.0,
        "elapsed": gg.elapsed_min.last().clip(upper=d_default) / d_default,          # most recently started incident
        "proximity": np.exp(-(gg.distance_km.min() ** 2) / SIGMA_KM ** 2),          # nearest active incident
        "n_active": gg.ID.nunique().clip(upper=3) / 3,
    }).reset_index()
    for c in NLP_CHANNELS:
        feat[c] = np.nan
    feat = feat[["t_idx", "node_idx"] + CHANNELS].astype({"t_idx": "int32", "node_idx": "int16"})
    feat.to_parquet(OUT / "incident_features_sparse.parquet", index=False)

    # Empirical alignment check: speed change at mapped sensors vs. same time-of-week training median.
    speed = np.load(PROC / "pems_bay" / "speed.npy")
    tow = (ts.dayofweek * 288 + ts.hour * 12 + ts.minute // 5).to_numpy()
    tr = scaler["fit_rows"][1] + 1
    base = pd.DataFrame(speed[:tr]).groupby(tow[:tr]).median().to_numpy()  # (2016, N)
    offs = np.arange(-24, 25)  # -120 .. +120 minutes

    def profile(start_bins: np.ndarray, nodes: np.ndarray) -> list[float]:
        res = []
        for o in offs:
            t = start_bins + o
            ok = (t >= 0) & (t < len(ts))
            res.append(float(np.mean(speed[t[ok], nodes[ok]] - base[tow[t[ok]], nodes[ok]])))
        return res

    pp = prim.drop_duplicates(["ID", "node_idx"])
    prof_all = profile(pp.active_start_bin.to_numpy(), pp.node_idx.to_numpy())
    pm = pp[pp.direction == "match"]
    prof_match = profile(pm.active_start_bin.to_numpy(), pm.node_idx.to_numpy())
    rng = np.random.default_rng(0)
    prof_placebo = profile(rng.integers(24, len(ts) - 25, len(pp)), pp.node_idx.to_numpy())
    write_json(OUT / "alignment_profile.json", {"offset_min": (offs * 5).tolist(), "primary_pairs": prof_all,
                                                "direction_match_pairs": prof_match, "placebo_random_times": prof_placebo})

    funnel = json.loads((OUT / "accidents_profile.json").read_text())["funnel"]
    nonrej = rep[rep.duplicate_of == ""]
    summary = {
        "funnel": {**funnel, "bay_records": len(bay), "duplicates_flagged": int((bay.duplicate_of != "").sum()),
                   "bay_unique": len(nonrej)},
        "radius_sensitivity_unique_incidents": {
            f"{r}km": {"any_sensor": int(pairs[pairs.ID.isin(nonrej.ID) & (pairs.distance_km <= r)].ID.nunique()),
                       "same_road": int(pairs[pairs.ID.isin(nonrej.ID) & (pairs.distance_km <= r) & pairs.same_road].ID.nunique()),
                       "same_road_dir_not_opposite": int(pairs[pairs.ID.isin(nonrej.ID) & (pairs.distance_km <= r) & pairs.same_road
                                                              & (pairs.direction != "mismatch")].ID.nunique())} for r in R_KM},
        "mapped_primary_incidents": int(len(mapped)), "mapping_success_pct_of_bay_unique": 100 * len(mapped) / max(1, len(nonrej)),
        "mapped_by_split": mapped.split.value_counts().to_dict(),
        "mapped_by_severity": mapped.Severity.value_counts().sort_index().to_dict(),
        "primary_pairs": int(len(prim.drop_duplicates(["ID", "node_idx"]))),
        "sensors_touched": int(prim.node_idx.nunique()),
        "direction_status_primary_pairs": pairs[pairs.primary].direction.value_counts().to_dict(),
        "rejection_reasons": report.reason.replace("", "mapped").value_counts().to_dict(),
        "nearest_sensor_km_quantiles": bay.nearest_sensor_km.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(3).to_dict(),
        "route_axes_learned": axis, "sensor_direction_counts": snap.sensor_dir.replace("", "none").value_counts().to_dict(),
        "start_bins_not_exact": int((~mapped.start_bin_exact).sum()),
        "binning": args.binning,
        "d_default_min": d_default, "d_default_basis": f"median recorded duration of {len(train_dur)} training-period mapped incidents "
                                                      f"= {train_dur.median():.1f} min, rounded up to 5 min, cap {D_MAX_MIN}",
        "sparse_rows": len(feat), "node_steps_with_incident_pct": 100 * len(feat) / (len(ts) * len(sensors)),
        "alignment_check": {
            "definition": "mean of (speed - same time-of-week training median) at mapped sensors, by offset from the "
                          "incident start bin; placebo = same sensors at random times",
            "pairs": int(len(pp)), "direction_match_pairs": int(len(pm)),
            "primary_at_-120_0_+20_+120_min": [round(prof_all[i], 3) for i in (0, 24, 28, 48)],
            "direction_match_at_-120_0_+20_+120_min": [round(prof_match[i], 3) for i in (0, 24, 28, 48)],
            "placebo_at_-120_0_+20_+120_min": [round(prof_placebo[i], 3) for i in (0, 24, 28, 48)],
            "min_primary": {"offset_min": int(offs[int(np.argmin(prof_all))] * 5), "mph": round(min(prof_all), 3)}},
    }
    write_json(OUT / "mapping_summary.json", summary)
    write_json(OUT / "incident_tensor_metadata.json", {
        "shape": [len(ts), len(sensors), 9], "channel_order": CHANNELS, "blueprint_section": "12.4",
        "filled_now": ["incident_active", "elapsed", "proximity", "n_active"],
        "pending_nlp": {c: "NaN in the sparse file until the NER/BERT models exist; never replaced by guesses" for c in NLP_CHANNELS},
        "absent_value": 0.0, "d_default_min": d_default, "sigma_km": SIGMA_KM, "radius_km": R_PRIMARY,
        "binning": args.binning,
        "leakage": "features use only incidents with start bin <= t; recorded End_Time is not used (only in "
                   "incident_time_bins.recorded_end_bin for the labelled look-ahead upper bound)",
        "densify": "X = zeros(T, N, 9); X[t_idx, node_idx, :] = row[channel_order] (fill pending NLP channels after inference)",
        "sensor_order": "datasets/processed/pems_bay/sensors.parquet node_idx",
    })
    log.info("mapped %d of %d unique Bay incidents; summary %s", len(mapped), len(nonrej), summary["radius_sensitivity_unique_incidents"])


if __name__ == "__main__":
    main()
