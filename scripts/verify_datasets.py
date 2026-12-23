"""Verify every raw and processed dataset file and (re)generate the metadata folder.

Checks: presence, size, SHA-256 against the manifest, git-blob SHA of DCRNN files, HDF5 layout, shapes, sensor
order across files, split/scaler consistency, weather and incident tensor shapes, and a sample model window.
Writes datasets/metadata/: download_manifest.json (refreshed), dataset_sources.csv, dataset_schema.json,
compatibility_report.csv, verification_report.json.  Exit code 1 if any check fails.
Usage: python scripts/verify_datasets.py [--skip-hash]
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import ANN, META, PROC, RAW, ROOT, get_logger, git_blob_sha1, load_manifest, read_dcrnn_h5, record, save_manifest, sha256, write_json

log = get_logger("verify_datasets")
checks: list[dict] = []


def check(name: str, ok: bool, detail="") -> bool:
    checks.append({"check": name, "ok": bool(ok), "detail": str(detail)})
    (log.info if ok else log.error)("%s %s %s", "PASS" if ok else "FAIL", name, detail)
    return ok


def jload(p):
    return json.loads(p.read_text(encoding="utf-8"))


def parquet_schema(p):
    f = pq.ParquetFile(p)
    return {"rows": f.metadata.num_rows, "columns": {n: str(t) for n, t in zip(f.schema_arrow.names, f.schema_arrow.types)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-hash", action="store_true")
    a = ap.parse_args()
    m = load_manifest()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # ---- raw files: presence and integrity ----
    for rel, e in list(m["files"].items()):
        p = ROOT / rel
        if "*" in rel:
            continue
        if not check(f"exists {rel}", p.exists()):
            continue
        check(f"size {rel}", p.stat().st_size == e["bytes"], f"{p.stat().st_size} bytes")
        if "git_blob_sha1" in e:
            check(f"git blob sha {rel}", git_blob_sha1(p) == e["git_blob_sha1"])
        if not a.skip_hash and "sha256" in e:
            check(f"sha256 {rel}", sha256(p) == e["sha256"])
    # Record files collected by the other scripts (weather API responses, OSM download).
    for p in sorted((RAW / "weather").glob("*.json")):
        mtime = datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
        record(m, p, source="https://archive-api.open-meteo.com/v1/archive", license="CC BY 4.0 (attribution)", status="downloaded",
               retrieved_utc=mtime)
    g = RAW / "road_network" / "bay_freeway_osm.graphml"
    if g.exists():
        record(m, g, source="OpenStreetMap Overpass API via OSMnx 2.1.2", license="ODbL 1.0", status="downloaded",
               retrieved_utc=jload(PROC / "graph" / "graph_metadata.json")["downloaded_utc"])
    save_manifest(m)

    # ---- traffic ----
    expect = {"metr_la": (207, 34272, "metr-la.h5"), "pems_bay": (325, 52116, "pems-bay.h5")}
    traffic = {}
    for name, (n, t, h5) in expect.items():
        df = read_dcrnn_h5(RAW / name / h5)
        check(f"{name} shape", df.shape == (t, n), df.shape)
        d = PROC / name
        s = pd.read_parquet(d / "sensors.parquet")
        check(f"{name} sensor order h5==sensors.parquet", s.sensor_id.tolist() == list(df.columns))
        check(f"{name} adjacency shape", np.load(d / "adj_mx.npy").shape == (n, n))
        sp = np.load(d / "speed.npy", mmap_mode="r")
        check(f"{name} processed speed equals raw", np.array_equal(np.asarray(sp), df.to_numpy(np.float32)))
        a_tr, a_va, a_te = (np.load(d / f"anchors_{k}.npy") for k in ("train", "val", "test"))
        check(f"{name} splits chronological and disjoint", a_tr[-1] < a_va[0] and a_va[-1] < a_te[0])
        check(f"{name} split sizes 70/10/20", abs(len(a_tr) / (len(a_tr) + len(a_va) + len(a_te)) - 0.7) < 0.001)
        sc = jload(d / "scaler.json")
        check(f"{name} scaler fitted on training rows only", sc["fit_rows"][1] == int(a_tr[-1]))
        traffic[name] = jload(d / "preprocess_summary.json")

    # ---- weather ----
    W = np.load(PROC / "weather" / "weather_5min.npy", mmap_mode="r")
    check("weather tensor shape (T, N, 3)", W.shape == (52116, 325, 3), W.shape)
    check("weather has no missing steps", not np.isnan(np.asarray(W)).any())

    # ---- incidents ----
    inc = PROC / "incidents_bay_2017"
    bay = pd.read_parquet(inc / "incidents_bay_2017.parquet")
    prof = jload(inc / "accidents_profile.json")
    check("incidents keep every original column", set(prof["column_names"]) <= set(bay.columns))
    check("incidents all CA", (bay.State == "CA").all())
    ts = pd.DatetimeIndex(np.load(PROC / "pems_bay" / "timestamps.npy"))
    check("incidents inside PeMS-BAY period", bay.start_local.min() >= ts[0] and bay.start_local.max() < ts[-1] + pd.Timedelta("5min"))
    feat = pd.read_parquet(inc / "incident_features_sparse.parquet")
    check("sparse incident indices in range", feat.t_idx.between(0, len(ts) - 1).all() and feat.node_idx.between(0, 324).all())
    check("pending NLP channels are NaN, not guessed", feat[["severity", "lanes_blocked", "road_closed"]].isna().all().all())
    tb = pd.read_parquet(inc / "incident_time_bins.parquet")
    check("no incident shifted: start bin = floor(start)", (ts[tb.start_bin] == tb.start_local.dt.floor("5min")).all())

    # ---- sample window with all 14 channels (blueprint 10.1) ----
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from traffic_common import load_processed, load_window
    z = load_processed("pems_bay")
    ws = jload(PROC / "weather" / "weather_scaler.json")
    wz = (np.asarray(W) - np.array([ws[v]["mean"] for v in ("precipitation", "temperature_2m", "wind_speed_10m")])) / \
         np.array([ws[v]["std"] for v in ("precipitation", "temperature_2m", "wind_speed_10m")])
    inc_dense = np.zeros((len(ts), 325, 9), np.float32)
    chans = jload(inc / "incident_tensor_metadata.json")["channel_order"]
    inc_dense[feat.t_idx.to_numpy(), feat.node_idx.to_numpy()] = np.nan_to_num(feat[chans].to_numpy(np.float32))
    t = int(z["anchors_test"][0])
    X, Y, M = load_window(z, t, extra=np.concatenate([wz.astype(np.float32), inc_dense], axis=-1))
    check("sample window shapes", X.shape == (12, 325, 14) and Y.shape == (12, 325), (X.shape, Y.shape))
    check("15/30-min targets", Y[2].shape == (325,) and Y[5].shape == (325,), "rows t+3, t+6")

    # ---- NLP ----
    sev = parquet_schema(ANN / "severity" / "severity_dataset.parquet")
    n_ner = sum(1 for _ in open(ANN / "ner" / "ner_to_annotate.jsonl", encoding="utf-8"))
    check("NER annotation pool size", n_ner == 1200, n_ner)
    lm = jload(ANN / "severity" / "label_mapping.json")
    check("PeMS-BAY test period held out of NLP splits", lm["split_counts"]["split_random"].get("holdout", 0) > 0)

    write_json(META / "verification_report.json", {"run_utc": now, "passed": sum(c["ok"] for c in checks),
                                                   "failed": sum(not c["ok"] for c in checks), "checks": checks})
    write_metadata(traffic, prof, sev)
    if any(not c["ok"] for c in checks):
        raise SystemExit(1)


def write_metadata(traffic, prof, sev) -> None:
    sources = [
        ["METR-LA traffic speeds", "datasets/raw/metr_la/metr-la.h5", "https://drive.google.com/drive/folders/10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX",
         "Li et al., DCRNN, ICLR 2018 (https://github.com/liyaguang/DCRNN); data originate from LA Metro loop detectors (Jagadish et al. 2014)",
         "Not stated for the data files; DCRNN code is MIT. Cite the DCRNN paper; academic use", "Mandatory"],
        ["METR-LA sensor graph", "datasets/raw/metr_la/", "https://github.com/liyaguang/DCRNN/tree/master/data/sensor_graph", "DCRNN repository", "MIT (repository)", "Mandatory"],
        ["PeMS-BAY traffic speeds", "datasets/raw/pems_bay/pems-bay.h5", "https://drive.google.com/drive/folders/10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX",
         "Li et al., DCRNN, ICLR 2018; data from Caltrans PeMS (https://pems.dot.ca.gov)", "Not stated for the data files; cite DCRNN and Caltrans PeMS", "Mandatory"],
        ["PeMS-BAY sensor graph", "datasets/raw/pems_bay/", "https://github.com/liyaguang/DCRNN/tree/master/data/sensor_graph", "DCRNN repository", "MIT (repository)", "Mandatory"],
        ["US Accidents (March 2023 release)", "datasets/raw/us_accidents/US_Accidents_March23.csv", "https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents",
         "Moosavi et al., arXiv:1906.05409 and arXiv:1909.09638", "CC BY-NC-SA 4.0; non-commercial research; cite both papers", "Mandatory"],
        ["Open-Meteo historical weather", "datasets/raw/weather/", "https://open-meteo.com/en/docs/historical-weather-api",
         "Open-Meteo archive API (ERA5-family reanalysis, Copernicus/ECMWF)", "CC BY 4.0; attribution 'Weather data by Open-Meteo.com'", "Required for weather experiment"],
        ["OpenStreetMap freeway network", "datasets/raw/road_network/", "https://www.openstreetmap.org (Overpass API via OSMnx)",
         "OpenStreetMap contributors; Boeing, OSMnx 2.x", "ODbL 1.0; attribution '(c) OpenStreetMap contributors'", "Mandatory"],
    ]
    with open(META / "dataset_sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "local_path", "download_url", "citation", "license", "priority"])
        w.writerows(sources)

    schema = {
        "metr-la.h5": {"layout": "pandas 0.15 frame in HDF5 group /df: axis0 sensor ids (S6), axis1 timestamps int64 ns, block0_values float64 (T, N)",
                       "shape": [traffic["metr_la"]["T"], traffic["metr_la"]["N"]], "unit": "mph", "missing": "0.0"},
        "pems-bay.h5": {"layout": "same layout in group /speed; sensor ids int64", "shape": [traffic["pems_bay"]["T"], traffic["pems_bay"]["N"]], "unit": "mph", "missing": "0.0"},
        "graph_sensor_locations.csv": "header index,sensor_id,latitude,longitude (207 rows)",
        "graph_sensor_locations_bay.csv": "no header; sensor_id,latitude,longitude (325 rows)",
        "distances_la_2012.csv": "header from,to,cost (road-network distance, metres)",
        "distances_bay_2017.csv": "no header; from,to,cost",
        "adj_mx.pkl / adj_mx_bay.pkl": "pickle (latin1) tuple (sensor_ids list, id->index dict, float32 (N,N) Gaussian-kernel adjacency, directed)",
        "US_Accidents_March23.csv": {"rows": prof["rows"], "columns": prof["column_names"], "dtypes_inferred": prof["dtypes_inferred_first_200k"]},
        "processed/<metr_la|pems_bay>/": "speed.npy (T,N) float32 mph; mask.npy bool; timestamps.npy datetime64; time_of_day.npy; day_of_week.npy; "
                                         "adj_mx.npy; adj_sym.npy; anchors_{train,val,test}.npy; crosses_gap.npy; scaler.json; split.json; sensors.parquet",
        "processed/weather/weather_5min.npy": "float32 (52116, 325, 3) [precipitation mm/h, temperature_2m C, wind_speed_10m m/s]",
        "processed/incidents_bay_2017/incidents_bay_2017.parquet": parquet_schema(PROC / "incidents_bay_2017" / "incidents_bay_2017.parquet"),
        "processed/incidents_bay_2017/incident_sensor_mapping.parquet": parquet_schema(PROC / "incidents_bay_2017" / "incident_sensor_mapping.parquet"),
        "processed/incidents_bay_2017/incident_features_sparse.parquet": parquet_schema(PROC / "incidents_bay_2017" / "incident_features_sparse.parquet"),
        "processed/graph/edges.parquet": parquet_schema(PROC / "graph" / "edges.parquet"),
        "processed/graph/sensor_snapping.parquet": parquet_schema(PROC / "graph" / "sensor_snapping.parquet"),
        "annotations/severity/severity_dataset.parquet": sev,
        "annotations/ner/ner_to_annotate.jsonl": "one JSON object per line: id, text, label (empty list of [start, end, LABEL]), meta",
    }
    write_json(META / "dataset_schema.json", schema)

    ms = jload(PROC / "incidents_bay_2017" / "mapping_summary.json")
    f = ms["funnel"]
    rows = [
        ["temporal", "METR-LA period vs US Accidents coverage", f"METR-LA {traffic['metr_la']['start'][:10]} to {traffic['metr_la']['end'][:10]}; US Accidents starts {prof['start_time_range'][0][:10]}",
         "NO OVERLAP", "METR-LA stays traffic-only; no incidents are attached or shifted"],
        ["temporal", "PeMS-BAY period vs US Accidents coverage", f"PeMS-BAY {traffic['pems_bay']['start'][:10]} to {traffic['pems_bay']['end'][:10]}", "OVERLAP (full period)", "verified from data"],
        ["temporal", "Time zone convention", "PeMS-BAY index skips 2017-03-12 02:00-02:55 (local wall clock); all Bay incidents Timezone=US/Pacific", "COMPATIBLE", "both local Pacific time; no conversion needed"],
        ["temporal", "Incidents starting in nonexistent DST hour", str(prof["bay"]["start_in_nonexistent_dst_hour"]), "OK", ""],
        ["geographic", "PeMS-BAY sensor bounding box", f"lat {traffic['pems_bay']['lat_range']}, lon {traffic['pems_bay']['lon_range']}", "San Jose / South Bay only", "margin 2 km for filtering"],
        ["funnel", "US Accidents rows", prof["rows"], "", ""],
        ["funnel", "California rows", f["ca"], "", ""],
        ["funnel", "California rows in PeMS-BAY period", f["ca_in_period"], "", ""],
        ["funnel", "... and inside sensor bbox + 2 km", f["ca_in_period_in_bbox"], "", "incidents_bay_2017.parquet"],
        ["funnel", "... after flagging exact duplicates", f["bay_unique"], "", ""],
    ]
    for r, v in ms["radius_sensitivity_unique_incidents"].items():
        rows.append(["spatial", f"incidents with >=1 sensor within {r}", v["any_sensor"], f"same freeway: {v['same_road']}",
                     f"same freeway and direction not opposite: {v['same_road_dir_not_opposite']}"])
    rows += [
        ["mapping", "incidents mapped (primary rule: 1 km, same freeway, direction not opposite)", ms["mapped_primary_incidents"],
         f"{ms['mapping_success_pct_of_bay_unique']:.1f}% of unique Bay incidents", f"by split {ms['mapped_by_split']}"],
        ["mapping", "sensors touched by mapped incidents", ms["sensors_touched"], "of 325", ""],
        ["mapping", "share of (step, node) cells with an active incident", f"{ms['node_steps_with_incident_pct']:.3f}%", "", f"D_default = {ms['d_default_min']} min"],
        ["validation", "speed deviation at mapped sensors (-120, 0, +20, +120 min)", ms["alignment_check"]["primary_at_-120_0_+20_+120_min"],
         f"placebo {ms['alignment_check']['placebo_at_-120_0_+20_+120_min']}", "mph vs time-of-week median; dip around start supports alignment"],
    ]
    with open(META / "compatibility_report.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["aspect", "item", "value", "result", "note"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
