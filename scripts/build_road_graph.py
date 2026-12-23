"""Download the PeMS-BAY freeway network from OpenStreetMap (OSMnx), attach free-flow speeds, snap sensors.

Follows blueprint Section 13.1-13.2: freeway classes only (motorway, motorway_link, trunk, trunk_link), downloaded
once, saved as GraphML; sensors snapped to the nearest directed edge in UTM 10N (EPSG:32610).

Outputs
  datasets/raw/road_network/osm_cache/                Overpass responses as received (OSMnx cache)
  datasets/raw/road_network/bay_freeway_osm.graphml    simplified OSM graph as downloaded (no derived attributes)
  datasets/processed/graph/bay_freeway.graphml         + speed_kph, travel_time, bearing
  datasets/processed/graph/nodes.parquet, edges.parquet (edges carry WKT geometry)
  datasets/processed/graph/sensor_snapping.parquet     sensor -> (u, v, key), distance, road keys, bearing, flags
  datasets/processed/graph/graph_metadata.json
Usage: python scripts/build_road_graph.py [--margin-km 3]
"""
from __future__ import annotations

import argparse
import re
import time

import numpy as np
import pandas as pd

from common import PROC, RAW, get_logger, write_json

log = get_logger("build_road_graph")
FILTER = '["highway"~"motorway|motorway_link|trunk|trunk_link"]'
HWY_SPEEDS = {"motorway": 105, "motorway_link": 70, "trunk": 90, "trunk_link": 60}  # km/h, blueprint 13.1
CRS_UTM = "EPSG:32610"

# Named freeways in the study area -> route keys, so OSM 'name' tags and US Accidents 'Street' values that use
# names instead of numbers still match. Sources: OSM name tags inside the bbox (checked in the output edges).
NAMED = {"bayshore": "US101", "junipero serra": "I280", "sinclair": "I280", "nimitz": "I880", "west valley": "SR85",
         "guadalupe": "SR87", "stevens creek fwy": "SR85", "southwest": "I280"}


def route_keys(text: str) -> set[str]:
    """Normalise route identifiers: 'I-280 N', 'I 280', 'US 101', 'CA-85', 'SR 87', 'State Route 237' -> I280, US101, SR85..."""
    if not isinstance(text, str) or not text:
        return set()
    t = text.upper()
    keys = set()
    for pre, num in re.findall(r"\b(I|INTERSTATE|US|CA|SR|STATE ROUTE|HWY|HIGHWAY)[- ]?(\d{1,3})\b", t):
        p = "I" if pre in ("I", "INTERSTATE") else "US" if pre == "US" else "SR"
        keys.add(f"{p}{int(num)}")
    low = text.lower()
    for name, k in NAMED.items():
        if name in low and ("fwy" in low or "freeway" in low or "expy" not in low and "pkwy" in low or "hwy" in low):
            keys.add(k)
    return keys


def as_list(v):
    return v if isinstance(v, list) else [] if v is None or (isinstance(v, float) and np.isnan(v)) else [v]


def main() -> None:
    import geopandas as gpd
    import osmnx as ox
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin-km", type=float, default=3.0)
    a = ap.parse_args()
    raw_dir, out = RAW / "road_network", PROC / "graph"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(raw_dir / "osm_cache")
    ox.settings.log_console = False

    s = pd.read_parquet(PROC / "pems_bay" / "sensors.parquet")
    lat0 = s.latitude.mean()
    dlat, dlon = a.margin_km / 111.32, a.margin_km / (111.32 * np.cos(np.radians(lat0)))
    bbox = (s.longitude.min() - dlon, s.latitude.min() - dlat, s.longitude.max() + dlon, s.latitude.max() + dlat)
    log.info("bbox (left, bottom, right, top) = %s", bbox)
    t0 = time.time()
    G = ox.graph_from_bbox(bbox, custom_filter=FILTER, simplify=True, retain_all=False)
    log.info("downloaded: %d nodes, %d edges in %.1fs", len(G.nodes), len(G.edges), time.time() - t0)
    ox.io.save_graphml(G, raw_dir / "bay_freeway_osm.graphml")

    G = ox.routing.add_edge_speeds(G, hwy_speeds=HWY_SPEEDS, fallback=50)
    G = ox.routing.add_edge_travel_times(G)
    G = ox.bearing.add_edge_bearings(G)
    ox.io.save_graphml(G, out / "bay_freeway.graphml")
    t1 = time.time()
    ox.io.load_graphml(out / "bay_freeway.graphml")
    load_s = time.time() - t1

    nodes, edges = ox.convert.graph_to_gdfs(G)
    nodes = nodes.reset_index()
    edges = edges.reset_index()
    nodes[["osmid", "x", "y", "street_count"]].rename(columns={"x": "lon", "y": "lat"}).to_parquet(out / "nodes.parquet", index=False)
    e = edges.copy()
    for c in ("osmid", "highway", "ref", "name", "lanes", "maxspeed", "reversed"):
        if c in e:
            e[c] = e[c].map(lambda v: ";".join(map(str, as_list(v))))
    e["route_keys"] = [";".join(sorted(route_keys(r) | route_keys(n))) for r, n in zip(e.get("ref", ""), e.get("name", ""))]
    e["geometry_wkt"] = edges.geometry.to_wkt()
    keep = [c for c in ("u", "v", "key", "osmid", "highway", "ref", "name", "route_keys", "oneway", "reversed", "lanes",
                        "maxspeed", "length", "speed_kph", "travel_time", "bearing", "geometry_wkt") if c in e]
    e[keep].to_parquet(out / "edges.parquet", index=False)

    # Sensor snapping in metres. Nearest edge by Euclidean distance (ignores heading); ambiguity flag when an
    # edge of roughly opposite bearing lies within 30 m of the chosen distance (other carriageway).
    Gp = ox.projection.project_graph(G, to_crs=CRS_UTM)
    sp = gpd.GeoDataFrame(s, geometry=gpd.points_from_xy(s.longitude, s.latitude), crs="EPSG:4326").to_crs(CRS_UTM)
    ne, dist = ox.distance.nearest_edges(Gp, sp.geometry.x.to_numpy(), sp.geometry.y.to_numpy(), return_dist=True)
    ep = ox.convert.graph_to_gdfs(Gp, nodes=False).reset_index()
    sidx = ep.sindex
    rows = []
    for i, (pt, (u, v, k), d) in enumerate(zip(sp.geometry, ne, dist)):
        ed = G.edges[u, v, k]
        b = ed.get("bearing", np.nan)
        cand = ep.iloc[sidx.query(pt.buffer(d + 30))]
        cand = cand.assign(dd=cand.distance(pt))
        opp = cand[(cand.dd <= d + 30) & (((cand.bearing - b + 180) % 360 - 180).abs() > 135)]
        rk = route_keys(";".join(map(str, as_list(ed.get("ref")))) + " " + ";".join(map(str, as_list(ed.get("name")))))
        rows.append({"node_idx": int(s.node_idx[i]), "sensor_id": s.sensor_id[i], "u": int(u), "v": int(v), "key": int(k),
                     "snap_dist_m": float(d), "highway": ";".join(map(str, as_list(ed.get("highway")))),
                     "ref": ";".join(map(str, as_list(ed.get("ref")))), "name": ";".join(map(str, as_list(ed.get("name")))),
                     "route_keys": ";".join(sorted(rk)), "edge_bearing": float(b), "far_snap_gt_50m": bool(d > 50),
                     "opposite_carriageway_within_30m": bool(len(opp) > 0)})
    snap = pd.DataFrame(rows)
    snap.to_parquet(out / "sensor_snapping.parquet", index=False)

    hw = edges["highway"].map(lambda v: ";".join(map(str, as_list(v)))).value_counts().to_dict()
    write_json(out / "graph_metadata.json", {
        "source": "OpenStreetMap via Overpass API (OSMnx 2.1.2); (c) OpenStreetMap contributors, ODbL 1.0",
        "custom_filter": FILTER, "bbox_left_bottom_right_top": bbox, "margin_km": a.margin_km, "simplify": True,
        "downloaded_utc": pd.Timestamp.now("UTC").isoformat(), "nodes": len(G.nodes), "edges": len(G.edges),
        "edges_by_highway": hw, "oneway_edges": int(edges["oneway"].astype(bool).sum()),
        "total_length_km": float(edges["length"].sum() / 1000), "graphml_bytes": (out / "bay_freeway.graphml").stat().st_size,
        "graphml_load_seconds": round(load_s, 2), "hwy_speeds_kph": HWY_SPEEDS, "fallback_kph": 50,
        "weakly_connected_components": int(__import__("networkx").number_weakly_connected_components(G)),
        "sensor_snapping": {"n": len(snap), "median_dist_m": float(snap.snap_dist_m.median()),
                            "p95_dist_m": float(snap.snap_dist_m.quantile(0.95)), "max_dist_m": float(snap.snap_dist_m.max()),
                            "over_50m": int(snap.far_snap_gt_50m.sum()),
                            "opposite_carriageway_ambiguous": int(snap.opposite_carriageway_within_30m.sum()),
                            "sensors_without_route_key": int((snap.route_keys == "").sum()),
                            "route_key_counts": snap.route_keys.value_counts().to_dict()},
        "limitations": ["Released PeMS-BAY location files have no freeway or direction fields; road identity comes from the "
                        "snapped OSM edge and must be hand-checked on a map (blueprint 13.2).",
                        "Snapping minimises distance and ignores heading; sensors flagged opposite_carriageway_within_30m "
                        "may be on the wrong carriageway."],
    })
    log.info("snapping: median %.1f m, >50 m: %d, ambiguous: %d", snap.snap_dist_m.median(), snap.far_snap_gt_50m.sum(),
             snap.opposite_carriageway_within_30m.sum())


if __name__ == "__main__":
    main()
