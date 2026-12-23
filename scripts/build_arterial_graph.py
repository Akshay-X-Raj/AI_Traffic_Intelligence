"""Download the arterial roads (OSM primary / secondary and their links) for the PeMS-BAY routing extension E9b
(improvement work, 27 Nov 2026). The freeway graph from build_road_graph.py is not changed.

Same bounding box as the freeway graph (graph_metadata.json). The arterials are downloaded UNsimplified, then
simplified with every node that also exists in the freeway graph kept as an endpoint, so freeway ramps and arterials
meet at shared OSM nodes (a ramp usually ends in the middle of an arterial chain, which plain simplification would
remove).
Speeds: OSM maxspeed where tagged, else 64 km/h (primary), 56 (secondary), 40 (links): posted-speed estimates; the
routing experiment scales them by a signal/congestion factor.

Outputs
  datasets/raw/road_network/osm_cache/                        Overpass responses (OSMnx cache)
  datasets/processed/graph/arterial_edges.parquet             u, v, key, highway, name, maxspeed, length, speed_kph, geometry_wkt
  datasets/processed/graph/arterial_nodes.parquet             osmid, lon, lat
  datasets/processed/graph/arterial_metadata.json
Usage: python scripts/build_arterial_graph.py
"""
from __future__ import annotations

import json
import time

import pandas as pd

from build_road_graph import as_list
from common import PROC, RAW, get_logger, write_json

log = get_logger("build_arterial_graph")
FILTER = '["highway"~"^(primary|primary_link|secondary|secondary_link)$"]'
HWY_SPEEDS = {"primary": 64, "primary_link": 40, "secondary": 56, "secondary_link": 40}  # km/h


def main() -> None:
    import networkx as nx
    import osmnx as ox
    raw_dir, out = RAW / "road_network", PROC / "graph"
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(raw_dir / "osm_cache")
    ox.settings.log_console = False
    meta = json.loads((out / "graph_metadata.json").read_text())
    bbox = tuple(meta["bbox_left_bottom_right_top"])
    fw_nodes = set(pd.read_parquet(out / "nodes.parquet").osmid)
    t0 = time.time()
    G = ox.graph_from_bbox(bbox, custom_filter=FILTER, simplify=False, retain_all=True)
    log.info("downloaded: %d nodes, %d edges in %.1fs", len(G.nodes), len(G.edges), time.time() - t0)
    nx.set_node_attributes(G, {n: True for n in G.nodes if n in fw_nodes}, "shared")  # presence, not value, makes an endpoint
    G = ox.simplification.simplify_graph(G, node_attrs_include=["shared"])
    G = ox.routing.add_edge_speeds(G, hwy_speeds=HWY_SPEEDS, fallback=48)
    nodes, edges = ox.convert.graph_to_gdfs(G)
    nodes, edges = nodes.reset_index(), edges.reset_index()
    e = edges.copy()
    for c in ("osmid", "highway", "name", "maxspeed", "lanes", "ref"):
        if c in e:
            e[c] = e[c].map(lambda v: ";".join(map(str, as_list(v))))
    e["geometry_wkt"] = edges.geometry.to_wkt()
    keep = [c for c in ("u", "v", "key", "osmid", "highway", "ref", "name", "lanes", "maxspeed", "length", "speed_kph",
                        "geometry_wkt") if c in e]
    e[keep].to_parquet(out / "arterial_edges.parquet", index=False)
    nodes[["osmid", "x", "y"]].rename(columns={"x": "lon", "y": "lat"}).to_parquet(out / "arterial_nodes.parquet", index=False)
    shared = sorted(set(nodes.osmid) & fw_nodes)
    write_json(out / "arterial_metadata.json", {
        "source": "OpenStreetMap via Overpass API (OSMnx 2.1.2); (c) OpenStreetMap contributors, ODbL 1.0",
        "custom_filter": FILTER, "bbox_left_bottom_right_top": bbox, "downloaded_utc": pd.Timestamp.now("UTC").isoformat(),
        "nodes": len(nodes), "edges": len(edges), "nodes_shared_with_freeway_graph": len(shared),
        "edges_by_highway": e.highway.value_counts().to_dict(), "total_length_km": float(edges["length"].sum() / 1000),
        "maxspeed_tagged_share": float((e.maxspeed != "").mean()), "hwy_speeds_kph": HWY_SPEEDS, "fallback_kph": 48})
    log.info("simplified: %d nodes, %d edges, %d shared with the freeway graph", len(nodes), len(edges), len(shared))


if __name__ == "__main__":
    main()
