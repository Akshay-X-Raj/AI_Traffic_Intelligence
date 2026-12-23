"""Freeway routing graph for PeMS-BAY (blueprint 13.1) and direction-aware sensor snapping (blueprint 13.2).

Routing graph: the OSM edges of datasets/processed/graph/edges.parquet whose highway tag contains "motorway" or that
carry a freeway route number (route_keys), restricted to the largest strongly connected component. The other trunk
edges are Santa Clara County's signalised expressways (Lawrence, Central, San Tomas, ...): they have no sensors, and
OSMnx's default 90 km/h would make them look like free-flowing shortcuts, so they are left out ("freeway-network
routing", blueprint 13.1).

Snapping: the data stage snapped every sensor to its nearest edge, ignoring heading; 310 of 325 sensors have the
opposite carriageway within 30 m. Here each sensor is snapped to a mainline candidate edge within 40 m (projected,
EPSG:32610), choosing the carriageway whose local direction agrees with the sensor's directed neighbours in the DCRNN
road distances (distances_bay_2017.csv): for every pair with a directed road distance A -> B of at most 3 km, the
geographic direction A -> B should be A's travel direction (and B's). Sensors without such neighbours keep the
nearest candidate and are flagged. Check: for neighbour pairs, the OSM network distance between the two snapped
points is compared with the DCRNN distance.
Usage: python -m src.routing.graph   (writes datasets/processed/graph/sensor_edges_directed.parquet + routing_graph.json)
"""
from __future__ import annotations

import json
from functools import lru_cache

import networkx as nx
import numpy as np
import pandas as pd
from pyproj import Transformer
import shapely
from shapely import wkt
from shapely.geometry import Point
from shapely.strtree import STRtree

from src import PROC, ROOT

GDIR = PROC / "graph"
_proj = Transformer.from_crs("EPSG:4326", "EPSG:32610", always_xy=True).transform


def routing_edges() -> pd.DataFrame:
    """Edges of the freeway routing graph (largest strongly connected component)."""
    e = pd.read_parquet(GDIR / "edges.parquet")
    e = e[e.highway.str.contains("motorway") | (e.route_keys != "")].copy()
    G = nx.MultiDiGraph()
    G.add_edges_from(zip(e.u, e.v, e.key))
    scc = max(nx.strongly_connected_components(G), key=len)
    e = e[e.u.isin(scc) & e.v.isin(scc)].reset_index(drop=True)
    e["mainline"] = ~e.highway.str.contains("link")
    return e


@lru_cache(maxsize=1)
def load_graph() -> tuple[nx.MultiDiGraph, pd.DataFrame, pd.DataFrame]:
    """(G, edges, nodes). G edges carry 'eid' = row index into edges; nodes carry lon / lat."""
    e = routing_edges()
    n = pd.read_parquet(GDIR / "nodes.parquet").set_index("osmid")
    G = nx.MultiDiGraph()
    for i, r in enumerate(e.itertuples()):
        G.add_edge(r.u, r.v, r.key, eid=i, length=r.length)
    for nid in G.nodes:
        G.nodes[nid]["lon"], G.nodes[nid]["lat"] = n.at[nid, "lon"], n.at[nid, "lat"]
    return G, e, n


def _unit(a):
    a = np.asarray(a, float)
    nrm = np.linalg.norm(a)
    return a / nrm if nrm > 0 else a


def snap_sensors(max_dist=40.0, nb_max=3000.0) -> pd.DataFrame:
    G, e, _ = load_graph()
    sensors = pd.read_parquet(PROC / "pems_bay" / "sensors.parquet")
    geoms = [shapely.transform(wkt.loads(g), lambda c: np.column_stack(_proj(c[:, 0], c[:, 1]))) for g in e.geometry_wkt]
    tree = STRtree(geoms)
    pts = [Point(*_proj(lo, la)) for lo, la in zip(sensors.longitude, sensors.latitude)]
    xy = np.array([[p.x, p.y] for p in pts])
    sid = list(sensors.sensor_id.astype(str))
    pos = {s: i for i, s in enumerate(sid)}
    dist = pd.read_csv(ROOT / "datasets" / "raw" / "pems_bay" / "distances_bay_2017.csv", header=None, names=["a", "b", "d"],
                       dtype={"a": str, "b": str})
    dist = dist[(dist.a != dist.b) & (dist.d <= nb_max) & dist.a.isin(pos) & dist.b.isin(pos)]
    # pairs listed in both directions within nb_max are co-located stations (often 3-15 m apart on opposite
    # carriageways); they carry no direction information, so only one-directional pairs are used
    both = set(zip(dist.a, dist.b)) & set(zip(dist.b, dist.a))
    dist = dist[[(a, b) not in both for a, b in zip(dist.a, dist.b)]]
    # travel-direction vector per sensor from its directed neighbours (weighted by 1 / distance)
    dirv = np.zeros((len(sid), 2))
    nnb = np.zeros(len(sid), int)
    for a, b, d in dist.itertuples(index=False):
        u = _unit(xy[pos[b]] - xy[pos[a]]) / max(d, 100.0)
        dirv[pos[a]] += u; dirv[pos[b]] += u
        nnb[pos[a]] += 1; nnb[pos[b]] += 1
    rows = []
    for i, p in enumerate(pts):
        cand = [j for j in tree.query(p.buffer(max_dist)) if geoms[j].distance(p) <= max_dist]
        main = [j for j in cand if e.mainline.iat[j]]
        cand = main or cand
        if not cand:
            rows.append({"node_idx": i, "sensor_id": sid[i], "eid": -1})
            continue
        info = []
        for j in cand:
            g = geoms[j]
            s = g.project(p)
            a, b = g.interpolate(max(s - 15, 0)), g.interpolate(min(s + 15, g.length))
            tdir = _unit([b.x - a.x, b.y - a.y])
            info.append((j, g.distance(p), s / g.length if g.length else 0.0, tdir))
        near = min(info, key=lambda t: t[1])
        if nnb[i] and np.linalg.norm(dirv[i]) > 0:
            v = _unit(dirv[i])
            best = max(info, key=lambda t: (round(float(t[3] @ v), 1), -t[1]))
            score = float(best[3] @ v)
        else:
            best, score = near, np.nan
        rows.append({"node_idx": i, "sensor_id": sid[i], "eid": best[0], "frac": best[2], "snap_dist_m": best[1],
                     "dir_score": score, "n_neighbours": int(nnb[i]), "nearest_eid": near[0],
                     "_cand": [(j, f, dd) for j, dd, f, _ in info]})
    snap = pd.DataFrame(rows)
    # refinement: per sensor, the candidate that makes most of its DCRNN neighbour pairs consistent (others fixed)
    nbrs = {}
    for a, b, d in dist.itertuples(index=False):
        nbrs.setdefault(a, []).append((a, b, d)); nbrs.setdefault(b, []).append((a, b, d))
    snap["refined"] = False
    for _ in range(3):
        changed = 0
        cur = {r.sensor_id: (r.eid, r.frac) for r in snap.itertuples() if r.eid >= 0}
        for k, r in snap.iterrows():
            if r.eid < 0 or len(r._cand) < 2 or r.sensor_id not in nbrs:
                continue
            def n_ok(eid, frac):
                pos_ = dict(cur); pos_[r.sensor_id] = (eid, frac)
                return sum(_consistent(G, e, pos_, a, b, d) for a, b, d in nbrs[r.sensor_id])
            base = n_ok(r.eid, r.frac)
            alt = max(r._cand, key=lambda c: (n_ok(c[0], c[1]), -c[2]))
            if alt[0] != r.eid and n_ok(alt[0], alt[1]) > base:
                snap.loc[k, ["eid", "frac", "snap_dist_m"]] = [alt[0], alt[1], alt[2]]
                snap.loc[k, "refined"] = True
                cur[r.sensor_id] = (alt[0], alt[1])
                changed += 1
        if not changed:
            break
    ok = snap.eid >= 0
    for c in ("u", "v", "key", "route_keys", "ref"):
        snap.loc[ok, c] = e[c].to_numpy()[snap.eid[ok].astype(int)]
    snap["changed_from_nearest"] = ok & (snap.eid != snap.nearest_eid)
    snap["direction_verified"] = ok & (snap.n_neighbours > 0) & (snap.dir_score > 0.5)
    return snap.drop(columns="_cand"), dist


def _netdist(G, e, pa, pb) -> float:
    (ea, fa), (eb, fb) = pa, pb
    la, lb = e.length.iat[ea], e.length.iat[eb]
    if ea == eb and fb >= fa:
        return (fb - fa) * la
    try:
        mid = nx.shortest_path_length(G, e.v.iat[ea], e.u.iat[eb], weight="length")
    except nx.NetworkXNoPath:
        return np.inf
    return (1 - fa) * la + mid + fb * lb


def _consistent(G, e, pos_, a, b, d) -> bool:
    if a not in pos_ or b not in pos_:
        return False
    return abs(_netdist(G, e, pos_[a], pos_[b]) - d) <= max(300.0, 0.2 * d)


def check_pairs(snap: pd.DataFrame, dist: pd.DataFrame) -> pd.DataFrame:
    """OSM network distance between the snapped points of DCRNN neighbour pairs vs the DCRNN road distance."""
    G, e, _ = load_graph()
    pos_ = {r.sensor_id: (int(r.eid), r.frac) for r in snap.itertuples() if r.eid >= 0}
    out = [{"a": a, "b": b, "dcrnn_m": d, "osm_m": _netdist(G, e, pos_[a], pos_[b])}
           for a, b, d in dist.itertuples(index=False) if a in pos_ and b in pos_]
    return pd.DataFrame(out)


def main() -> None:
    G, e, _ = load_graph()
    snap, dist = snap_sensors()
    pairs = check_pairs(snap, dist)
    ok = (pairs.osm_m - pairs.dcrnn_m).abs() <= np.maximum(300, 0.2 * pairs.dcrnn_m)
    snap.to_parquet(GDIR / "sensor_edges_directed.parquet", index=False)
    summ = {
        "routing_graph": {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "length_km": round(e.length.sum() / 1000, 1),
                          "rule": "highway contains 'motorway' or has a freeway route number; largest strongly connected component"},
        "sensors": len(snap), "snapped": int((snap.eid >= 0).sum()),
        "changed_edge_vs_nearest": int(snap.changed_from_nearest.sum()),
        "changed_by_pair_refinement": int(snap.refined.sum()),
        "direction_verified": int(snap.direction_verified.sum()),
        "neighbour_pairs_checked": len(pairs), "pairs_network_distance_within_20pct_or_300m": int(ok.sum()),
        "pairs_unreachable": int(np.isinf(pairs.osm_m).sum()),
        "sensors_per_edge_max": int(snap[snap.eid >= 0].groupby("eid").size().max()),
    }
    (GDIR / "routing_graph.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    pairs.to_csv(GDIR / "snap_pair_check.csv", index=False)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
