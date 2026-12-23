"""Experiment E9b: the E9 routing replay on freeways + arterials (improvement work, 27 Nov 2026).

Why: on the freeway-only graph even the oracle saves only 0.19 % at peak, because there are few alternative routes.
E9b adds the alternatives a driver really has: OSM primary / secondary roads and links
(scripts/build_arterial_graph.py) and the signalised Santa Clara expressways that E9 left out (trunk edges without a
freeway route number).

The arterials have no sensors, so their speed is an ASSUMPTION: a static f x posted speed (OSM maxspeed, else 64 /
56 / 40 km/h for primary / secondary / links, 72 km/h for expressways), the same in every strategy and in the replayed
"truth". f stands for signal delay and urban congestion; results are reported for f = 0.5, 0.65 and 0.8. Therefore
E9b measures how much the freeway FORECAST helps when a driver can leave the freeway, not how good arterial
forecasting is. Freeway edges, sensor mapping, forecasts, strategies and the 1,000 queries (results/routing/
queries.csv) are exactly those of E9, so the two experiments are paired query by query.
Network: freeway routing edges (E9, same order, so the sensor mapping rows are unchanged) + arterial edges inside the
largest strongly connected component of the union.
Outputs: results/routing/E9b_f<f>/ (routes.csv, E9_summary.csv, E9_h3.csv, routing_eval.md, eta_eval.md) and
results/routing/E9b_summary.md.
    python -m src.routing.arterial_eval [--factors 0.5 0.65 0.8] [--n-boot 2000]
"""
from __future__ import annotations

import argparse
import json

import networkx as nx
import numpy as np
import pandas as pd

from src import PROC, RESULTS
from src.routing.edge_speeds import KPH_TO_MPH, edge_free_flow, mapping, sensor_tables
from src.routing.graph import GDIR, routing_edges
from src.routing.replay_eval import PRED, replay_queries, summarise
from src.routing.strategies import H_FCST, MODELS, SliceBuilder
from src.routing.td_dijkstra import Net

OUT = RESULTS / "routing"
EXPRESSWAY_KPH = 72.0


def arterial_layer() -> pd.DataFrame:
    """Arterial + expressway edges (u, v, key, length, posted_mph, kind)."""
    a = pd.read_parquet(GDIR / "arterial_edges.parquet")
    a = a.assign(posted_mph=a.speed_kph * KPH_TO_MPH, kind=a.highway.str.split(";").str[0])
    fw = pd.read_parquet(GDIR / "edges.parquet")
    used = routing_edges()
    used_keys = set(zip(used.u, used.v, used.key))
    x = fw[~fw.highway.str.contains("motorway") & (fw.route_keys == "")]
    x = x[[k not in used_keys for k in zip(x.u, x.v, x.key)]]
    x = x.assign(posted_mph=np.where(x.maxspeed != "", x.speed_kph, EXPRESSWAY_KPH) * KPH_TO_MPH, kind="expressway")
    cols = ["u", "v", "key", "length", "posted_mph", "kind"]
    return pd.concat([a[cols], x[cols]], ignore_index=True)


def network():
    """(edges [freeway first], number of freeway edges, info dict)."""
    fw = routing_edges()[["u", "v", "key", "length"]].assign(posted_mph=np.nan, kind="freeway")
    art = arterial_layer()
    G = nx.DiGraph()
    G.add_edges_from(zip(fw.u, fw.v))
    G.add_edges_from(zip(art.u, art.v))
    scc = max(nx.strongly_connected_components(G), key=len)
    missing = (set(fw.u) | set(fw.v)) - scc
    assert not missing, f"{len(missing)} freeway nodes fall outside the joint strongly connected component"
    art_in = art[art.u.isin(scc) & art.v.isin(scc)]
    e = pd.concat([fw, art_in], ignore_index=True)
    info = {"freeway_edges": len(fw), "arterial_edges": int(len(art_in)), "arterial_edges_dropped_outside_scc": int(len(art) - len(art_in)),
            "arterial_km_by_kind": (art_in.groupby("kind").length.sum() / 1000).round(1).to_dict(), "nodes": len(scc)}
    return e, len(fw), info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--factors", type=float, nargs="+", default=[0.5, 0.65, 0.8])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    e, n_fw, info = network()
    print(json.dumps(info, indent=1), flush=True)
    L = e.length.to_numpy()
    net = Net(e.u.to_numpy(), e.v.to_numpy())
    W, c, src_fw = mapping()
    filled, ha_tab, ff_s, tow = sensor_tables()
    ff_fw = edge_free_flow()
    zs = {k: np.load(PRED / f"{v}.npz") for k, v in MODELS.items()}
    anchors = zs["stgcn"]["anchors"].astype(np.int64)
    sb = SliceBuilder(filled, ha_tab, tow, ff_s, {k: z["y_hat"][:, :H_FCST] for k, z in zs.items()}, anchors)
    q = pd.read_csv(OUT / "queries.csv", parse_dates=["depart", "day"])
    n_art = len(e) - n_fw
    W_ext = np.vstack([W, np.zeros((n_art, W.shape[1]))])
    src = np.concatenate([src_fw, np.full(n_art, 3, np.int8)])
    is_art = src == 3
    rows = []
    for f in a.factors:
        out = OUT / f"E9b_f{f}"
        out.mkdir(parents=True, exist_ok=True)
        c_ext = np.concatenate([c, f * e.posted_mph.to_numpy()[n_fw:]])
        ff_edge = np.concatenate([ff_fw, f * e.posted_mph.to_numpy()[n_fw:]])
        speeds = lambda sp, c_ext=c_ext: sp @ W_ext.T + c_ext
        print(f"factor {f}: routing {len(q)} queries", flush=True)
        R = replay_queries(q, net, L, speeds, ff_edge, src, sb)
        R["share_arterial"] = [L[list(map(int, p.split()))][is_art[list(map(int, p.split()))]].sum() / l
                               for p, l in zip(R.path, R.length_m)]
        R.to_csv(out / "routes.csv", index=False)
        summarise(R, q, a.n_boot, a.seed, out)
        rows.append(R.assign(factor=f))
    write_summary(pd.concat(rows), q, info)


def write_summary(R: pd.DataFrame, q: pd.DataFrame, info: dict) -> None:
    fw = pd.read_csv(OUT / "routes.csv")
    lines = ["# E9b: routing replay on freeways + arterials (PeMS-BAY test split)", "",
             "Generated by `src/routing/arterial_eval.py`. Same 1,000 queries, strategies and freeway data as E9; arterial "
             "speeds are an assumed static f x posted speed (no sensors), identical in the plan and the replayed truth. "
             "Reductions are paired per query; 95 % intervals from 2,000 bootstrap resamples of departure days (per-factor "
             "files `E9b_f<f>/routing_eval.md`).", "",
             f"Network: {info['freeway_edges']} freeway edges + {info['arterial_edges']} arterial edges "
             f"({info['arterial_km_by_kind']} km); {info['nodes']} nodes.", ""]
    rows = []
    for f, g in R.groupby("factor"):
        h3 = pd.read_csv(OUT / f"E9b_f{f}" / "E9_h3.csv")
        pick = lambda b, s, sub: h3[(h3.baseline == b) & (h3.strategy == s) & (h3.subset == sub)].iloc[0]
        for sub in ("all", "weekday peak"):
            ids = q.qid if sub == "all" else q.qid[q.stratum == sub]
            gg = g[g.qid.isin(ids)]
            o, s = pick("reactive", "oracle", sub), pick("reactive", "STGCN predictive", sub)
            hs = pick("HA predictive", "STGCN predictive", sub)
            fwr = fw[(fw.strategy == "reactive") & fw.qid.isin(ids)].set_index("qid").realised_s
            ar = gg[gg.strategy == "reactive"].set_index("qid").realised_s
            eta = gg.pivot(index="qid", columns="strategy", values="eta_err_s")
            rows.append({"f": f, "subset": sub,
                         "reactive: trips using arterials %": round(100 * (gg[gg.strategy == "reactive"].share_arterial > 0).mean(), 1),
                         "reactive: arterial share of km %": round(100 * gg[gg.strategy == "reactive"].share_arterial.mean(), 1),
                         "reactive vs freeway-only reactive, time saved %": round(100 * (1 - ar.sum() / fwr.loc[ar.index].sum()), 2),
                         "oracle vs reactive %": f"{o.mean_reduction_pct:+.2f} [{o.ci_low:+.2f}, {o.ci_high:+.2f}]",
                         "STGCN vs reactive %": f"{s.mean_reduction_pct:+.2f} [{s.ci_low:+.2f}, {s.ci_high:+.2f}]",
                         "STGCN vs HA %": f"{hs.mean_reduction_pct:+.2f} [{hs.ci_low:+.2f}, {hs.ci_high:+.2f}]",
                         "routes differ STGCN vs reactive %": s.routes_differ_pct,
                         "ETA error s (reactive / HA / STGCN)": f"{eta['reactive'].mean():.1f} / {eta['HA predictive'].mean():.1f} / {eta['STGCN predictive'].mean():.1f}"})
    t = pd.DataFrame(rows)
    lines += [t.to_markdown(index=False), "",
              "For comparison, freeway-only E9 (all queries): oracle vs reactive +0.09 %, STGCN vs reactive −0.01 %; "
              "weekday peak +0.19 % / −0.05 %.", ""]
    (OUT / "E9b_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
