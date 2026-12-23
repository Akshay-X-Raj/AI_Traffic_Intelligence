"""Experiment E9: reactive vs predictive routing by ground-truth replay on the PeMS-BAY test split (blueprint 13.7-13.9,
19.3; Tables R11-R12). Open-loop replay for one marginal vehicle on historical freeway sensor data.

Queries: 1,000 (origin, destination, departure) triples, seed 0. Origins / destinations are endpoints of sensored
edges; free-flow trip-time bands 10-20, 20-40 and > 40 min; departures are test-split anchors (rows whose 12 input
steps and next 24 steps lie in the test split), stratified into weekday peak (07-10, 16-19), weekday off-peak and
weekend (equal quotas; within each, equal quotas per band, filled from the shorter bands when a band runs out).

Strategies (what each may see when choosing the route; slice k = 5-minute step after departure):
  free-flow         OSM / sensor free-flow speeds, static
  reactive          speeds observed at departure (slice 0), frozen
  single-horizon    one STGCN 15-min forecast snapshot, static Dijkstra (the synopsis's method)
  HA predictive     observed slice 0, then the historical time-of-week mean (training rows) for every later slice
  STGCN predictive  observed slice 0, STGCN forecasts for slices 1-6 (30 min), then the time-of-week mean
  STGCN + NLP       same with the E4 all-nine-channel incident model
  oracle            the true speeds of every slice (lower bound)
STGCN models: seed 0 of the selected configuration. Forecasts are clipped to [5 mph, 1.1 x free-flow]. Every route
is scored by replaying it through the true (filled) speeds with the same entry-time rule (td_dijkstra.replay).
Outputs: results/routing/{queries,routes}.csv, E9_summary.csv, E9_h3.csv, routing_eval.md.
    python -m src.routing.replay_eval [--n 1000] [--seed 0] [--n-boot 2000]
"""
from __future__ import annotations

import argparse
import json

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src import PROC, RESULTS
from src.routing.edge_speeds import edge_free_flow, edge_speeds, mapping, sensor_tables, travel_time_s
from src.routing.graph import load_graph
from src.routing.strategies import H_FCST, KMAX, MODELS, STRATS, SliceBuilder
from src.routing.td_dijkstra import Net, replay, td_dijkstra

PRED = RESULTS / "predictions" / "pems_bay"
BANDS = [(600, 1200, "10-20 min"), (1200, 2400, "20-40 min"), (2400, np.inf, "> 40 min")]


def is_peak(ts):
    ts = pd.DatetimeIndex(ts)
    return np.asarray((ts.dayofweek < 5) & (((ts.hour >= 7) & (ts.hour < 10)) | ((ts.hour >= 16) & (ts.hour < 19))))


def sample_queries(n, seed, net, L, ff_tt, src_cls, anchors, ts):
    rng = np.random.default_rng(seed)
    _, e, _ = load_graph()
    nodes = sorted(set(e.u[src_cls == 0]) | set(e.v[src_cls == 0]))
    G = nx.DiGraph()
    for i, (a, b) in enumerate(zip(net.u, net.v)):
        if not G.has_edge(a, b) or G[a][b]["w"] > ff_tt[i]:
            G.add_edge(a, b, w=ff_tt[i])
    pairs = []
    for o in nodes:
        dl = nx.single_source_dijkstra_path_length(G, o, weight="w")
        pairs += [(o, d, dl[d]) for d in nodes if d != o and d in dl]
    pairs = pd.DataFrame(pairs, columns=["origin", "dest", "ff_s"])
    pairs["band"] = pd.cut(pairs.ff_s, [b[0] for b in BANDS] + [np.inf], right=False, labels=[b[2] for b in BANDS])
    pairs = pairs.dropna(subset=["band"])
    t = pd.DatetimeIndex(ts[anchors])
    stratum = np.where(t.dayofweek >= 5, "weekend", np.where(is_peak(t), "weekday peak", "weekday off-peak"))
    q = []
    quotas = {"weekday peak": n - 2 * (n // 3), "weekday off-peak": n // 3, "weekend": n // 3}
    avail = pairs.band.value_counts()
    bands = [b for b in BANDS if avail.get(b[2], 0) > 0]               # empty bands (no OD pair) are dropped
    for st, nq in quotas.items():
        cand = anchors[stratum == st]
        per = np.full(len(bands), nq // len(bands)); per[: nq % len(bands)] += 1
        for (lo, hi, bn), kk in zip(bands, per):
            sub = pairs[pairs.band == bn].sample(int(kk), random_state=int(rng.integers(1 << 31)))
            for r in sub.itertuples():
                q.append({"origin": r.origin, "dest": r.dest, "ff_s": r.ff_s, "band": bn, "stratum": st,
                          "anchor": int(rng.choice(cand))})
    q = pd.DataFrame(q)
    q["depart"] = ts[q.anchor.to_numpy()]
    q["day"] = pd.DatetimeIndex(q.depart).normalize()
    q.insert(0, "qid", range(len(q)))
    return q, pairs


def replay_queries(q, net, L, edge_speeds_fn, ff_edge, src_cls, sb, progress=True) -> pd.DataFrame:
    """Route every query with every strategy and replay it through the true speeds. edge_speeds_fn maps sensor speeds
    [..., S] to edge speeds [..., E] of the network `net` (freeway only here; freeway + arterials in arterial_eval)."""
    ff_tt = travel_time_s(L, ff_edge)

    def strategy_tt(an):
        tt = {s: travel_time_s(L, edge_speeds_fn(sb.slices(s, an))) for s in STRATS if s != "free-flow"}
        tt["free-flow"] = ff_tt[None]
        true_sp = edge_speeds_fn(sb.slices("oracle", an))
        return tt, travel_time_s(L, true_sp), true_sp

    rows = []
    for r in q.itertuples():
        res = {}
        for dt in (0, 1):                          # departure and 5 min later (route stability)
            tt, tt_true, sp_true = strategy_tt(r.anchor + dt)
            for s in STRATS:
                eta, path = td_dijkstra(net, r.origin, r.dest, tt[s])
                res[(s, dt)] = path
                if dt:
                    continue
                R, legs = replay(path, tt_true)
                cong = sum(d for (k, d), eid in zip(legs, path) if sp_true[k, eid] < 0.5 * ff_edge[eid])
                lens = L[path]
                rows.append({"qid": r.qid, "strategy": s, "eta_s": eta, "realised_s": R, "length_m": lens.sum(),
                             "n_edges": len(path), "congested_s": cong,
                             "share_sensored": lens[src_cls[path] == 0].sum() / lens.sum(),
                             "share_interp": lens[src_cls[path] == 1].sum() / lens.sum(),
                             "path": " ".join(map(str, path))})
        for s in STRATS:
            p0, p1 = res[(s, 0)], res[(s, 1)]
            i, u = set(p0) & set(p1), set(p0) | set(p1)
            rows[-len(STRATS) + STRATS.index(s)]["stability"] = L[list(i)].sum() / L[list(u)].sum()
        if progress and r.qid % 100 == 99:
            print(f"  {r.qid + 1} queries done", flush=True)
    R = pd.DataFrame(rows).merge(q[["qid", "stratum", "band", "day", "depart", "ff_s"]], on="qid")
    piv = R.pivot(index="qid", columns="strategy", values="realised_s")
    R["gap_pct"] = 100 * (R.realised_s / R.qid.map(piv["oracle"]) - 1)
    R["eta_err_s"] = (R.eta_s - R.realised_s).abs()
    path_react = R[R.strategy == "reactive"].set_index("qid").path
    R["differs_from_reactive"] = R.path != R.qid.map(path_react)
    return R


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    out = RESULTS / "routing"
    out.mkdir(parents=True, exist_ok=True)

    _, e, _ = load_graph()
    L = e.length.to_numpy()
    net = Net(e.u.to_numpy(), e.v.to_numpy())
    W, c, src_cls = mapping()
    filled, ha_tab, ff_s, tow = sensor_tables()
    ff_edge = edge_free_flow()
    ts = np.load(PROC / "pems_bay" / "timestamps.npy")
    T = len(ts)
    zs = {k: np.load(PRED / f"{v}.npz") for k, v in MODELS.items()}
    anchors = zs["stgcn"]["anchors"].astype(np.int64)
    for z in zs.values():
        assert np.array_equal(z["anchors"].astype(np.int64), anchors)
    sb = SliceBuilder(filled, ha_tab, tow, ff_s, {k: z["y_hat"][:, :H_FCST] for k, z in zs.items()}, anchors)
    ok = anchors[(anchors + KMAX + 1 < T) & np.isin(anchors + 1, anchors)]
    ff_tt = travel_time_s(L, ff_edge)
    q, pairs = sample_queries(a.n, a.seed, net, L, ff_tt, src_cls, ok, ts)
    print(f"{len(q)} queries; OD pairs per band: {pairs.band.value_counts().to_dict()}", flush=True)

    R = replay_queries(q, net, L, edge_speeds, ff_edge, src_cls, sb)
    q.to_csv(out / "queries.csv", index=False)
    R.to_csv(out / "routes.csv", index=False)
    summarise(R, q, a.n_boot, a.seed, out)


def boot_mean(vals: pd.Series, days: pd.Series, n_boot, rng):
    g = pd.DataFrame({"v": vals.to_numpy(), "d": days.to_numpy()}).groupby("d").v.agg(["sum", "count"])
    idx = rng.integers(0, len(g), (n_boot, len(g)))
    m = g["sum"].to_numpy()[idx].sum(1) / g["count"].to_numpy()[idx].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarise(R, q, n_boot, seed, out):
    rng = np.random.default_rng(seed)
    summ = R.groupby("strategy", sort=False).agg(
        mean_time_s=("realised_s", "mean"), median_time_s=("realised_s", "median"), gap_pct=("gap_pct", "mean"),
        eta_err_s=("eta_err_s", "mean"), stability=("stability", "mean"), routes_differ_pct=("differs_from_reactive", "mean"),
        length_km=("length_m", lambda x: x.mean() / 1000), share_sensor_based=("share_sensored", "mean")).reindex(STRATS)
    summ["routes_differ_pct"] *= 100
    summ["share_sensor_based"] = summ.share_sensor_based + R.groupby("strategy").share_interp.mean().reindex(STRATS)
    summ = summ.round(3)
    summ.to_csv(out / "E9_summary.csv")
    piv = {k: R.pivot(index="qid", columns="strategy", values=k) for k in ("realised_s", "congested_s", "path")}
    qq = q.set_index("qid")
    subsets = {"all": qq.index, "weekday peak": qq.index[qq.stratum == "weekday peak"],
               "weekday off-peak": qq.index[qq.stratum == "weekday off-peak"], "weekend": qq.index[qq.stratum == "weekend"],
               "trips over 30 min": qq.index[piv["realised_s"]["reactive"] > 1800]}
    comps = [("reactive", "STGCN predictive"), ("reactive", "HA predictive"), ("HA predictive", "STGCN predictive"),
             ("STGCN predictive", "STGCN + NLP predictive"), ("reactive", "single-horizon"), ("reactive", "oracle")]
    h3 = []
    for base, alt in comps:
        for sub, ids in subsets.items():
            rb, ra = piv["realised_s"].loc[ids, base], piv["realised_s"].loc[ids, alt]
            red = 100 * (rb - ra) / rb
            diff = rb - ra
            lo, hi = boot_mean(red, qq.loc[ids, "day"], n_boot, rng)
            dlo, dhi = boot_mean(diff, qq.loc[ids, "day"], n_boot, rng)
            nz = diff[diff.abs() > 1e-6]
            p = float(wilcoxon(nz).pvalue) if len(nz) >= 10 else np.nan
            cb, ca = piv["congested_s"].loc[ids, base], piv["congested_s"].loc[ids, alt]
            has = cb > 0
            h3.append({"baseline": base, "strategy": alt, "subset": sub, "n": len(ids),
                       "routes_differ_pct": round(100 * float((piv["path"].loc[ids, base] != piv["path"].loc[ids, alt]).mean()), 1),
                       "mean_reduction_pct": round(float(red.mean()), 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3),
                       "mean_diff_s": round(float(diff.mean()), 2), "diff_ci_low_s": round(dlo, 2), "diff_ci_high_s": round(dhi, 2),
                       "median_diff_s": round(float(diff.median()), 2),
                       "win": int((diff > 1).sum()), "tie": int((diff.abs() <= 1).sum()), "loss": int((diff < -1).sum()),
                       "wilcoxon_p_nonzero": p, "congestion_avoid_rate": round(float((ca[has] < cb[has]).mean()), 3) if has.any() else np.nan,
                       "n_base_congested": int(has.sum())})
    h3 = pd.DataFrame(h3)
    h3.to_csv(out / "E9_h3.csv", index=False)
    md = ["# E9 routing replay (PeMS-BAY test split)", "",
          "Generated by `src/routing/replay_eval.py`. Open-loop replay for one marginal vehicle on historical freeway sensor data; "
          "times are simulated, not measured savings. Reduction = (R_base - R_strategy) / R_base, positive = strategy faster; "
          f"95 % interval from {n_boot} bootstrap resamples of departure days; win / tie / loss with a 1 s tie band; "
          "Wilcoxon signed-rank on non-zero differences (zeros dropped).", "",
          f"Queries: {len(q)}; strata {q.stratum.value_counts().to_dict()}; bands {q.band.value_counts().to_dict()}; "
          f"{q.day.nunique()} departure days.", "", "## Table R11 - strategies", "", summ.to_markdown(), "",
          "## Table R12 - paired comparisons", "", h3.to_markdown(index=False), ""]
    (out / "routing_eval.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
