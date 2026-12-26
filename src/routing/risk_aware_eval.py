"""Risk-aware routing replay using conformal lower-bound speeds (Phase 1, 2026-12-20).

Evaluates whether routing on conservative split-conformal lower speed bounds improves On-Time Arrival Reliability
(OTAR), lateness, and tail travel times (p90 / p95 / CVaR-95) compared with point-forecast (mean) STGCN routing and
reactive routing. Reuses the exact 1,000 paired queries in results/routing/queries.csv on both:
  - freeway:               E9 Bay Area freeway graph
  - freeway_arterial_f0.65: E9b freeway + arterial/expressway graph (static f = 0.65 x posted speed)

Does NOT overwrite any baseline E9/E9b outputs. Outputs (in results/routing/):
  risk_aware_routes_freeway.csv
  risk_aware_routes_arterial_f0.65.csv
  risk_aware_summary.csv
  risk_aware_paired.csv
  risk_aware_eval.md

    python -m src.routing.risk_aware_eval [--n-boot 2000] [--seed 0]
numpy / pandas / networkx / scipy only - must not import torch.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src import PROC, RESULTS
from src.routing.arterial_eval import network as arterial_network
from src.routing.edge_speeds import edge_free_flow, edge_speeds, mapping, sensor_tables, travel_time_s
from src.routing.graph import load_graph
from src.routing.replay_eval import PRED, boot_mean
from src.routing.strategies import H_FCST, KMAX, MODELS, SliceBuilder
from src.routing.td_dijkstra import Net, audit_fifo, replay, td_dijkstra, td_earliest_arrival
from src.training.conformal import BLOCKS
from src.training.conformal_adaptive import forecast_regime, last_observed

OUT = RESULTS / "routing"
UNC = RESULTS / "uncertainty"

STRATEGIES = (
    "reactive",
    "STGCN mean",
    "STGCN risk (tod 90%)",
    "STGCN risk (regime 80%)",
    "STGCN risk (regime 90%)",
    "STGCN risk (regime 95%)",
    "STGCN risk 60m (regime 90%)",
    "oracle",
)

PAIRED_COMPS = (
    ("STGCN mean", "STGCN risk (tod 90%)"),
    ("STGCN mean", "STGCN risk (regime 80%)"),
    ("STGCN mean", "STGCN risk (regime 90%)"),
    ("STGCN mean", "STGCN risk (regime 95%)"),
    ("STGCN mean", "STGCN risk 60m (regime 90%)"),
    ("STGCN risk (tod 90%)", "STGCN risk (regime 90%)"),
)


class RiskSliceBuilder:
    """Builds sensor-speed slices [K, S] for baseline and conformal risk-aware routing strategies."""

    def __init__(
        self,
        sb: SliceBuilder,
        y_hat_full: np.ndarray,
        anchors: np.ndarray,
        blk_row: np.ndarray,
        x_last: np.ndarray,
        q_tod: np.ndarray,
        tod_levels: np.ndarray,
        q_reg_lo: np.ndarray,
        reg_levels: np.ndarray,
        reg_thresh: np.ndarray,
        free_flow: np.ndarray,
        post_horizon_margin_mph: float = 0.0,
    ):
        self.sb = sb
        self.y_hat_full = y_hat_full
        self.arow = {int(a): i for i, a in enumerate(anchors)}
        self.blk_row = blk_row
        self.q_tod = q_tod
        self.tod_levels = np.asarray(tod_levels, dtype=np.float64)
        self.q_reg_lo = q_reg_lo
        self.reg_levels = np.asarray(reg_levels, dtype=np.float64)
        self.cap = sb.cap
        self.post_horizon_margin_mph = float(post_horizon_margin_mph)
        self.reg_all = forecast_regime(y_hat_full.astype(np.float32), x_last, free_flow, thresh=tuple(reg_thresh))

    def _level_idx(self, levels: np.ndarray, target: float) -> int:
        idx = int(np.argmin(np.abs(levels - target)))
        assert np.isclose(levels[idx], target), f"Level {target} not found in {levels}"
        return idx

    def _clip(self, arr: np.ndarray) -> np.ndarray:
        return np.clip(arr.astype(np.float64), 5.0, self.cap)

    def _tod_low(self, an: int, level: float, horizon_steps: int) -> np.ndarray:
        li = self._level_idx(self.tod_levels, level)
        ai = self.arow[int(an)]
        out = np.empty((horizon_steps, self.y_hat_full.shape[2]), dtype=np.float64)
        arange_N = np.arange(self.y_hat_full.shape[2])
        for h in range(horizon_steps):
            b = int(self.blk_row[an + h + 1])
            q = self.q_tod[li, h, b, arange_N]
            out[h] = self.y_hat_full[ai, h] - q
        return self._clip(out)

    def _regime_low(self, an: int, level: float, horizon_steps: int) -> np.ndarray:
        li = self._level_idx(self.reg_levels, level)
        ai = self.arow[int(an)]
        out = np.empty((horizon_steps, self.y_hat_full.shape[2]), dtype=np.float64)
        arange_N = np.arange(self.y_hat_full.shape[2])
        for h in range(horizon_steps):
            r = self.reg_all[ai, h]
            ql = self.q_reg_lo[li, h, r, arange_N]
            out[h] = self.y_hat_full[ai, h] + ql
        return self._clip(out)

    def slices(self, name: str, an: int, kmax: int = KMAX) -> np.ndarray:
        if name == "reactive":
            return self.sb.slices("reactive", an, kmax)
        if name == "STGCN mean":
            return self.sb.slices("STGCN predictive", an, kmax)
        if name == "oracle":
            return self.sb.slices("oracle", an, kmax)
        rows = an + np.arange(kmax + 1)
        obs = self.sb.filled[an][None]
        haf = self.sb.ha_tab[self.sb.tow[rows]]
        tail_ha = self._clip(haf - self.post_horizon_margin_mph) if self.post_horizon_margin_mph > 0 else haf
        if name == "STGCN risk (tod 90%)":
            return np.vstack([obs, self._tod_low(an, 0.90, H_FCST), tail_ha[H_FCST + 1:]])
        if name == "STGCN risk (regime 80%)":
            return np.vstack([obs, self._regime_low(an, 0.80, H_FCST), tail_ha[H_FCST + 1:]])
        if name == "STGCN risk (regime 90%)":
            return np.vstack([obs, self._regime_low(an, 0.90, H_FCST), tail_ha[H_FCST + 1:]])
        if name == "STGCN risk (regime 95%)":
            return np.vstack([obs, self._regime_low(an, 0.95, H_FCST), tail_ha[H_FCST + 1:]])
        if name == "STGCN risk 60m (regime 90%)":
            return np.vstack([obs, self._regime_low(an, 0.90, 12), tail_ha[13:]])
        raise KeyError(name)


def replay_risk_queries(
    network_name: str,
    q: pd.DataFrame,
    net: Net,
    L: np.ndarray,
    edge_speeds_fn,
    ff_edge: np.ndarray,
    rsb: RiskSliceBuilder,
    progress: bool = True,
) -> pd.DataFrame:
    rows = []
    for r in q.itertuples():
        an = int(r.anchor)
        sp_true = edge_speeds_fn(rsb.slices("oracle", an))
        tt_true = travel_time_s(L, sp_true)
        sp_mean = edge_speeds_fn(rsb.slices("STGCN mean", an))
        tt_mean = travel_time_s(L, sp_mean)
        _, path_mean = td_earliest_arrival(net, int(r.origin), int(r.dest), tt_mean)
        if path_mean is None:
            raise RuntimeError(f"Unreachable OD for qid={r.qid} ({network_name}, STGCN mean)")
        realised_mean_s, _ = replay(path_mean, tt_true)
        for s in STRATEGIES:
            tt_s = tt_true if s == "oracle" else (tt_mean if s == "STGCN mean" else travel_time_s(L, edge_speeds_fn(rsb.slices(s, an))))
            budget_s, path = td_earliest_arrival(net, int(r.origin), int(r.dest), tt_s)
            if path is None:
                raise RuntimeError(f"Unreachable OD for qid={r.qid} ({network_name}, {s})")
            realised_s, legs = replay(path, tt_true)
            mean_eta_s, _ = replay(path, tt_mean)
            mean_path_budget_s, _ = replay(path_mean, tt_s)
            cong_s = sum(d for (k, d), eid in zip(legs, path) if sp_true[k, eid] < 0.5 * ff_edge[eid])
            planned_buf = float(100.0 * (budget_s - mean_eta_s) / mean_eta_s) if (s.startswith("STGCN") and mean_eta_s > 0) else np.nan
            realised_margin = float(100.0 * (budget_s - realised_s) / realised_s) if realised_s > 0 else 0.0
            rows.append({
                "network": network_name,
                "qid": int(r.qid),
                "strategy": s,
                "budget_s": float(budget_s),
                "mean_eta_s": float(mean_eta_s),
                "realised_s": float(realised_s),
                "lateness_s": float(max(0.0, realised_s - budget_s)),
                "on_time": int(realised_s <= budget_s + 1e-9),
                "planned_buffer_pct": planned_buf,
                "realised_margin_pct": realised_margin,
                "buffer_pct": realised_margin,
                "mean_path_budget_s": float(mean_path_budget_s),
                "mean_path_on_time_same_budget": int(realised_mean_s <= mean_path_budget_s + 1e-9),
                "mean_path_lateness_same_budget_s": float(max(0.0, realised_mean_s - mean_path_budget_s)),
                "congested_s": float(cong_s),
                "path": " ".join(map(str, path)),
            })
        if progress and r.qid % 200 == 199:
            print(f"  [{network_name}] {r.qid + 1}/{len(q)} queries done", flush=True)

    df = pd.DataFrame(rows).merge(q[["qid", "stratum", "band", "day", "depart", "ff_s"]], on="qid")
    piv_or = df[df.strategy == "oracle"].set_index("qid")["realised_s"]
    piv_mean = df[df.strategy == "STGCN mean"].set_index("qid")["path"]
    df["gap_pct"] = 100.0 * (df["realised_s"] / df["qid"].map(piv_or) - 1.0)
    df["differs_from_mean"] = (df["path"] != df["qid"].map(piv_mean)).astype(int)
    df["eta_abs_err_s"] = (df["mean_eta_s"] - df["realised_s"]).abs()
    return df


def cvar(values: pd.Series, q: float = 0.95) -> float:
    arr = values.to_numpy(dtype=np.float64)
    if arr.size == 0:
        return np.nan
    thr = np.quantile(arr, q)
    tail = arr[arr >= thr]
    return float(tail.mean()) if tail.size > 0 else float(thr)


def boot_cvar_diff(ra: pd.Series, rb: pd.Series, days: pd.Series, n_boot: int, rng) -> tuple[float, float]:
    """Day-block bootstrap 95 % CI for cvar95(ra) - cvar95(rb)."""
    uniq = np.unique(days.to_numpy())
    if len(uniq) == 0:
        return float("nan"), float("nan")
    groups_a = {d: ra.to_numpy(dtype=np.float64)[days.to_numpy() == d] for d in uniq}
    groups_b = {d: rb.to_numpy(dtype=np.float64)[days.to_numpy() == d] for d in uniq}
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        sa = np.concatenate([groups_a[d] for d in pick])
        sb = np.concatenate([groups_b[d] for d in pick])
        ta, tb = np.quantile(sa, 0.95), np.quantile(sb, 0.95)
        diffs[b] = float(sa[sa >= ta].mean() - sb[sb >= tb].mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def summarise_network(df: pd.DataFrame, q: pd.DataFrame, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    network_name = df["network"].iloc[0]
    react = df[df.strategy == "reactive"].set_index("qid")
    qq = q.set_index("qid")
    subsets = {
        "all": qq.index,
        "weekday peak": qq.index[qq.stratum == "weekday peak"],
        "congested trips": react.index[react.congested_s > 0],
        "trips over 30 min": react.index[react.realised_s > 1800],
    }

    summ_rows = []
    for sname, ids in subsets.items():
        d = df[df.qid.isin(ids)]
        for strat in STRATEGIES:
            g = d[d.strategy == strat]
            if g.empty:
                continue
            summ_rows.append({
                "network": network_name,
                "subset": sname,
                "strategy": strat,
                "n": int(len(g)),
                "mean_time_s": float(g["realised_s"].mean()),
                "p90_time_s": float(g["realised_s"].quantile(0.90)),
                "p95_time_s": float(g["realised_s"].quantile(0.95)),
                "cvar95_time_s": cvar(g["realised_s"], 0.95),
                "gap_pct": float(g["gap_pct"].mean()),
                "diff_from_mean_pct": float(100.0 * g["differs_from_mean"].mean()),
                "otar_pct": float(100.0 * g["on_time"].mean()),
                "mean_lateness_s": float(g["lateness_s"].mean()),
                "p95_lateness_s": float(g["lateness_s"].quantile(0.95)),
                "mean_planned_buffer_pct": float(g["planned_buffer_pct"].mean()),
                "mean_realised_margin_pct": float(g["realised_margin_pct"].mean()),
                "mean_buffer_pct": float(g["buffer_pct"].mean()),
                "eta_mae_s": float(g["eta_abs_err_s"].mean()),
            })

    piv_r = df.pivot(index="qid", columns="strategy", values="realised_s")
    piv_l = df.pivot(index="qid", columns="strategy", values="lateness_s")
    piv_o = df.pivot(index="qid", columns="strategy", values="on_time")
    piv_b = df.pivot(index="qid", columns="strategy", values="buffer_pct")
    piv_p = df.pivot(index="qid", columns="strategy", values="path")
    piv_mo = df.pivot(index="qid", columns="strategy", values="mean_path_on_time_same_budget")
    piv_ml = df.pivot(index="qid", columns="strategy", values="mean_path_lateness_same_budget_s")

    pair_rows = []
    for sname, ids in subsets.items():
        if len(ids) == 0:
            continue
        days = qq.loc[ids, "day"]
        for base, alt in PAIRED_COMPS:
            rb, ra = piv_r.loc[ids, base], piv_r.loc[ids, alt]
            time_change_pct = 100.0 * (ra - rb) / rb           # negative = alt faster
            lateness_red_s = piv_l.loc[ids, base] - piv_l.loc[ids, alt]  # positive = alt less late
            otar_gain_pp = 100.0 * (piv_o.loc[ids, alt] - piv_o.loc[ids, base])  # positive = higher OTAR
            buf_diff_pp = piv_b.loc[ids, alt] - piv_b.loc[ids, base]
            cvar95_diff_s = cvar(ra, 0.95) - cvar(rb, 0.95)
            cv_lo, cv_hi = boot_cvar_diff(ra, rb, days, n_boot, rng)
            t_lo, t_hi = boot_mean(time_change_pct, days, n_boot, rng)
            l_lo, l_hi = boot_mean(lateness_red_s, days, n_boot, rng)
            o_lo, o_hi = boot_mean(otar_gain_pp, days, n_boot, rng)
            row = {
                "network": network_name,
                "subset": sname,
                "baseline": base,
                "strategy": alt,
                "n": int(len(ids)),
                "routes_differ_pct": float(100.0 * (piv_p.loc[ids, base] != piv_p.loc[ids, alt]).mean()),
                "time_change_pct": float(time_change_pct.mean()),
                "time_ci_low": t_lo,
                "time_ci_high": t_hi,
                "cvar95_diff_s": float(cvar95_diff_s),
                "cvar95_ci_low": cv_lo,
                "cvar95_ci_high": cv_hi,
                "lateness_red_s": float(lateness_red_s.mean()),
                "lateness_ci_low": l_lo,
                "lateness_ci_high": l_hi,
                "otar_gain_pp": float(otar_gain_pp.mean()),
                "otar_ci_low": o_lo,
                "otar_ci_high": o_hi,
                "buffer_diff_pp": float(buf_diff_pp.mean()),
                "mean_otar_same_budget_pct": np.nan,
                "otar_route_only_gain_pp": np.nan,
                "otar_route_ci_low": np.nan,
                "otar_route_ci_high": np.nan,
                "lateness_route_only_red_s": np.nan,
            }
            if base == "STGCN mean":
                otar_route_only = 100.0 * (piv_o.loc[ids, alt] - piv_mo.loc[ids, alt])
                lat_route_only = piv_ml.loc[ids, alt] - piv_l.loc[ids, alt]
                or_lo, or_hi = boot_mean(otar_route_only, days, n_boot, rng)
                row.update({
                    "mean_otar_same_budget_pct": float(100.0 * piv_mo.loc[ids, alt].mean()),
                    "otar_route_only_gain_pp": float(otar_route_only.mean()),
                    "otar_route_ci_low": or_lo,
                    "otar_route_ci_high": or_hi,
                    "lateness_route_only_red_s": float(lat_route_only.mean()),
                })
            pair_rows.append(row)
    return pd.DataFrame(summ_rows), pd.DataFrame(pair_rows)


def write_md(summ: pd.DataFrame, paired: pd.DataFrame, n_boot: int, out_prefix: str = "risk_aware") -> None:
    lines = [
        "# Risk-Aware Routing Replay (Conformal Lower Speed Bounds)",
        "",
        "Generated by `src/routing/risk_aware_eval.py` on the exact 1,000 paired PeMS-BAY queries from E9. "
        "`budget_s` is the conservative travel time planned under the strategy's speed profile; "
        "`realised_s` is the replayed travel time through true recorded speeds. "
        "OTAR = On-Time Arrival Reliability (% of trips with `realised_s <= budget_s`). "
        "CVaR-95 = mean of the worst 5 % realised travel times. All strategies use exact time-expanded "
        "`td_earliest_arrival` (safe under piecewise-constant non-FIFO slice jumps). "
        "`mean_planned_buffer_pct` reports budget padding vs `STGCN mean` ETA (`NaN` for non-STGCN strategies); "
        "`mean_realised_margin_pct` reports `(budget_s - realised_s) / realised_s` (`mean_buffer_pct` is retained "
        "as a legacy alias of `mean_realised_margin_pct`). "
        f"Paired 95 % intervals use {n_boot} day-block bootstrap resamples.",
        "",
        "> **Methodological note:** Raw `otar_gain_pp` vs `STGCN mean` conflates **budget padding** "
        "(quoting a conformal lower-bound budget instead of a point-forecast median) with **route choice**. "
        "To isolate the pure route-choice effect, compare `otar_route_only_gain_pp` and `lateness_route_only_red_s`, "
        "which score `STGCN mean`'s route under the risk strategy's identical conformal budget (`mean_otar_same_budget_pct`), "
        "and `cvar95_diff_s` (change in worst-5 % realised travel time). `freeway` is the primary benchmark because "
        "`freeway_arterial_f0.65` assigns static zero-variance speeds (`0.65 × posted_mph`) to arterial edges.",
        "",
    ]
    for net_name in summ["network"].unique():
        lines += [f"## Network: `{net_name}`", ""]
        for sname in ("all", "weekday peak", "congested trips", "trips over 30 min"):
            sub = summ[(summ.network == net_name) & (summ.subset == sname)].drop(columns=["network", "subset"])
            if sub.empty:
                continue
            lines += [f"### `{net_name}` — {sname} (n = {int(sub['n'].iloc[0])})", "",
                      sub.drop(columns=["n"]).round(2).to_markdown(index=False), ""]
        p_sub = paired[(paired.network == net_name) & (paired.subset.isin(("all", "weekday peak", "congested trips", "trips over 30 min")))]
        lines += [f"### `{net_name}` — Paired Comparisons (95 % day-bootstrap CI)", "",
                  p_sub.drop(columns=["network"]).round(2).to_markdown(index=False), ""]
    (OUT / f"{out_prefix}_eval.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="stgcn", help="Model key in strategies.MODELS or selection run stem")
    ap.add_argument("--post-horizon-margin-mph", type=float, default=0.0,
                    help="Conservative speed margin subtracted from HA slices beyond the forecast horizon")
    ap.add_argument("--audit-fifo", action="store_true", help="Report non-FIFO inversions and label-correcting diffs")
    ap.add_argument("--out-prefix", default="", help="Output filename prefix (default: risk_aware)")
    args = ap.parse_args()

    out_prefix = args.out_prefix or ("risk_aware" if args.model == "stgcn" and args.post_horizon_margin_mph == 0.0 else f"risk_aware_{args.model}")
    OUT.mkdir(parents=True, exist_ok=True)
    q = pd.read_csv(OUT / "queries.csv", parse_dates=["depart", "day"])

    filled, ha_tab, ff_s, tow = sensor_tables()
    model_run = MODELS.get(args.model, args.model)
    z_stgcn = np.load(PRED / f"{model_run}.npz")
    anchors = z_stgcn["anchors"].astype(np.int64)
    y_hat_full = z_stgcn["y_hat"].astype(np.float64)
    sb = SliceBuilder(filled, ha_tab, tow, ff_s, {"stgcn": y_hat_full[:, :H_FCST]}, anchors)

    d = PROC / "pems_bay"
    speed = np.load(d / "speed.npy").astype(np.float32)
    mask = np.load(d / "mask.npy")
    ts = pd.DatetimeIndex(np.load(d / "timestamps.npy"))
    qtod = np.load(UNC / "quantiles_pems_bay.npz")
    qreg = np.load(UNC / "quantiles_regime_pems_bay.npz")
    block_edges = qtod["blocks"][1:-1] if "blocks" in qtod else BLOCKS[1:-1]
    blk_row = np.digitize(np.asarray(ts.hour), block_edges)
    x_last = last_observed(speed, mask, anchors)

    rsb = RiskSliceBuilder(
        sb=sb,
        y_hat_full=y_hat_full,
        anchors=anchors,
        blk_row=blk_row,
        x_last=x_last,
        q_tod=qtod["q"],
        tod_levels=qtod["levels"],
        q_reg_lo=qreg["q_lo"],
        reg_levels=qreg["levels"],
        reg_thresh=qreg["regime_thresh"],
        free_flow=qreg["free_flow"],
        post_horizon_margin_mph=args.post_horizon_margin_mph,
    )

    all_summ, all_paired = [], []

    # 1. Freeway-only graph (E9)
    _, e_fw, _ = load_graph()
    L_fw = e_fw.length.to_numpy()
    net_fw = Net(e_fw.u.to_numpy(), e_fw.v.to_numpy())
    ff_fw = edge_free_flow()
    if args.audit_fifo:
        audit_strats = ("oracle", "STGCN mean", "STGCN risk (tod 90%)", "STGCN risk (regime 90%)")
        stats = {st: {"inv": 0, "max_inv": 0.0, "diff": 0, "max_diff": 0.0} for st in audit_strats}
        for r in q.itertuples():
            an = int(r.anchor)
            for st in audit_strats:
                tt_s = travel_time_s(L_fw, edge_speeds(rsb.slices(st, an)))
                fi = audit_fifo(net_fw, tt_s)
                stats[st]["inv"] += fi["violations"]
                stats[st]["max_inv"] = max(stats[st]["max_inv"], fi["max_inversion_s"])
                t_d, _ = td_dijkstra(net_fw, int(r.origin), int(r.dest), tt_s)
                t_lc, _ = td_earliest_arrival(net_fw, int(r.origin), int(r.dest), tt_s)
                diff = abs(t_d - t_lc)
                if diff > 1e-6:
                    stats[st]["diff"] += 1
                    stats[st]["max_diff"] = max(stats[st]["max_diff"], diff)
        for st in audit_strats:
            sv = stats[st]
            print(f"[FIFO check] {st}: edge_inversions={sv['inv']}, max_inv_s={sv['max_inv']:.3f}, "
                  f"queries_differ={sv['diff']}/{len(q)}, max_diff_s={sv['max_diff']:.3f}", flush=True)
    print("Evaluating risk-aware routing on freeway network...", flush=True)
    df_fw = replay_risk_queries("freeway", q, net_fw, L_fw, edge_speeds, ff_fw, rsb)
    df_fw.to_csv(OUT / f"{out_prefix}_routes_freeway.csv", index=False)
    s_fw, p_fw = summarise_network(df_fw, q, args.n_boot, args.seed)
    all_summ.append(s_fw)
    all_paired.append(p_fw)

    # 2. Freeway + arterial/expressway graph (E9b, f = 0.65)
    if (PROC / "graph" / "arterial_edges.parquet").exists():
        e_ar, n_fw, _ = arterial_network()
        L_ar = e_ar.length.to_numpy()
        net_ar = Net(e_ar.u.to_numpy(), e_ar.v.to_numpy())
        W, c, _ = mapping()
        n_art = len(e_ar) - n_fw
        W_ext = np.vstack([W, np.zeros((n_art, W.shape[1]))])
        f = 0.65
        c_ext = np.concatenate([c, f * e_ar.posted_mph.to_numpy()[n_fw:]])
        ff_ar = np.concatenate([ff_fw, f * e_ar.posted_mph.to_numpy()[n_fw:]])
        speeds_ar = lambda sp, c_ext=c_ext, W_ext=W_ext: sp @ W_ext.T + c_ext
        print("Evaluating risk-aware routing on freeway + arterial (f=0.65) network...", flush=True)
        df_ar = replay_risk_queries("freeway_arterial_f0.65", q, net_ar, L_ar, speeds_ar, ff_ar, rsb)
        df_ar.to_csv(OUT / f"{out_prefix}_routes_arterial_f0.65.csv", index=False)
        s_ar, p_ar = summarise_network(df_ar, q, args.n_boot, args.seed)
        all_summ.append(s_ar)
        all_paired.append(p_ar)
    else:
        print("Skipping freeway_arterial_f0.65 (arterial_edges.parquet not found).", flush=True)

    summ = pd.concat(all_summ, ignore_index=True)
    paired = pd.concat(all_paired, ignore_index=True)
    summ.to_csv(OUT / f"{out_prefix}_summary.csv", index=False)
    paired.to_csv(OUT / f"{out_prefix}_paired.csv", index=False)
    write_md(summ, paired, args.n_boot, out_prefix=out_prefix)


if __name__ == "__main__":
    main()
