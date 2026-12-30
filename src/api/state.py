"""Replay state for the API (blueprint 16.10, 17): everything is loaded once at start-up from local files.

Historical replay mode on PeMS-BAY: sim_time must be a 5-minute step of the test split (2017-05-25 18:45 to
2017-06-30 22:55). Forecasts are the stored test-set predictions of the trained models (results/predictions/), which
are exactly what each checkpoint outputs for those windows; serving them avoids loading torch next to numpy's LAPACK
(avoiding dual-OpenMP conflicts between PyTorch and NumPy/LAPACK). The first start decompresses them once into `TRAFFIC_API_CACHE_DIR`
(default datasets/processed/api_cache/*.npy; Docker mounts a named volume at /app/api_cache), which later starts memory-map.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import wkt

from src import PROC, RESULTS
from src.routing.edge_speeds import edge_free_flow, mapping, sensor_tables
from src.routing.graph import GDIR, load_graph
from src.routing.strategies import MODELS, SliceBuilder
from src.routing.td_dijkstra import Net

CACHE = Path(os.environ.get("TRAFFIC_API_CACHE_DIR", str(PROC / "api_cache")))
_CACHE_LOCK = threading.Lock()
INC = PROC / "incidents_bay_2017"
SEV_LEVEL = np.array([1 / 3, 2 / 3, 1.0])          # Low, Medium, High (as in build_incident_channels)
MODERN_MODELS = ("stid", "gwnet", "patchstg", "staeformer")
REGIME_NAMES = ("congested", "transitional", "free_flow")


class APIError(Exception):
    def __init__(self, status: int, code: str, detail: str):
        super().__init__(detail)
        self.status, self.code, self.detail = status, code, detail


def _haversine_m(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(a))


def wide_lstm_run(ds: str) -> str | None:
    """Seed-0 prediction file of the improved LSTM baseline (X1: wider grid + per-sensor embedding), if present."""
    f = RESULTS / "selection" / f"X1_rnn_wide_{ds}.json"
    if not f.exists():
        return None
    name = json.loads(f.read_text())["lstm"]["selected"]["run"].rsplit("_s", 1)[0] + "_s0"
    return name if (RESULTS / "predictions" / ds / f"{name}.npz").exists() else None


def discover_modern_runs(ds: str) -> dict[str, str]:
    """Auto-discover seed-0 prediction files for Phase 2A modern models if present.

    Prefers the selected run in results/selection/P2_modern_<ds>.json; falls back to globbing
    while excluding staeformer_film_* so Phase 2B fusion/placebo runs never collide with base staeformer.
    """
    pdir = RESULTS / "predictions" / ds
    found: dict[str, str] = {}
    if not pdir.exists():
        return found
    sel_file = RESULTS / "selection" / f"P2_modern_{ds}.json"
    sel_data = json.loads(sel_file.read_text()) if sel_file.exists() else {}
    for m in MODERN_MODELS:
        sel_run = sel_data.get(m, {}).get("selected", {}).get("run")
        if sel_run:
            run_s0 = sel_run.rsplit("_s", 1)[0] + "_s0"
            if (pdir / f"{run_s0}.npz").exists():
                found[m] = run_s0
                continue
        candidates = [
            p for p in (list(pdir.glob(f"{m}_*_s0.npz")) + list(pdir.glob(f"{m}_s0.npz")))
            if not (m == "staeformer" and p.stem.startswith("staeformer_film_"))
        ]
        if candidates:
            latest = max(candidates, key=lambda p: p.stat().st_mtime)
            found[m] = latest.stem
    return found


def last_observed_row(speed: np.ndarray, mask: np.ndarray, r: int, node_idx: int | None = None):
    """Most recent observed speed in the 12-step input window ending at r; NaN if all 12 steps are masked.

    Matches src.training.conformal_adaptive.last_observed for train/serve regime parity.
    """
    lo = max(0, int(r) - 11)
    hi = int(r) + 1
    if node_idx is not None:
        w_m = np.asarray(mask[lo:hi, node_idx], dtype=bool)
        if not w_m.any():
            return float("nan")
        last_i = int(np.flatnonzero(w_m)[-1])
        return float(speed[lo + last_i, node_idx])
    w_x = np.asarray(speed[lo:hi], dtype=np.float32)
    w_m = np.asarray(mask[lo:hi], dtype=bool)
    pos = np.where(w_m, np.arange(w_x.shape[0])[:, None], -1)
    last_i = pos.max(axis=0)
    has = last_i >= 0
    picked = w_x[np.maximum(last_i, 0), np.arange(w_x.shape[1])]
    return np.where(has, picked, np.nan).astype(np.float32)


def _is_cache_fresh(cache_path: Path, src_path: Path | None) -> bool:
    if not cache_path.exists():
        return False
    if src_path is not None and src_path.exists():
        return cache_path.stat().st_mtime_ns >= src_path.stat().st_mtime_ns
    return True


def atomic_mmap_cache(cache_path, load_array_fn, src_path=None) -> np.ndarray:
    """Thread-safe atomic cache writer with staleness check, mmap read, and OSError in-memory fallback."""
    cache_path = Path(cache_path)
    src = Path(src_path) if src_path is not None else None
    if _is_cache_fresh(cache_path, src):
        return np.load(cache_path, mmap_mode="r")
    with _CACHE_LOCK:
        if _is_cache_fresh(cache_path, src):
            return np.load(cache_path, mmap_mode="r")
        arr = np.asarray(load_array_fn(), dtype=np.float32)
        tmp_path = None
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=cache_path.parent, prefix=".tmp_", suffix=".npy", delete=False) as tf:
                tmp_path = tf.name
                np.save(tf, arr)
            os.replace(tmp_path, cache_path)
            return np.load(cache_path, mmap_mode="r")
        except OSError:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            return arr


def _cached_pred(name: str) -> np.ndarray:
    src_path = RESULTS / "predictions" / "pems_bay" / f"{name}.npz"
    return atomic_mmap_cache(
        CACHE / f"{name}.npy",
        lambda: np.load(src_path)["y_hat"],
        src_path=src_path,
    )


@dataclass
class ReplayState:
    ts: pd.DatetimeIndex = None
    anchors: np.ndarray = None
    arow: dict = field(default_factory=dict)
    sensors: pd.DataFrame = None
    speed: np.ndarray = None
    mask: np.ndarray = None
    filled: np.ndarray = None
    ha_tab: np.ndarray = None
    tow: np.ndarray = None
    ff_s: np.ndarray = None
    preds: dict = field(default_factory=dict)
    sb: SliceBuilder = None
    edges: pd.DataFrame = None
    coords: list = field(default_factory=list)
    net: Net = None
    node_xy: pd.DataFrame = None
    src_cls: np.ndarray = None
    ff_edge: np.ndarray = None
    inc: pd.DataFrame = None
    inc_prim: pd.DataFrame = None
    sensor_edge: dict = field(default_factory=dict)
    loaded: dict = field(default_factory=dict)
    conf_q90: np.ndarray | None = None
    conf_blocks: np.ndarray | None = None
    reg_q_lo: np.ndarray | None = None
    reg_q_hi: np.ndarray | None = None
    reg_levels: np.ndarray | None = None
    reg_thresh: np.ndarray | None = None
    reg_ff: np.ndarray | None = None
    severity_source: str = "distilbert"

    # ---------------------------------------------------------------- loading
    @classmethod
    def load(cls) -> "ReplayState":
        s = cls()
        d = PROC / "pems_bay"
        s.ts = pd.DatetimeIndex(np.load(d / "timestamps.npy"))
        s.speed = np.load(d / "speed.npy", mmap_mode="r")
        s.mask = np.load(d / "mask.npy", mmap_mode="r")
        s.sensors = pd.read_parquet(d / "sensors.parquet")
        s.sensors["sensor_id"] = s.sensors.sensor_id.astype(str)
        s.filled, s.ha_tab, s.ff_s, s.tow = sensor_tables()
        z = np.load(RESULTS / "predictions" / "pems_bay" / f"{MODELS['stgcn']}.npz")
        s.anchors = z["anchors"].astype(np.int64)
        s.arow = {int(a): i for i, a in enumerate(s.anchors)}

        def _check_anchors(label: str, name: str) -> None:
            npz_p = RESULTS / "predictions" / "pems_bay" / f"{name}.npz"
            ak = np.load(npz_p)["anchors"].astype(np.int64)
            assert np.array_equal(ak, s.anchors), f"{label} ({name}) and STGCN test anchors differ"

        for key, name in {**MODELS}.items():
            if key != "stgcn":
                _check_anchors(key, name)
            s.preds[key] = _cached_pred(name)
            s.loaded[key] = name
        lstm = wide_lstm_run("pems_bay")      # display only (forecast map / chart); routing strategies use MODELS
        if lstm:
            _check_anchors("lstm", lstm)
            s.preds["lstm"] = _cached_pred(lstm)
            s.loaded["lstm"] = lstm
        if (RESULTS / "predictions" / "pems_bay" / "arima612.npz").exists():   # classical baseline, display only
            _check_anchors("arima", "arima612")
            s.preds["arima"] = _cached_pred("arima612")
            s.loaded["arima"] = "arima612"
        for key, name in discover_modern_runs("pems_bay").items():
            _check_anchors(key, name)
            s.preds[key] = _cached_pred(name)
            s.loaded[key] = name
        qf = RESULTS / "uncertainty" / "quantiles_pems_bay.npz"
        if qf.exists():
            qz = np.load(qf)
            li = int(np.flatnonzero(np.isclose(qz["levels"], 0.9))[0])
            s.conf_q90 = qz["q"][li].astype(np.float32)
            s.conf_blocks = qz["blocks"].astype(np.int64)
        rqf = RESULTS / "uncertainty" / "quantiles_regime_pems_bay.npz"
        if rqf.exists():
            rqz = np.load(rqf)
            s.reg_q_lo = rqz["q_lo"].astype(np.float32)
            s.reg_q_hi = rqz["q_hi"].astype(np.float32)
            s.reg_levels = rqz["levels"].astype(np.float64)
            s.reg_thresh = rqz["regime_thresh"].astype(np.float64)
            s.reg_ff = rqz["free_flow"].astype(np.float32)
        s.sb = SliceBuilder(s.filled, s.ha_tab, s.tow, s.ff_s, s.preds, s.anchors)
        _, e, n = load_graph()
        s.edges = e
        s.coords = [list(wkt.loads(g).coords) for g in e.geometry_wkt]
        s.net = Net(e.u.to_numpy(), e.v.to_numpy())
        nodes = sorted(set(e.u) | set(e.v))
        s.node_xy = n.loc[nodes, ["lon", "lat"]]
        _, _, s.src_cls = mapping()
        s.ff_edge = edge_free_flow()
        snap = pd.read_parquet(GDIR / "sensor_edges_directed.parquet")
        s.sensor_edge = {str(r.sensor_id): int(r.eid) for r in snap.itertuples() if r.eid >= 0}
        s.sensors["on_routing_graph"] = s.sensors.sensor_id.isin(s.sensor_edge)
        # incidents: activation window of E4 (start bin .. active_end_bin_excl; the recorded end time is not used)
        tb = pd.read_parquet(INC / "incident_time_bins.parquet")
        ner = pd.read_parquet(INC / "incident_nlp_ner.parquet")
        raw = pd.read_parquet(INC / "incidents_bay_2017.parquet", columns=["ID", "Start_Lat", "Start_Lng"])
        deb_cal_p = INC / "severity_probs_deberta_calibrated.npz"
        deb_p = INC / "severity_probs_deberta.npz"
        if deb_cal_p.exists():
            sev = np.load(deb_cal_p, allow_pickle=False)
            s.severity_source = "deberta_v3_small_calibrated"
        elif deb_p.exists():
            sev = np.load(deb_p, allow_pickle=False)
            s.severity_source = "deberta_v3_small"
        else:
            sev = np.load(INC / "severity_probs_distilbert.npz", allow_pickle=False)
            s.severity_source = "distilbert"
        sev = pd.DataFrame({"ID": sev["ids"].astype(str), **{f"p_{c}": sev["p"][:, i] for i, c in enumerate(("Low", "Medium", "High"))},
                            "severity_expected": sev["p"] @ SEV_LEVEL})
        s.inc = (tb[["ID", "start_local", "active_start_bin", "active_end_bin_excl", "split"]]
                 .merge(ner.drop(columns=["split", "Severity"]), on="ID", how="left")
                 .merge(raw, on="ID", how="left").merge(sev, on="ID", how="left"))
        m = pd.read_parquet(INC / "incident_sensor_mapping.parquet")
        s.inc_prim = m[m.primary][["ID", "sensor_id", "distance_km"]].astype({"sensor_id": str})
        s.loaded["incidents"] = len(s.inc)
        return s

    # ---------------------------------------------------------------- helpers
    def row(self, sim_time: str) -> int:
        try:
            t = pd.Timestamp(sim_time).floor("5min")
        except (ValueError, TypeError):
            raise APIError(400, "BAD_TIME", f"cannot parse sim_time {sim_time!r}")
        if t.tzinfo is not None:
            t = t.tz_localize(None)
        i = self.ts.get_indexer([t])[0]
        if i < 0 or i not in self.arow:
            raise APIError(400, "BAD_TIME", f"sim_time must lie in the test split, {self.ts[self.anchors[0]]} to "
                                            f"{self.ts[self.anchors[-1]]} (historical replay mode)")
        return int(i)

    def nearest_node(self, lat: float, lon: float, max_m: float = 10000.0):
        d = _haversine_m(lat, lon, self.node_xy.lat.to_numpy(), self.node_xy.lon.to_numpy())
        j = int(np.argmin(d))
        if d[j] > max_m:
            raise APIError(400, "OUT_OF_AREA", f"no freeway node within {max_m / 1000:.0f} km of ({lat}, {lon}); "
                                               "routing covers the PeMS-BAY freeway network only")
        return self.node_xy.index[j], float(d[j])

    # -- snapping to the road itself (car travel: leave from / arrive at the pin, on the carriageway nearest to it)
    def _segments(self):
        if getattr(self, "_seg", None) is None:
            lat0 = float(self.node_xy.lat.mean())
            kx, ky = 111320.0 * math.cos(math.radians(lat0)), 110574.0
            A, B, eid, cum, tot = [], [], [], [], []
            for e, c in enumerate(self.coords):
                xy = np.array([[x * kx, y * ky] for x, y in c])
                d = np.hypot(*(xy[1:] - xy[:-1]).T)
                cs = np.concatenate([[0.0], np.cumsum(d)])
                A.append(xy[:-1]); B.append(xy[1:]); eid.append(np.full(len(d), e)); cum.append(cs[:-1]); tot.append(np.full(len(d), cs[-1]))
            self._seg = (kx, ky, np.vstack(A), np.vstack(B), np.concatenate(eid), np.concatenate(cum), np.concatenate(tot))
        return self._seg

    def nearest_edge(self, lat: float, lon: float, max_m: float = 10000.0):
        """Nearest directed road edge to (lat, lon): (eid, fraction along the edge 0-1, distance m, snapped lat, snapped lon).
        The two carriageways of a freeway are separate directed edges, so the one nearest the pin wins."""
        kx, ky, A, B, eid, cum, tot = self._segments()
        P = np.array([lon * kx, lat * ky])
        AB = B - A
        L2 = np.maximum((AB ** 2).sum(1), 1e-9)
        t = np.clip(((P - A) * AB).sum(1) / L2, 0.0, 1.0)
        Q = A + AB * t[:, None]
        d = np.hypot(*(Q - P).T)
        j = int(np.argmin(d))
        if d[j] > max_m:
            raise APIError(400, "OUT_OF_AREA", f"no freeway within {max_m / 1000:.0f} km of ({lat}, {lon}); "
                                               "routing covers the PeMS-BAY freeway network only")
        frac = float((cum[j] + t[j] * math.sqrt(L2[j])) / max(tot[j], 1e-9))
        return int(eid[j]), min(max(frac, 0.0), 1.0), float(d[j]), float(Q[j][1] / ky), float(Q[j][0] / kx)

    def legs_geometry(self, legs: list) -> dict:
        """legs = [(eid, f0, f1), ...] -> LineString; each leg is the part of the edge between the two fractions."""
        pts = []
        for eid, f0, f1 in legs:
            c = np.array(self.coords[eid])
            if f1 - f0 < 1e-9:
                continue
            seg = np.hypot(*np.diff(c, axis=0).T)
            cs = np.concatenate([[0.0], np.cumsum(seg)])
            T = cs[-1] if cs[-1] > 0 else 1.0
            a, b = f0 * T, f1 * T
            inner = [i for i in range(len(c)) if a < cs[i] < b]
            at = lambda x: np.array([np.interp(x, cs, c[:, 0]), np.interp(x, cs, c[:, 1])])
            part = [at(a)] + [c[i] for i in inner] + [at(b)]
            pts.extend(part if not pts else part[1:])
        return {"type": "LineString", "coordinates": [[round(float(x), 6), round(float(y), 6)] for x, y in pts]}

    def active_incidents(self, r: int) -> pd.DataFrame:
        # strict: the incident must have started by sim_time itself (its 5-min start bin alone would reveal an incident
        # starting later inside the same bin)
        a = self.inc[(self.inc.active_start_bin <= r) & (self.inc.active_end_bin_excl > r) & (self.inc.start_local <= self.ts[r])]
        return a

    def geometry(self, path: list[int]) -> dict:
        pts = []
        for eid in path:
            c = self.coords[eid]
            pts.extend(c if not pts else c[1:])
        return {"type": "LineString", "coordinates": [[round(x, 6), round(y, 6)] for x, y in pts]}


def is_finite(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def metrics_tables() -> dict:
    """Stored experiment tables (CSV) for the dashboard."""
    files = {"R1_metr_la": RESULTS / "tables" / "R1_metr_la.csv", "R2_pems_bay": RESULTS / "tables" / "R2_pems_bay.csv",
             "bootstrap_ci": RESULTS / "analysis" / "bootstrap_ci.csv", "onset": RESULTS / "analysis" / "onset.csv",
             "R3_h1": RESULTS / "tables" / "R3_h1.csv", "subset_mae": RESULTS / "analysis" / "subset_mae.csv", "incident_E4_E5": RESULTS / "incident" / "incident_eval.csv",
             "ablation_E3": RESULTS / "ablation" / "E3_eval.csv", "ablation_E6": RESULTS / "ablation" / "E6_eval.csv",
             "routing_E9_summary": RESULTS / "routing" / "E9_summary.csv", "routing_E9_h3": RESULTS / "routing" / "E9_h3.csv",
             "conformal_adaptive": RESULTS / "uncertainty" / "conformal_adaptive_summary.csv",
             "risk_aware_routing": RESULTS / "routing" / "risk_aware_summary.csv"}
    out = {}
    for k, f in files.items():
        if f.exists():
            df = pd.read_csv(f)
            out[k] = json.loads(df.to_json(orient="records"))
    return out
