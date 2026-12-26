"""METR-LA view for the API (improvement work, 27 Nov 2026): sensors, current speeds and forecasts of the METR-LA
test split in historical replay mode. Read-only: METR-LA has no incident data (project rule) and no routing graph, so
there is no routing, incident or NLP view for it; the two datasets are never mixed.

Loaded lazily on the first /api/la/... request, so PeMS-BAY start-up is unchanged. Forecasts are the stored test-set
predictions of the selected STGCN (seed 0, results/selection/E1_metr_la.json); "ha" is the time-of-week mean of the
training rows. Missing readings (METR-LA stores them as 0, mask = 0) are filled for display as in
src.routing.edge_speeds.sensor_tables: last valid reading within 15 min, else the time-of-week mean, else free-flow.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import PROC, RESULTS

DS = "metr_la"
_LA_LOCK = threading.Lock()
_LA_CACHE: "LAState | None" = None


@dataclass
class LAState:
    ts: pd.DatetimeIndex
    sensors: pd.DataFrame
    mask: np.ndarray
    filled: np.ndarray
    ha_tab: np.ndarray
    tow: np.ndarray
    ff: np.ndarray
    stgcn: np.ndarray
    anchors: np.ndarray
    arow: dict
    model_file: str
    lstm: np.ndarray | None = None      # improved LSTM baseline (X1), seed 0; None if its predictions are absent
    lstm_file: str = ""
    arima: np.ndarray | None = None     # ARIMA(6,1,2) baseline per sensor; None if its predictions are absent
    conf_q90: np.ndarray | None = None  # 90% split-conformal half-widths (12, 5, N) from quantiles_metr_la.npz
    conf_blocks: np.ndarray | None = None  # local-hour bin edges [0, 6, 10, 15, 19, 24]
    extra_preds: dict[str, np.ndarray] = field(default_factory=dict)
    extra_files: dict[str, str] = field(default_factory=dict)
    reg_q_lo: np.ndarray | None = None
    reg_q_hi: np.ndarray | None = None
    reg_levels: np.ndarray | None = None
    reg_thresh: np.ndarray | None = None
    reg_ff: np.ndarray | None = None
    speed: np.ndarray | None = None

    def row(self, sim_time: str) -> int:
        from src.api.state import APIError
        try:
            t = pd.Timestamp(sim_time).floor("5min")
        except (ValueError, TypeError):
            raise APIError(400, "BAD_TIME", f"cannot parse sim_time {sim_time!r}")
        if t.tzinfo is not None:
            t = t.tz_localize(None)
        i = self.ts.get_indexer([t])[0]
        if i < 0 or i not in self.arow:
            raise APIError(400, "BAD_TIME", f"sim_time must lie in the METR-LA test split, {self.ts[self.anchors[0]]} to "
                                            f"{self.ts[self.anchors[-1]]} (historical replay mode)")
        return int(i)

    def index_of(self, sensor_id: str) -> int:
        from src.api.state import APIError
        idx = np.flatnonzero(self.sensors.sensor_id.to_numpy() == sensor_id)
        if len(idx) == 0:
            raise APIError(404, "NOT_AVAILABLE", f"unknown METR-LA sensor {sensor_id}")
        return int(self.sensors.node_idx.iat[idx[0]])


def la_state() -> LAState:
    global _LA_CACHE
    if _LA_CACHE is not None:
        return _LA_CACHE
    with _LA_LOCK:
        if _LA_CACHE is not None:
            return _LA_CACHE
        _LA_CACHE = _build_la_state()
        return _LA_CACHE


def _build_la_state() -> LAState:
    d = PROC / DS
    speed, mask = np.load(d / "speed.npy").astype(np.float64), np.load(d / "mask.npy").astype(bool)
    ts = pd.DatetimeIndex(np.load(d / "timestamps.npy"))
    tr_end = json.loads((d / "scaler.json").read_text())["fit_rows"][1]
    tow = np.asarray(ts.dayofweek * 288 + ts.hour * 12 + ts.minute // 5)
    obs = np.where(mask[: tr_end + 1], speed[: tr_end + 1], np.nan)
    ff = np.nanpercentile(obs, 85, axis=0)
    df = pd.DataFrame(obs)
    df["tow"] = tow[: tr_end + 1]
    m = df.groupby("tow").mean()
    ha = np.full((2016, speed.shape[1]), np.nan)
    ha[m.index.to_numpy()] = m.to_numpy()
    ha = np.where(np.isnan(ha), ff, ha)
    last = pd.DataFrame(np.where(mask, speed, np.nan)).ffill(limit=3).to_numpy()
    filled = np.where(np.isnan(last), ha[tow], last)
    sel = json.loads((RESULTS / "selection" / "E1_metr_la.json").read_text())["stgcn"]["selected"]["run"]
    name = sel.rsplit("_s", 1)[0] + "_s0"
    stgcn, anchors = _pred(name)
    from src.api.state import discover_modern_runs, wide_lstm_run
    lstm_name = wide_lstm_run(DS)
    lstm = None
    if lstm_name:
        lstm, a2 = _pred(lstm_name)
        assert np.array_equal(a2, anchors), "LSTM and STGCN test anchors differ"
    arima = None
    if (RESULTS / "predictions" / DS / "arima612.npz").exists():
        arima, a3 = _pred("arima612")
        assert np.array_equal(a3, anchors), "ARIMA and STGCN test anchors differ"
    extra_preds: dict[str, np.ndarray] = {}
    extra_files: dict[str, str] = {}
    for key, run_name in discover_modern_runs(DS).items():
        arr, ak = _pred(run_name)
        assert np.array_equal(ak, anchors), f"{key} and STGCN test anchors differ"
        extra_preds[key] = arr
        extra_files[key] = run_name
    conf_q90 = conf_blocks = None
    qf = RESULTS / "uncertainty" / "quantiles_metr_la.npz"
    if qf.exists():
        z = np.load(qf)
        li = int(np.flatnonzero(np.isclose(z["levels"], 0.9))[0])
        conf_q90 = z["q"][li].astype(np.float32)
        conf_blocks = z["blocks"].astype(np.int64)
    reg_q_lo = reg_q_hi = reg_levels = reg_thresh = reg_ff = None
    rqf = RESULTS / "uncertainty" / "quantiles_regime_metr_la.npz"
    if rqf.exists():
        rz = np.load(rqf)
        reg_q_lo = rz["q_lo"].astype(np.float32)
        reg_q_hi = rz["q_hi"].astype(np.float32)
        reg_levels = rz["levels"].astype(np.float64)
        reg_thresh = rz["regime_thresh"].astype(np.float64)
        reg_ff = rz["free_flow"].astype(np.float32)
    s = pd.read_parquet(d / "sensors.parquet")
    s["sensor_id"] = s.sensor_id.astype(str)
    return LAState(ts, s, mask, filled, ha, tow, ff, stgcn, anchors, {int(a): i for i, a in enumerate(anchors)}, name,
                   lstm, lstm_name or "", arima, conf_q90, conf_blocks, extra_preds, extra_files,
                   reg_q_lo, reg_q_hi, reg_levels, reg_thresh, reg_ff,
                   speed=np.load(d / "speed.npy", mmap_mode="r"))


def _pred(name: str):
    """Stored test predictions [anchors, 12, N] (atomic mmap cache with staleness check and in-memory fallback) and their anchors."""
    from src.api.state import CACHE, atomic_mmap_cache
    src_path = RESULTS / "predictions" / DS / f"{name}.npz"
    z = np.load(src_path)
    cache = CACHE / f"metr_la_{name}.npy"
    arr = atomic_mmap_cache(cache, lambda: z["y_hat"], src_path=src_path)
    return arr, z["anchors"].astype(np.int64)
