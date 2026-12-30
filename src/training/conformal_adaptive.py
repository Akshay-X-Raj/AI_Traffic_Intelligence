"""Regime-conditioned & delayed-feedback adaptive conformal prediction (Phase 1, 2026-12-20).

Extends src/training/conformal.py without modifying any baseline output files:
  - Strictly causal forecast regime assignment using only the 12 input steps and model forecast.
  - Asymmetric (signed) conformal quantiles to handle downside congestion skew.
  - Hierarchical fallback: (regime, sensor) -> pooled (regime) -> pooled (all), never falling back from
    congested to a sensor's free-flow quantile.
  - Delayed-feedback Adaptive Conformal Inference (ACI) over a finite validation quantile grid
    (alpha_t clipped to [0.005, 0.50] rather than unbounded (-inf, +inf) intervals), updating
    alpha_t strictly once target row at[rev] + h_step <= at[t] has been revealed.
  - Proper interval scoring via the Winkler score.

Methods compared:
  sensor_tod    symmetric |e| per (sensor, horizon, time-of-day block)  [baseline from conformal.py]
  adaptive_vol  symmetric |e| / (v + c) per (sensor, horizon)           [baseline from conformal.py]
  regime_sym    symmetric |e| per (regime, sensor, horizon)
  regime_asym   asymmetric signed (y - y_hat) per (regime, sensor, horizon)
  aci_sensor    online delayed-feedback ACI over sensor_tod grid
  regime_aci    online delayed-feedback ACI over regime_asym grid

Outputs (in results/uncertainty/):
  quantiles_regime_<dataset>.npz   (STGCN seed 0, all 12 horizons: q_lo, q_hi, q_sym, levels, regime_thresh, free_flow)
  conformal_adaptive_test.csv      (per-run, per-method, per-subset metrics)
  conformal_adaptive_summary.csv   (aggregated over seeds)
  conformal_adaptive.md            (formatted markdown comparison)

    python -m src.training.conformal_adaptive [--gamma 0.02] [--seed0-only]
numpy / pandas only - must not import torch (OpenMP conflict, see tests/run_tests.py).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src import PROC, RESULTS, ROOT
from src.training.conformal import BLOCKS, HZ, LABEL, LEVELS, MIN_CELLS, OUT, SELECTION, conf_q, input_vol
from src.training.metrics import horizon_label

REGIME_THRESH = (0.65, 0.85)   # 0: congested (<0.65), 1: transitional ([0.65,0.85)), 2: free-flow (>=0.85)
MODERN_LABELS = {"stid": "STID", "gwnet": "Graph WaveNet", "patchstg": "PatchSTG", "staeformer": "STAEformer"}
N_REGIMES = len(REGIME_THRESH) + 1
METHODS = ("sensor_tod", "adaptive_vol", "regime_sym", "regime_asym", "aci_sensor", "regime_aci", "regime_aci_per_regime")
ACI_GAMMA = 0.02
ALPHA_MIN = 0.005
ALPHA_MAX = 0.50
GRID_LEVELS = np.linspace(0.50, 0.995, 100)
GRID_STEP = float(GRID_LEVELS[1] - GRID_LEVELS[0])


def last_observed(speed: np.ndarray, mask: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """Most recent observed speed in the 12 input steps ending at each anchor; NaN if all 12 are masked."""
    idx = anchors[:, None] + np.arange(-11, 1)
    x, m = speed[idx], mask[idx]                          # (M, 12, N)
    pos = np.where(m, np.arange(12)[None, :, None], -1)
    last_i = pos.max(axis=1)                              # (M, N)
    has = last_i >= 0
    picked = np.take_along_axis(x, np.maximum(last_i, 0)[:, None, :], axis=1)[:, 0, :]
    return np.where(has, picked, np.nan).astype(np.float32)


def forecast_regime(
    y_hat: np.ndarray,
    x_last: np.ndarray,
    free_flow: np.ndarray,
    thresh=REGIME_THRESH,
) -> np.ndarray:
    """Strictly causal regime index in {0, 1, 2} from min(y_hat, x_last) / free_flow."""
    xl = x_last[:, None, :]
    ref = np.where(np.isnan(xl), y_hat, np.minimum(y_hat, xl))
    ratio = ref / np.maximum(free_flow[None, None, :], 1.0)
    return np.digitize(ratio, thresh).astype(np.int8)


def _fast_conf_q(score: np.ndarray, ok: np.ndarray, levels=LEVELS, axis: int = 0):
    """Vectorized multi-level finite-sample conformal quantiles (sorts once, indexes all levels together)."""
    lev_arr = np.asarray(levels, dtype=np.float64)
    if score.ndim == 1:
        n = int(ok.sum())
        if n == 0:
            return np.full(len(lev_arr), np.inf, dtype=np.float64), n
        s = np.sort(score[ok])
        k = np.ceil((n + 1) * lev_arr).astype(np.int64) - 1
        q = np.where(k < n, s[np.clip(k, 0, len(s) - 1)], np.inf)
        return q, n
    if axis != 0 or score.ndim != 2:
        return conf_q(score, ok, levels=levels, axis=axis)
    M, N = score.shape
    n = ok.sum(axis=0)
    if M == 0:
        return np.full((len(lev_arr), N), np.inf, dtype=np.float64), n
    s = np.sort(np.where(ok, score, np.inf), axis=0)
    k = np.ceil((n[None, :] + 1) * lev_arr[:, None]).astype(np.int64) - 1
    q = np.where(k < n[None, :], s[np.clip(k, 0, M - 1), np.arange(N)[None, :]], np.inf)
    return q, n


def signed_conf_q(resid: np.ndarray, ok: np.ndarray, levels=LEVELS, axis: int = 0):
    """Finite-sample asymmetric signed conformal quantiles for resid = y_true - y_hat.
    Uses one-sided level 1 - (1 - L)/2 on each tail so [q_lo, q_hi] covers >= L on exchangeable data.
    Returns (q_lo, q_hi, n) where q_lo = -q_neg (typically <= 0) and q_hi = q_pos (typically >= 0).
    """
    one_side = tuple(1.0 - (1.0 - float(lev)) / 2.0 for lev in levels)
    q_neg, n = _fast_conf_q(-resid, ok, levels=one_side, axis=axis)
    q_pos, _ = _fast_conf_q(resid, ok, levels=one_side, axis=axis)
    return -q_neg, q_pos, n


def winkler_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> np.ndarray:
    """Proper interval scoring rule: width + (2/alpha) * overshoot."""
    return (hi - lo) + (2.0 / alpha) * np.maximum(lo - y, 0.0) + (2.0 / alpha) * np.maximum(y - hi, 0.0)


def _finite_fallback(arr: np.ndarray, fallback_vals: np.ndarray) -> np.ndarray:
    """Replace non-finite entries in arr (G, N) with fallback_vals (G,) then finite max along axis 0."""
    out = np.where(np.isfinite(arr), arr, fallback_vals[:, None])
    if not np.isfinite(out).all():
        finite_vals = out[np.isfinite(out)]
        cap = float(finite_vals.max()) if finite_vals.size > 0 else 0.0
        out = np.where(np.isfinite(out), out, cap)
    return out


def _cap_pool_inf(pool: np.ndarray, scores: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Replace any infinite tail quantile in a 1D pooled quantile vector with the max finite observed score."""
    if np.isfinite(pool).all():
        return pool
    vals = scores[ok]
    cap = float(np.max(vals)) if vals.size > 0 else 0.0
    return np.where(np.isfinite(pool), pool, cap)


def _hierarchical_sym_q(rh: np.ndarray, mh: np.ndarray, reg_h: np.ndarray, levels, min_cells: int = MIN_CELLS):
    """Symmetric |e| quantiles of shape (len(levels), N_REGIMES, N) with fallback:
    (regime, sensor) -> pooled (regime) -> pooled (all).
    """
    L, N = len(levels), rh.shape[1]
    out = np.empty((L, N_REGIMES, N), dtype=np.float64)
    q_all = _cap_pool_inf(_fast_conf_q(rh.ravel(), mh.ravel(), levels=levels)[0], rh, mh)
    for r in range(N_REGIMES):
        sel = reg_h == r
        mr = mh & sel
        if mr.any():
            q_pool = _fast_conf_q(rh[mr], np.ones(int(mr.sum()), dtype=bool), levels=levels)[0]
            q_pool = np.where(np.isfinite(q_pool), q_pool, q_all)
        else:
            q_pool = q_all
        q_rs, n_rs = _fast_conf_q(rh, mr, levels=levels, axis=0)
        ok_group = (n_rs[None, :] >= min_cells) & np.isfinite(q_rs)
        out[:, r, :] = np.where(ok_group, q_rs, q_pool[:, None])
    return np.maximum.accumulate(out, axis=0)


def _hierarchical_asym_q(eh: np.ndarray, mh: np.ndarray, reg_h: np.ndarray, levels, min_cells: int = MIN_CELLS):
    """Asymmetric signed (y - y_hat) quantiles (q_lo, q_hi) of shape (len(levels), N_REGIMES, N) with fallback:
    (regime, sensor) -> pooled (regime) -> pooled (all).
    """
    L, N = len(levels), eh.shape[1]
    out_lo = np.empty((L, N_REGIMES, N), dtype=np.float64)
    out_hi = np.empty((L, N_REGIMES, N), dtype=np.float64)
    ql_all, qh_all, _ = signed_conf_q(eh.ravel(), mh.ravel(), levels=levels)
    ql_all = -_cap_pool_inf(-ql_all, -eh, mh)
    qh_all = _cap_pool_inf(qh_all, eh, mh)
    for r in range(N_REGIMES):
        sel = reg_h == r
        mr = mh & sel
        if mr.any():
            ql_p, qh_p, _ = signed_conf_q(eh[mr], np.ones(int(mr.sum()), dtype=bool), levels=levels)
            ql_p = np.where(np.isfinite(ql_p), ql_p, ql_all)
            qh_p = np.where(np.isfinite(qh_p), qh_p, qh_all)
        else:
            ql_p, qh_p = ql_all, qh_all
        ql_rs, qh_rs, n_rs = signed_conf_q(eh, mr, levels=levels, axis=0)
        ok_lo = (n_rs[None, :] >= min_cells) & np.isfinite(ql_rs)
        ok_hi = (n_rs[None, :] >= min_cells) & np.isfinite(qh_rs)
        out_lo[:, r, :] = np.where(ok_lo, ql_rs, ql_p[:, None])
        out_hi[:, r, :] = np.where(ok_hi, qh_rs, qh_p[:, None])
    return np.minimum.accumulate(out_lo, axis=0), np.maximum.accumulate(out_hi, axis=0)


class AdaptiveCalib:
    """Validation-fitted quantiles and fine ACI grids for one model across chosen 0-based horizon indices."""

    def __init__(
        self,
        yv: np.ndarray,
        Yv: np.ndarray,
        Mv: np.ndarray,
        blk_v: np.ndarray,
        vol_v: np.ndarray,
        reg_v: np.ndarray,
        horizons=tuple(range(12)),
    ):
        self.horizons = tuple(int(h) for h in horizons)
        H = len(self.horizons)
        L = len(LEVELS)
        G = len(GRID_LEVELS)
        NB = len(BLOCKS) - 1
        N = Yv.shape[2]

        self.c = float(np.nanmedian(vol_v))
        if not np.isfinite(self.c):
            self.c = 1.0
        vol_v_f = np.nan_to_num(vol_v, nan=self.c) + self.c

        self.q_tod = np.empty((L, H, NB, N), dtype=np.float64)
        self.q_vol = np.empty((L, H, N), dtype=np.float64)
        self.q_reg_sym = np.empty((L, H, N_REGIMES, N), dtype=np.float64)
        self.q_reg_lo = np.empty((L, H, N_REGIMES, N), dtype=np.float64)
        self.q_reg_hi = np.empty((L, H, N_REGIMES, N), dtype=np.float64)

        self.grid_tod = np.empty((G, H, NB, N), dtype=np.float32)
        self.grid_reg_lo = np.empty((G, H, N_REGIMES, N), dtype=np.float32)
        self.grid_reg_hi = np.empty((G, H, N_REGIMES, N), dtype=np.float32)

        for hi_idx, h in enumerate(self.horizons):
            eh = (Yv[:, h] - yv[:, h]).astype(np.float64)
            rh = np.abs(eh)
            mh = Mv[:, h]
            bh = blk_v[:, h]
            regh = reg_v[:, h]

            # Baseline sensor_tod & adaptive_vol
            q_s, _ = _fast_conf_q(rh, mh, levels=LEVELS)
            q_all = _cap_pool_inf(_fast_conf_q(rh.ravel(), mh.ravel(), levels=LEVELS)[0], rh, mh)
            q_s = np.maximum.accumulate(np.where(np.isfinite(q_s), q_s, q_all[:, None]), axis=0)
            for b in range(NB):
                sel = bh == b
                if not sel.any():
                    self.q_tod[:, hi_idx, b] = q_s
                    continue
                qb, nb = _fast_conf_q(rh[sel], mh[sel], levels=LEVELS)
                self.q_tod[:, hi_idx, b] = np.maximum.accumulate(
                    np.where((nb[None, :] >= MIN_CELLS) & np.isfinite(qb), qb, q_s), axis=0
                )

            sv = rh / vol_v_f
            q_va, _ = _fast_conf_q(sv, mh, levels=LEVELS)
            q_va_pool = _cap_pool_inf(_fast_conf_q(sv.ravel(), mh.ravel(), levels=LEVELS)[0], sv, mh)
            self.q_vol[:, hi_idx] = np.where(np.isfinite(q_va), q_va, q_va_pool[:, None])

            # Regime-conditioned symmetric & asymmetric quantiles
            self.q_reg_sym[:, hi_idx] = _hierarchical_sym_q(rh, mh, regh, LEVELS)
            ql, qh = _hierarchical_asym_q(eh, mh, regh, LEVELS)
            self.q_reg_lo[:, hi_idx] = ql
            self.q_reg_hi[:, hi_idx] = qh

            # Fine ACI grid: sensor_tod (symmetric)
            g_all = _cap_pool_inf(_fast_conf_q(rh.ravel(), mh.ravel(), levels=GRID_LEVELS)[0], rh, mh)
            g_s, _ = _fast_conf_q(rh, mh, levels=GRID_LEVELS)
            g_s = np.maximum.accumulate(_finite_fallback(g_s, g_all), axis=0)
            for b in range(NB):
                sel = bh == b
                if not sel.any():
                    self.grid_tod[:, hi_idx, b] = g_s.astype(np.float32)
                    continue
                gb, nb = _fast_conf_q(rh[sel], mh[sel], levels=GRID_LEVELS)
                ok_b = (nb[None, :] >= MIN_CELLS) & np.isfinite(gb)
                self.grid_tod[:, hi_idx, b] = np.maximum.accumulate(
                    np.where(ok_b, gb, g_s), axis=0
                ).astype(np.float32)

            # Fine ACI grid: regime_asym (signed)
            gl, gh = _hierarchical_asym_q(eh, mh, regh, GRID_LEVELS)
            self.grid_reg_lo[:, hi_idx] = gl.astype(np.float32)
            self.grid_reg_hi[:, hi_idx] = gh.astype(np.float32)

    def bounds_static(
        self,
        method: str,
        li: int,
        hi_idx: int,
        yt_hat_h: np.ndarray,
        blk_t_h: np.ndarray,
        vol_t: np.ndarray,
        reg_t_h: np.ndarray,
    ):
        """Return (lo, hi) arrays of shape (n_test, N) clipped to lo >= 0, hi >= lo."""
        if method == "sensor_tod":
            hw = self.q_tod[li, hi_idx][blk_t_h]
            ql, qh = -hw, hw
        elif method == "adaptive_vol":
            hw = self.q_vol[li, hi_idx][None, :] * (np.nan_to_num(vol_t, nan=self.c) + self.c)
            ql, qh = -hw, hw
        elif method == "regime_sym":
            hw = np.take_along_axis(self.q_reg_sym[li, hi_idx], reg_t_h, axis=0)
            ql, qh = -hw, hw
        elif method == "regime_asym":
            ql = np.take_along_axis(self.q_reg_lo[li, hi_idx], reg_t_h, axis=0)
            qh = np.take_along_axis(self.q_reg_hi[li, hi_idx], reg_t_h, axis=0)
        else:
            raise ValueError(f"Unknown static method: {method}")
        lo = np.maximum(yt_hat_h + ql, 0.0)
        hi = np.maximum(yt_hat_h + qh, lo)
        return lo, hi

    def bounds_aci_multi(
        self,
        method: str,
        alphas: np.ndarray,
        h_step: int,
        hi_idx: int,
        at: np.ndarray,
        yt_hat_h: np.ndarray,
        Yt_h: np.ndarray,
        Mt_h: np.ndarray,
        blk_t_h: np.ndarray,
        reg_t_h: np.ndarray,
        gamma: float = ACI_GAMMA,
        unbounded_aci: bool = False,
    ):
        """Strictly causal delayed-feedback ACI vectorized across all target alphas simultaneously.
        Returns (lo, hi) each of shape (len(alphas), n_test, N).
        When unbounded_aci=True, emits [0, +inf) whenever alpha_t <= 0 or 1 - alpha_t > gmax.
        """
        alphas = np.asarray(alphas, dtype=np.float64)
        L = len(alphas)
        n_test, N = yt_hat_h.shape
        lo = np.empty((L, n_test, N), dtype=np.float64)
        hi = np.empty((L, n_test, N), dtype=np.float64)
        alphas_col = alphas[:, None]
        arange_N = np.arange(N)[None, :]
        G = len(GRID_LEVELS)
        g0 = float(GRID_LEVELS[0])
        gmax = float(GRID_LEVELS[-1])
        a_lo = -float(gamma) if unbounded_aci else ALPHA_MIN
        assert len(at) <= 1 or np.all(np.diff(at) >= 0), "test anchors must be sorted ascending for causal ACI"
        at_list = at.tolist()
        rev = 0

        if method == "aci_sensor":
            alpha_t = np.broadcast_to(alphas[:, None], (L, N)).copy()
            g_tod = self.grid_tod[:, hi_idx]          # (G, NB, N)
            for t in range(n_test):
                at_t = at_list[t]
                while rev < t and at_list[rev] + h_step <= at_t:
                    obs = Mt_h[rev][None, :]
                    y_rev = Yt_h[rev][None, :]
                    miss = (y_rev < lo[:, rev]) | (y_rev > hi[:, rev])
                    alpha_t = np.where(
                        obs,
                        np.clip(alpha_t + gamma * (alphas_col - miss), a_lo, ALPHA_MAX),
                        alpha_t,
                    )
                    rev += 1
                eff_L = np.clip(1.0 - alpha_t, g0, gmax)
                pos = (eff_L - g0) / GRID_STEP
                i0 = np.minimum(pos.astype(np.int64), G - 2)
                frac = pos - i0
                b = blk_t_h[t]
                hw0 = g_tod[i0, b, arange_N]
                hw1 = g_tod[i0 + 1, b, arange_N]
                hw = hw0 + frac * (hw1 - hw0)
                yh_t = yt_hat_h[t][None, :]
                lo_t = np.maximum(yh_t - hw, 0.0)
                hi_t = np.maximum(yh_t + hw, lo_t)
                if unbounded_aci:
                    inf_m = (alpha_t <= 0.0) | ((1.0 - alpha_t) > gmax)
                    lo_t = np.where(inf_m, 0.0, lo_t)
                    hi_t = np.where(inf_m, np.inf, hi_t)
                lo[:, t] = lo_t
                hi[:, t] = hi_t
        elif method == "regime_aci":
            alpha_t = np.broadcast_to(alphas[:, None], (L, N)).copy()
            g_lo = self.grid_reg_lo[:, hi_idx]        # (G, 3, N)
            g_hi = self.grid_reg_hi[:, hi_idx]        # (G, 3, N)
            for t in range(n_test):
                at_t = at_list[t]
                while rev < t and at_list[rev] + h_step <= at_t:
                    obs = Mt_h[rev][None, :]
                    y_rev = Yt_h[rev][None, :]
                    miss = (y_rev < lo[:, rev]) | (y_rev > hi[:, rev])
                    alpha_t = np.where(
                        obs,
                        np.clip(alpha_t + gamma * (alphas_col - miss), a_lo, ALPHA_MAX),
                        alpha_t,
                    )
                    rev += 1
                eff_L = np.clip(1.0 - alpha_t, g0, gmax)
                pos = (eff_L - g0) / GRID_STEP
                i0 = np.minimum(pos.astype(np.int64), G - 2)
                frac = pos - i0
                r = reg_t_h[t][None, :]
                ql0 = g_lo[i0, r, arange_N]
                ql1 = g_lo[i0 + 1, r, arange_N]
                qh0 = g_hi[i0, r, arange_N]
                qh1 = g_hi[i0 + 1, r, arange_N]
                ql = ql0 + frac * (ql1 - ql0)
                qh = qh0 + frac * (qh1 - qh0)
                yh_t = yt_hat_h[t][None, :]
                lo_t = np.maximum(yh_t + ql, 0.0)
                hi_t = np.maximum(yh_t + qh, lo_t)
                if unbounded_aci:
                    inf_m = (alpha_t <= 0.0) | ((1.0 - alpha_t) > gmax)
                    lo_t = np.where(inf_m, 0.0, lo_t)
                    hi_t = np.where(inf_m, np.inf, hi_t)
                lo[:, t] = lo_t
                hi[:, t] = hi_t
        elif method == "regime_aci_per_regime":
            alpha_r = np.broadcast_to(alphas[:, None, None], (L, N_REGIMES, N)).copy()
            g_lo = self.grid_reg_lo[:, hi_idx]        # (G, 3, N)
            g_hi = self.grid_reg_hi[:, hi_idx]        # (G, 3, N)
            l_idx = np.arange(L)[:, None]
            for t in range(n_test):
                at_t = at_list[t]
                while rev < t and at_list[rev] + h_step <= at_t:
                    obs = Mt_h[rev][None, :]
                    y_rev = Yt_h[rev][None, :]
                    miss = (y_rev < lo[:, rev]) | (y_rev > hi[:, rev])
                    rr = reg_t_h[rev][None, :]
                    cur = alpha_r[l_idx, rr, arange_N]
                    upd = np.where(obs, np.clip(cur + gamma * (alphas_col - miss), a_lo, ALPHA_MAX), cur)
                    alpha_r[l_idx, rr, arange_N] = upd
                    rev += 1
                r = reg_t_h[t][None, :]
                at_cur = alpha_r[l_idx, r, arange_N]
                eff_L = np.clip(1.0 - at_cur, g0, gmax)
                pos = (eff_L - g0) / GRID_STEP
                i0 = np.minimum(pos.astype(np.int64), G - 2)
                frac = pos - i0
                ql0 = g_lo[i0, r, arange_N]
                ql1 = g_lo[i0 + 1, r, arange_N]
                qh0 = g_hi[i0, r, arange_N]
                qh1 = g_hi[i0 + 1, r, arange_N]
                ql = ql0 + frac * (ql1 - ql0)
                qh = qh0 + frac * (qh1 - qh0)
                yh_t = yt_hat_h[t][None, :]
                lo_t = np.maximum(yh_t + ql, 0.0)
                hi_t = np.maximum(yh_t + qh, lo_t)
                if unbounded_aci:
                    inf_m = (at_cur <= 0.0) | ((1.0 - at_cur) > gmax)
                    lo_t = np.where(inf_m, 0.0, lo_t)
                    hi_t = np.where(inf_m, np.inf, hi_t)
                lo[:, t] = lo_t
                hi[:, t] = hi_t
        else:
            raise ValueError(f"Unknown ACI method: {method}")
        return lo, hi

    def bounds_aci(
        self,
        method: str,
        alpha_target: float,
        h_step: int,
        hi_idx: int,
        at: np.ndarray,
        yt_hat_h: np.ndarray,
        Yt_h: np.ndarray,
        Mt_h: np.ndarray,
        blk_t_h: np.ndarray,
        reg_t_h: np.ndarray,
        gamma: float = ACI_GAMMA,
        unbounded_aci: bool = False,
    ):
        """Single-level convenience wrapper around bounds_aci_multi."""
        lo, hi = self.bounds_aci_multi(
            method, np.array([alpha_target], dtype=np.float64), h_step, hi_idx, at,
            yt_hat_h, Yt_h, Mt_h, blk_t_h, reg_t_h, gamma=gamma, unbounded_aci=unbounded_aci,
        )
        return lo[0], hi[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=float, default=ACI_GAMMA, help="ACI step size")
    ap.add_argument("--seed0-only", action="store_true", help="Evaluate only seed 0 per neural model")
    ap.add_argument("--datasets", nargs="+", default=["metr_la", "pems_bay"], help="Datasets to evaluate")
    ap.add_argument("--include-modern", action="store_true", help="Include available Phase 2A/2B modern model runs")
    ap.add_argument("--unbounded-aci", action="store_true", help="Emit [0, +inf) when alpha_t <= 0")
    ap.add_argument("--out-suffix", default="", help="Optional suffix for output CSV/MD files")
    args = ap.parse_args()

    out_suffix = args.out_suffix or ("_unbounded" if args.unbounded_aci else "")
    OUT.mkdir(parents=True, exist_ok=True)
    eval_horizons = tuple(h - 1 for h in HZ)
    rows = []

    for ds in args.datasets:
        d = PROC / ds
        speed = np.load(d / "speed.npy").astype(np.float32)
        mask = np.load(d / "mask.npy")
        ts = pd.DatetimeIndex(np.load(d / "timestamps.npy"))
        sc = json.loads((d / "scaler.json").read_text())
        tr_end = int(sc["fit_rows"][1])
        step_min = int(sc.get("step_min", 5))
        free = np.nanpercentile(np.where(mask[: tr_end + 1], speed[: tr_end + 1], np.nan), 85, axis=0).astype(np.float32)
        blk_row = np.digitize(np.asarray(ts.hour), BLOCKS[1:-1])
        peak_row = np.asarray((ts.dayofweek < 5) & (((ts.hour >= 7) & (ts.hour < 10)) | ((ts.hour >= 16) & (ts.hour < 19))))
        wkend_row = np.asarray(ts.dayofweek >= 5)
        inc = None
        if ds == "pems_bay":
            sp = pd.read_parquet(
                PROC / "incidents_bay_2017" / "channels" / "full.parquet",
                columns=["t_idx", "node_idx", "incident_active"],
            )
            sp = sp[sp["incident_active"] > 0]
            inc = np.zeros(speed.shape, bool)
            inc[sp["t_idx"].to_numpy(), sp["node_idx"].to_numpy()] = True

        av = np.load(d / "anchors_val.npy").astype(np.int64)
        at = np.load(d / "anchors_test.npy").astype(np.int64)
        off = np.arange(1, 13)
        Yv, Mv, blk_v = speed[av[:, None] + off], mask[av[:, None] + off], blk_row[av[:, None] + off]
        Yt, Mt, blk_t = speed[at[:, None] + off], mask[at[:, None] + off], blk_row[at[:, None] + off]
        vol_v, vol_t = input_vol(speed, mask, av), input_vol(speed, mask, at)
        xl_v, xl_t = last_observed(speed, mask, av), last_observed(speed, mask, at)

        def subsets(h):
            r = at + h
            yt = speed[r]
            s = {"all": np.ones_like(Mt[:, h - 1]), "peak": np.repeat(peak_row[r][:, None], yt.shape[1], 1)}
            s["offpeak"] = ~s["peak"]
            s["weekend"] = np.repeat(wkend_row[r][:, None], yt.shape[1], 1)
            s["congested"] = yt < 0.6 * free
            if inc is not None:
                s["incident"] = inc[r]
            return {k: v & Mt[:, h - 1] for k, v in s.items()}

        subs = {h: subsets(h) for h in HZ}
        sel_files = []
        if ds in SELECTION and (RESULTS / "selection" / f"{SELECTION[ds]}.json").exists():
            sel_files.append(RESULTS / "selection" / f"{SELECTION[ds]}.json")
        if args.include_modern:
            p2a_sel = RESULTS / "selection" / f"P2_modern_{ds}.json"
            if p2a_sel.exists():
                sel_files.append(p2a_sel)
            for sf in sorted((RESULTS / "selection").glob("P2B_*.json")):
                exp_yaml = ROOT / "experiments" / f"{sf.stem}.yaml"
                if not exp_yaml.exists():
                    continue
                import yaml
                exp_ds = yaml.safe_load(exp_yaml.read_text(encoding="utf-8")).get("dataset")
                if exp_ds != ds:
                    continue
                sel_files.append(sf)
        models = {"HA": ["ha"]} if (RESULTS / "predictions_val" / ds / "ha.npz").exists() else {}
        for sf in sel_files:
            sel = json.loads(sf.read_text())
            for m, s in sel.items():
                if not isinstance(s, dict) or "selected" not in s:
                    continue
                base = s["selected"]["run"].rsplit("_s", 1)[0]
                seeds = sorted(
                    int(p.stem.rsplit("_s", 1)[1])
                    for p in (RESULTS / "predictions_val" / ds).glob(f"{base}_s*.npz")
                    if p.stem.rsplit("_s", 1)[0] == base and (RESULTS / "predictions" / ds / p.name).exists()
                )
                if args.seed0_only:
                    seeds = [k for k in seeds if k == 0]
                if not seeds:
                    continue
                if m == "staeformer_film":
                    lab = f"STAEformer-FiLM ({sf.stem})"
                else:
                    lab = MODERN_LABELS.get(m, LABEL.get(m, m.upper()))
                    if lab in models:
                        lab = f"{lab} ({sf.stem})"
                models[lab] = [f"{base}_s{k}" for k in seeds]

        for label, names in models.items():
            for name in names:
                zv = np.load(RESULTS / "predictions_val" / ds / f"{name}.npz")
                zt = np.load(RESULTS / "predictions" / ds / f"{name}.npz")
                assert np.array_equal(zv["anchors"].astype(np.int64), av) and np.array_equal(zt["anchors"].astype(np.int64), at), name
                yv_hat = zv["y_hat"].astype(np.float32)
                yt_hat = zt["y_hat"].astype(np.float32)
                reg_v = forecast_regime(yv_hat, xl_v, free)
                reg_t = forecast_regime(yt_hat, xl_t, free)

                is_export = (label == "STGCN" and name.endswith("_s0"))
                fit_hz = tuple(range(12)) if is_export else eval_horizons
                cal = AdaptiveCalib(yv_hat, Yv, Mv, blk_v, vol_v, reg_v, horizons=fit_hz)
                if is_export:
                    np.savez_compressed(
                        OUT / f"quantiles_regime_{ds}.npz",
                        q_lo=cal.q_reg_lo.astype(np.float32),
                        q_hi=cal.q_reg_hi.astype(np.float32),
                        q_sym=cal.q_reg_sym.astype(np.float32),
                        levels=np.array(LEVELS),
                        regime_thresh=np.array(REGIME_THRESH),
                        free_flow=free.astype(np.float32),
                        model=name,
                    )

                alphas = np.array([1.0 - float(lev) for lev in LEVELS], dtype=np.float64)
                for h in HZ:
                    hname = horizon_label(h, step_min)
                    hi_idx = cal.horizons.index(h - 1)
                    yt_h = Yt[:, h - 1].astype(np.float64)
                    mt_h = Mt[:, h - 1]
                    yh_h = yt_hat[:, h - 1].astype(np.float64)
                    blk_h = blk_t[:, h - 1]
                    reg_h = reg_t[:, h - 1]

                    for meth in METHODS:
                        if meth in ("aci_sensor", "regime_aci", "regime_aci_per_regime"):
                            lo_all, hi_all = cal.bounds_aci_multi(
                                meth, alphas, h, hi_idx, at, yh_h, yt_h, mt_h, blk_h, reg_h,
                                gamma=args.gamma, unbounded_aci=args.unbounded_aci,
                            )
                        else:
                            lo_all = hi_all = None
                        for li, lev in enumerate(LEVELS):
                            alpha = float(alphas[li])
                            if lo_all is not None:
                                lo, hi = lo_all[li], hi_all[li]
                            else:
                                lo, hi = cal.bounds_static(meth, li, hi_idx, yh_h, blk_h, vol_t, reg_h)
                            cov = (yt_h >= lo) & (yt_h <= hi)
                            fin = np.isfinite(hi)
                            width = hi - lo
                            wink = winkler_score(yt_h, lo, hi, alpha)
                            for sname, S in subs[h].items():
                                n = int(S.sum())
                                if n == 0:
                                    continue
                                S_fin = S & fin
                                row = {
                                    "dataset": ds,
                                    "model": label,
                                    "run": name,
                                    "horizon": hname,
                                    "level": lev,
                                    "method": meth,
                                    "subset": sname,
                                    "cells": n,
                                    "coverage": float(cov[S].mean()),
                                    "width": float(width[S_fin].mean()) if S_fin.any() else float("nan"),
                                    "winkler": float(wink[S_fin].mean()) if S_fin.any() else float("nan"),
                                    "inf_rate": float((~fin)[S].mean()),
                                }
                                if sname == "all":
                                    per_sensor = cov.sum(0, where=S) / np.maximum(S.sum(0), 1)
                                    row["sensor_cov_p05"] = float(np.percentile(per_sensor[S.sum(0) > 0], 5))
                                rows.append(row)
                print(f"{ds} {name} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"conformal_adaptive_test{out_suffix}.csv", index=False)
    write_md(df, args.gamma, out_suffix=out_suffix)


def write_md(df: pd.DataFrame, gamma: float, out_suffix: str = "") -> None:
    g = df.groupby(["dataset", "model", "horizon", "level", "method", "subset"])
    agg_kw = dict(
        coverage=("coverage", "mean"),
        coverage_sd=("coverage", "std"),
        width=("width", "mean"),
        winkler=("winkler", "mean"),
        sensor_cov_p05=("sensor_cov_p05", "mean"),
        seeds=("run", "nunique"),
        cells=("cells", "first"),
    )
    if "inf_rate" in df.columns:
        agg_kw["inf_rate"] = ("inf_rate", "mean")
    agg = g.agg(**agg_kw).reset_index()
    agg.to_csv(OUT / f"conformal_adaptive_summary{out_suffix}.csv", index=False)

    pct = lambda x: f"{100 * x:.1f}"
    lines = [
        "# Adaptive & Regime-Conditioned Conformal Prediction",
        "",
        f"Generated by `src/training/conformal_adaptive.py` (ACI `gamma = {gamma}`, "
        f"`alpha_t` clipped to `[{ALPHA_MIN}, {ALPHA_MAX}]` unless `--unbounded-aci`, regime thresholds `{REGIME_THRESH}`). "
        "Note: clipping `alpha_t` to a bounded validation quantile grid yields practical finite intervals rather than "
        "unbounded `(-inf, +inf)` Gibbs & Candes asymptotic guarantees. "
        "Regimes are strictly causal (`min(y_hat, x_last) / free_flow`). "
        "Coverage = % of observed test cells inside `[lo, hi]`; width = mean `hi - lo` (mph); "
        "Winkler = proper interval score (lower is better). Neural models: mean over seeds (see seeds column; n=1 denotes seed 0).",
        "",
    ]

    for ds in list(dict.fromkeys(agg["dataset"].tolist())):
        lines += [f"## {ds}: STGCN 90 % intervals by method", ""]
        hz_cols = list(dict.fromkeys(agg.loc[agg.dataset == ds, "horizon"].tolist()))
        sub_list = ("all", "peak", "congested", "incident") if ds == "pems_bay" else ("all", "peak", "congested")
        for sname in sub_list:
            sub = agg[(agg.dataset == ds) & (agg.model == "STGCN") & (agg.level == 0.9) & (agg.subset == sname)]
            if sub.empty:
                continue
            hdr = " | ".join(f"{h} cov % | {h} width | {h} Winkler" for h in hz_cols)
            sep = "|".join(["---"] * (1 + 3 * len(hz_cols)))
            lines += [
                f"### {ds} — `{sname}` (90 % nominal, cells at {hz_cols[0]}: {int(sub[sub.horizon == hz_cols[0]].cells.iloc[0]):,})",
                "",
                f"| method | {hdr} |",
                f"|{sep}|",
            ]
            for meth in METHODS:
                x = sub[sub.method == meth].set_index("horizon")
                if x.empty:
                    continue
                vals = []
                for h in hz_cols:
                    vals += [pct(x.loc[h, "coverage"]), f"{x.loc[h, 'width']:.2f}", f"{x.loc[h, 'winkler']:.2f}"]
                lines.append(f"| `{meth}` | " + " | ".join(vals) + " |")
            lines.append("")

        lines += [f"### {ds}: All models at 90 % (`sensor_tod` vs `regime_asym` vs `regime_aci`)", "",
                  "| model | seeds | subset | method | " + " | ".join(f"{h} cov % (width / Wk)" for h in hz_cols) + f" | p05 sensor cov ({hz_cols[-1]}) |",
                  "|" + "|".join(["---"] * (5 + len(hz_cols))) + "|"]
        m_sub = agg[(agg.dataset == ds) & (agg.level == 0.9) & agg.subset.isin(("all", "congested")) & agg.method.isin(("sensor_tod", "regime_asym", "regime_aci"))]
        for (m, sname, meth), x in m_sub.groupby(["model", "subset", "method"], sort=False):
            x = x.set_index("horizon")
            n_seeds = int(x["seeds"].iloc[0])
            cells = [f"{pct(x.loc[h, 'coverage'])} ({x.loc[h, 'width']:.1f} / {x.loc[h, 'winkler']:.1f})" for h in hz_cols if h in x.index]
            p05 = pct(x.loc[hz_cols[-1], "sensor_cov_p05"]) if sname == "all" and hz_cols[-1] in x.index else "—"
            lines.append(f"| {m} | {n_seeds} | {sname} | `{meth}` | " + " | ".join(cells) + f" | {p05} |")
        lines.append("")

        lines += [f"### {ds}: STGCN `regime_aci` breakdown across 80 / 90 / 95 %", "",
                  "| subset | level | " + " | ".join(f"{h} cov % (width / Wk)" for h in hz_cols) + " |",
                  "|" + "|".join(["---"] * (2 + len(hz_cols))) + "|"]
        r_sub = agg[(agg.dataset == ds) & (agg.model == "STGCN") & (agg.method == "regime_aci")]
        for (sname, lev), x in r_sub.groupby(["subset", "level"], sort=False):
            x = x.set_index("horizon")
            cells = [f"{pct(x.loc[h, 'coverage'])} ({x.loc[h, 'width']:.1f} / {x.loc[h, 'winkler']:.1f})" for h in hz_cols if h in x.index]
            lines.append(f"| {sname} | {int(lev * 100)} % | " + " | ".join(cells) + " |")
        lines.append("")

    (OUT / f"conformal_adaptive{out_suffix}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
