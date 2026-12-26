"""Per-sensor ARIMA baseline (blueprint 10.2), statsmodels state-space SARIMAX.

Parameters are estimated once per sensor on a recent block of the training split (zeros -> NaN, so the Kalman
filter treats them as missing). With parameters fixed, the model is applied to the whole series and the
filtered state a_{t|t} at every anchor t gives the h-step forecasts in closed form:
    y_{t+h|t} = d + Z (T^h a_{t|t} + sum_{j<h} T^j c)
which equals statsmodels' own multi-step forecast from origin t (asserted in tests/test_arima.py) but costs one
filter pass per sensor instead of one forecast call per window.
"""
from __future__ import annotations

import warnings

import numpy as np


def _sarimax(endog, order):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    trend = "c" if order[1] == 0 else "n"
    # Stationarity and invertibility are enforced (statsmodels defaults): without them some sensors fitted
    # explosive AR polynomials and multi-step forecasts overflowed (run logged in results/logs/invalidated_runs.csv).
    return SARIMAX(endog, order=order, trend=trend, enforce_stationarity=True, enforce_invertibility=True)


PLAUSIBLE_MPH = 200.0


def persistence(series: np.ndarray, anchors: np.ndarray, n_out: int = 12, fallback_mean: float | None = None) -> np.ndarray:
    """Last observed (non-zero) value at or before each anchor, repeated for all horizons."""
    y = np.where(series > 0, series, np.nan)
    idx = np.where(~np.isnan(y), np.arange(len(y)), 0)
    last = np.maximum.accumulate(idx)
    v = y[last[anchors]]
    fill = float(fallback_mean) if fallback_mean is not None else float(np.nanmean(y))
    v = np.where(np.isnan(v), fill, v)
    return np.repeat(v[:, None], n_out, axis=1)


def fit_sensor_robust(series, fit_slice, order, anchors, n_out=12):
    """fit_sensor with lbfgs, then powell; if both fail or give non-finite/implausible forecasts
    (|y| > 200 mph), fall back to persistence. Returns (forecasts, status, message)."""
    msg = ""
    for method in ("lbfgs", "powell"):
        try:
            f, _, conv = fit_sensor(series, fit_slice, order, anchors, n_out, method)
            if np.isfinite(f).all() and np.abs(f).max() <= PLAUSIBLE_MPH:
                return f, ("ok" if conv else "ok_nonconverged") + ("" if method == "lbfgs" else "_powell"), msg
            msg += f"{method}: implausible forecasts (max |y| {np.nanmax(np.abs(f)):.3g}); "
        except Exception as e:
            msg += f"{method}: {e!r}; "
    fit_vals = np.where(series[fit_slice] > 0, series[fit_slice], np.nan)
    fit_mean = float(np.nanmean(fit_vals)) if np.isfinite(fit_vals).any() else 0.0
    return persistence(series, anchors, n_out, fallback_mean=fit_mean), "fallback_persistence", msg


def fit_sensor(series: np.ndarray, fit_slice: slice, order: tuple[int, int, int], anchors: np.ndarray, n_out: int = 12,
               method: str = "lbfgs"):
    """Returns (forecasts (len(anchors), n_out), params, converged)."""
    y = np.where(series > 0, series, np.nan).astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _sarimax(y[fit_slice], order).fit(disp=False, maxiter=200 if method == "lbfgs" else 2000, method=method)
        full = res.apply(y)                       # same parameters, filter the whole series
    fr = full.filter_results
    Tm = fr.transition[:, :, 0]
    Z = fr.design[0, :, 0]
    c = fr.state_intercept[:, 0]
    d = fr.obs_intercept[0, 0]
    A = fr.filtered_state[:, anchors]             # (k, n)
    out = np.empty((n_out, A.shape[1]))
    acc_c = np.zeros_like(c)
    P = np.eye(len(Tm))
    for h in range(n_out):
        acc_c = Tm @ acc_c + c                    # sum_{j<=h} T^j c  (shifted form)
        P = Tm @ P                                # T^(h+1)
        out[h] = d + Z @ (P @ A) + Z @ acc_c
    conv = bool(res.mle_retvals.get("converged", True)) if res.mle_retvals else True
    return out.T, res.params, conv


class ArimaBaseline:
    def __init__(self, order: tuple[int, int, int]):
        self.order = tuple(order)
