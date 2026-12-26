"""Unit tests for regime-conditioned & delayed-feedback ACI conformal prediction and risk-aware routing.
numpy only - must not import torch.
"""
import numpy as np

from src.routing.edge_speeds import travel_time_s
from src.routing.td_dijkstra import Net, td_dijkstra
from src.training.conformal_adaptive import (
    AdaptiveCalib,
    forecast_regime,
    last_observed,
    winkler_score,
)


def test_signed_quantiles_cover_skewed_data():
    rng = np.random.default_rng(7)
    n, N = 2500, 2
    # Downside-skewed residuals: actual speeds often drop sharply below forecast
    yh = np.full((2 * n, 12, N), 20.0, dtype=np.float32)
    resid = -rng.exponential(scale=6.0, size=yh.shape) + rng.normal(0.0, 1.0, size=yh.shape)
    Y = np.maximum(yh + resid, 0.0).astype(np.float32)
    M = np.ones(Y.shape, dtype=bool)
    blk = np.zeros((2 * n, 12), dtype=np.int64)
    vol = np.ones((2 * n, N), dtype=np.float32)
    reg = np.zeros((2 * n, 12, N), dtype=np.int8)

    cal = AdaptiveCalib(yh[:n], Y[:n], M[:n], blk[:n], vol[:n], reg[:n], horizons=(2,))
    lo_sym, hi_sym = cal.bounds_static("regime_sym", 1, 0, yh[n:, 2], blk[n:, 2], vol[n:], reg[n:, 2])
    lo_asym, hi_asym = cal.bounds_static("regime_asym", 1, 0, yh[n:, 2], blk[n:, 2], vol[n:], reg[n:, 2])

    y_te = Y[n:, 2]
    cov_asym = ((y_te >= lo_asym) & (y_te <= hi_asym)).mean()
    assert 0.87 <= cov_asym <= 0.93, cov_asym

    wk_sym = winkler_score(y_te, lo_sym, hi_sym, 0.10).mean()
    wk_asym = winkler_score(y_te, lo_asym, hi_asym, 0.10).mean()
    assert wk_asym < wk_sym, (wk_asym, wk_sym)


def test_regime_assignment_is_strictly_causal():
    rng = np.random.default_rng(1)
    T, N = 80, 4
    speed = rng.uniform(20.0, 70.0, size=(T, N)).astype(np.float32)
    mask = np.ones((T, N), dtype=bool)
    anchors = np.array([20, 40, 60], dtype=np.int64)
    y_hat = rng.uniform(20.0, 70.0, size=(len(anchors), 12, N)).astype(np.float32)
    free_flow = np.full(N, 65.0, dtype=np.float32)

    xl_ref = last_observed(speed, mask, anchors)
    reg_ref = forecast_regime(y_hat, xl_ref, free_flow)

    # Perturb everything strictly after anchor 20
    speed_p = speed.copy()
    speed_p[21:] = 5.0
    xl_20 = last_observed(speed_p, mask, anchors[:1])
    reg_20 = forecast_regime(y_hat[:1], xl_20, free_flow)
    assert np.array_equal(xl_20, xl_ref[:1])
    assert np.array_equal(reg_20, reg_ref[:1])


def test_delayed_aci_strictly_causal_no_lookahead():
    rng = np.random.default_rng(3)
    n_cal, n_te, N = 500, 80, 2
    yv = rng.normal(50.0, 3.0, size=(n_cal, 12, N)).astype(np.float32)
    Yv = yv + rng.normal(0.0, 2.0, size=(n_cal, 12, N)).astype(np.float32)
    Mv = np.ones_like(Yv, dtype=bool)
    blk_v = np.zeros((n_cal, 12), dtype=np.int64)
    vol_v = np.ones((n_cal, N), dtype=np.float32)
    reg_v = np.full((n_cal, 12, N), 2, dtype=np.int8)
    cal = AdaptiveCalib(yv, Yv, Mv, blk_v, vol_v, reg_v, horizons=(5,))

    h_step = 6
    at = np.arange(n_te, dtype=np.int64)
    yt_hat = np.full((n_te, N), 50.0, dtype=np.float64)
    Yt = yt_hat + rng.normal(0.0, 3.0, size=(n_te, N))
    Mt = np.ones((n_te, N), dtype=bool)
    blk_t = np.zeros((n_te, N), dtype=np.int64)
    reg_t = np.full((n_te, N), 2, dtype=np.int8)

    lo_ref, hi_ref = cal.bounds_aci("regime_aci", 0.10, h_step, 0, at, yt_hat, Yt, Mt, blk_t, reg_t, gamma=0.05)

    # Modify t and every unrevealed future target (at[rev] + 6 > at[t] -> rev >= t - 5)
    t_check = 40
    Yt_p = Yt.copy()
    Yt_p[t_check - h_step + 1 :] = 0.0
    lo_p, hi_p = cal.bounds_aci("regime_aci", 0.10, h_step, 0, at, yt_hat, Yt_p, Mt, blk_t, reg_t, gamma=0.05)
    assert np.array_equal(lo_ref[t_check], lo_p[t_check])
    assert np.array_equal(hi_ref[t_check], hi_p[t_check])


def test_delayed_aci_recovers_coverage_under_shift():
    rng = np.random.default_rng(11)
    n_cal, n_te, N = 800, 600, 2
    yv = np.full((n_cal, 12, N), 50.0, dtype=np.float32)
    Yv = yv + rng.normal(0.0, 2.0, size=(n_cal, 12, N)).astype(np.float32)
    Mv = np.ones_like(Yv, dtype=bool)
    blk_v = np.zeros((n_cal, 12), dtype=np.int64)
    vol_v = np.ones((n_cal, N), dtype=np.float32)
    reg_v = np.full((n_cal, 12, N), 2, dtype=np.int8)
    cal = AdaptiveCalib(yv, Yv, Mv, blk_v, vol_v, reg_v, horizons=(2,))

    # Test error scale jumps 1.6x vs validation (so 90% val quantile covers ~70%, while 99.5% val quantile can cover >90%)
    at = np.arange(n_te, dtype=np.int64)
    yt_hat = np.full((n_te, N), 50.0, dtype=np.float64)
    Yt = yt_hat + rng.normal(0.0, 3.2, size=(n_te, N))
    Mt = np.ones((n_te, N), dtype=bool)
    blk_t = np.zeros((n_te, N), dtype=np.int64)
    reg_t = np.full((n_te, N), 2, dtype=np.int8)

    lo_s, hi_s = cal.bounds_static("sensor_tod", 1, 0, yt_hat, blk_t[:, 0], vol_v[:n_te], reg_t)
    lo_a, hi_a = cal.bounds_aci("regime_aci", 0.10, 3, 0, at, yt_hat, Yt, Mt, blk_t, reg_t, gamma=0.05)

    cov_static = ((Yt >= lo_s) & (Yt <= hi_s)).mean()
    cov_aci_late = ((Yt[n_te // 2 :] >= lo_a[n_te // 2 :]) & (Yt[n_te // 2 :] <= hi_a[n_te // 2 :])).mean()
    assert cov_static < 0.80, cov_static
    assert cov_aci_late > 0.84, cov_aci_late


def test_risk_aware_lower_bounds_are_conservative():
    net = Net(np.array([0, 0, 1, 2]), np.array([1, 2, 3, 3]))
    L = np.array([1000.0, 1000.0, 1000.0, 1000.0])
    v_mean = np.array([[60.0, 55.0, 60.0, 55.0]])
    v_low = np.array([[45.0, 50.0, 45.0, 50.0]])  # strictly <= v_mean
    t_mean, p_mean = td_dijkstra(net, 0, 3, travel_time_s(L, v_mean))
    t_risk, p_risk = td_dijkstra(net, 0, 3, travel_time_s(L, v_low))
    assert p_mean is not None and p_risk is not None
    assert t_risk >= t_mean


def test_quantile_grids_are_monotonic():
    rng = np.random.default_rng(19)
    n_cal, N = 450, 3
    yv = np.full((n_cal, 12, N), 50.0, dtype=np.float32)
    resid = rng.normal(0.0, 2.0, size=yv.shape).astype(np.float32)
    # Sensor 0 has rare regime-0 visits so it triggers hierarchical fallback between levels
    reg = np.full((n_cal, 12, N), 2, dtype=np.int8)
    reg[:60, :, 0] = 0
    resid[:60, :, 0] *= 4.0
    Yv = yv + resid
    Mv = np.ones_like(Yv, dtype=bool)
    blk = np.zeros((n_cal, 12), dtype=np.int64)
    vol = np.ones((n_cal, N), dtype=np.float32)

    cal = AdaptiveCalib(yv, Yv, Mv, blk, vol, reg, horizons=(2,))
    assert np.all(np.diff(cal.q_tod, axis=0) >= -1e-6)
    assert np.all(np.diff(cal.grid_tod, axis=0) >= -1e-6)
    assert np.all(np.diff(cal.q_reg_sym, axis=0) >= -1e-6)
    assert np.all(np.diff(cal.q_reg_lo, axis=0) <= 1e-6)
    assert np.all(np.diff(cal.q_reg_hi, axis=0) >= -1e-6)
    assert np.all(np.diff(cal.grid_reg_lo, axis=0) <= 1e-6)
    assert np.all(np.diff(cal.grid_reg_hi, axis=0) >= -1e-6)


def test_regime_aci_per_regime_isolates_and_unbounded_emits_inf():
    rng = np.random.default_rng(23)
    n_cal, n_te, N = 600, 60, 1
    yv = np.full((n_cal, 12, N), 50.0, dtype=np.float32)
    Yv = yv + rng.normal(0.0, 1.5, size=yv.shape).astype(np.float32)
    Mv = np.ones_like(Yv, dtype=bool)
    blk_v = np.zeros((n_cal, 12), dtype=np.int64)
    vol_v = np.ones((n_cal, N), dtype=np.float32)
    reg_v = np.zeros((n_cal, 12, N), dtype=np.int8)
    reg_v[300:] = 2
    cal = AdaptiveCalib(yv, Yv, Mv, blk_v, vol_v, reg_v, horizons=(2,))

    at = np.arange(n_te, dtype=np.int64)
    yt_hat = np.full((n_te, N), 50.0, dtype=np.float64)
    # Huge misses strictly in regime 0; evaluate regime 2 at the end
    Yt = np.full((n_te, N), 50.0, dtype=np.float64)
    Yt[:40] = 0.0
    Mt = np.ones((n_te, N), dtype=bool)
    blk_t = np.zeros((n_te, N), dtype=np.int64)
    reg_t = np.zeros((n_te, N), dtype=np.int64)
    reg_t[40:] = 2

    lo_p, hi_p = cal.bounds_aci("regime_aci_per_regime", 0.10, 1, 0, at, yt_hat, Yt, Mt, blk_t, reg_t, gamma=0.05)
    lo_s, hi_s = cal.bounds_static("regime_asym", 1, 0, yt_hat, blk_t[:, 0], vol_v[:n_te], reg_t)
    # First step entering regime 2 (t=40) must remain at baseline alpha=0.10 (unaffected by regime-0 misses)
    assert np.isclose(hi_p[40, 0] - lo_p[40, 0], hi_s[40, 0] - lo_s[40, 0], atol=0.15)

    # Unbounded ACI drives alpha_t <= 0 under repeated misses and emits [0, +inf)
    lo_u, hi_u = cal.bounds_aci(
        "regime_aci", 0.10, 1, 0, at, yt_hat, np.zeros((n_te, N)), Mt, blk_t, reg_t, gamma=0.05, unbounded_aci=True
    )
    assert np.isinf(hi_u[-1, 0]) and lo_u[-1, 0] == 0.0
