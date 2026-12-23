"""The closed-form multi-step forecast from filtered states equals statsmodels' own forecast from the same origin
(same parameters, series truncated at the origin)."""
import warnings

import numpy as np

from src.models.arima_baseline import _sarimax, fit_sensor


def _check(order):
    rng = np.random.default_rng(0)
    n = 3000
    t = np.arange(n)
    y = 60 + 5 * np.sin(2 * np.pi * t / 288) + rng.normal(0, 1.5, n)
    y[rng.random(n) < 0.05] = 0.0  # missing readings
    anchors = np.array([2100, 2500, 2987])
    fc, params, _ = fit_sensor(y, slice(0, 2000), order, anchors)
    yy = np.where(y > 0, y, np.nan)
    for k, a in enumerate(anchors):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = _sarimax(yy[: a + 1], order).filter(params).forecast(12)
        np.testing.assert_allclose(fc[k], ref, rtol=1e-6, atol=1e-6)


def test_arima_612():
    _check((6, 1, 2))


def test_arima_301():
    _check((3, 0, 1))
