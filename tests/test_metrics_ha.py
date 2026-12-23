import numpy as np

from src.training.metrics import masked_metrics


def test_masked_metrics_hand_computed():
    y = np.zeros((2, 12, 2)); yh = np.zeros_like(y); m = np.zeros_like(y, bool)
    # horizon 3: cells (0,·,0)=60 pred 58, (1,·,1)=50 pred 55, (0,·,1)=0 missing pred 99
    y[0, 2, 0], yh[0, 2, 0], m[0, 2, 0] = 60, 58, True
    y[1, 2, 1], yh[1, 2, 1], m[1, 2, 1] = 50, 55, True
    yh[0, 2, 1] = 99
    r = masked_metrics(yh, y, m, steps=(3,))[3]
    assert np.isclose(r["MAE"], 3.5)
    assert np.isclose(r["RMSE"], np.sqrt((4 + 25) / 2))
    assert np.isclose(r["MAPE"], 100 * (2 / 60 + 5 / 50) / 2)
    assert r["n_cells"] == 2


def test_copy_last_value_is_finite():
    rng = np.random.default_rng(1)
    y = rng.uniform(20, 70, (5, 12, 3)); m = rng.random(y.shape) > 0.1
    r = masked_metrics(np.repeat(y[:, :1], 12, 1), y, m)
    assert all(np.isfinite(v["MAE"]) for v in r.values())
