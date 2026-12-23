"""Split-conformal helpers (src/training/conformal.py). numpy only."""
import numpy as np

from src.training.conformal import BLOCKS, Calib, conf_q, input_vol


def test_conf_q_finite_sample_rank():
    s = np.arange(1, 10, dtype=float)                       # n = 9
    q, n = conf_q(s, np.ones(9, bool), (0.8, 0.9, 0.95))
    assert n == 9
    assert q[0] == 8 and q[1] == 9 and np.isinf(q[2])       # ceil(10 L)-th smallest; 0.95 needs n >= 19


def test_conf_q_ignores_masked_cells_per_column():
    s = np.array([[1.0, 100.0], [2.0, 1.0], [3.0, 2.0], [50.0, 3.0]])
    ok = np.array([[True, False], [True, True], [True, True], [False, True]])
    q, n = conf_q(s, ok, (0.5,))
    assert list(n) == [3, 3]
    assert list(q[0]) == [2.0, 2.0]                         # the masked 50 and 100 never count


def test_calibrated_intervals_cover_exchangeable_data():
    rng = np.random.default_rng(0)
    n, N = 4000, 3
    Y = rng.normal(50, 5, (2 * n, 12, N)).astype(np.float32)
    yh = Y + rng.normal(0, 2, Y.shape).astype(np.float32)
    M = np.ones(Y.shape, bool)
    blk = rng.integers(0, len(BLOCKS) - 1, (2 * n, 12))
    vol = np.abs(rng.normal(3, 1, (2 * n, N))).astype(np.float32)
    cal = Calib(yh[:n], Y[:n], M[:n], blk[:n], vol[:n])
    err = np.abs(yh[n:] - Y[n:])
    for m in ("global", "sensor", "sensor_tod", "adaptive"):
        cov = (err[:, 5] <= cal.half_width(m, 1, 5, blk[n:], vol[n:])).mean()   # level 0.9, horizon 6
        assert 0.88 < cov < 0.92, (m, cov)


def test_input_vol_uses_observed_inputs_only():
    speed = np.zeros((30, 1), np.float32)
    speed[:, 0] = np.arange(30)
    mask = np.ones((30, 1), bool)
    mask[15, 0] = False
    v = input_vol(speed, mask, np.array([20]))
    x = np.delete(np.arange(9, 21), 15 - 9)
    assert np.isclose(v[0, 0], x.std(ddof=1))
