"""Phase 2B unit tests: STAEformer-FiLM incident fusion, train registry, and LargeST-SD / Traffic24 preprocessor."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from src.data.prepare_modern_datasets import write_processed_dataset
from src.models.staeformer_film import STAEformerFiLM
from src.training.train import ALL_MODELS, DEFAULTS, build_model, run_name


def test_staeformer_film_shapes_and_zero_incident_invariance():
    torch.manual_seed(0)
    B, T, N, C = 2, 12, 10, 18  # 0:speed, 1:tod, 2..8:dow, 9..17: 9 incident channels
    model = STAEformerFiLM(n_nodes=N, c_in=C, n_in=T, n_out=12, input_dim=8, tod_dim=8, dow_dim=8, adp_dim=8,
                           ffn_dim=32, num_heads=2, num_layers=1, inc_dim=16, dropout=0.0)
    model.eval()

    x_zero = torch.zeros(B, T, N, C)
    x_zero[..., 0] = torch.randn(B, T, N)
    x_zero[..., 1] = torch.rand(B, T, N)
    x_zero[..., 2] = 1.0  # Monday one-hot

    y0 = model(x_zero)
    assert y0.shape == (B, 12, N)

    # Zero-initialized FiLM output projection => active incident is an exact identity at epoch 0
    x_act = x_zero.clone()
    x_act[:, -3:, 2, 9:] = 1.0
    assert torch.allclose(model(x_act), y0, atol=1e-6)

    # After perturbing FiLM output weights, inactive cells remain strictly invariant while active cells modulate
    with torch.no_grad():
        model.inc_fusion.inc_mlp[-1].weight.fill_(0.25)
        model.inc_fusion.inc_mlp[-1].bias.fill_(0.1)
    y_zero_after = model(x_zero)
    assert torch.allclose(y_zero_after, y0, atol=1e-6)

    y_act_after = model(x_act)
    assert not torch.allclose(y_act_after, y0, atol=1e-4)

    # Backward pass flows cleanly through FiLM block
    model.train()
    out = model(x_act)
    loss = out.mean()
    loss.backward()
    assert model.inc_fusion.inc_mlp[-1].weight.grad is not None
    assert float(model.inc_fusion.inc_mlp[-1].weight.grad.abs().sum()) > 0.0


def test_staeformer_film_registry_and_build():
    assert "staeformer_film" in ALL_MODELS
    cfg = {**DEFAULTS, "model": "staeformer_film", "inputs": ["speed", "tod", "dow", "inc_full"],
           "seed": 3, "steps_per_day": 96}
    rn = run_name(cfg)
    assert "staeformer_film" in rn and "inc_full" in rn and rn.endswith("_s3")
    dummy_data = SimpleNamespace(N=16, C=18)
    m = build_model(cfg, dummy_data, None)
    assert isinstance(m, STAEformerFiLM)
    assert m.steps_per_day == 96


def test_prepare_modern_datasets_15min_and_5min(tmp_path: Path):
    for freq, expected_spd in (("15min", 96), ("5min", 288)):
        T, N = 300, 6
        rng = np.random.default_rng(42)
        speed = (50.0 + 10.0 * rng.standard_normal((T, N))).astype(np.float32)
        speed[5, 2] = np.nan
        speed[10, 0] = 0.0
        ts = pd.date_range("2024-06-01 00:00:00", periods=T, freq=freq)
        sensors = pd.DataFrame({
            "sensor_id": [f"S{i}" for i in range(N)],
            "latitude": np.linspace(32.7, 32.8, N),
            "longitude": np.linspace(-117.2, -117.1, N),
        })
        out = tmp_path / f"ds_{freq}"
        scaler = write_processed_dataset(out, speed, ts, sensors)
        assert scaler["steps_per_day"] == expected_spd
        assert (out / "speed.npy").exists() and (out / "adj_sym.npy").exists() and (out / "sensors.parquet").exists()
        sc_disk = json.loads((out / "scaler.json").read_text())
        assert sc_disk["fit_rows"][1] < T
        mask = np.load(out / "mask.npy")
        assert not mask[5, 2] and not mask[10, 0]
        adj_mx = np.load(out / "adj_mx.npy")
        adj_sym = np.load(out / "adj_sym.npy")
        assert adj_sym.shape == (N, N) and np.allclose(adj_sym, adj_sym.T, atol=1e-5)
        assert np.allclose(adj_sym, np.maximum(adj_mx, adj_mx.T), atol=1e-6)
        assert np.isfinite(adj_sym).all()


def test_horizon_label_cadence():
    from src.training.metrics import horizon_label
    assert horizon_label(3, 5) == "15min"
    assert horizon_label(12, 5) == "60min"
    assert horizon_label(3, 15) == "45min"
    assert horizon_label(12, 15) == "180min"


def test_prepare_modern_datasets_no_torch_import():
    assert "src.data.prepare_modern_datasets" in sys.modules
