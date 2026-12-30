"""Unit tests for Phase 2A modern forecasting models (STID, GraphWaveNet, STAEformer, PatchSTG).
PyTorch tests live in their own file (isolated process via tests/run_tests.py for OpenMP safety).
"""
import numpy as np
import pytest
import torch

from src.models.gwnet import GraphWaveNet
from src.models.patchstg import PatchSTG, kdtree_partition
from src.models.staeformer import STAEformer
from src.models.stid import STID
from src.training import train as train_mod
from src.training.metrics import masked_mae


def _make_inputs(B: int, T: int, N: int, C: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(B, T, N, C)
    x[..., 0] = torch.randn(B, T, N, generator=g)
    if C >= 2:
        x[..., 1] = torch.rand(B, T, N, generator=g)
    if C >= 9:
        idx = torch.randint(0, 7, (B, T, N), generator=g)
        x[..., 2:9] = torch.nn.functional.one_hot(idx, 7).float()
    return x


def _make_graph(N: int):
    torch.manual_seed(0)
    W = torch.rand(N, N)
    W.fill_diagonal_(0.0)
    P_fwd = W / W.sum(dim=1, keepdim=True).clamp_min(1e-6)
    P_bwd = W.T / W.T.sum(dim=1, keepdim=True).clamp_min(1e-6)
    coords = torch.rand(N, 2)
    return {"P_fwd": P_fwd, "P_bwd": P_bwd, "coords": coords}


def _build_all(N: int, C: int, graph: dict):
    return {
        "stid": STID(N, C, n_in=12, n_out=12, embed_dim=16, node_dim=16, temp_dim=16, num_layers=2, dropout=0.0),
        "gwnet": GraphWaveNet(N, C, n_in=12, n_out=12, residual_channels=16, dilation_channels=16,
                              skip_channels=32, end_channels=64, apt_dim=6, K=2, dropout=0.0),
        "staeformer": STAEformer(N, C, n_in=12, n_out=12, input_dim=8, tod_dim=8, dow_dim=8, adp_dim=16,
                                 ffn_dim=32, num_heads=4, num_layers=1, dropout=0.0),
        "patchstg": PatchSTG(N, C, n_in=12, n_out=12, d_model=16, node_dim=8, temp_dim=8, tree_depth=2,
                             num_heads=4, num_layers=1, dropout=0.0, coords=graph["coords"]),
    }


@pytest.mark.parametrize("C", [2, 9])
def test_modern_models_forward_and_backward(C: int):
    B, T, N = 4, 12, 17
    x = _make_inputs(B, T, N, C)
    graph = _make_graph(N)
    for name, model in _build_all(N, C, graph).items():
        y = model(x, graph)
        assert y.shape == (B, 12, N), (name, y.shape)
        assert torch.isfinite(y).all(), name
        loss = y.pow(2).mean()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads), name


def test_modern_models_overfit_one_batch():
    torch.manual_seed(42)
    B, T, N, C = 4, 12, 12, 9
    x = _make_inputs(B, T, N, C, seed=42)
    y_true = torch.randn(B, 12, N) * 0.5 + x[:, -1:, :, 0]
    mask = torch.ones_like(y_true, dtype=torch.bool)
    graph = _make_graph(N)
    for name, model in _build_all(N, C, graph).items():
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        first = None
        last = None
        for _ in range(40):
            opt.zero_grad()
            loss = masked_mae(model(x, graph), y_true, mask)
            loss.backward()
            opt.step()
            val = float(loss.detach())
            if first is None:
                first = val
            last = val
        assert last < 0.7 * first, (name, first, last)


@pytest.mark.parametrize("N", [17, 37])
def test_patchstg_kdtree_non_power_of_two(N: int):
    rng = np.random.default_rng(0)
    coords = rng.uniform(37.0, 38.0, size=(N, 2)).astype(np.float32)
    order_padded, pad_mask, inv_index, P, M = kdtree_partition(coords, N, depth=4)
    assert order_padded.shape == (P, M)
    assert pad_mask.sum() == N
    # Every real node appears exactly once and inv_index maps back to it
    flat = order_padded.reshape(-1)
    assert sorted(flat[inv_index].tolist()) == list(range(N))


def test_chronos_label_matches_table_order():
    from pathlib import Path
    from src.training.make_tables import MODEL_INPUTS, MODERN_ORDER
    src = (Path(__file__).resolve().parents[1] / "src" / "training" / "chronos_eval.py").read_text(encoding="utf-8")
    assert 'label = f"Chronos-Bolt ({args.context_len}w)"' in src
    for lab in ("Chronos-Bolt (12w)", "Chronos-Bolt (288w)"):
        assert lab in MODERN_ORDER
        assert lab in MODEL_INPUTS


def test_p2b_fusion_labels_match_table_order():
    from pathlib import Path
    import yaml
    from src.training.make_tables import MODEL_INPUTS, MODERN_ORDER
    exp_dir = Path(__file__).resolve().parents[1] / "experiments"
    for p in sorted(exp_dir.glob("P2B_fusion_*.yaml")):
        cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        for label in cfg.get("labels", {}).values():
            assert label in MODERN_ORDER, (p.name, label)
            assert label in MODEL_INPUTS, (p.name, label)


def test_train_and_eval_smoke_modern(monkeypatch, tmp_path):
    monkeypatch.setenv("TRAFFIC_SMOKE_ANCHORS", "16")
    monkeypatch.setattr(train_mod, "CHECKPOINTS", tmp_path)
    for m_name, extra in [
        ("stid", {"embed_dim": 16, "node_dim": 16, "temp_dim": 16, "num_layers": 1}),
        ("patchstg", {"d_model": 16, "node_dim": 8, "temp_dim": 8, "tree_depth": 2, "num_layers": 1, "num_heads": 4}),
    ]:
        cfg = {
            "dataset": "metr_la",
            "model": m_name,
            "inputs": ["speed", "tod", "dow"],
            "seed": 0,
            "max_epochs": 1,
            "patience": 1,
            "batch": 8,
            "lr": 1e-3,
            **extra,
        }
        rd = train_mod.train(cfg, log=lambda *_: None)
        assert (rd / "done.json").exists()
        met = train_mod.evaluate_test(rd, record=False)
        assert 3 in met and np.isfinite(met[3]["MAE"])


def test_explicit_channel_layouts():
    from src.models.patchstg import PatchSTG
    from src.models.staeformer import STAEformer
    from src.models.staeformer_film import STAEformerFiLM
    from src.models.stid import STID

    # ["speed", "tod", "inc_full"] -> c_in=11, no dow, exog at 2..10
    x11 = torch.zeros(2, 12, 8, 11)
    x11[..., 0] = torch.randn(2, 12, 8)
    x11[..., 1] = 0.5
    x11[..., 2:] = 0.2
    ch11 = ["speed", "tod", "inc_full"]
    for cls, kw in [
        (STID, {"embed_dim": 8, "node_dim": 8, "temp_dim": 8, "num_layers": 1}),
        (STAEformer, {"input_dim": 8, "tod_dim": 8, "dow_dim": 8, "adp_dim": 8, "ffn_dim": 16, "num_heads": 2, "num_layers": 1}),
        (STAEformerFiLM, {"input_dim": 8, "tod_dim": 8, "dow_dim": 8, "adp_dim": 8, "ffn_dim": 16, "num_heads": 2, "num_layers": 1, "inc_dim": 8}),
        (PatchSTG, {"d_model": 8, "node_dim": 8, "temp_dim": 8, "tree_depth": 2, "num_heads": 2, "num_layers": 1}),
    ]:
        m = cls(8, 11, channels=ch11, **kw)
        assert m.has_tod and not m.has_dow
        assert m(x11).shape == (2, 12, 8)

    # ["speed", "dow"] -> c_in=8, no tod, dow at 1..7
    x8 = torch.zeros(2, 12, 8, 8)
    x8[..., 0] = torch.randn(2, 12, 8)
    x8[..., 3] = 1.0
    m = STAEformer(8, 8, input_dim=8, tod_dim=8, dow_dim=8, adp_dim=8, ffn_dim=16, num_heads=2, num_layers=1, channels=["speed", "dow"])
    assert not m.has_tod and m.has_dow and m.dow_slice == (1, 8)
    assert m(x8).shape == (2, 12, 8)

    with pytest.raises(ValueError, match="speed"):
        STID(8, 9, channels=["tod", "speed", "dow"])
