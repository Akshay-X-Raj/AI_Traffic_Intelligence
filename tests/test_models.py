"""Blueprint 16.6 tests: shape trace, dense == PyG backend, graph locality, window equivalence, overfit a batch."""
import sys

import numpy as np
import pytest
import torch

from src import ROOT
from src.graph.adjacency import build_graph
from src.models.layers import ChebGraphConv, STConvBlock
from src.models.rnn_baselines import SharedRNN
from src.models.stgcn import STGCN

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def test_shape_trace():
    g = build_graph("metr_la", 3, device=DEV)
    m = STGCN(207, 2).to(DEV)
    x = torch.randn(2, 12, 207, 2, device=DEV)
    h1 = m.b1(x, g); h2 = m.b2(h1, g); h3 = m.out_t(h2)
    assert h1.shape[1] == 8 and h2.shape[1] == 4 and h3.shape[1] == 1
    assert m(x, g).shape == (2, 12, 207)
    assert SharedRNN(2).to(DEV)(x).shape == (2, 12, 207)


def test_dense_equals_pyg():
    pytest.importorskip("torch_geometric")
    g = build_graph("metr_la", 3, device=DEV)
    torch.manual_seed(0)
    conv = ChebGraphConv(4, 5, K=3).to(DEV)
    x = torch.randn(2, 3, 207, 4, device=DEV)
    d = conv(x, g)
    conv.backend = "pyg"
    p = conv(x, g)
    torch.testing.assert_close(d, p, rtol=1e-4, atol=1e-4)


def test_graph_locality():
    g = build_graph("metr_la", 3, device=DEV)
    W = np.load(ROOT / "datasets/processed/metr_la/adj_sym.npy")
    np.fill_diagonal(W, 0)
    reach = torch.from_numpy((np.eye(207) + W > 0).astype(np.float64))
    reach2 = ((reach @ reach) > 0).numpy()  # torch matmul: numpy BLAS after torch import aborts (see adjacency.py)
    i = 0
    far = int(np.where(~reach2[i])[0][0])
    nbr = int(np.where(W[i] > 0)[0][0])
    conv = ChebGraphConv(1, 1, K=3).to(DEV)
    x = torch.randn(1, 1, 207, 1, device=DEV)
    base = conv(x, g)[0, 0, i]
    for j, should_change in ((nbr, True), (far, False)):
        x2 = x.clone(); x2[0, 0, j] += 5.0
        changed = not torch.allclose(conv(x2, g)[0, 0, i], base, atol=1e-6)
        assert changed == should_change


def test_windows_match_data_stage_loader():
    sys.path.insert(0, str(ROOT / "scripts"))
    from traffic_common import load_processed, load_window
    from src.data.windows import TrafficData
    d = TrafficData("pems_bay", device=DEV)
    z = load_processed("pems_bay")
    t = int(d.anchors["test"][5])
    X, Y, M = d.batch(torch.tensor([t], device=DEV))
    X0, Y0, M0 = load_window(z, t)
    np.testing.assert_allclose(X[0].cpu().numpy(), X0, atol=1e-5)
    np.testing.assert_allclose(Y[0].cpu().numpy(), Y0)
    assert (M[0].cpu().numpy() == M0).all()


def test_overfit_one_batch():
    torch.manual_seed(0)
    g = build_graph("metr_la", 3, device=DEV)
    m = STGCN(207, 2).to(DEV)
    x = torch.randn(4, 12, 207, 2, device=DEV); y = torch.randn(4, 12, 207, device=DEV)
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    first = None
    for _ in range(150):
        loss = (m(x, g) - y).abs().mean()
        opt.zero_grad(); loss.backward(); opt.step()
        first = first or float(loss)
    assert float(loss) < 0.3 * first


def test_rnn_sensor_embedding_and_run_names():
    """X1: emb > 0 adds a per-sensor vector; emb = 0 is the original model and keeps the original run names."""
    from src.training.train import DEFAULTS, run_name
    x = torch.randn(2, 12, 207, 2, device=DEV)
    m0, m16 = SharedRNN(2).to(DEV), SharedRNN(2, n_nodes=207, emb=16).to(DEV)
    assert m16(x).shape == (2, 12, 207)
    assert sum(p.numel() for p in m16.parameters()) - sum(p.numel() for p in m0.parameters()) == 207 * 16 + 16 * 4 * 64
    base = {**DEFAULTS, "model": "gru", "lr": 0.001, "batch": 32, "dropout": 0.0, "seed": 0}
    assert run_name(base) == "gru_lr0.001_batch32_dropout0.0_hidden64_s0"
    assert run_name({**base, "emb": 16, "hidden": 128}) == "gru_lr0.001_batch32_dropout0.0_hidden128_emb16_s0"
    assert run_name({**base, "model": "stgcn", "inputs": ["speed", "tod", "dow"]}).endswith("_speed-tod-dow_s0")


def test_day_of_week_channels():
    """X2: 7 one-hot channels after speed and time of day; exactly one is 1 at every step; 2017-01-01 is a Sunday."""
    from src.data.windows import TrafficData
    d = TrafficData("pems_bay", ("speed", "tod", "dow"), DEV)
    assert d.C == 9
    oh = d.x[:, 0, 2:].cpu().numpy()
    assert (oh.sum(1) == 1).all() and oh[0, 6] == 1
    base = TrafficData("pems_bay", ("speed", "tod"), DEV)
    torch.testing.assert_close(d.x[..., :2], base.x)
