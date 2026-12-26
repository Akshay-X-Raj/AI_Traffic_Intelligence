import networkx as nx
import numpy as np

from src.routing.edge_speeds import travel_time_s
from src.routing.td_dijkstra import Net, replay, td_dijkstra


def _random_net(seed=0, n=40, m=160):
    rng = np.random.default_rng(seed)
    u = rng.integers(0, n, m); v = rng.integers(0, n, m)
    keep = u != v
    return Net(u[keep], v[keep]), rng.uniform(10, 200, keep.sum())


def test_mph_conversion():
    assert np.isclose(travel_time_s(1609.344, 60.0), 60.0)
    assert np.isclose(travel_time_s(1609.344, 0.0), 1609.344 / (0.44704 * 5))   # v_min = 5 mph


def test_constant_speed_equals_networkx():
    net, tt = _random_net()
    G = nx.MultiDiGraph()
    for i, (a, b) in enumerate(zip(net.u, net.v)):
        G.add_edge(a, b, w=tt[i])
    for s, d in [(0, 5), (3, 17), (10, 39)]:
        try:
            ref = nx.dijkstra_path_length(G, s, d, weight=lambda a, b, data: min(x["w"] for x in data.values()))
        except nx.NetworkXNoPath:
            ref = np.inf
        t, path = td_dijkstra(net, s, d, tt[None, :])
        assert np.isclose(t, ref)
        if path is not None:
            assert np.isclose(replay(path, tt[None, :])[0], t)


def test_oracle_never_worse_and_closed_edge_unused():
    net, tt = _random_net(1)
    rng = np.random.default_rng(2)
    TT = tt[None, :] * rng.uniform(0.5, 3, (12, len(tt)))
    for s, d in [(0, 5), (3, 17), (10, 39)]:
        t_or, p_or = td_dijkstra(net, s, d, TT)
        t_st, p_st = td_dijkstra(net, s, d, TT[:1])
        if p_or is None:
            continue
        assert np.isclose(replay(p_or, TT)[0], t_or)
        assert t_or <= replay(p_st, TT)[0] + 1e-9 + TT.max()     # FIFO tolerance: one edge
        closed = {p_or[0]}
        t_c, p_c = td_dijkstra(net, s, d, TT, closed=closed)
        assert p_c is None or p_or[0] not in p_c


def test_arterial_network_keeps_freeway_edges_first():
    """E9b: freeway edges keep their E9 order (sensor mapping rows stay valid); arterials are reachable both ways."""
    import pytest
    from src import PROC
    if not (PROC / "graph" / "arterial_edges.parquet").exists():
        pytest.skip("arterial layer not built (scripts/build_arterial_graph.py)")
    from src.routing.arterial_eval import network
    from src.routing.graph import routing_edges
    e, n_fw, info = network()
    fw = routing_edges()
    assert n_fw == len(fw) and (e.iloc[:n_fw][["u", "v", "key"]].to_numpy() == fw[["u", "v", "key"]].to_numpy()).all()
    assert (e.kind.iloc[n_fw:] != "freeway").all() and e.posted_mph.iloc[n_fw:].between(5, 80).all()
    assert info["arterial_edges"] > 1000


def test_audit_fifo_and_label_correcting():
    from src.routing.td_dijkstra import audit_fifo, td_earliest_arrival
    # Edge 0 (0->1): 100s in slice 0, edge 1 (0->1): 160s in slice 0 (enters slice 1 at 160s > 150s)
    # Edge 2 (1->2): 500s in slice 0, drops sharply to 10s in slice 1 -> non-FIFO inversion!
    net = Net(np.array([0, 0, 1]), np.array([1, 1, 2]))
    TT = np.array([
        [100.0, 160.0, 500.0],
        [100.0, 160.0, 10.0],
    ])
    info = audit_fifo(net, TT)
    assert info["violations"] == 1 and info["max_inversion_s"] == 490.0
    # Any drop across a slice boundary (< 300 s too) violates piecewise-constant FIFO at t_b = 150 s
    info_small = audit_fifo(net, np.array([[100.0, 160.0, 200.0], [100.0, 160.0, 10.0]]))
    assert info_small["violations"] == 1 and info_small["max_inversion_s"] == 190.0
    t_d, _ = td_dijkstra(net, 0, 2, TT)
    t_lc, _ = td_earliest_arrival(net, 0, 2, TT)
    assert np.isclose(t_d, 600.0)
    assert np.isclose(t_lc, 170.0)
