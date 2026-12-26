"""One TestClient test per endpoint (blueprint 16.10). Loads the real replay state from local files (about 10 s)."""
import pytest
from fastapi.testclient import TestClient

from src.api.main import app

T = "2017-06-01T08:00:00"
O, D = {"lat": 37.364085, "lon": -121.901149}, {"lat": 37.253303, "lon": -121.945440}   # sensors 400001 -> 400017


@pytest.fixture(scope="module")
def c():
    with TestClient(app) as client:
        yield client


def test_health(c):
    j = c.get("/api/health").json()
    assert j["status"] == "ok" and j["dataset"] == "pems_bay" and j["replay_range"][0].startswith("2017-05-25")


def test_sensors_and_roads(c):
    s = c.get("/api/sensors").json()
    assert s["type"] == "FeatureCollection" and len(s["features"]) == 325
    lon, lat = s["features"][0]["geometry"]["coordinates"]
    assert -123 < lon < -121 and 37 < lat < 38            # GeoJSON is longitude-first
    r = c.get("/api/roads").json()
    assert len(r["features"]) == 751


def test_traffic_and_forecast(c):
    j = c.get("/api/traffic/current", params={"sim_time": T}).json()
    assert len(j["sensors"]) == 325 and len(j["edges_mph"]) == 751
    f = c.get("/api/forecast", params={"sim_time": T, "horizon_min": 15}).json()
    assert f["target_time"] == "2017-06-01 08:15:00" and len(f["forecasts"]) == 325
    assert all(0 < x["predicted"] < 100 for x in f["forecasts"])
    assert c.get("/api/forecast", params={"sim_time": T, "horizon_min": 7}).status_code == 422


def test_sensor_series(c):
    j = c.get("/api/sensor/400001/series", params={"sim_time": T}).json()
    assert len(j["observed"]) == 12 and j["observed"][-1]["t"] == "2017-06-01 08:00:00"
    assert len(j["forecasts"]["stgcn"]) == 12 and "ground_truth" not in j      # no future data unless asked
    assert "intervals" in j and j["intervals"]["level"] == 0.9 and len(j["intervals"]["bounds"]) == 12
    for f, b in zip(j["forecasts"]["stgcn"], j["intervals"]["bounds"]):
        assert b["low"] >= 0.0 and b["low"] - 0.1 <= f["speed"] <= b["high"] + 0.1
    g = c.get("/api/sensor/400001/series", params={"sim_time": T, "ground_truth": True}).json()
    assert g["ground_truth"][0]["t"] == "2017-06-01 08:05:00"
    assert c.get("/api/sensor/999/series", params={"sim_time": T}).status_code == 404


def test_bad_time(c):
    r = c.get("/api/forecast", params={"sim_time": "2017-02-01T08:00:00"})
    assert r.status_code == 400 and r.json()["code"] == "BAD_TIME"


def test_incidents_never_from_the_future(c):
    # incident A-453975 starts 2017-06-01 17:37:40: hidden at 17:35, shown at 17:40
    ids = lambda t: {x["id"] for x in c.get("/api/incidents", params={"sim_time": t}).json()["incidents"]}
    assert "A-453975" not in ids("2017-06-01T17:35:00")
    assert "A-453975" in ids("2017-06-01T17:40:00")


def test_nlp_extract(c):
    j = c.post("/api/nlp/extract", json={"text": "Right lane blocked due to accident on I-880 Northbound at CA-17."}).json()
    labels = {e["label"] for e in j["entities"]}
    assert {"INCIDENT", "ROAD", "LANES"} <= labels
    assert j["derived"]["type"] == "accident" and j["derived"]["lanes_blocked"] == 1
    assert c.post("/api/nlp/extract", json={"text": ""}).status_code == 422


def test_route(c):
    j = c.post("/api/route", json={"origin": O, "destination": D, "sim_time": T, "with_ground_truth": True}).json()
    for k in ("reactive", "predictive", "predictive_nlp", "ha"):
        assert j[k]["est_time_s"] > 0 and j[k]["geometry"]["type"] == "LineString"
        assert j[k]["ground_truth_time_s"] > 0
    assert "not a measured saving" in j["note"]


def test_route_errors(c):
    far = {"lat": 34.05, "lon": -118.25}                                          # Los Angeles
    r = c.post("/api/route", json={"origin": far, "destination": D, "sim_time": T})
    assert r.status_code == 400 and r.json()["code"] == "OUT_OF_AREA"
    assert c.post("/api/route", json={"origin": {"lat": 91, "lon": 0}, "destination": D, "sim_time": T}).status_code == 422


def test_query_and_metrics(c):
    j = c.post("/api/query", json={"text": "fastest route from Cupertino to Milpitas avoiding accidents", "sim_time": T}).json()
    assert j["frame"]["intent"] == "route_query" and j["frame"]["valid"] and j["route"]["predictive"]["est_time_s"] > 0
    assert j["sim_time_used"] == "2017-06-01 08:00:00"
    k = c.post("/api/query", json={"text": "traffic on 101 in 30 minutes", "sim_time": T}).json()
    assert k["sim_time_used"] == "2017-06-01 08:30:00" and "moved" in k["answer"]   # clock moves; nothing after it is used
    assert c.post("/api/query", json={"text": "take me to sunnyvale", "sim_time": T}).json()["frame"]["valid"] is False
    fb_r = c.post("/api/query", json={"text": "what is the weather on Mars?", "sim_time": T})
    assert fb_r.status_code == 200
    fb = fb_r.json()
    assert fb["frame"]["intent"] == "fallback" and fb["frame"]["valid"] is False and fb["answer"]
    m = c.get("/api/metrics").json()
    assert "routing_E9_summary" in m and "R2_pems_bay" in m


def test_metr_la_view(c):
    """METR-LA read-only view: forecasts equal the stored test predictions; PeMS-BAY times are rejected."""
    import numpy as np
    from src.api.la_state import la_state
    h = c.get("/api/la/health").json()
    assert h["dataset"] == "metr_la" and h["sensors"] == 207 and h["replay_range"][0].startswith("2012-06")
    s = c.get("/api/la/sensors").json()
    lon, lat = s["features"][0]["geometry"]["coordinates"]
    assert -119 < lon < -118 and 33.9 < lat < 34.3
    t = "2012-06-14 08:00:00"
    f = c.get("/api/la/forecast", params={"sim_time": t, "horizon_min": 30}).json()
    st = la_state()
    r = st.ts.get_loc(pd_ts(t))
    assert f["target_time"] == "2012-06-14 08:30:00"
    assert np.allclose([x["predicted"] for x in f["forecasts"]], st.stgcn[st.arow[r], 5], atol=0.051)
    assert c.get("/api/la/forecast", params={"sim_time": T}).json()["code"] == "BAD_TIME"
    j = c.get("/api/la/sensor/773869/series", params={"sim_time": t, "ground_truth": True}).json()
    assert len(j["observed"]) == 12 and len(j["forecasts"]["stgcn"]) == 12 and len(j["ground_truth"]) == 12
    assert "intervals" in j and j["intervals"]["level"] == 0.9 and len(j["intervals"]["bounds"]) == 12
    for f, b in zip(j["forecasts"]["stgcn"], j["intervals"]["bounds"]):
        assert b["low"] >= 0.0 and b["low"] - 0.1 <= f["speed"] <= b["high"] + 0.1
    assert c.get("/api/la/sensor/1/series", params={"sim_time": t}).status_code == 404
    if st.lstm is not None:     # improved LSTM baseline (X1), served next to STGCN
        g = c.get("/api/la/forecast", params={"sim_time": t, "horizon_min": 30, "model": "lstm"}).json()
        assert np.allclose([x["predicted"] for x in g["forecasts"]], st.lstm[st.arow[r], 5], atol=0.051)
        assert len(j["forecasts"]["lstm"]) == 12
    if st.arima is not None:    # ARIMA(6,1,2) baseline
        g = c.get("/api/la/forecast", params={"sim_time": t, "horizon_min": 30, "model": "arima"}).json()
        assert np.allclose([x["predicted"] for x in g["forecasts"]], st.arima[st.arow[r], 5], atol=0.051)


def test_improved_lstm_bay(c):
    """PeMS-BAY: the improved LSTM is a display model (forecast + chart), consistent between the two endpoints."""
    h = c.get("/api/health").json()
    if "lstm" not in h["models"]:
        return
    t = "2017-06-14 08:00:00"
    f = c.get("/api/forecast", params={"sim_time": t, "horizon_min": 15, "model": "lstm"}).json()
    assert f["model_file"] == h["models"]["lstm"] and len(f["forecasts"]) == 325
    j = c.get("/api/sensor/400001/series", params={"sim_time": t}).json()
    assert set(j["forecasts"]) >= {"stgcn", "lstm", "ha"}
    if "arima" in h["models"]:
        a = c.get("/api/forecast", params={"sim_time": t, "horizon_min": 15, "model": "arima"}).json()
        assert a["model_file"] == "arima612" and len(j["forecasts"]["arima"]) == 12
    assert [p["speed"] for p in j["forecasts"]["lstm"]][2] == next(x["predicted"] for x in f["forecasts"] if x["sensor_id"] == "400001")
    assert "R3_h1" in c.get("/api/metrics").json()


def test_regime_conformal_series(c):
    """Regime-conditioned asymmetric conformal intervals on PeMS-BAY and METR-LA."""
    regimes = {"congested", "transitional", "free_flow"}
    j = c.get("/api/sensor/400001/series", params={"sim_time": T, "conformal_mode": "regime"}).json()
    assert "intervals_regime" in j and "intervals_standard" in j
    assert j["intervals"]["method"] == "regime_asymmetric"
    assert j["intervals_regime"]["current_regime"] in regimes
    assert len(j["intervals_regime"]["bounds"]) == 12
    for b in j["intervals_regime"]["bounds"]:
        assert 0.0 <= b["low"] <= b["high"] and b["regime"] in regimes

    la_j = c.get("/api/la/sensor/773869/series", params={"sim_time": "2012-06-14 08:00:00", "conformal_mode": "regime"}).json()
    assert "intervals_regime" in la_j and "intervals_standard" in la_j
    assert la_j["intervals"]["method"] == "regime_asymmetric"
    assert la_j["intervals_regime"]["current_regime"] in regimes
    assert len(la_j["intervals_regime"]["bounds"]) == 12
    for b in la_j["intervals_regime"]["bounds"]:
        assert 0.0 <= b["low"] <= b["high"] and b["regime"] in regimes


def test_risk_aware_route(c):
    """Risk-aware conformal routing returns arrival budgets, buffers, and on-time flag."""
    for mode in ("risk_regime_90", "risk_regime_95"):
        j = c.post("/api/route", json={"origin": O, "destination": D, "sim_time": T,
                                       "risk_mode": mode, "with_ground_truth": True}).json()
        assert j["risk_mode"] == mode and "predictive_risk" in j
        pr = j["predictive_risk"]
        assert pr["budget_time_s"] >= pr["est_time_s"] and pr["buffer_pct"] >= 0.0
        assert isinstance(pr["on_time_within_budget"], bool)
        assert j["predictive"]["budget_time_s"] >= j["predictive"]["est_time_s"]


def test_unloaded_modern_model_404(c):
    """Unloaded Phase 2A models return 404 NOT_AVAILABLE; loaded ones return 200."""
    h = c.get("/api/health").json()
    r = c.get("/api/forecast", params={"sim_time": T, "horizon_min": 15, "model": "staeformer"})
    if "staeformer" in h["models"]:
        assert r.status_code == 200
    else:
        assert r.status_code == 404 and r.json()["code"] == "NOT_AVAILABLE"


def test_discover_modern_runs_ignores_film_collision(tmp_path, monkeypatch):
    import src.api.state as state_mod
    pdir = tmp_path / "predictions" / "pems_bay"
    pdir.mkdir(parents=True)
    (pdir / "staeformer_film_lr0.001_inc_shuffled_s0.npz").write_bytes(b"fake")
    (pdir / "staeformer_lr0.001_s0.npz").write_bytes(b"fake")
    monkeypatch.setattr(state_mod, "RESULTS", tmp_path)
    found = state_mod.discover_modern_runs("pems_bay")
    assert found.get("staeformer") == "staeformer_lr0.001_s0"

    (pdir / "staeformer_lr0.001_s0.npz").unlink()
    assert "staeformer" not in state_mod.discover_modern_runs("pems_bay")


def test_last_observed_row_and_pickle_free_deberta():
    import numpy as np
    from pathlib import Path
    from src.api.state import last_observed_row
    from src.training.conformal_adaptive import forecast_regime, last_observed

    speed = np.arange(30, dtype=np.float32)[:, None] * 2.0 + 10.0
    mask = np.ones_like(speed, dtype=bool)
    # 6-step gap ending at r=20 -> last observed is r=14 (38.0)
    mask[15:21, 0] = False
    assert last_observed_row(speed, mask, 20, 0) == 38.0
    assert np.array_equal(last_observed_row(speed, mask, 20), last_observed(speed, mask, np.array([20]))[0])
    # 15-step gap ending at r=20 -> all 12 input steps masked -> NaN
    mask[6:21, 0] = False
    assert np.isnan(last_observed_row(speed, mask, 20, 0))
    xl = last_observed_row(speed, mask, 20)
    assert np.isnan(xl[0])
    y_hat = np.full((1, 1, 1), 30.0, dtype=np.float32)
    ff = np.array([60.0], dtype=np.float32)
    assert forecast_regime(y_hat, xl[None, :], ff)[0, 0, 0] == 0

    deb_p = Path("datasets/processed/incidents_bay_2017/severity_probs_deberta.npz")
    if deb_p.exists():
        z = np.load(deb_p, allow_pickle=False)
        assert z["ids"].dtype.kind == "U"


def test_atomic_mmap_cache_readonly_and_concurrency(tmp_path, monkeypatch):
    import threading
    import numpy as np
    from src.api.state import atomic_mmap_cache

    # 1. Read-only fallback returns in-memory float32 array when mkdir raises OSError
    ro_path = tmp_path / "ro" / "x.npy"
    orig_mkdir = type(ro_path).mkdir

    def fail_mkdir(self, *args, **kwargs):
        if self == ro_path.parent:
            raise OSError("read-only filesystem")
        return orig_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(type(ro_path), "mkdir", fail_mkdir)
    arr = atomic_mmap_cache(ro_path, lambda: np.arange(6, dtype=np.float64))
    assert arr.dtype == np.float32 and np.array_equal(arr, np.arange(6, dtype=np.float32))
    monkeypatch.setattr(type(ro_path), "mkdir", orig_mkdir)

    # 2. Concurrent cold-start calls execute loader exactly once and all return valid arrays
    calls = 0
    calls_lock = threading.Lock()
    out_path = tmp_path / "cc" / "y.npy"
    results = []
    errors = []

    def loader():
        nonlocal calls
        with calls_lock:
            calls += 1
        return np.ones((4, 3), dtype=np.float32) * 7.0

    def worker():
        try:
            results.append(atomic_mmap_cache(out_path, loader))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and calls == 1 and len(results) == 8
    assert all(r.shape == (4, 3) and float(r[0, 0]) == 7.0 for r in results)


def test_atomic_mmap_cache_invalidates_stale_source(tmp_path):
    import os
    import time
    import numpy as np
    from src.api.state import atomic_mmap_cache

    src = tmp_path / "src.npz"
    cache = tmp_path / "cache.npy"
    np.savez(src, y_hat=np.array([1.0, 2.0], dtype=np.float32))
    first = atomic_mmap_cache(cache, lambda: np.load(src)["y_hat"], src_path=src)
    assert np.allclose(first, [1.0, 2.0])
    # Rewrite source with strictly newer mtime so cache invalidates and reloads
    np.savez(src, y_hat=np.array([9.0, 8.0], dtype=np.float32))
    newer = time.time() + 5.0
    os.utime(src, (newer, newer))
    second = atomic_mmap_cache(cache, lambda: np.load(src)["y_hat"], src_path=src)
    assert np.allclose(second, [9.0, 8.0])


def test_metr_la_modern_discovery_and_conformal_standard(c):
    import json
    import numpy as np
    from src import RESULTS
    from src.api.la_state import la_state
    from src.api.state import discover_modern_runs

    sel_p = RESULTS / "selection" / "P2_modern_metr_la.json"
    if not sel_p.exists():
        pytest.skip("P2_modern_metr_la.json not present")
    sel = json.loads(sel_p.read_text())
    found = discover_modern_runs("metr_la")
    expected_stae = sel["staeformer"]["selected"]["run"].rsplit("_s", 1)[0] + "_s0"
    assert found.get("staeformer") == expected_stae

    t_la = "2012-06-14 08:00:00"
    f = c.get("/api/la/forecast", params={"sim_time": t_la, "horizon_min": 30, "model": "staeformer"}).json()
    st = la_state()
    r = st.ts.get_loc(pd_ts(t_la))
    assert np.allclose([x["predicted"] for x in f["forecasts"]], st.extra_preds["staeformer"][st.arow[r], 5], atol=0.051)

    j_std = c.get("/api/sensor/400001/series", params={"sim_time": T, "conformal_mode": "standard"}).json()
    assert j_std["intervals"]["method"] == "sensor_tod"


def test_la_health_503_when_data_missing(monkeypatch):
    import src.api.la_state as la_mod
    from src.api.main import app
    from fastapi.testclient import TestClient

    def _missing():
        raise FileNotFoundError("metr_la/speed.npy missing")

    monkeypatch.setattr(la_mod, "la_state", _missing)
    with TestClient(app) as client:
        r = client.get("/api/la/health")
    assert r.status_code == 503 and r.json()["code"] == "NOT_AVAILABLE"


def pd_ts(s):
    import pandas as pd
    return pd.Timestamp(s)
