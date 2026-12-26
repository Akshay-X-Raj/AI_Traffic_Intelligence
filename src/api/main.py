"""FastAPI backend in historical replay mode (blueprint 16.10, 17.1) for the PeMS-BAY test split.

    .venv\\Scripts\\python -m uvicorn src.api.main:app --port 8000        (docs at http://127.0.0.1:8000/docs)

Endpoints: health, sensors, roads, traffic/current, forecast, incidents, nlp/extract, route, query, metrics.
The server never returns data later than sim_time, except fields named ground_truth (evaluation views).
Errors: {"detail": message, "code": OUT_OF_AREA | NO_PATH | MISSING_SLOT | BAD_TIME | NOT_AVAILABLE}; request-schema
errors are FastAPI's standard 422. CPU-bound endpoints are plain `def` (run in the thread pool). No torch is loaded.
"""
from __future__ import annotations

import src.nlp  # noqa: F401  (blocks torch: spaCy's backend would import it - OpenMP rule)

from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.api.state import APIError, MODERN_MODELS, REGIME_NAMES, ReplayState, is_finite, last_observed_row, metrics_tables
from src.routing.edge_speeds import edge_speeds, travel_time_s
from src.routing.strategies import H_FCST
from src.routing.td_dijkstra import replay, td_earliest_arrival

NOTE = "Estimates from historical replay for a single vehicle; not a measured saving."
BETA = 1.0                        # incident penalty: edge time x (1 + BETA x expected severity) (blueprint 13.4)
# User-requested avoidance ("avoid": incidents / congestion) must be strong enough to change the route: with BETA alone a
# typical incident (expected severity ~0.3 on a ~1 km edge) adds ~15 s and never moves a path. These multiply the search
# cost only; reported est_time_s stays the unpenalised travel time.
AVOID_INC = 10.0                  # incident edge: x AVOID_INC x (1 + BETA x severity)
AVOID_CONG = 5.0                  # congested edge (speed < CONG_FRAC x free-flow in that slice): x AVOID_CONG
CONG_FRAC = 0.6                   # matches the dashboard's orange/red bands (< 60 % of free-flow)
STRATEGY = {"reactive": "reactive", "predictive": "STGCN predictive", "predictive_nlp": "STGCN + NLP predictive",
            "ha": "HA predictive"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.rs = ReplayState.load()
        app.state.load_error = None
    except FileNotFoundError as exc:
        app.state.rs = None
        app.state.load_error = str(exc)
        print(f"[startup] WARNING: replay data missing ({exc}); serving degraded /api/health")
    app.state.ner = None
    yield


app = FastAPI(title="AI Traffic Intelligence - replay API", version="0.1", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(APIError)
def _api_error(request: Request, exc: APIError):
    return JSONResponse(status_code=exc.status, content={"detail": exc.detail, "code": exc.code})


def rs(request: Request) -> ReplayState:
    state = request.app.state.rs
    if state is None:
        raise APIError(503, "NOT_AVAILABLE", f"Replay data unavailable on this machine: {request.app.state.load_error}")
    return state


def _severity_label(severity_source: str | None) -> str:
    return "DeBERTa-v3-small" if "deberta" in (severity_source or "") else "DistilBERT"


# ------------------------------------------------------------------------------------------------- read endpoints
@app.get("/api/health")
def health(request: Request):
    s = request.app.state.rs
    if s is None:
        return {"status": "degraded", "detail": request.app.state.load_error,
                "dataset": "pems_bay", "mode": "historical replay"}
    return {"status": "ok", "dataset": "pems_bay", "mode": "historical replay",
            "replay_range": [str(s.ts[s.anchors[0]]), str(s.ts[s.anchors[-1]])], "step_min": 5,
            "models": s.loaded, "sensors": len(s.sensors), "routing_graph": {"nodes": len(s.node_xy), "edges": len(s.edges)},
            "conformal_modes": ["regime", "standard"] if s.reg_q_lo is not None else ["standard"],
            "risk_modes": ["mean", "risk_regime_90", "risk_regime_95"] if s.reg_q_lo is not None else ["mean"],
            "nlp": {"ner": _ner_status(request), "severity": f"precomputed {s.severity_source} scores for dataset incidents only"}}


@app.get("/api/sensors")
def sensors(request: Request):
    s = rs(request)
    feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [r.longitude, r.latitude]},
              "properties": {"sensor_id": r.sensor_id, "node_idx": int(r.node_idx), "free_flow_mph": round(float(s.ff_s[r.node_idx]), 1),
                             "on_routing_graph": bool(r.on_routing_graph)}} for r in s.sensors.itertuples()]
    return {"type": "FeatureCollection", "features": feats}


@app.get("/api/roads")
def roads(request: Request):
    s = rs(request)
    src = {0: "sensor", 1: "interpolated", 2: "freeflow"}
    feats = [{"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[round(x, 6), round(y, 6)] for x, y in c]},
              "properties": {"eid": i, "ref": r.ref, "highway": r.highway, "length_m": round(float(r.length), 1),
                             "speed_source": src[int(s.src_cls[i])], "free_flow_mph": round(float(s.ff_edge[i]), 1)}}
             for i, (c, r) in enumerate(zip(s.coords, s.edges.itertuples()))]
    return {"type": "FeatureCollection", "features": feats}


@app.get("/api/traffic/current")
def traffic_current(request: Request, sim_time: str):
    s = rs(request)
    r = s.row(sim_time)
    obs = s.mask[r]
    return {"sim_time": str(s.ts[r]), "unit": "mph", "edges_mph": np.round(edge_speeds(s.filled[r]), 1).tolist(),
            "sensors": [{"sensor_id": sid, "speed": round(float(s.filled[r, i]), 1), "observed": bool(obs[i]),
                         "congested": bool(s.filled[r, i] < 0.6 * s.ff_s[i])}
                        for i, sid in enumerate(s.sensors.sensor_id)]}


@app.get("/api/forecast")
def forecast(request: Request, sim_time: str, horizon_min: int = Query(15, ge=5, le=60, multiple_of=5),
             model: Literal["stgcn", "stgcn_nlp", "stid", "gwnet", "patchstg", "staeformer", "lstm", "arima", "ha"] = "stgcn"):
    s = rs(request)
    r = s.row(sim_time)
    h = horizon_min // 5
    if model != "ha" and model not in s.preds:
        raise APIError(404, "NOT_AVAILABLE", f"no stored predictions for model {model}")
    if model == "ha":
        pred = s.ha_tab[s.tow[r + h]]
    else:
        pred = np.asarray(s.preds[model][s.arow[r], h - 1], dtype=float)
    return {"sim_time": str(s.ts[r]), "target_time": str(s.ts[r + h]), "horizon_min": horizon_min, "model": model,
            "model_file": s.loaded.get(model, "time-of-week mean (training rows)"), "unit": "mph",
            "forecasts": [{"sensor_id": sid, "current": round(float(s.filled[r, i]), 1), "predicted": round(float(pred[i]), 1),
                           "congested": bool(pred[i] < 0.6 * s.ff_s[i])} for i, sid in enumerate(s.sensors.sensor_id)]}


def _stgcn_interval(ts, fut, vals, conf_q90, conf_blocks, node_idx: int):
    if conf_q90 is None:
        return None
    blks = np.digitize(np.asarray(ts[list(fut)].hour), conf_blocks[1:-1])
    bounds = []
    for h, (k, v, b) in enumerate(zip(fut, vals, blks)):
        hw = float(conf_q90[h, int(b), node_idx])
        bounds.append({"t": str(ts[k]), "low": round(max(0.0, float(v) - hw), 1), "high": round(float(v) + hw, 1)})
    return {"model": "stgcn", "level": 0.9, "method": "sensor_tod", "bounds": bounds}


def _regime_interval(ts, fut, vals, x_last: float, q_lo, q_hi, levels, thresh, ff, node_idx: int, level: float = 0.9):
    if q_lo is None or q_hi is None or levels is None or thresh is None or ff is None:
        return None
    li = int(np.argmin(np.abs(np.asarray(levels) - level)))
    ff_i = max(float(ff[node_idx]), 1.0)
    cur_ref = float(x_last) if np.isfinite(x_last) else float(vals[0])
    cur_reg = int(np.digitize(cur_ref / ff_i, thresh))
    bounds = []
    for h, (k, v) in enumerate(zip(fut, vals)):
        ref = min(float(v), float(x_last)) if np.isfinite(x_last) else float(v)
        reg = int(np.digitize(ref / ff_i, thresh))
        low = max(0.0, float(v) + float(q_lo[li, h, reg, node_idx]))
        high = max(low, float(v) + float(q_hi[li, h, reg, node_idx]))
        bounds.append({"t": str(ts[k]), "low": round(low, 1), "high": round(high, 1), "regime": REGIME_NAMES[reg]})
    return {"model": "stgcn", "level": float(levels[li]), "method": "regime_asymmetric",
            "current_regime": REGIME_NAMES[cur_reg], "bounds": bounds}


@app.get("/api/sensor/{sensor_id}/series")
def sensor_series(request: Request, sensor_id: str, sim_time: str, ground_truth: bool = False,
                  conformal_mode: Literal["standard", "regime"] = "standard"):
    """Last hour of observations and the 5-60 min forecasts of one sensor at sim_time (forecast chart).
    ground_truth (evaluation view only): the speeds that actually followed."""
    s = rs(request)
    r = s.row(sim_time)
    idx = s.sensors.index[s.sensors.sensor_id == sensor_id]
    if len(idx) == 0:
        raise APIError(404, "NOT_AVAILABLE", f"unknown sensor {sensor_id}")
    i = int(s.sensors.node_idx[idx[0]])
    past = range(r - 11, r + 1)
    fut = list(range(r + 1, r + 13))
    model_keys = ("stgcn", "stgcn_nlp", *MODERN_MODELS, "lstm", "arima")
    out = {"sim_time": str(s.ts[r]), "sensor_id": sensor_id, "unit": "mph", "free_flow_mph": round(float(s.ff_s[i]), 1),
           "observed": [{"t": str(s.ts[k]), "speed": round(float(s.filled[k, i]), 1), "measured": bool(s.mask[k, i])} for k in past],
           "forecasts": {m: [{"t": str(s.ts[k]), "speed": round(float(v), 1)} for k, v in zip(fut, vals)]
                         for m, vals in [(k, s.preds[k][s.arow[r], :, i]) for k in model_keys if k in s.preds]
                         + [("ha", s.ha_tab[s.tow[fut], i])]}}
    stgcn_vals = s.preds["stgcn"][s.arow[r], :, i]
    std_iv = _stgcn_interval(s.ts, fut, stgcn_vals, s.conf_q90, s.conf_blocks, i)
    x_last_i = last_observed_row(s.speed, s.mask, r, i)
    reg_iv = _regime_interval(s.ts, fut, stgcn_vals, x_last_i, s.reg_q_lo, s.reg_q_hi,
                              s.reg_levels, s.reg_thresh, s.reg_ff, i, level=0.9)
    if std_iv is not None:
        out["intervals_standard"] = std_iv
    if reg_iv is not None:
        out["intervals_regime"] = reg_iv
    chosen_iv = reg_iv if (conformal_mode == "regime" and reg_iv is not None) else (std_iv if std_iv is not None else reg_iv)
    if chosen_iv is not None:
        out["intervals"] = chosen_iv
    if ground_truth:
        out["ground_truth"] = [{"t": str(s.ts[k]), "speed": round(float(s.filled[k, i]), 1), "measured": bool(s.mask[k, i])} for k in fut]
    return out


@app.get("/api/incidents")
def incidents(request: Request, sim_time: str):
    s = rs(request)
    r = s.row(sim_time)
    a = s.active_incidents(r)
    prim = s.inc_prim[s.inc_prim.ID.isin(a.ID)].groupby("ID").sensor_id.apply(list)
    out = []
    for x in a.itertuples():
        out.append({"id": x.ID, "start": str(x.start_local), "lat": float(x.Start_Lat), "lon": float(x.Start_Lng),
                    "description": x.Description,
                    "severity": {"probs": {"Low": float(x.p_Low), "Medium": float(x.p_Medium), "High": float(x.p_High)},
                                 "expected": round(float(x.severity_expected), 3)} if is_finite(x.severity_expected) else None,
                    "derived": {"type": "accident" if x.type_accident == 1 else ("other" if x.type_other == 1 else None),
                                "lanes_blocked_frac": float(x.lanes_blocked) if is_finite(x.lanes_blocked) else None,
                                "road_closed": bool(x.road_closed) if is_finite(x.road_closed) else None},
                    "sensors": prim.get(x.ID, [])})
    return {"sim_time": str(s.ts[r]), "active_rule": "30 min from the start bin (E4 channels; recorded end time not used)",
            "severity_source": s.severity_source, "incidents": out}


@app.get("/api/metrics")
def metrics():
    return metrics_tables()


# ------------------------------------------------------------------------------------------------- NLP
class ExtractIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


def _ner(request: Request):
    """Hybrid NER (team-annotated spaCy model + rule component) if spaCy loads, else the rule-based NER."""
    if request.app.state.ner is None:
        try:
            import spacy

            from src.nlp.incident_nlp_features import MODEL
            from src.nlp.ner_rules import register_spacy_component
            register_spacy_component()
            nlp = spacy.load(MODEL)
            request.app.state.ner = ("hybrid spaCy NER (models/ner/template/frac100/model-best)", nlp)
        except Exception as ex:                                      # e.g. a DLL blocked by Windows Application Control
            request.app.state.ner = (f"rules only (spaCy unavailable: {type(ex).__name__})", None)
    return request.app.state.ner


def _ner_status(request: Request) -> str:
    return request.app.state.ner[0] if request.app.state.ner else "not loaded yet (loads on first /api/nlp/extract)"


@app.post("/api/nlp/extract")
def nlp_extract(request: Request, body: ExtractIn):
    from src.nlp.incident_nlp_features import COLLISION, OTHER, lanes_from
    from src.nlp.ner_rules import rule_spans
    name, nlp = _ner(request)
    t = body.text
    if nlp is not None:
        ents = [{"start": e.start_char, "end": e.end_char, "label": e.label_, "text": e.text} for e in nlp(t).ents]
    else:
        ents = [{"start": a, "end": b, "label": lab, "text": t[a:b]} for a, b, lab in rule_spans(t)]
    inc = [e["text"] for e in ents if e["label"] == "INCIDENT"]
    lanes, closed = lanes_from([e["text"] for e in ents if e["label"] == "LANES"])
    dur = [e["text"] for e in ents if e["label"] == "DURATION"]
    sev_source = request.app.state.rs.severity_source if request.app.state.rs is not None else None
    sev_label = _severity_label(sev_source)
    return {"ner_model": name, "entities": ents,
            "severity": None, "severity_note": "the severity classifier weights are not on this machine (trained on Kaggle); "
                                                f"dataset incidents carry precomputed {sev_label} scores (GET /api/incidents)",
            "derived": {"type": "accident" if any(COLLISION.search(x) for x in inc) else ("other" if any(OTHER.search(x) for x in inc) else None),
                        "lanes_blocked": int(round(lanes * 4)), "road_closed": bool(closed), "duration_text": dur[0] if dur else None}}


# ------------------------------------------------------------------------------------------------- routing
class LatLon(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


class RouteIn(BaseModel):
    origin: LatLon
    destination: LatLon
    sim_time: str
    preference: Literal["fastest", "shortest"] = "fastest"
    avoid: list[Literal["incidents", "congestion"]] = []
    risk_mode: Literal["mean", "risk_regime_90", "risk_regime_95"] = "mean"
    with_ground_truth: bool = False


def _replay_legs(legs, TT):
    """Seconds to drive legs [(eid, f0, f1)] with the entry-time rule (5-min slices), a partial edge taking its share."""
    K, t = TT.shape[0], 0.0
    for e, f0, f1 in legs:
        t += float(TT[min(int(t / 300.0 + 0.5), K - 1), e]) * (f1 - f0)
    return t


def route_core(s: ReplayState, body: RouteIn) -> dict:
    r = s.row(body.sim_time)
    # Snap each pin to the nearest road edge (and the spot along it): the route leaves from / arrives at the pin on the
    # carriageway nearest to it, as a car would (not at the nearest graph node, possibly on the other carriageway).
    eo, fo, od, olat, olon = s.nearest_edge(body.origin.lat, body.origin.lon)
    ed, fd, dd, dlat, dlon = s.nearest_edge(body.destination.lat, body.destination.lon)
    same_edge = eo == ed and fo < fd
    if eo == ed and abs(fo - fd) * float(s.edges.length.iat[eo]) < 5.0:
        raise APIError(400, "NO_PATH", "origin and destination are at the same spot on the freeway")
    src_node, dst_node = int(s.edges.v.iat[eo]), int(s.edges.u.iat[ed])
    L = s.edges.length.to_numpy()
    inc_ids = []
    inc_edge = {}                      # incident ID -> {edge: penalty factor}
    if "incidents" in body.avoid:
        a = s.active_incidents(r)
        for x in a.itertuples():
            sev = float(x.severity_expected) if is_finite(x.severity_expected) else 0.0
            for sid in s.inc_prim[s.inc_prim.ID == x.ID].sensor_id:
                if sid in s.sensor_edge:
                    f = AVOID_INC * (1 + BETA * sev)
                    d_ = inc_edge.setdefault(x.ID, {})
                    d_[s.sensor_edge[sid]] = max(d_.get(s.sensor_edge[sid], 1.0), f)
                    inc_ids.append(x.ID)

    def make_pen(active):
        pen = np.ones(len(L))
        for i in active:
            for e, f in inc_edge[i].items():
                pen[e] = max(pen[e], f)
        return pen

    out = {"sim_time": str(s.ts[r]), "origin_snap_m": round(od, 1), "destination_snap_m": round(dd, 1),
           "origin_node": {"lat": olat, "lon": olon}, "destination_node": {"lat": dlat, "lon": dlon},
           "risk_mode": body.risk_mode}   # where routing really starts / ends
    truth_tt = travel_time_s(L, edge_speeds(s.sb.slices("oracle", r))) if body.with_ground_truth else None
    paths = {}
    pred_tt_mean = None
    pred_legs = None

    def solve_with_tt(sp_arr, tt_arr):
        base_tt = L[None] if body.preference == "shortest" else tt_arr
        cong = np.where(sp_arr < CONG_FRAC * s.ff_edge, AVOID_CONG, 1.0) if "congestion" in body.avoid else 1.0
        # An incident only deserves a detour if the detour actually gets past it. Search with every active incident
        # penalised; any incident the found route still crosses cannot be avoided (or not worth the detour), so drop its
        # penalty and search again, until the route crosses only incidents that are no longer penalised.
        active = set(inc_edge)
        for _ in range(len(inc_edge) + 1):
            TT = base_tt * make_pen(active) * cong
            if same_edge:
                mid = []
            else:
                _, mid = td_earliest_arrival(s.net, src_node, dst_node, TT)
                if mid is None:
                    raise APIError(404, "NO_PATH", "no freeway path between the snapped origin and destination")
            used = {eo, ed, *mid}
            crossed = {i for i in active if used & set(inc_edge[i])}
            if not crossed:
                break
            active -= crossed
        return [(eo, fo, fd)] if same_edge else [(eo, fo, 1.0)] + [(e, 0.0, 1.0) for e in mid] + [(ed, 0.0, fd)]

    for key, strat in STRATEGY.items():
        sp = edge_speeds(s.sb.slices(strat, r))                     # [K, E] mph
        tt = travel_time_s(L, sp)
        legs = solve_with_tt(sp, tt)
        path = [e for e, _, _ in legs]
        paths[key] = path
        if key == "predictive":
            pred_tt_mean = tt
            pred_legs = legs
        est = _replay_legs(legs, tt)                                 # time without penalties
        w = np.array([f1 - f0 for _, f0, f1 in legs])
        lens = L[path] * w
        cls = s.src_cls[path]
        res = {"strategy": strat, "est_time_s": round(est, 1), "length_m": round(float(lens.sum()), 1),
               "geometry": s.legs_geometry(legs), "edges": path,
               "speed_source_share": {k: round(float(lens[cls == i].sum() / lens.sum()), 3)
                                      for i, k in enumerate(("sensor", "interpolated", "freeflow"))},
               "beyond_horizon": bool(key.startswith("predictive") and est > 1800)}
        if truth_tt is not None:
            res["ground_truth_time_s"] = round(_replay_legs(legs, truth_tt), 1)
        out[key] = res

    if s.reg_q_lo is not None and pred_tt_mean is not None:
        risk_level = 0.95 if body.risk_mode == "risk_regime_95" else 0.90
        li = int(np.argmin(np.abs(s.reg_levels - risk_level)))
        risk_slices = s.sb.slices("STGCN predictive", r).copy()
        n_nodes = len(s.reg_ff)
        n_idx = np.arange(n_nodes)
        ff_safe = np.maximum(s.reg_ff, 1.0)
        x_last = last_observed_row(s.speed, s.mask, r)
        ai = s.arow[r]
        for h in range(min(H_FCST, risk_slices.shape[0] - 1)):
            y_hat = np.asarray(s.preds["stgcn"][ai, h], dtype=np.float32)
            ref = np.where(np.isnan(x_last), y_hat, np.minimum(y_hat, x_last))
            reg = np.digitize(ref / ff_safe, s.reg_thresh)
            ql = s.reg_q_lo[li, h, reg, n_idx]
            risk_slices[h + 1] = np.clip((y_hat + ql).astype(np.float64), 5.0, s.sb.cap)
        sp_risk = edge_speeds(risk_slices)
        tt_risk = travel_time_s(L, sp_risk)
        risk_legs = solve_with_tt(sp_risk, tt_risk)
        risk_path = [e for e, _, _ in risk_legs]
        est_mean = _replay_legs(risk_legs, pred_tt_mean)
        budget = _replay_legs(risk_legs, tt_risk)
        w = np.array([f1 - f0 for _, f0, f1 in risk_legs])
        lens = L[risk_path] * w
        cls = s.src_cls[risk_path]
        rres = {"strategy": f"STGCN risk (regime {int(round(risk_level * 100))}%)", "level": float(s.reg_levels[li]),
                "est_time_s": round(est_mean, 1), "budget_time_s": round(budget, 1),
                "buffer_pct": round(100.0 * (budget - est_mean) / max(est_mean, 1.0), 1),
                "length_m": round(float(lens.sum()), 1), "geometry": s.legs_geometry(risk_legs), "edges": risk_path,
                "speed_source_share": {k: round(float(lens[cls == i].sum() / lens.sum()), 3)
                                       for i, k in enumerate(("sensor", "interpolated", "freeflow"))},
                "beyond_horizon": bool(est_mean > 1800)}
        if truth_tt is not None:
            gt_r = _replay_legs(risk_legs, truth_tt)
            rres["ground_truth_time_s"] = round(gt_r, 1)
            rres["on_time_within_budget"] = bool(gt_r <= budget)
        out["predictive_risk"] = rres
        pred_budget = _replay_legs(pred_legs, tt_risk)
        pred_est = out["predictive"]["est_time_s"]
        out["predictive"]["budget_time_s"] = round(pred_budget, 1)
        out["predictive"]["buffer_pct"] = round(100.0 * (pred_budget - pred_est) / max(pred_est, 1.0), 1)
        out["risk_routes_differ"] = paths["predictive"] != risk_path

    out["routes_differ"] = paths["reactive"] != paths["predictive"]
    out["est_difference_s"] = round(out["reactive"]["est_time_s"] - out["predictive"]["est_time_s"], 1)
    out["incidents_penalised"] = sorted(set(inc_ids))
    # incidents still on the chosen route although "avoid incidents" was on: no other freeway path avoids them (or the
    # detour is far longer than the penalty justifies)
    out["incidents_on_route"] = sorted(i for i, es in inc_edge.items() if set(es) & set(paths["predictive"]))
    out["note"] = NOTE
    return out


@app.post("/api/route")
def route(request: Request, body: RouteIn):
    return route_core(rs(request), body)


class QueryIn(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    sim_time: str
    default_origin: LatLon | None = None      # e.g. the dashboard's A point, used when the text names no start


def _fmt_min(sec: float) -> str:
    return f"about {round(sec / 60)} min"


@app.post("/api/query")
def query(request: Request, body: QueryIn):
    """Natural-language question -> parsed frame -> route, traffic or incident answer (E8; src/nlp/nl_query.py)."""
    from src.nlp.nl_query import parse, validate_frame
    s = rs(request)
    frame = validate_frame(parse(body.text), have_default_origin=body.default_origin is not None)
    places = frame.pop("_places")
    out = {"frame": frame, "answer": frame["message"], "route": None, "traffic": None, "incidents": None}
    if not frame["valid"]:
        return out
    # departure time: mapped onto the simulated day of the replay clock
    t0 = pd.Timestamp(s.ts[s.row(body.sim_time)])
    dt = frame["depart_time"]
    t = t0 if dt in (None, "now") else t0 + pd.Timedelta(minutes=int(dt[1:-1])) if dt.startswith("+") else \
        t0.normalize() + pd.Timedelta(hours=int(dt[:2]), minutes=int(dt[3:]))
    try:
        r = s.row(str(t))
    except APIError:
        out["frame"]["valid"] = False
        out["answer"] = f"{t:%d %b %Y %H:%M} is outside the replay period ({s.ts[s.anchors[0]]:%d %b} – {s.ts[s.anchors[-1]]:%d %b %Y})."
        return out
    # A question about another time MOVES the replay clock there (the dashboard follows), so nothing later than the
    # clock is ever used; the answer says so.
    out["sim_time_used"] = str(s.ts[r])
    moved = "" if s.ts[r] == t0 else f"(Replay clock moved to {s.ts[r]:%H:%M}.) "
    when = f"{s.ts[r]:%a %d %b %H:%M}"
    it = frame["intent"]
    if it in ("route_query", "eta_query"):
        o = places["origin"]
        org = LatLon(lat=o["lat"], lon=o["lon"]) if o else body.default_origin
        dst = places["destination"]
        avoid = [a for a in frame["avoid"] if a in ("incidents", "congestion")]
        res = route_core(s, RouteIn(origin=org, destination=LatLon(lat=dst["lat"], lon=dst["lon"]), sim_time=str(s.ts[r]),
                                    preference=frame["preference"] or "fastest", avoid=avoid))
        p, re_ = res["predictive"], res["reactive"]
        start = o["name"] if o else "your start point (A)"
        if it == "eta_query":
            ans = f"From {start} to {dst['name']}, leaving {when}: {_fmt_min(p['est_time_s'])} ({p['length_m'] / 1000:.1f} km) with the STGCN forecast."
        else:
            ans = (f"{'Shortest' if frame['preference'] == 'shortest' else 'Predictive'} route from {start} to {dst['name']}, leaving {when}: "
                   f"{_fmt_min(p['est_time_s'])}, {p['length_m'] / 1000:.1f} km. Reactive route: {_fmt_min(re_['est_time_s'])}"
                   f"{' (same route)' if not res['routes_differ'] else ' (different route)'}.")
        if "highways" in frame["avoid"]:
            ans += " Freeways cannot be avoided: the routing network covers freeways only."
        if avoid:
            ans += f" Avoiding: {', '.join(avoid)}."
        out["route"] = res
        out["points"] = {"origin": {"lat": org.lat, "lon": org.lon}, "destination": {"lat": dst["lat"], "lon": dst["lon"]}}
        out["answer"] = moved + ans + " Estimates from historical replay."
        return out
    # traffic / incident questions about a place, a freeway or the whole network
    loc = places["location"]
    sens = s.sensors
    if loc is None:
        idx, where = list(range(len(sens))), "the whole network"
    elif loc["kind"] == "freeway":
        key = loc["route_key"]
        idx = [int(x.node_idx) for x in sens.itertuples() if x.sensor_id in s.sensor_edge
               and key in str(s.edges.route_keys.iat[s.sensor_edge[x.sensor_id]])]
        where = loc["name"]
    else:
        d = np.hypot((sens.latitude - loc["lat"]) * 111.0, (sens.longitude - loc["lon"]) * 111.0 * np.cos(np.radians(loc["lat"])))
        idx, where = list(sens.index[d <= 3.0]), f"within 3 km of {loc['name']}"
    if it == "traffic_status":
        if not idx:
            out["answer"] = f"No sensors {where}."
            return out
        v, ff = s.filled[r, idx], s.ff_s[idx]
        fc = np.asarray(s.preds["stgcn"][s.arow[r], 5], dtype=float)[idx]
        cong, cong30 = int((v < 0.6 * ff).sum()), int((fc < 0.6 * ff).sum())
        out["traffic"] = {"where": where, "sensors": len(idx), "mean_speed_mph": round(float(v.mean()), 1),
                          "congested_now": cong, "congested_in_30_min_forecast": cong30,
                          "sensor_ids": [s.sensors.sensor_id.iat[i] for i in idx]}
        out["answer"] = moved + (f"{when}, {where}: average {v.mean():.0f} mph over {len(idx)} sensors; {cong} congested now, "
                         f"{cong30} expected congested in 30 min (STGCN forecast).")
        return out
    a = s.active_incidents(r)
    if loc is not None:
        prim = s.inc_prim[s.inc_prim.ID.isin(a.ID)]
        if loc["kind"] == "freeway":
            keep = set(prim[prim.sensor_id.isin(set(s.sensors.sensor_id.iloc[idx]))].ID)
        else:
            dd = np.hypot((a.Start_Lat.astype(float) - loc["lat"]) * 111.0, (a.Start_Lng.astype(float) - loc["lon"]) * 111.0 * np.cos(np.radians(loc["lat"])))
            keep = set(a.ID[dd <= 5.0])
            where = f"within 5 km of {loc['name']}"
        a = a[a.ID.isin(keep)]
    out["incidents"] = [{"id": x.ID, "start": str(x.start_local), "description": x.Description} for x in a.itertuples()]
    out["answer"] = moved + (f"{when}: no active incidents {('on ' if loc is not None and loc['kind'] == 'freeway' else '')}{where}." if a.empty else
                     f"{when}: {len(a)} active incident{'s' if len(a) > 1 else ''} {('on ' if loc is not None and loc['kind'] == 'freeway' else '')}{where}: "
                     + "; ".join(str(x.Description) for x in a.itertuples()))
    return out


# ------------------------------------------------------------------------------------------------- METR-LA view
# Read-only replay of the METR-LA test split (src/api/la_state.py): no routing, incidents or NLP (no incident data).
def _la_state():
    from src.api.la_state import la_state
    try:
        return la_state()
    except FileNotFoundError as exc:
        raise APIError(503, "NOT_AVAILABLE", f"METR-LA replay data unavailable on this machine: {exc}")


@app.get("/api/la/health")
def la_health():
    s = _la_state()
    return {"status": "ok", "dataset": "metr_la", "mode": "historical replay (read-only: forecasts only)",
            "replay_range": [str(s.ts[s.anchors[0]]), str(s.ts[s.anchors[-1]])], "step_min": 5, "sensors": len(s.sensors),
            "conformal_modes": ["regime", "standard"] if s.reg_q_lo is not None else ["standard"],
            "models": {"stgcn": s.model_file, **s.extra_files,
                       **({"lstm": s.lstm_file} if s.lstm is not None else {}),
                       **({"arima": "arima612"} if s.arima is not None else {}),
                       "ha": "time-of-week mean (training rows)"}}


@app.get("/api/la/sensors")
def la_sensors():
    s = _la_state()
    feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [r.longitude, r.latitude]},
              "properties": {"sensor_id": r.sensor_id, "node_idx": int(r.node_idx), "free_flow_mph": round(float(s.ff[r.node_idx]), 1)}}
             for r in s.sensors.itertuples()]
    return {"type": "FeatureCollection", "features": feats}


@app.get("/api/la/traffic/current")
def la_traffic(sim_time: str):
    s = _la_state()
    r = s.row(sim_time)
    return {"sim_time": str(s.ts[r]), "unit": "mph",
            "sensors": [{"sensor_id": sid, "speed": round(float(s.filled[r, i]), 1), "observed": bool(s.mask[r, i]),
                         "congested": bool(s.filled[r, i] < 0.6 * s.ff[i])} for i, sid in enumerate(s.sensors.sensor_id)]}


@app.get("/api/la/forecast")
def la_forecast(sim_time: str, horizon_min: int = Query(15, ge=5, le=60, multiple_of=5),
                model: Literal["stgcn", "stid", "gwnet", "patchstg", "staeformer", "lstm", "arima", "ha"] = "stgcn"):
    s = _la_state()
    r = s.row(sim_time)
    h = horizon_min // 5
    arr = {"stgcn": s.stgcn, "lstm": s.lstm, "arima": s.arima, **s.extra_preds}.get(model)
    if model != "ha" and arr is None:
        raise APIError(404, "NOT_AVAILABLE", f"no stored predictions for model {model}")
    pred = s.ha_tab[s.tow[r + h]] if model == "ha" else np.asarray(arr[s.arow[r], h - 1], dtype=float)
    return {"sim_time": str(s.ts[r]), "target_time": str(s.ts[r + h]), "horizon_min": horizon_min, "model": model, "unit": "mph",
            "forecasts": [{"sensor_id": sid, "current": round(float(s.filled[r, i]), 1), "predicted": round(float(pred[i]), 1),
                           "congested": bool(pred[i] < 0.6 * s.ff[i])} for i, sid in enumerate(s.sensors.sensor_id)]}


@app.get("/api/la/sensor/{sensor_id}/series")
def la_series(sensor_id: str, sim_time: str, ground_truth: bool = False,
              conformal_mode: Literal["standard", "regime"] = "standard"):
    s = _la_state()
    r, i = s.row(sim_time), s.index_of(sensor_id)
    past, fut = range(r - 11, r + 1), list(range(r + 1, r + 13))
    fcs = {"stgcn": [{"t": str(s.ts[k]), "speed": round(float(v), 1)} for k, v in zip(fut, s.stgcn[s.arow[r], :, i])]}
    for mk, arr in s.extra_preds.items():
        fcs[mk] = [{"t": str(s.ts[k]), "speed": round(float(v), 1)} for k, v in zip(fut, arr[s.arow[r], :, i])]
    if s.lstm is not None:
        fcs["lstm"] = [{"t": str(s.ts[k]), "speed": round(float(v), 1)} for k, v in zip(fut, s.lstm[s.arow[r], :, i])]
    if s.arima is not None:
        fcs["arima"] = [{"t": str(s.ts[k]), "speed": round(float(v), 1)} for k, v in zip(fut, s.arima[s.arow[r], :, i])]
    fcs["ha"] = [{"t": str(s.ts[k]), "speed": round(float(v), 1)} for k, v in zip(fut, s.ha_tab[s.tow[fut], i])]
    out = {"sim_time": str(s.ts[r]), "sensor_id": sensor_id, "unit": "mph", "free_flow_mph": round(float(s.ff[i]), 1),
           "observed": [{"t": str(s.ts[k]), "speed": round(float(s.filled[k, i]), 1), "measured": bool(s.mask[k, i])} for k in past],
           "forecasts": fcs}
    stgcn_vals = s.stgcn[s.arow[r], :, i]
    std_iv = _stgcn_interval(s.ts, fut, stgcn_vals, s.conf_q90, s.conf_blocks, i)
    x_last_i = last_observed_row(s.speed, s.mask, r, i)
    reg_iv = _regime_interval(s.ts, fut, stgcn_vals, x_last_i, s.reg_q_lo, s.reg_q_hi,
                              s.reg_levels, s.reg_thresh, s.reg_ff, i, level=0.9)
    if std_iv is not None:
        out["intervals_standard"] = std_iv
    if reg_iv is not None:
        out["intervals_regime"] = reg_iv
    chosen_iv = reg_iv if (conformal_mode == "regime" and reg_iv is not None) else (std_iv if std_iv is not None else reg_iv)
    if chosen_iv is not None:
        out["intervals"] = chosen_iv
    if ground_truth:
        out["ground_truth"] = [{"t": str(s.ts[k]), "speed": round(float(s.filled[k, i]), 1), "measured": bool(s.mask[k, i])} for k in fut]
    return out
