import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CircleMarker, GeoJSON, MapContainer, Marker, Pane, Polyline, Popup, Tooltip, ZoomControl, useMapEvents } from "react-leaflet";
import L from "leaflet";
import { api, fmtMin } from "./api.js";
import ForecastChart from "./ForecastChart.jsx";
import ResultsCard from "./ResultsCard.jsx";
import LAView from "./LAView.jsx";
import { speedColour } from "./colours.js";
import { Brand, CorrectedTileLayer, FitTo, Kpis, Legend, MODEL_NAMES, ModelSelect, Segmented, Tabs, TimeBar, Toggle, usePlayer } from "./ui.jsx";

const CENTER = [37.335, -121.96];
const HORIZONS = [5, 10, 15, 20, 30, 45, 60];
const EXAMPLES = ["fastest route from Cupertino to Milpitas avoiding accidents", "how is traffic on I-880 at 8am",
                  "any incidents near San Jose", "shortest route from Sunnyvale to Campbell"];

export { speedColour };

const pin = (label, bg) =>
  L.divIcon({ className: "pin", html: `<span style="background:${bg}">${label}</span>`, iconSize: [28, 28], iconAnchor: [14, 14] });
const PIN_O = pin("A", "#1f4e96");
const PIN_D = pin("B", "#7a1fa2");

function ClickHandler({ mode, onPick }) {
  useMapEvents({ click: (e) => mode && onPick(mode, { lat: e.latlng.lat, lon: e.latlng.lng }) });
  return null;
}

// Dataset switch: the Bay Area view (routing, incidents, NLP) and the read-only Los Angeles view (forecasts only).
export default function App() {
  const [ds, setDsState] = useState(() => (window.location.hash === "#la" ? "la" : "bay"));   // #la links to Los Angeles
  const setDs = (d) => { setDsState(d); window.history.replaceState(null, "", d === "la" ? "#la" : "#"); };
  const switcher = (
    <div className="switch" role="tablist" aria-label="Dataset">
      <button role="tab" aria-selected={ds === "bay"} className={ds === "bay" ? "on" : ""} onClick={() => setDs("bay")}>Bay Area · 2017</button>
      <button role="tab" aria-selected={ds === "la"} className={ds === "la" ? "on" : ""} onClick={() => setDs("la")}>Los Angeles · 2012</button>
    </div>
  );
  return ds === "bay" ? <BayView switcher={switcher} /> : <LAView switcher={switcher} />;
}

function BayView({ switcher }) {
  const [health, setHealth] = useState(null);
  const [roads, setRoads] = useState(null);
  const [sensors, setSensors] = useState(null);
  const [simTime, setSimTime] = useState("2017-06-01 08:00:00");
  const [traffic, setTraffic] = useState(null);
  const [fc, setFc] = useState(null);
  const [incidents, setIncidents] = useState([]);
  const [horizon, setHorizon] = useState(15);
  const [model, setModel] = useState("stgcn");
  const [layer, setLayer] = useState("current"); // sensor colouring: current speeds or forecast
  const [err, setErr] = useState(null);
  const [selected, setSelected] = useState("400001");
  const [series, setSeries] = useState(null);
  const [evalView, setEvalView] = useState(false); // show ground truth (evaluation view)
  const [conformalMode, setConformalMode] = useState("regime");
  const [riskMode, setRiskMode] = useState("risk_regime_90");
  const [mode, setMode] = useState(null);
  const [origin, setOrigin] = useState({ lat: 37.364085, lon: -121.901149 });
  const [dest, setDest] = useState({ lat: 37.253303, lon: -121.94544 });
  const [avoid, setAvoid] = useState({ incidents: false, congestion: false });
  const [preference, setPreference] = useState("fastest");
  const [route, setRoute] = useState(null);
  const [routeOn, setRouteOn] = useState(false); // once routes are requested, re-route whenever conditions change
  const routeSeq = useRef(0);                    // drops responses that arrive after a newer request
  const askSeq = useRef(0);
  const [routeBusy, setRouteBusy] = useState(false);
  const [askBusy, setAskBusy] = useState(false);
  const [question, setQuestion] = useState("");
  const [reply, setReply] = useState(null);
  const [tab, setTab] = useState("forecast");
  const player = usePlayer(health, simTime, setSimTime);

  const ask = (e, text) => {
    e?.preventDefault();
    const q = (text ?? question).trim();
    if (!q) return;
    const seq = ++askSeq.current;
    setQuestion(q);
    setErr(null);
    setAskBusy(true);
    api.query({ text: q, sim_time: simTime, default_origin: origin })
      .then((j) => {
        if (seq !== askSeq.current) return;
        setReply(j);
        if (j.sim_time_used && j.sim_time_used !== simTime) setSimTime(j.sim_time_used);
        if (j.route) {
          routeSeq.current += 1;     // supersede any re-route in flight
          setRoute(j.route);
          setOrigin(j.points.origin); setDest(j.points.destination);
          const av = j.frame.avoid ?? [];
          setAvoid({ incidents: av.includes("incidents"), congestion: av.includes("congestion") });
          setPreference(j.frame.preference || "fastest");
          setRouteOn(true);
        }
        setErr(null);
      })
      .catch((e2) => { if (seq === askSeq.current) setErr(e2.message); })
      .finally(() => { if (seq === askSeq.current) setAskBusy(false); });
  };

  // static layers once
  useEffect(() => {          // retry every 3 s until the backend has finished loading
    let stop = false, t;
    const load = () => Promise.all([api.health(), api.roads(), api.sensors()])
      .then(([h, r, s]) => { if (!stop) { setHealth(h); setRoads(r); setSensors(s); setErr(null); } })
      .catch((e) => {
        if (stop) return;
        setErr(`Waiting for the backend (${e.message}). Start it with: python -m uvicorn src.api.main:app --port 8000`);
        t = setTimeout(load, 3000);
      });
    load();
    return () => { stop = true; clearTimeout(t); };
  }, []);

  // everything that depends on the replay clock
  useEffect(() => {
    if (!health) return;
    let cancelled = false;
    setErr(null);
    Promise.all([api.traffic(simTime), api.forecast(simTime, horizon, model), api.incidents(simTime)])
      .then(([t, f, i]) => { if (!cancelled) { setTraffic(t); setFc(f); setIncidents(i.incidents); } })
      .catch((e) => { if (!cancelled) { setErr(e.message); player.setPlaying(false); } });
    return () => { cancelled = true; };
  }, [health, simTime, horizon, model]);   // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!health || !selected) return;
    let cancelled = false;
    api.series(selected, simTime, evalView, conformalMode)
      .then((res) => { if (!cancelled) setSeries(res); })
      .catch((e) => { if (!cancelled) setErr(e.message); });
    return () => { cancelled = true; };
  }, [health, selected, simTime, evalView, conformalMode]);

  const fcById = useMemo(() => Object.fromEntries((fc?.forecasts ?? []).map((x) => [x.sensor_id, x])), [fc]);

  const roadStyle = useCallback((f) => {
    const v = traffic?.edges_mph?.[f.properties.eid];
    const colour = v == null ? "#9aa3ae" : speedColour(v, f.properties.free_flow_mph);
    return { color: colour, weight: f.properties.highway.includes("link") ? 2 : 4.5, opacity: 0.9 };
  }, [traffic]);

  const runRoute = useCallback(() => {
    askSeq.current += 1;
    setAskBusy(false);
    const seq = ++routeSeq.current;
    setRouteBusy(true);
    api.route({ origin, destination: dest, sim_time: simTime, preference, risk_mode: riskMode,
                avoid: Object.keys(avoid).filter((k) => avoid[k]), with_ground_truth: evalView })
      .then((r) => { if (seq === routeSeq.current) { setRoute(r); setErr(null); } })
      .catch((e) => { if (seq === routeSeq.current) { setRoute(null); setErr(e.message); } })
      .finally(() => { if (seq === routeSeq.current) setRouteBusy(false); });
  }, [origin, dest, simTime, preference, riskMode, avoid, evalView]);

  // live re-routing: replay clock, avoid options, preference, evaluation view or A/B changed
  useEffect(() => {
    if (health && routeOn) runRoute();
  }, [health, routeOn, runRoute]);

  const pick = (m, p) => { (m === "origin" ? setOrigin : setDest)(p); setMode(null); setReply(null); };

  const n = traffic?.sensors.length ?? 0;
  const congested = traffic ? traffic.sensors.filter((s) => s.congested).length : 0;
  const congestedFc = fc ? fc.forecasts.filter((s) => s.congested).length : 0;
  const meanSpeed = traffic && n ? traffic.sensors.reduce((a, s) => a + s.speed, 0) / n : null;
  const selIdx = sensors ? sensors.features.findIndex((f) => f.properties.sensor_id === selected) : -1;
  const selNow = traffic && selIdx >= 0 ? traffic.sensors[selIdx] : null;
  const selFc = fcById[selected];

  return (
    <div className="app">
      <aside className="side">
        <Brand switcher={switcher} sub="PeMS-BAY · 325 freeway sensors · historical replay" />
        <Tabs value={tab} onChange={setTab} tabs={[["forecast", "Forecast"], ["route", "Route"], ["ask", "Ask"], ["results", "Results"]]} />

        <div className="panel">
          {tab === "forecast" && (
            <>
              <section className="card">
                <h2>Model</h2>
                <ModelSelect value={model} onChange={setModel} loadedModels={health?.models} includeNlp />
                <h2>Uncertainty bands (90%)</h2>
                <Segmented label="Conformal mode" value={conformalMode} onChange={setConformalMode} disabled={model !== "stgcn"}
                           options={[["regime", "Regime-Adaptive"], ["standard", "Standard ToD"]]} />
                {model !== "stgcn" && <p className="hint">90% conformal bands are shown for STGCN.</p>}
                <h2>Horizon</h2>
                <Segmented label="Forecast horizon" value={horizon} onChange={setHorizon} options={HORIZONS.map((h) => [h, `${h}`])} />
                <p className="hint">minutes ahead of the replay clock</p>
                <h2>Colour sensors by</h2>
                <Segmented label="Sensor colouring" value={layer} onChange={setLayer}
                           options={[["current", "Speed now"], ["forecast", `Forecast +${horizon} min`]]} />
                <Toggle checked={evalView} onChange={setEvalView}>Evaluation view: show what really happened</Toggle>
              </section>

              <section className="card">
                <div className="card-head">
                  <h2>Sensor {selected}</h2>
                  {selNow && <span className={`pill ${selNow.congested ? "bad" : "good"}`}>{selNow.congested ? "congested" : "flowing"}</span>}
                </div>
                {selNow && (
                  <div className="mini-stats">
                    <div><b>{selNow.speed}</b><span>mph now{selNow.observed ? "" : " (filled)"}</span></div>
                    {selFc && <div><b>{selFc.predicted}</b><span>mph in {horizon} min · {MODEL_NAMES[model]}</span></div>}
                  </div>
                )}
                {series && <ForecastChart series={series} model={model} conformalMode={conformalMode} />}
                <p className="hint">Click any sensor on the map to chart it.</p>
              </section>
            </>
          )}

          {tab === "route" && (
            <section className="card">
              <h2>Origin and destination</h2>
              <div className="row">
                <button className={`grow ${mode === "origin" ? "on" : ""}`} onClick={() => setMode(mode === "origin" ? null : "origin")}><span className="dot a">A</span> Set start</button>
                <button className={`grow ${mode === "dest" ? "on" : ""}`} onClick={() => setMode(mode === "dest" ? null : "dest")}><span className="dot b">B</span> Set destination</button>
              </div>
              <h2>Options</h2>
              <Segmented label="Route preference" value={preference} onChange={(v) => { setReply(null); setPreference(v); }}
                         options={[["fastest", "Fastest"], ["shortest", "Shortest"]]} />
              <h2>Risk-aware routing (conformal)</h2>
              <Segmented label="Risk mode" value={riskMode} onChange={(v) => { setReply(null); setRiskMode(v); }}
                         options={[["mean", "Mean ETA"], ["risk_regime_90", "90% budget"], ["risk_regime_95", "95% budget"]]} />
              <Toggle checked={avoid.incidents} onChange={(v) => { setReply(null); setAvoid({ ...avoid, incidents: v }); }}>Avoid incidents</Toggle>
              <Toggle checked={avoid.congestion} onChange={(v) => { setReply(null); setAvoid({ ...avoid, congestion: v }); }}>Avoid congestion</Toggle>
              <button className="primary full" disabled={routeBusy && !routeOn} onClick={() => (routeOn ? runRoute() : setRouteOn(true))}>
                {routeBusy ? "Routing…" : routeOn ? "Re-route now" : "Find routes"}</button>
              {routeOn && <p className="hint">Routes follow the replay clock, the options and the A/B pins automatically.</p>}
              {route && <RouteResult r={route} evalView={evalView} riskMode={riskMode} />}
            </section>
          )}

          {tab === "ask" && (
            <section className="card">
              <h2>Ask in plain English</h2>
              <form className="ask" onSubmit={ask}>
                <input type="text" value={question} onChange={(e) => setQuestion(e.target.value)} aria-label="Question"
                       placeholder="Ask about routes, traffic or incidents…" />
                <button className="primary" disabled={askBusy} type="submit">{askBusy ? "…" : "Ask"}</button>
              </form>
              <div className="chips">
                {EXAMPLES.map((q) => <button key={q} className="chip" onClick={() => ask(null, q)}>{q}</button>)}
              </div>
              {reply && (
                <div className={`reply ${reply.frame.valid ? "" : "clarify"}`}>
                  <p>{reply.answer}</p>
                  <p className="hint">Understood as <b>{reply.frame.intent.replace("_", " ")}</b>
                    {reply.frame.origin_resolved && <> · from {reply.frame.origin_resolved}</>}
                    {reply.frame.destination_resolved && <> · to {reply.frame.destination_resolved}</>}
                    {reply.frame.location_resolved && <> · {reply.frame.location_resolved}</>}
                    {reply.frame.depart_time && <> · time {reply.frame.depart_time}</>}
                    {reply.frame.avoid.length > 0 && <> · avoid {reply.frame.avoid.join(", ")}</>}</p>
                  {reply.route && <button className="link" onClick={() => setTab("route")}>Route details →</button>}
                </div>
              )}
            </section>
          )}

          {tab === "results" && <ResultsCard ds="pems_bay" />}

          {err && <p className="error">{err}</p>}
        </div>
        <footer>Stored test-set predictions of the trained models, replayed in time. Route times are simulated for one vehicle, not measured savings.</footer>
      </aside>

      <main className="map">
        <MapContainer center={CENTER} zoom={11} zoomControl={false} style={{ height: "100%", width: "100%" }}>
          <CorrectedTileLayer />
          <ZoomControl position="bottomright" />
          <FitTo features={sensors?.features} />
          <ClickHandler mode={mode} onPick={pick} />
          {/* fixed panes keep the stacking order when the road layer is redrawn on every clock tick */}
          <Pane name="roads" style={{ zIndex: 410 }}>
            {roads && <GeoJSON key={`roads-${simTime}-${traffic ? 1 : 0}`} data={roads} style={roadStyle} />}
          </Pane>
          <Pane name="routes" style={{ zIndex: 420 }}>
            {route && (() => {
              const snapKey = `${route.origin_node?.lat ?? ""},${route.origin_node?.lon ?? ""}-${route.destination_node?.lat ?? ""},${route.destination_node?.lon ?? ""}`;
              return (
                <>
                  <GeoJSON key={`r-${snapKey}-${route.reactive.length_m}-${JSON.stringify(route.reactive.edges)}`} data={route.reactive.geometry}
                           style={{ color: "#94a3b8", weight: 7, opacity: 0.65, dashArray: "8 8" }} />
                  <GeoJSON key={`pc-${snapKey}-${route.predictive.length_m}-${JSON.stringify(route.predictive.edges)}`} data={route.predictive.geometry}
                           style={{ color: "#0b1120", weight: 10, opacity: 0.85 }} />
                  <GeoJSON key={`p-${snapKey}-${route.predictive.length_m}-${JSON.stringify(route.predictive.edges)}`} data={route.predictive.geometry}
                           style={{ color: "#38bdf8", weight: 6.5, opacity: 1 }} />
                  {route.predictive_risk && riskMode !== "mean" && (
                    <GeoJSON key={`pr-${riskMode}-${snapKey}-${route.predictive_risk.length_m}-${JSON.stringify(route.predictive_risk.edges)}`} data={route.predictive_risk.geometry}
                             style={{ color: "#a855f7", weight: 5, opacity: 0.95 }} />
                  )}
                </>
              );
            })()}
          </Pane>
          <Pane name="points" style={{ zIndex: 430 }}>
          {sensors && traffic && sensors.features.map((f, i) => {
            const id = f.properties.sensor_id;
            const now = traffic.sensors[i];
            const pred = fcById[id];
            const v = layer === "forecast" && pred ? pred.predicted : now.speed;
            const [lon, lat] = f.geometry.coordinates;
            return (
              <CircleMarker key={id} center={[lat, lon]} radius={id === selected ? 8 : route ? 3 : 4}
                            pathOptions={{ color: id === selected ? "#111" : "#fff", weight: id === selected ? 2.5 : 1, fillColor: speedColour(v, f.properties.free_flow_mph),
                                           fillOpacity: route && id !== selected ? 0.45 : 1, opacity: route && id !== selected ? 0.45 : 1 }}
                            eventHandlers={{ click: () => { setSelected(id); setTab("forecast"); } }}>
                <Tooltip>{`Sensor ${id}: now ${now.speed} mph${now.observed ? "" : " (filled)"}` + (pred ? ` · ${horizon} min: ${pred.predicted} mph` : "")}</Tooltip>
              </CircleMarker>
            );
          })}
          {incidents.map((x) => (
            <CircleMarker key={x.id} center={[x.lat, x.lon]} radius={10} pathOptions={{ color: "#c62828", weight: 3, fillColor: "#c62828", fillOpacity: 0.18 }}>
              <Popup>
                <b>Incident {x.id}</b><br />started {x.start}<br />{x.description}<br />
                {x.severity && <>expected severity {x.severity.expected} ({health?.nlp?.severity?.includes("deberta") ? "DeBERTa-v3-small" : "DistilBERT"})<br /></>}
                {x.derived?.lanes_blocked_frac ? <>lanes blocked: {Math.round(x.derived.lanes_blocked_frac * 4)}<br /></> : null}
              </Popup>
            </CircleMarker>
          ))}
          </Pane>
          {route?.origin_node && route.origin_snap_m > 5 && <Polyline positions={[[origin.lat, origin.lon], [route.origin_node.lat, route.origin_node.lon]]} pathOptions={{ color: "#555", weight: 2, dashArray: "4 4" }} />}
          {route?.destination_node && route.destination_snap_m > 5 && <Polyline positions={[[dest.lat, dest.lon], [route.destination_node.lat, route.destination_node.lon]]} pathOptions={{ color: "#555", weight: 2, dashArray: "4 4" }} />}
          <Marker position={[origin.lat, origin.lon]} icon={PIN_O} />
          <Marker position={[dest.lat, dest.lon]} icon={PIN_D} />
        </MapContainer>

        <div className="overlay-top">
          <TimeBar simTime={simTime} setSimTime={setSimTime} range={health?.replay_range} {...player} />
          <Kpis items={[
            { label: "congested now", value: traffic ? congested : "…", sub: n ? `of ${n} sensors (${Math.round(100 * congested / n)} %)` : "", tone: n && congested / n > 0.2 ? "bad" : "" },
            { label: `in ${horizon} min`, value: fc ? congestedFc : "…", sub: `forecast · ${MODEL_NAMES[model]}`, tone: congestedFc > congested ? "bad" : "good" },
            { label: "mean speed", value: meanSpeed != null ? `${meanSpeed.toFixed(0)}` : "…", sub: "mph, all sensors" },
            { label: "active incidents", value: incidents.length, sub: "US Accidents reports", tone: incidents.length ? "warn" : "" },
          ]} />
        </div>
        <Legend routes={!!route} riskRoute={!!(route?.predictive_risk && riskMode !== "mean")} />
        {mode && <div className="banner">Click the map to place {mode === "origin" ? "A (start)" : "B (destination)"} · <button className="link light" onClick={() => setMode(null)}>cancel</button></div>}
      </main>
    </div>
  );
}

function RouteResult({ r, evalView, riskMode }) {
  const showRisk = Boolean(r.predictive_risk && riskMode !== "mean");
  const riskPct = riskMode === "risk_regime_95" ? "95%" : "90%";
  const rows = [
    ["Reactive", "speeds now", r.reactive, ""],
    ["STGCN (mean)", "point forecast", r.predictive, "hl"],
    ...(r.predictive_risk ? [[`STGCN risk ${riskPct}`, "conformal lower bound", r.predictive_risk, showRisk ? "hl-risk" : ""]] : []),
    ["STGCN + incidents", "NLP channels", r.predictive_nlp, ""],
    ["Historical avg", "daily pattern", r.ha, ""],
  ];
  const best = Math.min(...rows.map(([, , x]) => x.est_time_s));
  return (
    <div className="route">
      <div className={`verdict ${showRisk && r.risk_routes_differ ? "risk" : r.routes_differ ? "diff" : "same"}`}>
        {showRisk && r.risk_routes_differ
          ? `Risk-aware (${riskPct}) shifts to a more reliable corridor.`
          : r.routes_differ
          ? "STGCN chooses a different route than reactive routing."
          : "All strategies choose the same corridor."}
      </div>
      <table>
        <thead>
          <tr>
            <th>Strategy</th>
            <th>ETA</th>
            {showRisk && <th>Budget</th>}
            {evalView && <th>Actual</th>}
            <th>km</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, how, x, cls]) => (
            <tr key={name} className={cls}>
              <td>{name}<small>{how}</small></td>
              <td className={x.est_time_s === best ? "best" : ""}>{fmtMin(x.est_time_s)}</td>
              {showRisk && (
                <td className={x.budget_time_s != null ? "buf" : ""}>
                  {x.budget_time_s != null ? (
                    <>{fmtMin(x.budget_time_s)}<small>{x.buffer_pct > 0 ? "+" : ""}{x.buffer_pct}% buf</small></>
                  ) : "—"}
                </td>
              )}
              {evalView && (
                <td>
                  {fmtMin(x.ground_truth_time_s)}
                  {showRisk && x.budget_time_s != null && x.ground_truth_time_s != null && (() => {
                    const ok = x.on_time_within_budget ?? (x.ground_truth_time_s <= x.budget_time_s);
                    return (
                      <span className={ok ? "tag-ok" : "tag-late"}>
                        {ok ? "ON-TIME" : "LATE"}
                      </span>
                    );
                  })()}
                </td>
              )}
              <td>{(x.length_m / 1000).toFixed(1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {r.incidents_penalised.length > 0 && <p className="hint">Penalised incidents: {r.incidents_penalised.join(", ")}.</p>}
      {r.incidents_on_route?.length > 0 && <p className="hint warn">{r.incidents_on_route.length === 1 ? "Incident" : "Incidents"} {r.incidents_on_route.join(", ")} {r.incidents_on_route.length === 1 ? "is" : "are"} still on this route: there is no other freeway path that avoids {r.incidents_on_route.length === 1 ? "it" : "them"} (or the detour is far longer). The route is penalised but cannot go around.</p>}
      {(r.origin_snap_m > 30 || r.destination_snap_m > 30) && <p className="hint">Routes start and end on the freeway carriageway nearest each pin (dashed link from the pin to that spot).</p>}
      {(r.origin_snap_m > 500 || r.destination_snap_m > 500) && (
        <p className="hint">Routing runs on freeways only: {r.origin_snap_m > 500 && `A is ${(r.origin_snap_m / 1000).toFixed(1)} km from the nearest freeway`}
          {r.origin_snap_m > 500 && r.destination_snap_m > 500 && "; "}{r.destination_snap_m > 500 && `B is ${(r.destination_snap_m / 1000).toFixed(1)} km from the nearest freeway`}. Times cover the freeway part only.</p>
      )}
      {(r.predictive?.beyond_horizon || r.predictive_risk?.beyond_horizon) && (
        <p className="hint warn">Trip exceeds the 30 min routing horizon; speeds beyond 30 min fall back to historical average.</p>
      )}
      <p className="hint">Sensor-based speeds on {Math.round(100 * (r.predictive.speed_source_share.sensor + r.predictive.speed_source_share.interpolated))} % of the route. {r.note}</p>
    </div>
  );
}
