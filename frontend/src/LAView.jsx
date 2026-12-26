import React, { useEffect, useMemo, useState } from "react";
import { CircleMarker, MapContainer, Tooltip, ZoomControl } from "react-leaflet";
import { laApi } from "./api.js";
import ForecastChart from "./ForecastChart.jsx";
import ResultsCard from "./ResultsCard.jsx";
import { speedColour } from "./colours.js";
import { Brand, CorrectedTileLayer, FitTo, Kpis, Legend, MODEL_NAMES, ModelSelect, Segmented, Tabs, TimeBar, Toggle, usePlayer } from "./ui.jsx";

// METR-LA (Los Angeles) replay: forecasts only. No routing, incident or NLP view: METR-LA has no incident data and the
// project has no Los Angeles road graph. Same clock, colours and chart as the Bay Area view.
const CENTER = [34.11, -118.33];
const HORIZONS = [5, 10, 15, 20, 30, 45, 60];

export default function LAView({ switcher }) {
  const [health, setHealth] = useState(null);
  const [sensors, setSensors] = useState(null);
  const [simTime, setSimTime] = useState("2012-06-14 08:00:00");
  const [traffic, setTraffic] = useState(null);
  const [fc, setFc] = useState(null);
  const [horizon, setHorizon] = useState(15);
  const [model, setModel] = useState("stgcn");
  const [layer, setLayer] = useState("current");
  const [selected, setSelected] = useState("773869");
  const [series, setSeries] = useState(null);
  const [evalView, setEvalView] = useState(false);
  const [conformalMode, setConformalMode] = useState("regime");
  const [err, setErr] = useState(null);
  const [tab, setTab] = useState("forecast");
  const player = usePlayer(health, simTime, setSimTime);

  useEffect(() => {
    let stop = false, t;
    const load = () => Promise.all([laApi.health(), laApi.sensors()])
      .then(([h, s]) => { if (!stop) { setHealth(h); setSensors(s); setErr(null); } })
      .catch((e) => { if (!stop) { setErr(`Waiting for the backend (${e.message})`); t = setTimeout(load, 3000); } });
    load();
    return () => { stop = true; clearTimeout(t); };
  }, []);

  useEffect(() => {
    if (!health) return;
    let cancelled = false;
    Promise.all([laApi.traffic(simTime), laApi.forecast(simTime, horizon, model)])
      .then(([t, f]) => { if (!cancelled) { setTraffic(t); setFc(f); setErr(null); } })
      .catch((e) => { if (!cancelled) { setErr(e.message); player.setPlaying(false); } });
    return () => { cancelled = true; };
  }, [health, simTime, horizon, model]);   // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!health || !selected) return;
    let cancelled = false;
    laApi.series(selected, simTime, evalView, conformalMode)
      .then((res) => { if (!cancelled) setSeries(res); })
      .catch((e) => { if (!cancelled) setErr(e.message); });
    return () => { cancelled = true; };
  }, [health, selected, simTime, evalView, conformalMode]);

  const fcById = useMemo(() => Object.fromEntries((fc?.forecasts ?? []).map((x) => [x.sensor_id, x])), [fc]);
  const n = traffic?.sensors.length ?? 0;
  const congested = traffic ? traffic.sensors.filter((s) => s.congested).length : 0;
  const congestedFc = fc ? fc.forecasts.filter((s) => s.congested).length : 0;
  const meanSpeed = traffic && n ? traffic.sensors.reduce((a, s) => a + s.speed, 0) / n : null;
  const selNow = traffic?.sensors.find((s) => s.sensor_id === selected);
  const selFc = fcById[selected];

  return (
    <div className="app">
      <aside className="side">
        <Brand switcher={switcher} sub="METR-LA · 207 freeway sensors · historical replay" />
        <Tabs value={tab} onChange={setTab} tabs={[["forecast", "Forecast"], ["results", "Results"], ["about", "About"]]} />

        <div className="panel">
          {tab === "forecast" && (
            <>
              <section className="card">
                <h2>Model</h2>
                <ModelSelect value={model} onChange={setModel} loadedModels={health?.models} />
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

          {tab === "results" && <ResultsCard ds="metr_la" />}

          {tab === "about" && (
            <section className="card">
              <h2>Why no routes or incidents here?</h2>
              <p className="text">The project has incident reports only for the Bay Area (PeMS-BAY, 2017). METR-LA (2012) is used for
                forecasting only, and the two datasets are never mixed. Routing, incidents and the question box are in the Bay Area view.</p>
              <h2>What is shown</h2>
              <p className="text">Stored test-set predictions (seed 0) of the trained models for 4–27 June 2012, replayed in 5-minute steps.
                Missing sensor readings are filled for display (last reading within 15 min, else the time-of-week mean).</p>
            </section>
          )}

          {err && <p className="error">{err}</p>}
        </div>
        <footer>Stored test-set predictions of the trained models, replayed in time. Forecasts only.</footer>
      </aside>

      <main className="map">
        <MapContainer center={CENTER} zoom={11} zoomControl={false} style={{ height: "100%", width: "100%" }}>
          <CorrectedTileLayer />
          <ZoomControl position="bottomright" />
          <FitTo features={sensors?.features} />
          {sensors && traffic && sensors.features.map((f, i) => {
            const id = f.properties.sensor_id;
            const now = traffic.sensors[i];
            const pred = fcById[id];
            const v = layer === "forecast" && pred ? pred.predicted : now.speed;
            const [lon, lat] = f.geometry.coordinates;
            return (
              <CircleMarker key={id} center={[lat, lon]} radius={id === selected ? 9 : 5.5}
                            pathOptions={{ color: id === selected ? "#111" : "#fff", weight: id === selected ? 2.5 : 1, fillColor: speedColour(v, f.properties.free_flow_mph), fillOpacity: 1 }}
                            eventHandlers={{ click: () => { setSelected(id); setTab("forecast"); } }}>
                <Tooltip>{`Sensor ${id}: now ${now.speed} mph${now.observed ? "" : " (filled)"}` + (pred ? ` · ${horizon} min: ${pred.predicted} mph` : "")}</Tooltip>
              </CircleMarker>
            );
          })}
        </MapContainer>

        <div className="overlay-top">
          <TimeBar simTime={simTime} setSimTime={setSimTime} range={health?.replay_range} {...player} />
          <Kpis items={[
            { label: "congested now", value: traffic ? congested : "…", sub: n ? `of ${n} sensors (${Math.round(100 * congested / n)} %)` : "", tone: n && congested / n > 0.2 ? "bad" : "" },
            { label: `in ${horizon} min`, value: fc ? congestedFc : "…", sub: `forecast · ${MODEL_NAMES[model]}`, tone: congestedFc > congested ? "bad" : "good" },
            { label: "mean speed", value: meanSpeed != null ? `${meanSpeed.toFixed(0)}` : "…", sub: "mph, all sensors" },
          ]} />
        </div>
        <Legend routes={false} />
      </main>
    </div>
  );
}
