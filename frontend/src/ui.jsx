import React, { useEffect, useRef, useState } from "react";
import { useMap } from "react-leaflet";
import L from "leaflet";
import { extendLeaflet } from "@india-boundary-corrector/leaflet-layer";
import indiaPmtilesUrl from "@india-boundary-corrector/data/pmtiles?url";
import { addMinutes } from "./api.js";

extendLeaflet(L);

// Shared building blocks of the Bay Area and Los Angeles views.

const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const asDate = (s) => new Date(s.replace(" ", "T") + "Z");          // sim times are naive local times; keep them in UTC fields
const stepsBetween = (a, b) => Math.round((asDate(b) - asDate(a)) / 300000);

// Same definition as the peak subset of the analysis (weekdays 07-10 and 16-19).
export function period(s) {
  const d = asDate(s), h = d.getUTCHours(), wd = d.getUTCDay();
  if (wd === 0 || wd === 6) return { label: "Weekend", cls: "off" };
  if (h >= 7 && h < 10) return { label: "AM peak", cls: "peak" };
  if (h >= 16 && h < 19) return { label: "PM peak", cls: "peak" };
  return { label: "Off-peak", cls: "off" };
}

export function fmtClock(s) {
  const d = asDate(s);
  return {
    day: `${DAYS[d.getUTCDay()]} ${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`,
    time: `${String(d.getUTCHours()).padStart(2, "0")}:${String(d.getUTCMinutes()).padStart(2, "0")}`,
  };
}

const SPEEDS = [[1500, "1×"], [700, "2×"], [300, "5×"]];

// Floating replay clock over the map: big time read-out, transport buttons, speed, jump-to-peak and a timeline slider.
export function TimeBar({ simTime, setSimTime, range, playing, setPlaying, stepMs, setStepMs }) {
  const total = range ? stepsBetween(range[0], range[1]) : 0;
  const idx = range ? stepsBetween(range[0], simTime) : 0;
  const [drag, setDrag] = useState(null);           // slider position while dragging (commit on release)
  const shown = drag == null ? simTime : addMinutes(range[0], 5 * drag);
  const { day, time } = fmtClock(shown);
  const p = period(shown);
  const commit = () => { if (drag != null) { setSimTime(addMinutes(range[0], 5 * drag)); setDrag(null); } };
  const jump = (hh, mm) => {
    const d = asDate(simTime); d.setUTCHours(hh, mm, 0, 0);
    const s = d.toISOString().slice(0, 19).replace("T", " ");
    if (range && s >= range[0] && s <= range[1]) setSimTime(s);
  };
  const atStart = Boolean(range && simTime <= range[0]);
  const atEnd = Boolean(range && simTime >= range[1]);
  const stepBy = (m) => setSimTime((t) => {
    const n = addMinutes(t, m);
    if (!range) return n;
    if (n < range[0]) return range[0];
    if (n > range[1]) return range[1];
    return n;
  });
  return (
    <div className="timebar">
      <div className="tb-top">
        <div className="tb-clock">
          <span className="tb-time">{time}</span>
          <span className="tb-day">{day}</span>
          <span className={`tb-period ${p.cls}`}>{p.label}</span>
        </div>
        <div className="tb-ctl">
          <button className="icon" title="Back 5 minutes" aria-label="Back 5 minutes" disabled={atStart} onClick={() => stepBy(-5)}>‹</button>
          <button className={`icon play ${playing ? "on" : ""}`} title={playing ? "Pause" : "Play"} aria-label={playing ? "Pause" : "Play"}
                  onClick={() => setPlaying((x) => !x)}>{playing ? "❚❚" : "▶"}</button>
          <button className="icon" title="Forward 5 minutes" aria-label="Forward 5 minutes" disabled={atEnd} onClick={() => stepBy(5)}>›</button>
          <div className="seg small" role="group" aria-label="Replay speed">
            {SPEEDS.map(([ms, lab]) => <button key={ms} className={stepMs === ms ? "on" : ""} onClick={() => setStepMs(ms)}>{lab}</button>)}
          </div>
          <div className="seg small" role="group" aria-label="Jump to">
            <button onClick={() => jump(8, 0)} title="Same day, 08:00">08:00</button>
            <button onClick={() => jump(17, 45)} title="Same day, 17:45">17:45</button>
          </div>
        </div>
      </div>
      {range && (
        <input className="tb-slider" type="range" min={0} max={total} step={1} value={drag ?? idx} aria-label="Replay time"
               onChange={(e) => setDrag(+e.target.value)} onPointerUp={commit} onKeyUp={commit} onBlur={commit} />
      )}
      {range && <div className="tb-range"><span>{fmtClock(range[0]).day}</span><span>historical replay · test period</span><span>{fmtClock(range[1]).day}</span></div>}
    </div>
  );
}

// Replay clock ticker shared by both views.
export function usePlayer(health, simTime, setSimTime) {
  const [playing, setPlaying] = useState(false);
  const [stepMs, setStepMs] = useState(1500);
  const timer = useRef(null);
  useEffect(() => {
    if (playing && health && simTime >= health.replay_range[1]) setPlaying(false);
  }, [playing, health, simTime]);
  useEffect(() => {
    if (!playing) return;
    timer.current = setInterval(() => setSimTime((t) => {
      const n = addMinutes(t, 5);
      return health && n > health.replay_range[1] ? t : n;
    }), stepMs);
    return () => clearInterval(timer.current);
  }, [playing, health, stepMs, setSimTime]);
  return { playing, setPlaying, stepMs, setStepMs };
}

export function Kpis({ items }) {
  return (
    <div className="kpis">
      {items.filter(Boolean).map((k) => (
        <div key={k.label} className={`kpi ${k.tone ?? ""}`}>
          <span className="kpi-v">{k.value}</span>
          <span className="kpi-l">{k.label}</span>
          {k.sub && <span className="kpi-s">{k.sub}</span>}
        </div>
      ))}
    </div>
  );
}

export function Tabs({ tabs, value, onChange }) {
  return (
    <nav className="tabs" role="tablist">
      {tabs.map(([k, label]) => (
        <button key={k} role="tab" aria-selected={value === k} className={value === k ? "on" : ""} onClick={() => onChange(k)}>{label}</button>
      ))}
    </nav>
  );
}

export function Segmented({ options, value, onChange, label, disabled = false }) {
  return (
    <div className="seg" role="group" aria-label={label}>
      {options.map(([v, lab]) => <button key={v} disabled={disabled} className={value === v ? "on" : ""} onClick={() => onChange(v)}>{lab}</button>)}
    </div>
  );
}

export function Toggle({ checked, onChange, children }) {
  return (
    <label className="toggle">
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span className="track"><span className="knob" /></span>
      <span>{children}</span>
    </label>
  );
}

export function Legend({ routes, riskRoute = false }) {
  return (
    <div className="legend">
      <div className="lg-title">Speed vs free-flow</div>
      <div className="lg-scale">
        <span><i style={{ background: "#2e9d5b" }} />≥ 80 %</span>
        <span><i style={{ background: "#d9a400" }} />60–80</span>
        <span><i style={{ background: "#e2641b" }} />40–60</span>
        <span><i style={{ background: "#c62828" }} />&lt; 40 %</span>
      </div>
      {routes && (
        <div className="lg-routes">
          <span><i className="dash" />reactive</span>
          <span><i style={{ background: "#38bdf8" }} />STGCN mean</span>
          {riskRoute && <span><i style={{ background: "#a855f7" }} />risk-aware conformal</span>}
        </div>
      )}
    </div>
  );
}

// Fit the map to the sensors once they are loaded (leaves room for the floating panels).
export function FitTo({ features }) {
  const map = useMap();
  const done = useRef(false);
  useEffect(() => {
    if (done.current || !features?.length) return;
    const ll = features.map((f) => [f.geometry.coordinates[1], f.geometry.coordinates[0]]);
    map.fitBounds(ll, { paddingTopLeft: [20, 150], paddingBottomRight: [20, 60] });
    done.current = true;
  }, [features, map]);
  return null;
}

// OpenStreetMap basemap with Survey of India boundary corrections; muted in CSS (.leaflet-tile-pane).
export const BASEMAP = {
  url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
};

export function CorrectedTileLayer() {
  const map = useMap();
  useEffect(() => {
    const layer = L.tileLayer.indiaBoundaryCorrected(BASEMAP.url, {
      attribution: BASEMAP.attribution,
      layerConfig: "osm-carto",
      pmtilesUrl: indiaPmtilesUrl,
      crossOrigin: true,
    });
    layer.addTo(map);
    return () => {
      map.removeLayer(layer);
    };
  }, [map]);
  return null;
}

export const MODEL_NAMES = {
  stgcn: "STGCN",
  stgcn_nlp: "STGCN + incidents",
  stid: "STID (CIKM '22)",
  gwnet: "Graph WaveNet",
  patchstg: "PatchSTG (AAAI '25)",
  staeformer: "STAEformer (CIKM '23)",
  lstm: "LSTM (improved)",
  arima: "ARIMA(6,1,2)",
  ha: "Historical average",
};

const MODERN_SLOTS = ["stid", "gwnet", "patchstg", "staeformer"];

export function ModelSelect({ value, onChange, loadedModels, includeNlp = false }) {
  const has = (k) => k === "ha" || !loadedModels || Boolean(loadedModels[k]);
  return (
    <select className="full" value={value} onChange={(e) => onChange(e.target.value)} aria-label="Forecast model">
      <option value="stgcn">STGCN (graph model)</option>
      {includeNlp && <option value="stgcn_nlp" disabled={!has("stgcn_nlp")}>STGCN + incident features</option>}
      <optgroup label="Modern 5-family suite (Phase 2A)">
        {MODERN_SLOTS.map((k) => (
          <option key={k} value={k} disabled={!has(k)}>
            {MODEL_NAMES[k]}{has(k) ? "" : " — training in Phase 2A"}
          </option>
        ))}
      </optgroup>
      <optgroup label="Baselines">
        <option value="lstm" disabled={!has("lstm")}>LSTM (improved baseline)</option>
        <option value="arima" disabled={!has("arima")}>ARIMA(6,1,2)</option>
        <option value="ha">Historical average</option>
      </optgroup>
    </select>
  );
}

export function Brand({ switcher, sub }) {
  return (
    <header className="brand">
      <div className="brand-row">
        <span className="logo" aria-hidden="true">⟟</span>
        <div><h1>Traffic Intelligence</h1><p className="sub">{sub}</p></div>
      </div>
      {switcher}
    </header>
  );
}
