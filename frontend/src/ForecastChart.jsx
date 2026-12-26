import React from "react";
import { MODEL_NAMES } from "./ui.jsx";

// Last hour observed + 5-60 min forecasts of one sensor, plain SVG. x = minutes from sim_time, y = mph.
const W = 340, H = 176, P = { l: 30, r: 8, t: 10, b: 22 };
const x = (m) => P.l + ((m + 55) / 115) * (W - P.l - P.r);
const y = (v) => H - P.b - (Math.min(Math.max(v, 0), 80) / 80) * (H - P.t - P.b);
const line = (pts) => pts.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join(" ");

const REGIME_LABELS = { free_flow: "Free-flow", transitional: "Transitional", congested: "Congested" };

const avgWidth = (iv) => {
  if (!iv?.bounds?.length) return null;
  const sum = iv.bounds.reduce((a, b) => a + (b.high - b.low), 0);
  return sum / iv.bounds.length;
};

export default function ForecastChart({ series, model, conformalMode = "regime" }) {
  const obs = series.observed.map((p, i) => [(i - 11) * 5, p.speed]);
  const last = obs[obs.length - 1];
  const fc = (k) => [last, ...series.forecasts[k].map((p, i) => [(i + 1) * 5, p.speed])];
  const main = series.forecasts[model] ? model : "stgcn";
  const gt = series.ground_truth ? [last, ...series.ground_truth.map((p, i) => [(i + 1) * 5, p.speed])] : null;

  const isRegime = conformalMode === "regime";
  const activeIv = isRegime
    ? (series.intervals_regime ?? series.intervals)
    : (series.intervals_standard ?? series.intervals);
  const altIv = isRegime ? series.intervals_standard : series.intervals_regime;
  const curRegime = series.intervals_regime?.current_regime;
  const bounds = main === "stgcn" && activeIv?.bounds?.length === 12 ? activeIv.bounds : null;
  const band = bounds
    ? `${line([last, ...bounds.map((b, i) => [(i + 1) * 5, b.high])])} ${[...bounds]
        .map((b, i) => [(i + 1) * 5, b.low])
        .reverse()
        .map((p) => `L${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`)
        .join(" ")} Z`
    : null;
  const wActive = avgWidth(activeIv);
  const wAlt = avgWidth(altIv);

  return (
    <figure className="chart">
      <div className="chart-meta">
        <figcaption>Sensor {series.sensor_id} · ff {series.free_flow_mph} mph</figcaption>
        <div className="chart-badges">
          {bounds && activeIv?.method === "regime_asymmetric" && curRegime && (
            <span className={`pill regime-${curRegime}`}>{REGIME_LABELS[curRegime] ?? curRegime}</span>
          )}
          {bounds && wActive != null && (
            <span className="hint" title={wAlt != null ? `Alternate mode width: ${wAlt.toFixed(1)} mph` : ""}>
              avg W = {wActive.toFixed(1)} mph
            </span>
          )}
        </div>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Speed chart for sensor ${series.sensor_id}`}>
        {[0, 20, 40, 60, 80].map((v) => (
          <g key={v}><line x1={P.l} x2={W - P.r} y1={y(v)} y2={y(v)} className="grid" /><text x={P.l - 4} y={y(v) + 3} className="ax" textAnchor="end">{v}</text></g>
        ))}
        {[-55, -30, 0, 30, 60].map((m) => <text key={m} x={x(m)} y={H - 6} className="ax" textAnchor="middle">{m > 0 ? `+${m}` : m}</text>)}
        <line x1={x(0)} x2={x(0)} y1={P.t} y2={H - P.b} className="now" />
        <line x1={P.l} x2={W - P.r} y1={y(0.6 * series.free_flow_mph)} y2={y(0.6 * series.free_flow_mph)} className="thr" />
        {band && <path d={band} className={activeIv?.method === "regime_asymmetric" ? "band-regime" : "band-std"} />}
        {main !== "ha" && series.forecasts.ha && <path d={line(fc("ha"))} className="ha" />}
        <path d={line(fc(main))} className="fc" />
        {gt && <path d={line(gt)} className="gt" />}
        <path d={line(obs)} className="obs" />
      </svg>
      <div className="keys">
        <span><i className="k-obs" />observed</span>
        <span><i className="k-fc" />{MODEL_NAMES[main] ?? main}</span>
        {band && (
          <span>
            <i className={activeIv?.method === "regime_asymmetric" ? "k-band-regime" : "k-band-std"} />
            90% {activeIv?.method === "regime_asymmetric" ? "regime" : "ToD"}
          </span>
        )}
        {main !== "ha" && series.forecasts.ha && <span><i className="k-ha" />HA</span>}
        {gt && <span><i className="k-gt" />actual</span>}
        <span><i className="k-thr" />congestion</span>
      </div>
    </figure>
  );
}
