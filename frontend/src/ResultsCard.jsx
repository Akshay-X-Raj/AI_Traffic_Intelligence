import React, { useEffect, useState } from "react";
import { api } from "./api.js";
import { Segmented } from "./ui.jsx";

// Headline test results (Tables R1/R2/R3, read live from results/tables via /api/metrics): mean test MAE over seeds.
const ROWS = [
  ["HA", "Historical average", "classical"],
  ["Persistence", "Persistence", "classical"],
  ["ARIMA(6,1,2)", "ARIMA(6,1,2)", "classical"],
  ["ARIMA(3,0,1)", "ARIMA(3,0,1)", "classical"],
  ["Ridge (12 lags + HA)", "Ridge regression", "classical"],
  ["LSTM (shared)", "LSTM (original)", "rnn"],
  ["GRU (shared)", "GRU (original)", "rnn"],
  ["LSTM (shared, wide grid)", "LSTM (improved)", "rnn2"],
  ["GRU (shared, wide grid)", "GRU (improved)", "rnn2"],
  ["STGCN", "STGCN", "best"],
  ["STGCN + day of week", "STGCN (+ day of week)", "modern"],
  ["STID", "STID", "modern"],
  ["Graph WaveNet", "Graph WaveNet", "modern"],
  ["PatchSTG", "PatchSTG", "modern"],
  ["STAEformer", "STAEformer", "modern"],
  ["STAEformer-FiLM", "STAEformer-FiLM", "modern"],
  ["STAEformer-FiLM (DeBERTa+NER)", "STAEformer-FiLM (DeBERTa+NER)", "modern"],
  ["STAEformer-FiLM (flag)", "STAEformer-FiLM (flag)", "modern"],
  ["STAEformer-FiLM (shuffled)", "STAEformer-FiLM (shuffled)", "modern"],
  ["Chronos-Bolt (12w)", "Chronos-Bolt (1h, zero-shot)", "modern"],
  ["Chronos-Bolt (288w)", "Chronos-Bolt (24h, zero-shot)", "modern"],
  ["Chronos-Bolt", "Chronos-Bolt (zero-shot)", "modern"],
];
const CONF_ORDER = ["sensor_tod", "adaptive_vol", "regime_sym", "regime_asym", "aci_sensor", "regime_aci", "regime_aci_per_regime"];
const CONF_LABELS = {
  sensor_tod: "Sensor ToD",
  adaptive_vol: "Volatility",
  regime_sym: "Regime (sym)",
  regime_asym: "Regime (asym)",
  aci_sensor: "ACI (ToD)",
  regime_aci: "Regime ACI",
  regime_aci_per_regime: "Regime ACI (split)",
};
const HZ = ["15min", "30min", "60min"];
let cached = null;   // one request for both views

const num = (x) => parseFloat(String(x ?? "").split(" ")[0]);
const fmtSignedPct = (v) => {
  const n = Number(v);
  return `${n > 0 ? "+" : ""}${n.toFixed(1)}%`;
};

export default function ResultsCard({ ds }) {
  const [m, setM] = useState(null);
  const [err, setErr] = useState(null);
  const [hz, setHz] = useState("30min");
  useEffect(() => {
    let cancelled = false;
    cached = cached ?? api.metrics();
    cached
      .then((res) => { if (!cancelled) setM(res); })
      .catch((e) => { cached = null; if (!cancelled) setErr(e.message); });
    return () => { cancelled = true; };
  }, []);
  const table = m?.[ds === "metr_la" ? "R1_metr_la" : "R2_pems_bay"] ?? [];
  const cell = (model, h) => table.find((r) => r.Model === model && r.Horizon === h);
  const r3 = (m?.R3_h1 ?? []).filter((r) => r.Dataset === (ds === "metr_la" ? "METR-LA" : "PeMS-BAY"));
  const gain = (h, col) => r3.find((r) => r.Horizon === h)?.[col];
  const rows = ROWS.map(([k, label, kind]) => ({ k, label, kind, v: num(cell(k, hz)?.MAE), sd: String(cell(k, hz)?.MAE ?? "").split("± ")[1] }))
    .filter((r) => !Number.isNaN(r.v)).sort((a, b) => b.v - a.v);
  const max = Math.max(...rows.map((r) => r.v), 1);
  const bestKey = rows.length ? rows[rows.length - 1].k : "STGCN";
  const neuralSeeds = [...new Set(
    table
      .filter((r) => r.Seeds !== undefined && r.Seeds !== null && String(r.Seeds).trim() !== "" && Number(r.Seeds) > 1)
      .map((r) => Number(r.Seeds))
      .filter((v) => Number.isFinite(v))
  )];
  const seedLabel = neuralSeeds.length === 1
    ? `${neuralSeeds[0]}`
    : neuralSeeds.length > 1
      ? `${Math.min(...neuralSeeds)}–${Math.max(...neuralSeeds)}`
      : null;
  const confRows = (m?.conformal_adaptive ?? [])
    .filter((r) => r.dataset === ds && r.model === "STGCN" && r.horizon === "30min" && Number(r.level) === 0.9 && r.subset === "all")
    .sort((a, b) => {
      const ia = CONF_ORDER.indexOf(a.method);
      const ib = CONF_ORDER.indexOf(b.method);
      return (ia === -1 ? 999 : ia) - (ib === -1 ? 999 : ib);
    });
  const riskRows = (m?.risk_aware_routing ?? []).filter(
    (r) => r.network === "freeway" && r.subset === "all" && ["STGCN mean", "STGCN risk (tod 90%)", "STGCN risk (regime 90%)", "STGCN risk (regime 95%)"].includes(r.strategy)
  );
  const showRouting = ds === "pems_bay" && riskRows.length > 0;
  const nTrips = riskRows[0]?.n;
  return (
    <>
      <section className="card">
        <div className="card-head"><h2>Test error by model</h2><Segmented label="Horizon" value={hz} onChange={setHz} options={HZ.map((h) => [h, h.replace("min", " min")])} /></div>
        {err && <p className="error">{err}</p>}
        {!m && !err && <p className="hint">Loading…</p>}
        {m && (
          <>
            <div className="bars" role="table" aria-label={`Test MAE at ${hz}`}>
              {rows.map((r) => {
                const rowKind = r.k === bestKey ? "best" : (r.kind === "best" ? "modern" : r.kind);
                return (
                  <div key={r.k} className={`bar-row ${rowKind}`} role="row">
                    <span className="bar-label" role="cell">{r.label}</span>
                    <span className="bar-track" role="cell"><span className="bar-fill" style={{ width: `${(100 * r.v) / max}%` }} /></span>
                    <span className="bar-val" role="cell">{r.v.toFixed(3)}</span>
                  </div>
                );
              })}
            </div>
            <p className="hint">Mean absolute error in mph on the whole test split (lower is better){seedLabel ? `; neural models average ${seedLabel} training seeds (zero-shot models: 1 run).` : "."}</p>
          </>
        )}
      </section>
      {m && gain("15min", "vs LSTM (shared, wide grid)") !== undefined && (
        <section className="card">
          <h2>STGCN vs classical &amp; RNN baselines</h2>
          <table className="res">
            <thead><tr><th>Error lower than…</th>{HZ.map((h) => <th key={h}>{h.replace("min", " min")}</th>)}</tr></thead>
            <tbody>
              {[["vs HA", "Historical average"], ["vs ARIMA(6,1,2)", "ARIMA(6,1,2)"], ["vs LSTM (shared)", "LSTM (original)"],
                ["vs LSTM (shared, wide grid)", "LSTM (improved)"]].map(([col, label]) => (
                <tr key={col} className={col.includes("wide") ? "best" : ""}>
                  <td>{label}</td>
                  {HZ.map((h) => {
                    const g = gain(h, col);
                    return <td key={h}>{g != null && Number.isFinite(Number(g)) ? `${Number(g).toFixed(1)} %` : "—"}</td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="hint">Relative MAE reduction of STGCN over classical and recurrent baselines (Table R3); improved RNNs add a per-sensor embedding and wider tuning grid.</p>
        </section>
      )}
      {m && (confRows.length > 0 || showRouting) && (
        <section className="card">
          <h2>{showRouting ? "Uncertainty & risk-aware routing" : "Uncertainty quantification"}</h2>
          {confRows.length > 0 && (
            <table className="res">
              <thead><tr><th>Conformal (30 min, 90%)</th><th>Cov.</th><th>Width (mph)</th></tr></thead>
              <tbody>
                {confRows.map((r) => (
                  <tr key={r.method} className={r.method.includes("regime") ? "best" : ""}>
                    <td title={r.method}>{CONF_LABELS[r.method] ?? r.method}</td>
                    <td>{(100 * Number(r.coverage)).toFixed(1)}%</td>
                    <td>{Number(r.width).toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {showRouting && (
            <table className="res">
              <thead><tr><th>Routing{nTrips ? ` (${Number(nTrips).toLocaleString()} trips)` : ""}</th><th>OTAR</th><th>Buf.</th></tr></thead>
              <tbody>
                {riskRows.map((r) => (
                  <tr key={r.strategy} className={r.strategy.includes("regime 90") ? "best" : ""}>
                    <td>{r.strategy.replace("STGCN ", "")}</td>
                    <td>{Number(r.otar_pct).toFixed(1)}%</td>
                    <td>{fmtSignedPct(r.mean_planned_buffer_pct ?? r.mean_buffer_pct)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          <p className="hint">
            {showRouting
              ? "Adaptive conformal prediction & lower-bound routing reliability (OTAR = on-time arrival rate within planned conformal budget; OTAR gains come primarily from conformal budgeting rather than route diversion, see risk_aware_eval.md)."
              : "Adaptive conformal prediction intervals on test-set forecasts (30 min horizon, 90% nominal coverage)."}
          </p>
        </section>
      )}
    </>
  );
}
