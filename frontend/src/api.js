// Thin client for the FastAPI replay backend (src/api/main.py). All calls go through the Vite proxy (/api).
async function call(path, opts) {
  const r = await fetch(path, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) {
    const d = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail ?? j);
    throw new Error(`${j.code ?? r.status}: ${d}`);
  }
  return j;
}

const q = (o) => new URLSearchParams(o).toString();

export const api = {
  health: () => call("/api/health"),
  roads: () => call("/api/roads"),
  sensors: () => call("/api/sensors"),
  traffic: (t) => call(`/api/traffic/current?${q({ sim_time: t })}`),
  forecast: (t, h, model) => call(`/api/forecast?${q({ sim_time: t, horizon_min: h, model })}`),
  incidents: (t) => call(`/api/incidents?${q({ sim_time: t })}`),
  series: (id, t, gt, conformalMode = "regime") => call(`/api/sensor/${id}/series?${q({ sim_time: t, ground_truth: gt, conformal_mode: conformalMode })}`),
  query: (body) => call("/api/query", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  metrics: () => call("/api/metrics"),
  route: (body) => call("/api/route", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
};

// METR-LA read-only view (no routing, incidents or NLP: METR-LA has no incident data)
export const laApi = {
  health: () => call("/api/la/health"),
  sensors: () => call("/api/la/sensors"),
  traffic: (t) => call(`/api/la/traffic/current?${q({ sim_time: t })}`),
  forecast: (t, h, model) => call(`/api/la/forecast?${q({ sim_time: t, horizon_min: h, model })}`),
  series: (id, t, gt, conformalMode = "regime") => call(`/api/la/sensor/${id}/series?${q({ sim_time: t, ground_truth: gt, conformal_mode: conformalMode })}`),
};

// "2017-06-01 08:00:00" <-> "2017-06-01T08:00" (datetime-local input)
export const toInput = (s) => s.replace(" ", "T").slice(0, 16);
export const fromInput = (s) => `${s}:00`.replace("T", " ");
export const addMinutes = (s, m) => {
  const d = new Date(s.replace(" ", "T") + "Z");
  d.setUTCMinutes(d.getUTCMinutes() + m);
  return d.toISOString().slice(0, 19).replace("T", " ");
};
export const fmtMin = (sec) => {
  if (sec == null || !Number.isFinite(sec)) return "—";
  const s = Math.round(sec);
  return `${Math.floor(s / 60)} min ${s % 60} s`;
};
