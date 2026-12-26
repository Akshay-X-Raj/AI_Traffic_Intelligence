# Traffic Intelligence dashboard (React + Leaflet)

Map dashboard for the FastAPI replay backend (`src/api/`), serving historical replay for **Bay Area (PeMS-BAY, 2017)**
with routing, incidents, conformal bands, and natural-language queries, plus **Los Angeles (METR-LA, 2012)** forecasting.

## Run

### With Docker (recommended)

```text
docker compose up --build -d     # open http://localhost:8080
docker compose down
```

### Local dev servers

Two terminals from the repository root (on Windows, replace `.venv/bin/python` with `.venv\Scripts\python`):

```text
.venv/bin/python -m uvicorn src.api.main:app --port 8000     # backend API (docs at http://127.0.0.1:8000/docs)
cd frontend && npm ci && npx vite --port 5173                # dashboard at http://localhost:5173
```

Vite proxies `/api` to port 8000, and the page retries until the backend is up. Map tiles come from OpenStreetMap and
need internet access; all model forecasts and replay data are local.

## What it shows

- **Dataset switcher:** Bay Area (`PeMS-BAY`, 325 sensors, full suite) and Los Angeles (`METR-LA`, 207 sensors, forecasts only).
- **Replay clock:** jump to peak times (`08:00` / `17:45`), step ±5 min, scrub the test timeline, or play at 1×/2×/5×.
- **Map & incidents:** freeway edges and sensors coloured by speed vs free-flow (≥ 80 %, 60–80 %, 40–60 %, < 40 %) or by forecast horizon; active Bay Area incidents with precomputed DeBERTa-v3-small (or DistilBERT fallback) expected severity.
- **Forecast chart:** last hour observed plus 5–60 min forecasts for `STGCN`, `STGCN + incidents`, Phase 2A modern models (`STID`, `Graph WaveNet`, `PatchSTG`, `STAEformer` as available), `LSTM (improved)`, `ARIMA(6,1,2)`, and `Historical average`, with 90% Regime-Adaptive vs Standard ToD conformal bands for STGCN and an optional Evaluation view overlaying ground truth.
- **Route (Bay Area):** place A/B pins on the map, pick Fastest/Shortest, toggle Mean ETA vs 90%/95% conformal risk budgets, and optionally avoid incidents or congestion.
- **Ask (Bay Area):** plain-English route, ETA, traffic, and incident queries parsed into structured frames.
- **Results:** live summary bars and tables from `results/tables/`, `results/uncertainty/`, and `results/routing/`.

Route times are simulated for one vehicle in historical replay, not measured savings.

## Files

`src/App.jsx` (Bay Area view, map, routing, Ask), `src/LAView.jsx` (METR-LA view), `src/ForecastChart.jsx` (SVG chart +
conformal bands), `src/ResultsCard.jsx` (live metrics & tables), `src/ui.jsx` (shared clock, KPIs, controls, basemap),
`src/api.js` (API client), `src/colours.js`, `src/styles.css`, `src/main.jsx`, `vite.config.js`. Production build:
`npm run build` → `dist/`.
