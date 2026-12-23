# Traffic Intelligence dashboard (React + Leaflet)

Map dashboard for the FastAPI replay backend (`src/api/`), blueprint module M10. PeMS-BAY freeways, historical replay of
the test period (25 May – 30 June 2017).

## Run

Two terminals, from `D:\Major Project\AI_Traffic_Intelligence`:

```text
.venv\Scripts\python -m uvicorn src.api.main:app --port 8000      # backend (first start ~20 s: builds a forecast cache)
cd frontend; npx vite --port 5173                                 # dashboard at http://localhost:5173
```

The page retries until the backend is up. Vite proxies `/api` to port 8000. `npm install` (once) restores
`node_modules/` from `package.json` (React 18.3.1, Leaflet 1.9.4, react-leaflet 4.2.1, Vite 6.4.6). Map tiles come
from OpenStreetMap and need internet; everything else is local.

## What it shows

- **Replay clock:** pick a test-period time, step ±5 min, or play (one 5-minute step every 1.5 s).
- **Map:** freeway edges coloured by current speed / free-flow (≥ 80 %, 60–80 %, 40–60 %, < 40 %); sensors coloured by the
  current speed or by the forecast at the chosen horizon; active incidents (red rings, popup with description and DistilBERT
  expected severity).
- **Forecast chart:** for the clicked sensor, the last hour observed plus STGCN (or STGCN + incidents) and historical-average
  forecasts for the next hour. "Evaluation view" adds what really happened (ground truth) and actual route times.
- **Route:** set A and B on the map, optionally avoid incidents or congestion, and compare the reactive, STGCN, STGCN +
  incidents and historical-average routes (STGCN route blue, reactive dashed grey).

Route times are simulated for one vehicle in historical replay, not measured savings (training report Section 2.12).

## Files

`src/App.jsx` (layout, map, route panel), `src/ForecastChart.jsx` (SVG chart), `src/api.js` (backend client),
`src/styles.css`, `vite.config.js` (proxy). Production build: `npx vite build` → `dist/`.
