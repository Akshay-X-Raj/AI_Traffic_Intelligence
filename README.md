# AI-Powered Urban Traffic Intelligence & Adaptive Route Planning

B.Tech CSE major project MP2026CSE176 (Akshay Raj, Aryan Kumar, Akshat Vashist; guide Mr. Priyank Pandey). Freeway speed forecasting with STGCN against HA, Persistence, ARIMA, Ridge, LSTM and GRU on METR-LA and PeMS-BAY; NLP incident features (spaCy NER + BERT severity) on PeMS-BAY; predictive routing replay on the Bay Area freeway graph; a FastAPI backend in historical replay mode.

## Folder layout

| Folder / file | What it holds |
|---|---|
| `src/` | Model and training code (`data/`, `graph/`, `models/`, `training/`), the NLP stage (`nlp/`: NER rules, batches, agreement, gold, training), routing (`routing/`: freeway graph, edge speeds, time-dependent Dijkstra, E9 replay) and the backend (`api/`: FastAPI, replay mode) |
| `frontend/` | React + Leaflet dashboard on the API (map, replay clock, forecast chart, route comparison); see `frontend/README.md` |
| `tools/` | `ner_annotator.html` — offline annotation tool for the NER labels (open in Chrome/Edge) |
| `scripts/` | Data-stage scripts (download, verify, preprocess, weather, OSM graph, incident mapping) |
| `experiments/` | Experiment definitions `E1_metr_la.yaml`, `E2_pems_bay.yaml` |
| `kaggle/` | Runner and configs used for PeMS-BAY seeds 3–9 on Kaggle T4 GPUs |
| `tests/` | Unit tests (`python tests/run_tests.py`) |
| `datasets/` | Raw and processed data, metadata, annotation pools; NER batches, exports and gold in `datasets/annotations/ner/` (see its README) |
| `models/` | Every trained run: `models/<dataset>/<run>/` with `best.pt`, `config.json`, `done.json`, `test_metrics.json` |
| `results/` | `forecasting_results.csv` (all test metrics), `tables/`, `figures/`, `predictions/`, `analysis/` (bootstrap CIs, onset scores), `selection/`, `logs/` |
| `docs/DATA_LICENSES.md` | Dataset licensing notes |
| `notebooks/` | Dataset exploration notebook and its figures |
| `run_training_queue.cmd` | Runs E1, then E2, then rebuilds the tables (resumes after interruptions) |
| `requirements-*.txt` | Pinned Python packages (datasets, training, nlp, api) |

## Common commands

```text
.venv\Scripts\python tests\run_tests.py                       # unit tests
.venv\Scripts\python -m src.training.make_tables              # Tables R1-R3 -> results/tables/
.venv\Scripts\python -m src.training.make_figures             # figures -> results/figures/
.venv\Scripts\python -m src.training.analysis                 # bootstrap + onset -> results/analysis/
.venv\Scripts\python -m src.nlp.ner_agreement <export A> <export B>   # annotator agreement
.venv\Scripts\python -m src.nlp.ner_build_gold                # gold set + template-disjoint split
.venv\Scripts\python -m src.nlp.ner_train --split template --curve   # NER rules / statistical / hybrid
.venv\Scripts\python -m src.routing.replay_eval              # E9 routing replay -> results/routing/
.venv\Scripts\python -m uvicorn src.api.main:app --port 8000  # backend; API docs at http://127.0.0.1:8000/docs
cd frontend; npx vite --port 5173                              # dashboard at http://localhost:5173 (backend must run)
.venv\Scripts\python -m src.nlp.nlq_eval                       # E8: score the query box on the team-written test set
```

Improvement work (27 Nov 2026):

```text
.venv\Scripts\python -m src.training.predict_val              # validation predictions of the final models (CPU, ~25 min)
.venv\Scripts\python -m src.training.conformal                # prediction intervals -> results/uncertainty/
.venv\Scripts\python -m src.training.incident_timing          # report vs speed drop, clearance -> results/incident/timing.md
.venv\Scripts\python -m src.training.incident_vs_congestion   # incident or congestion classifier -> results/incident/
.venv\Scripts\python -m src.routing.eta_eval                  # ETA accuracy of the E9 strategies -> results/routing/eta_eval.md
python scripts\build_arterial_graph.py                         # OSM arterials (run from scripts/; downloads once, cached)
.venv\Scripts\python -m src.routing.arterial_eval             # E9b: routing with arterials -> results/routing/E9b_*
```

### Dashboard with Docker

```text
docker compose up --build        # then open http://localhost:8080  (Bay Area and Los Angeles views)
docker compose down
```

The images hold only code and libraries. `datasets/processed`, `results/` and `models/ner` are mounted from this folder, so
the processed data, stored predictions and NER model must be present. The first start takes 1–3 minutes while
the API decompresses the forecast files into `datasets/processed/api_cache/`. Data derived from US Accidents is
non-commercial (CC BY-NC-SA). Do not bake it into an image you publish; see `docs/DATA_LICENSES.md`.

On Linux, use `.venv/bin/python` in place of `.venv\Scripts\python` (and `/` in paths); tests need `pytest`, which is not pinned in `requirements-*.txt`.
