# AI-Powered Urban Traffic Intelligence & Adaptive Route Planning

B.Tech CSE major project MP2026CSE176 (Akshay Raj, Aryan Kumar, Akshat Vashist; guide Mr. Priyank Pandey). Freeway speed forecasting on METR-LA and PeMS-BAY (classical baselines, RNNs, STGCN, and modern architectures STID, Graph WaveNet, PatchSTG, STAEformer, STAEformer-FiLM, and Chronos-Bolt), adaptive/regime-conditioned conformal prediction, risk-aware routing replay on the Bay Area freeway graph, NLP incident features (spaCy NER + DeBERTa-v3-small / DistilBERT severity), and a FastAPI + React/Leaflet Control Center in historical replay mode.

## Folder layout

| Folder / file | What it holds |
|---|---|
| `src/` | Model and training code (`data/`, `graph/`, `models/`, `training/`), NLP stage (`nlp/`: NER, severity evaluation, NLQ, incident channels), routing (`routing/`: freeway graph, edge speeds, time-dependent Dijkstra, E9/E9b and risk-aware replay), and backend (`api/`: FastAPI replay API) |
| `frontend/` | React + Leaflet dashboard on the API (map, replay clock, forecast chart, conformal bands, risk-aware routes, results); see `frontend/README.md` |
| `tools/` | `ner_annotator.html` — offline annotation tool for the NER labels (open in Chrome/Edge) |
| `scripts/` | Data-stage scripts (download, verify, preprocess, weather, OSM graph, incident mapping) |
| `experiments/` | Experiment YAMLs: `E1`–`E6`, `X1`–`X2`, `P2_modern_*.yaml`, and `P2B_*.yaml` |
| `colab/` | Colab / Kaggle notebooks and runner bundles for Phase 2A and Phase 2B GPU experiments |
| `kaggle/` | Runner and configs used for PeMS-BAY seeds 3–9 on Kaggle T4 GPUs |
| `tests/` | Unit tests (`python tests/run_tests.py`) |
| `datasets/` | Raw and processed data (gitignored), metadata, and annotation pools (`datasets/annotations/{ner,nlq,severity}/`) |
| `models/` | Local trained run checkpoints (gitignored): `models/<dataset>/<run>/` with `best.pt`, `config.json`, `done.json`, `test_metrics.json` |
| `results/` | `forecasting_results.csv`, `tables/`, `figures/`, `predictions/`, `analysis/`, `ablation/`, `selection/`, `uncertainty/`, `routing/`, `severity/`, `ner/` |
| `LICENSE` | MIT License for source code + CC BY-NC-SA 4.0 notice for US Accidents–derived artifacts |
| `docs/DATA_LICENSES.md` | Dataset licensing and attribution notes |
| `notebooks/` | Dataset exploration notebook and its figures |
| `run_training_queue.cmd` | Runs E1, then E2, then rebuilds the tables (resumes after interruptions) |
| `requirements-*.txt` | Pinned Python packages (datasets, training, nlp, api, docker) |

## Common commands

On Windows PowerShell/CMD, replace `.venv/bin/python` with `.venv\Scripts\python`.

```text
.venv/bin/python tests/run_tests.py                               # unit tests (per-file OpenMP-safe runner)
.venv/bin/python -m src.training.make_tables                      # Tables R1-R3 -> results/tables/
.venv/bin/python -m src.training.make_figures                     # figures -> results/figures/
.venv/bin/python -m src.training.analysis                         # bootstrap + onset -> results/analysis/
.venv/bin/python -m src.training.conformal                        # baseline prediction intervals -> results/uncertainty/
.venv/bin/python -m src.training.conformal_adaptive               # regime-conditioned & finite-grid ACI conformal
.venv/bin/python -m src.routing.replay_eval                       # E9 routing replay -> results/routing/
.venv/bin/python -m src.routing.arterial_eval                     # E9b: routing with arterials -> results/routing/E9b_*
.venv/bin/python -m src.routing.risk_aware_eval                   # risk-aware conformal routing replay (matched-budget)
.venv/bin/python -m src.routing.eta_eval                          # ETA accuracy of E9 strategies -> results/routing/eta_eval.md
.venv/bin/python -m src.nlp.ner_agreement <export A> <export B>   # annotator agreement
.venv/bin/python -m src.nlp.ner_build_gold                        # gold set + template-disjoint split
.venv/bin/python -m src.nlp.ner_train --split template --curve    # NER rules / statistical / hybrid
.venv/bin/python -m src.training.severity_transformer --help      # leak-free severity fine-tuning (DeBERTa-v3-small / DistilBERT)
.venv/bin/python -m src.nlp.severity_eval                         # severity evaluation -> results/severity/
.venv/bin/python -m src.nlp.nlq_eval                              # E8: score query box on team-written test set
.venv/bin/python -m src.training.incident_timing                  # report vs speed drop, clearance -> results/incident/timing.md
.venv/bin/python -m src.training.incident_vs_congestion           # incident or congestion classifier -> results/incident/
.venv/bin/python -m src.training.run_experiment experiments/P2_modern_metr_la.yaml --stage all
.venv/bin/python -m src.training.run_experiment experiments/P2B_fusion_pems_bay_full.yaml --stage all
.venv/bin/python -m uvicorn src.api.main:app --port 8000          # backend; API docs at http://127.0.0.1:8000/docs
cd frontend && npx vite --port 5173                               # dashboard at http://localhost:5173 (backend must run)
```

### Dashboard with Docker

```text
docker compose up --build -d     # then open http://localhost:8080  (Bay Area and Los Angeles views)
docker compose down
```

The images hold only code and libraries. `datasets/processed`, `results/` and `models/ner` are mounted read-only from this folder, while decompressed forecast arrays are cached in a named Docker volume (`api_cache`). The first start takes 1–3 minutes while the API decompresses the forecast files. If processed data is absent on a fresh clone, the API starts in degraded mode (`/api/health` returns `"status": "degraded"`).

## License

- **Source code** is licensed under the **MIT License** — see [`LICENSE`](LICENSE).
- **Third-party data & derived artifacts** (such as US Accidents–derived NER/severity outputs) remain under their original licenses (**CC BY-NC-SA 4.0** for US Accidents, **CC BY 4.0** for Open-Meteo, **ODbL 1.0** for OpenStreetMap). Do not bake US Accidents–derived data into a published Docker image. See [`docs/DATA_LICENSES.md`](docs/DATA_LICENSES.md).
