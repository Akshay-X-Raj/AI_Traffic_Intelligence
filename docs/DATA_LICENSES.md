# What the project may do with its data and models (licensing note, 27 Nov 2026)

This note covers how the licences apply to project work: sharing, publishing, the demo and a possible live system.
The licences themselves are recorded in `datasets/metadata/dataset_sources.csv` and in Section 11 of the dataset
report. This is a student summary, not legal advice. Check the licence texts linked there before any public or
commercial use.

## 1. Licences and what they mean for us

| Source | Licence | What it means for the project |
|---|---|---|
| **US Accidents** (Moosavi et al.) | **CC BY-NC-SA 4.0** | Non-commercial only. Credit the source (cite both papers). Share-alike applies to anything built from it. |
| METR-LA, PeMS-BAY speeds (DCRNN release; data from LA Metro and Caltrans PeMS) | No licence stated for the data files. The DCRNN code is MIT. | Cite DCRNN (and Caltrans PeMS). Don't redistribute the raw `.h5` files; point to the DCRNN download instead. |
| Open-Meteo historical weather | CC BY 4.0 | Attribution: "Weather data by Open-Meteo.com". |
| OpenStreetMap (freeway graph, map tiles) | ODbL 1.0 | Attribution: "© OpenStreetMap contributors". A public derived database must also be ODbL. |
| DistilBERT / BERT base weights (Hugging Face) | Apache 2.0 | Free to use, including fine-tuned versions. Keep the licence notice. |
| DeBERTa-v3-small base weights (Hugging Face, `microsoft/deberta-v3-small`) | MIT | Free to use, including fine-tuned versions. Keep the licence notice. |
| Chronos-Bolt base weights (Hugging Face, `amazon/chronos-bolt-small`) | Apache 2.0 | Free to use for zero-shot inference. Keep the licence notice. |
| spaCy, PyTorch, scikit-learn, FastAPI, React, Leaflet | MIT / BSD / Apache 2.0 | No restriction for this project. |

## 2. Project files covered by CC BY-NC-SA 4.0

These were built from US Accidents, so they are **non-commercial and share-alike**:
- **Mapped incidents:** `datasets/processed/incidents_bay_2017/` (incident tables, sensor mapping, incident channels, `severity_probs_distilbert.npz`, `severity_probs_deberta.npz`, `severity_probs_deberta_calibrated.npz`).
- **NER data and model:** the NER annotations (`datasets/annotations/`) and the trained spaCy NER model.
- **Severity models:** the severity classifiers (TF-IDF baseline, DistilBERT/BERT/DeBERTa-v3-small fine-tunes) and their predictions.
- **Incident-aware STGCN:** the E4/E5 checkpoints `models/pems_bay/*inc_*`, because they were trained on incident channels.
- **Incident results:** results built on the above (`results/incident/`, `results/severity/`, `results/ner/`).

Plain STGCN, the RNNs and the baselines (trained on speeds only) are **not** covered by this licence.

## 3. What this means in practice

- **College submission, report, viva and paper:** fine. That is non-commercial research. Cite US Accidents (both papers), DCRNN, Open-Meteo and OpenStreetMap as in the dataset report.
- **Kaggle:** keep every uploaded dataset **Private**. Every package contains processed data, and some contain US Accidents–derived files.
- **Publishing the code (e.g. GitHub):** source code is published under the MIT License (see root `LICENSE`). Bulk processed datasets and trained checkpoints remain excluded (`.gitignore` excludes `datasets/*` except `metadata/` and `annotations/`, plus `/models/`). Small US Accidents–derived annotation pools and summary results tracked in the repository (`datasets/annotations/`, `results/incident/`, `results/severity/`, `results/ner/`) remain under **CC BY-NC-SA 4.0** with attribution.
- **Demo / dashboard:**
  - The map shows "© OpenStreetMap contributors" (`frontend/src/App.jsx`). Keep it.
  - The public tile server (`tile.openstreetmap.org`) is fine for a class demo. Its usage policy does not allow heavy or production traffic.
  - If weather is shown, credit Open-Meteo.
- **A live or commercial system:**
  - Neither US Accidents nor anything trained on it may be used. That covers the severity model, the NER model and the incident channels.
  - A commercial version would need its own incident feed (e.g. Caltrans CHP incidents or a licensed provider). The NLP models would need retraining on that data.
  - Live speeds would come from Caltrans PeMS under its own terms of use (account required).
  - Map tiles would come from a provider whose terms allow production use.
