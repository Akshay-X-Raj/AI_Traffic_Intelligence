# Dataset package — AI-Powered Urban Traffic Intelligence & Adaptive Route Planning

Data-collection stage, executed 17 November 2026 on Windows 11 (Python 3.14.6, Anaconda base + project venv).
Every number below was computed from the downloaded files by the scripts in `scripts/`; nothing is estimated.
Methodology follows the project blueprint (Sections 9, 10.1, 12 and 13).

## 1. What is here

| Folder | Contents | Status |
|---|---|---|
| `raw/metr_la/` | `metr-la.h5`, `graph_sensor_ids.txt`, `graph_sensor_locations.csv`, `distances_la_2012.csv`, `adj_mx.pkl` | Downloaded, verified |
| `raw/pems_bay/` | `pems-bay.h5`, `graph_sensor_locations_bay.csv`, `distances_bay_2017.csv`, `adj_mx_bay.pkl` | Downloaded, verified |
| `raw/us_accidents/` | `US_Accidents_March23.csv` (3,058,183,727 bytes; Kaggle version 13) | Downloaded, verified |
| `raw/weather/` | 7 Open-Meteo archive API responses (JSON, one per 50 sensors) | Downloaded |
| `raw/road_network/` | `bay_freeway_osm.graphml` + `osm_cache/` (Overpass response) | Downloaded |
| `processed/metr_la/`, `processed/pems_bay/` | speed, mask, timestamps, time features, adjacency, splits, scaler | Processed |
| `processed/us_accidents_ca/` | `ca_accidents.parquet` — all 1,741,433 California records, all 46 columns | Processed |
| `processed/incidents_bay_2017/` | `incidents_bay_2017.parquet`, `incident_sensor_mapping.parquet`, `incident_mapping_report.csv`, time bins, sparse 9-channel features | Processed |
| `processed/weather/` | grid cells, sensor→cell map, hourly series, `weather_5min.npy` (T, N, 3) | Processed |
| `processed/graph/` | `bay_freeway.graphml`, nodes, edges, sensor snapping, metadata | Processed |
| `annotations/severity/` | `severity_dataset.parquet` (labels from the original Severity column + 3 split schemes), `label_mapping.json` | Prepared |
| `annotations/ner/` | `ner_to_annotate.jsonl` — 1,200 descriptions with **empty** label lists | **Pending manual annotation** |
| `metadata/` | sources, schema, compatibility report, download manifest (SHA-256), verification report, this file | Generated |

Raw files are never modified. Re-create everything with:

```
python -m venv --system-site-packages .venv      # on top of Anaconda (see requirements-datasets.txt)
.venv\Scripts\pip install -r requirements-datasets.txt
.venv\Scripts\python scripts\download_datasets.py
.venv\Scripts\python scripts\preprocess_metr_la.py
.venv\Scripts\python scripts\preprocess_pems_bay.py
.venv\Scripts\python scripts\build_road_graph.py
.venv\Scripts\python scripts\collect_weather.py
.venv\Scripts\python scripts\preprocess_accidents.py
.venv\Scripts\python scripts\map_incidents_to_sensors.py
.venv\Scripts\python scripts\verify_datasets.py
```

Order matters: accidents need the PeMS-BAY sensors and period; mapping needs the road graph.

## 2. Key verified facts

| Item | METR-LA | PeMS-BAY |
|---|---|---|
| Sensors | 207 | 325 |
| Steps | 34,272 | 52,116 |
| First / last timestamp | 2012-03-01 00:00 / **2012-06-27 23:55** | 2017-01-01 00:00 / 2017-06-30 23:55 |
| Interval | 5 min, no gaps | 5 min, one gap: 2017-03-12 02:00–02:55 missing (12 steps, DST start) |
| Missing (zero) readings | 8.109 % (2,148 steps with all sensors zero) | 0.003 % |
| Sensor order h5 = adjacency = locations | yes | yes |
| Adjacency | 207×207, 1,722 non-zero, directed | 325×325, 2,694 non-zero, directed |
| Windows train / val / test | 23,974 / 3,425 / 6,850 | 36,465 / 5,209 / 10,419 |
| Scaler (observed training speeds) | mean 58.585, std 12.822 mph | mean 62.738, std 9.434 mph |

* The METR-LA file ends on 27 June 2012, not 30 June as the DCRNN paper text says. Its index runs straight through 2012-03-11 02:00 (no DST gap), so its time convention cannot be confirmed from the file.
* PeMS-BAY timestamps are naive **local Pacific wall-clock** time: the DST hour is absent. 23 training windows straddle that gap; they are kept (DCRNN protocol) and flagged in `crosses_gap.npy`.
* pandas ≥ 3 cannot read the 2018-era HDF5 files with `read_hdf`; `scripts/common.py::read_dcrnn_h5` reads the fixed layout with h5py and is verified to reproduce the stored values exactly.

### US Accidents (`US_Accidents_March23.csv`)
7,728,394 rows × 46 columns; Start_Time from 2016-01-14 20:18:33 to 2023-03-31 23:30:00; 0 duplicate IDs; 102,338 rows identical apart from ID; 5 missing descriptions. Severity (all US): 1 = 67,366; 2 = 6,156,981; 3 = 1,299,337; 4 = 204,710. Severity measures **traffic impact**, not injury. The file has no "None" class, no entity annotations, no lanes or closure fields and no duration field. `End_Lat`/`End_Lng` are missing in 44.03 % of rows.

## 3. Compatibility (the critical result)

| Stage | Records |
|---|---|
| All records | 7,728,394 |
| California | 1,741,433 |
| California, inside the PeMS-BAY period [2017-01-01 00:00, 2017-07-01 00:00) | 82,241 |
| … inside sensor bounding box + 2 km | 3,497 (3 exact duplicates flagged → 3,494 unique) |
| … ≥ 1 sensor within 0.5 / 1 / 2 km | 2,864 / 3,102 / 3,336 |
| … same freeway within 0.5 / 1 / 2 km | 2,161 / 2,305 / 2,418 |
| **Mapped (1 km, same freeway, direction not opposite)** | **2,175 (62.2 % of unique Bay incidents)** — train 1,651, val 220, test 304 |

* **METR-LA has no temporal overlap** with US Accidents (2012 vs 2016+). No incident is attached to METR-LA and nothing is time-shifted.
* All 3,497 Bay records have `Timezone = US/Pacific`; none starts in the nonexistent DST hour; every start bin equals `floor(Start_Time, 5 min)` exactly.
* The 2 km margin equals the largest matching radius, so no record that could be within 2 km of a sensor is cut by the box.
* Empirical check: at mapped sensors, speed relative to the same time-of-week training median goes from −1.10 mph (−2 h) to −1.81 mph (+20 min, the minimum) and back to −1.00 mph (+2 h); at random times on the same sensors it stays at about −0.4 to −0.6 mph. The timing therefore lines up, but the average effect is small (≈ 0.7–0.8 mph).
* Mapped incidents are active in only 0.234 % of (step, node) cells with D_default = 30 min (median recorded duration of training-period incidents, 29.8 min).

## 4. Derived files you will use next

* **Traffic windows** — `scripts/traffic_common.py`: `load_processed(name)`, `load_window(z, t, extra)` → X (12, N, C), Y (12, N) in mph, M (12, N). 15 min = `Y[2]`, 30 min = `Y[5]`. Windows are not materialised to save disk.
* **Weather** — `processed/weather/weather_5min.npy` float32 (52116, 325, 3) = [precipitation mm/h, temperature °C, wind m/s]; step t uses the record stamped floor_hour(t) (last completed hour). Scaler: `weather_scaler.json` (training rows only). 6 grid cells cover the 325 sensors; 11,304 steps (21.7 %) have precipitation > 0 somewhere.
* **Incident tensor** — `incident_features_sparse.parquet` rows (t_idx, node_idx, 9 channels). Channels 1, 7, 8, 9 (`incident_active`, `elapsed`, `proximity`, `n_active`) are filled; channels 2–6 (`severity`, `type_accident`, `type_other`, `lanes_blocked`, `road_closed`) are **NaN until the NER/BERT models exist**. See `incident_tensor_metadata.json`.
* **Severity data** — 1,741,430 CA records with a non-empty description; label mapping **A** chosen (Low = 1–2, Medium = 3, High = 4) by the blueprint rule; splits `split_random`, `split_template` (template-disjoint), `split_time`; 13,150 records in the PeMS-BAY test period are `holdout`.
* **NER pool** — 1,200 descriptions from 1,200 distinct templates. Keyword counts over 807,103 unique pool descriptions: lane 204,187; closed 26,101; blocked 249,094; slow traffic 36,225; duration-like 733; severity words 1,118 → DURATION and SEVERITY will be under-supported.

## 5. Limitations

1. Sensor road identity comes from the snapped OSM edge (median snap distance 2.5 m, max 16 m), but 310 of 325 sensors have the opposite carriageway within 30 m, so carriageway (direction) assignment must be hand-checked. Sensor direction is derived from the one-way edge bearing; 45 sensors are "uncertain" and 10 have no route key.
2. Weather is ERA5-family reanalysis on ~km-scale cells, not station observations; neighbouring sensors share identical series. No visibility.
3. US Accidents start times are report times and may lag the real event; incidents near freeways can be on parallel surface streets (771 records rejected as "road not a sensor freeway").
4. The "None" severity class and all NER labels do not exist yet and must be created by the team (None = synthetic, labelled as such).

## 6. Licences and citation

| Dataset | Licence / terms | Cite |
|---|---|---|
| METR-LA, PeMS-BAY (DCRNN release) | No licence stated for the data files; DCRNN repository MIT; PeMS-BAY originates from Caltrans PeMS | Li et al., ICLR 2018 |
| US Accidents | CC BY-NC-SA 4.0 — non-commercial; derivatives under the same licence | Moosavi et al., arXiv:1906.05409; arXiv:1909.09638 |
| Open-Meteo | CC BY 4.0 — "Weather data by Open-Meteo.com" | Open-Meteo; ERA5 (Copernicus) |
| OpenStreetMap | ODbL 1.0 — "© OpenStreetMap contributors" | OSM; Boeing, OSMnx |
