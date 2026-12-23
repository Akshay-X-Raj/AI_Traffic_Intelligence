# X1 / X2: stronger RNN baselines and day-of-week input (review points 1–2)

Trained on Kaggle T4 (rounds 1–3, 27–30 Nov 2026), merged with `kaggle/merge_results.py --check-val`: every test MAE
recomputed from its stored prediction file and every validation MAE recomputed from `best.pt` matched the recorded value.
Test split used once per final run. Sources: `results/forecasting_results.csv`, `results/tables/`, `results/analysis/`
(`bootstrap_ci.csv`, `subset_mae.csv`, `onset.csv`), selections in `results/selection/X1_rnn_wide_<ds>.json`.

## X1: wider RNN grid with a per-sensor embedding

Grid (validation, seed 0): lr {0.002, 0.001} × hidden {64, 128, 256} × sensor embedding {none, 16-d}; batch 32 and
dropout 0 kept at their earlier selected values. Selected: METR-LA GRU and LSTM lr 0.002 / hidden 128 / emb 16;
PeMS-BAY GRU and LSTM lr 0.001 / hidden 256 / emb 16. Then 10 seeds each.

What made the difference was the **sensor embedding**, not width: on validation it lowers the RNN MAE by about 8 %
(METR-LA, 3.29 → 3.03) and 15 % (PeMS-BAY, 1.96 → 1.66); width alone changes it by 1–2 %. The original shared RNN had
no way to tell sensors apart.

Test MAE (mph), mean of 10 seeds (seed s.d. ≤ 0.018):

| Model | METR-LA 15 / 30 / 60 min | PeMS-BAY 15 / 30 / 60 min |
|---|---|---|
| LSTM (shared), original | 3.020 / 3.636 / 4.509 | 1.401 / 1.849 / 2.382 |
| GRU (shared), original | 3.029 / 3.651 / 4.539 | 1.403 / 1.854 / 2.393 |
| LSTM (shared, wide grid) | 2.873 / 3.315 / 3.813 | 1.352 / 1.714 / 2.040 |
| GRU (shared, wide grid) | 2.882 / 3.322 / 3.828 | 1.351 / 1.711 / 2.041 |
| **STGCN** | **2.749 / 3.138 / 3.579** | **1.327 / 1.648 / 1.925** |

STGCN improvement over the wide-grid RNNs, % (day-block bootstrap 95 % interval; STGCN better in 100 % of the 2,000
resamples in every cell):

| | 15 min | 30 min | 60 min |
|---|---|---|---|
| METR-LA vs LSTM / GRU | 4.3 (3.9–4.8) / 4.6 (4.2–5.1) | 5.3 (4.7–6.1) / 5.6 (4.9–6.3) | 6.1 (5.3–7.1) / 6.5 (5.6–7.5) |
| PeMS-BAY vs LSTM / GRU | 1.8 (1.5–2.2) / 1.8 (1.4–2.2) | 3.8 (3.2–4.4) / 3.7 (3.1–4.3) | 5.6 (4.6–6.8) / 5.7 (4.6–6.7) |

For comparison, against the original RNNs: 9.0 / 13.7 / 20.6 % (METR-LA) and 5.3 / 10.8 / 19.2 % (PeMS-BAY).

By subset (STGCN vs wide-grid LSTM, %, 15 / 30 / 60 min; `subset_mae.md`): congested 9.5 / 11.4 / 12.6 (METR-LA) and
6.0 / 8.8 / 10.0 (PeMS-BAY); weekday peak 5.6 / 6.8 / 8.6 and 3.2 / 5.0 / 6.3; off-peak 3.8 / 4.7 / 5.0 and 1.2 / 3.2 / 5.3.
**The remaining STGCN lead is concentrated in congestion and grows with horizon.**

Congestion-onset recall at 15 min (`onset.csv`): STGCN 0.25 / 0.37 (METR-LA / PeMS-BAY), wide-grid LSTM 0.20 / 0.32,
original LSTM 0.13 / 0.19, at similar precision (0.76–0.83). The earlier "about twice as many onsets" claim holds only
against the original RNNs; against the wide-grid RNNs STGCN catches about 15–30 % more.

Note (E3 ablation, 3 seeds): STGCN with an identity adjacency (no graph) on METR-LA scores 2.824 / 3.213 / 3.625, still
better than the wide-grid RNNs. Part of STGCN's lead therefore comes from its temporal-convolution design, and part
(about 2.4–2.7 %) from the graph.

## X2: day-of-week input to STGCN (3 seeds, seed-matched against plain STGCN seeds 0–2)

| Dataset | 15 min | 30 min | 60 min |
|---|---|---|---|
| METR-LA | −0.22 % | −1.04 % | **−2.62 %** (−2.2, −2.9, −2.7 per seed) |
| PeMS-BAY | +0.28 % | +0.01 % | −0.48 % |

Day of week helps METR-LA at long horizons, consistently over the three seeds, and does nothing on PeMS-BAY. It is
reported as an ablation; the main STGCN stays the blueprint configuration (selected and tested before X2).

## What this changes in the report (H1)

H1 expected a 15–25 % MAE gain of STGCN over the baselines. Proposed wording:

> STGCN is the best model on both datasets at every horizon. Against classical baselines (HA, persistence, ARIMA, ridge)
> its gain is 11.6–49.6 % (lowest: ridge at 60 min on METR-LA), in line with or above H1. Against recurrent baselines the gain depends on how strong the baseline is:
> 5–21 % against a shared LSTM/GRU without sensor identity, but only 1.8–6.5 % once the RNN is given a per-sensor
> embedding and a wider tuning grid. The gain is statistically clear (95 % day-block intervals exclude zero everywhere),
> is about twice as large in congested periods (6–13 %), and grows with the horizon. H1 is therefore supported against
> classical baselines and only partly supported against tuned recurrent baselines.

Deviation to record: the X1 and X2 runs were trained on Kaggle T4 GPUs (as were PeMS-BAY seeds 3–9 and E4–E6); their
seed-0 test evaluations of the selected X1 points were run on the laptop CPU from the Kaggle-trained checkpoints.
