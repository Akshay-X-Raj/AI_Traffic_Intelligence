# Severity baselines (3 real classes, mapping A)

| Split | Test rows | Test text also in train | Majority macro-F1 | Source-only macro-F1 | TF-IDF + LR macro-F1 | TF-IDF + LR accuracy | F1 Low / Medium / High |
|---|---|---|---|---|---|---|---|
| random | 345,061 | 61.3% | 0.304 | 0.304 | **0.766** | 0.942 | 0.967 / 0.865 / 0.468 |
| template | 345,011 | 0.0% | 0.304 | 0.304 | **0.755** | 0.937 | 0.963 / 0.858 / 0.445 |
| time | 345,656 | 32.0% | 0.328 | 0.328 | **0.816** | 0.982 | 0.991 / 0.809 / 0.647 |
