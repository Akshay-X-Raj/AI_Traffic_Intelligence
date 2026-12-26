# Severity classifier results (3 real classes, template-disjoint test subset)

Test: 50,000 records (natural mix: Low 84.1%, Medium 15.0%, High 0.9%). Masked test: the same records with closure words replaced by [MASK] (1,167 records changed). Leak-free subset check: 0 of 3,497 PeMS-BAY 2017 incidents in train/val; `test_no_bay` excludes the 84 Bay incidents present in the legacy test split.

Bay 2017 mapped subset (`bay_incidents`): 2,175 of 3,497 total Bay 2017 incidents (supports: Low=1,508, Medium=664, High=3). Because High has only n=3 overall (test split n=304: Low=217, Medium=87, High=0), both 3-class macro-F1 and weighted-F1 / present-class macro-F1 are reported below.

| Model | Macro-F1 | Accuracy | F1 Low | F1 Medium | F1 High | Macro-F1 masked | Macro-F1 (`test_no_bay`) | Bay 2017 3-cls F1 | Bay 2017 w-F1 | Bay test 2-cls F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LR | 0.7765 | 0.9369 | 0.963 | 0.845 | 0.522 | 0.7158 | 0.7765 | 0.7717 | 0.9195 | 0.9399 |
| Majority (Low) | 0.3045 | 0.8407 | 0.913 | 0.000 | 0.000 | 0.3045 | 0.3045 | 0.2730 | 0.5678 | 0.4165 |
| bert_s0 | 0.8524 | 0.9542 | 0.973 | 0.872 | 0.713 | 0.7568 | 0.8524 | — | — | — |
| bert_s1 | 0.8534 | 0.9525 | 0.972 | 0.868 | 0.721 | 0.7611 | 0.8534 | — | — | — |
| bert_s2 | 0.8514 | 0.9526 | 0.972 | 0.868 | 0.714 | 0.7548 | 0.8514 | — | — | — |
| deberta_v3_small_s0 | 0.8508 | 0.9519 | 0.972 | 0.866 | 0.715 | 0.7566 | 0.8508 | 0.9597 | 0.9488 | 0.9595 |
| deberta_v3_small_s1 | 0.8499 | 0.9521 | 0.972 | 0.867 | 0.711 | 0.7580 | 0.8498 | 0.9594 | 0.9484 | 0.9595 |
| deberta_v3_small_s2 | 0.8497 | 0.9505 | 0.971 | 0.863 | 0.716 | 0.7571 | 0.8497 | 0.9604 | 0.9498 | 0.9673 |
| deberta_v3_small_s3 | 0.8506 | 0.9518 | 0.972 | 0.866 | 0.714 | 0.7691 | 0.8506 | 0.9611 | 0.9507 | 0.9673 |
| deberta_v3_small_s4 | 0.8529 | 0.9521 | 0.972 | 0.867 | 0.720 | 0.7615 | 0.8529 | 0.9608 | 0.9502 | 0.9673 |
| deberta_v3_small_s5 | 0.8498 | 0.9507 | 0.971 | 0.863 | 0.715 | 0.7555 | 0.8497 | 0.9533 | 0.9404 | 0.9403 |
| deberta_v3_small_s6 | 0.8538 | 0.9551 | 0.974 | 0.874 | 0.714 | 0.7704 | 0.8538 | 0.9663 | 0.9576 | 0.9543 |
| deberta_v3_small_s7 | 0.8510 | 0.9516 | 0.971 | 0.865 | 0.716 | 0.7620 | 0.8510 | 0.9594 | 0.9484 | 0.9673 |
| deberta_v3_small_s8 | 0.8522 | 0.9524 | 0.972 | 0.868 | 0.717 | 0.7651 | 0.8522 | 0.9618 | 0.9516 | 0.9673 |
| deberta_v3_small_s9 | 0.8515 | 0.9516 | 0.971 | 0.865 | 0.718 | 0.7621 | 0.8515 | 0.9570 | 0.9453 | 0.9634 |
| distilbert_clean_s0 | 0.8495 | 0.9514 | 0.971 | 0.865 | 0.712 | 0.7549 | 0.8495 | 0.9576 | 0.9461 | 0.9595 |
| distilbert_s0 | 0.8516 | 0.9530 | 0.972 | 0.869 | 0.713 | 0.7542 | 0.8516 | — | — | — |
| distilbert_s0_runC | 0.8516 | 0.9530 | 0.972 | 0.869 | 0.713 | 0.7542 | 0.8516 | 0.9590 | 0.9479 | 0.9592 |

**bert** (mean ± std over 3 seeds): macro-F1 **0.8524 ± 0.0010**; with closure words masked 0.7576 ± 0.0032.
**deberta_v3_small** (mean ± std over 10 seeds): macro-F1 **0.8512 ± 0.0014**; with closure words masked 0.7617 ± 0.0052.

## Probability calibration (validation-fitted temperature + class bias)

| Split / variant | ECE (10-bin) | Brier | NLL | Macro-F1 | Weighted-F1 | High Recall | High F1 | Mean expected severity |
|---|---|---|---|---|---|---|---|---|
| DeBERTa ensemble — Bay 2017 (raw) | 0.0681 | 0.1063 | 0.2174 | 0.9607 | 0.9502 | 1.0000 | 1.0000 | 0.4636 |
| DeBERTa ensemble — Bay 2017 (calibrated, T=1.2061) | 0.0367 | 0.0931 | 0.1904 | 0.9640 | 0.9548 | 1.0000 | 1.0000 | 0.4252 |
| DeBERTa ensemble — test (raw) | 0.0405 | 0.0875 | 0.1782 | 0.8513 | 0.9535 | 0.8681 | 0.7156 | — |
| DeBERTa ensemble — test (calibrated) | 0.0021 | 0.0625 | 0.1182 | 0.8263 | 0.9595 | 0.4703 | 0.6185 | — |

> **Calibration trade-off note:** Validation-fitted vector calibration corrects class-weighted training logits back toward natural imbalanced priors, improving probability calibration and weighted-F1 while reducing argmax `High`-class recall on the test split. Use calibrated probabilities for continuous expected-severity estimation (`severity_probs_deberta_calibrated.npz`) and raw class-weighted logits when maximizing argmax macro-F1. On Bay 2017 (`bay_incidents`), `High` has only n=3 records, contributing one third of 3-class macro-F1.
