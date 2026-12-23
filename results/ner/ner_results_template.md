# NER results — template split

Test records: 94; out-of-template records: 0. Exact-match entity scores on gold character spans. Under-supported labels (< 50 gold entities): DURATION.

| Pipeline | Set | P | R | F1 | F1 ROAD | F1 LOC | F1 INCIDENT | F1 SEVERITY | F1 DURATION | F1 LANES |
|---|---|---|---|---|---|---|---|---|---|---|
| rules only | test | 0.985 | 0.957 | 0.971 | 1.000 (97) | 0.979 (144) | 0.939 (101) | 0.970 (17) | — (0) | 0.959 (62) |
| statistical | test | 0.883 | 0.881 | 0.882 | 0.899 (97) | 0.828 (144) | 0.922 (101) | 0.938 (17) | — (0) | 0.906 (62) |
| rules + statistical | test | 0.916 | 0.929 | 0.922 | 0.975 (97) | 0.883 (144) | 0.925 (101) | 0.970 (17) | — (0) | 0.913 (62) |

Learning curve (statistical, test F1): 10% 0.739, 25% 0.836, 50% 0.875, 75% 0.867, 100% 0.882
