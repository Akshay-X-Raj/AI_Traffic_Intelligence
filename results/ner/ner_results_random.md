# NER results — random split

Test records: 93; out-of-template records: 0. Exact-match entity scores on gold character spans. Under-supported labels (< 50 gold entities): DURATION.

| Pipeline | Set | P | R | F1 | F1 ROAD | F1 LOC | F1 INCIDENT | F1 SEVERITY | F1 DURATION | F1 LANES |
|---|---|---|---|---|---|---|---|---|---|---|
| rules only | test | 0.990 | 0.973 | 0.981 | 0.995 (95) | 0.993 (144) | 0.957 (96) | 1.000 (13) | — (0) | 0.963 (55) |
| statistical | test | 0.887 | 0.893 | 0.890 | 0.936 (95) | 0.793 (144) | 0.957 (96) | 0.963 (13) | — (0) | 0.937 (55) |
| rules + statistical | test | 0.941 | 0.943 | 0.942 | 0.990 (95) | 0.900 (144) | 0.952 (96) | 0.963 (13) | — (0) | 0.946 (55) |
