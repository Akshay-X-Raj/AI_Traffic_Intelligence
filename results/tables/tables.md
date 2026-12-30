### Table R1 — METR-LA (project results, test split)

All metric columns are means over seeds; ± is the standard deviation over seeds (neural models only). Compare Phase 2A `speed+tod+dow` models against `STGCN + day of week` (same 9 input channels; 3 seeds) as well as 2-channel `STGCN` (`speed+tod`, 10 seeds).

| Model                    | Inputs                 | Horizon   | MAE           | RMSE          | MAPE (%)     | R²            |   Seeds |
|:-------------------------|:-----------------------|:----------|:--------------|:--------------|:-------------|:--------------|--------:|
| HA                       | tow                    | 15min     | 4.187         | 7.852         | 13.03        | 0.669         |       1 |
| HA                       | tow                    | 30min     | 4.187         | 7.852         | 13.03        | 0.669         |       1 |
| HA                       | tow                    | 60min     | 4.187         | 7.852         | 13.03        | 0.669         |       1 |
| Persistence              | speed                  | 15min     | 3.498         | 6.416         | 8.61         | 0.779         |       1 |
| Persistence              | speed                  | 30min     | 4.205         | 8.049         | 10.85        | 0.652         |       1 |
| Persistence              | speed                  | 60min     | 5.378         | 10.340        | 14.52        | 0.425         |       1 |
| ARIMA(6,1,2)             | speed                  | 15min     | 3.288         | 6.018         | 8.66         | 0.805         |       1 |
| ARIMA(6,1,2)             | speed                  | 30min     | 4.056         | 7.544         | 11.34        | 0.694         |       1 |
| ARIMA(6,1,2)             | speed                  | 60min     | 5.274         | 9.593         | 15.49        | 0.505         |       1 |
| ARIMA(3,0,1)             | speed                  | 15min     | 3.301         | 5.953         | 8.91         | 0.810         |       1 |
| ARIMA(3,0,1)             | speed                  | 30min     | 4.091         | 7.394         | 11.86        | 0.706         |       1 |
| ARIMA(3,0,1)             | speed                  | 60min     | 5.305         | 9.200         | 16.31        | 0.545         |       1 |
| Ridge (12 lags + HA)     | speed+tow              | 15min     | 3.185         | 5.674         | 8.80         | 0.827         |       1 |
| Ridge (12 lags + HA)     | speed+tow              | 30min     | 3.652         | 6.618         | 10.66        | 0.765         |       1 |
| Ridge (12 lags + HA)     | speed+tow              | 60min     | 4.047         | 7.376         | 12.29        | 0.708         |       1 |
| LSTM (shared)            | speed+tod              | 15min     | 3.020 ± 0.003 | 5.941 ± 0.003 | 8.07 ± 0.01  | 0.810 ± 0.000 |      10 |
| LSTM (shared)            | speed+tod              | 30min     | 3.636 ± 0.005 | 7.322 ± 0.005 | 10.43 ± 0.01 | 0.712 ± 0.000 |      10 |
| LSTM (shared)            | speed+tod              | 60min     | 4.509 ± 0.010 | 8.995 ± 0.008 | 13.93 ± 0.02 | 0.565 ± 0.001 |      10 |
| GRU (shared)             | speed+tod              | 15min     | 3.029 ± 0.001 | 5.947 ± 0.003 | 8.09 ± 0.01  | 0.810 ± 0.000 |      10 |
| GRU (shared)             | speed+tod              | 30min     | 3.651 ± 0.002 | 7.333 ± 0.005 | 10.45 ± 0.02 | 0.711 ± 0.000 |      10 |
| GRU (shared)             | speed+tod              | 60min     | 4.539 ± 0.006 | 9.024 ± 0.008 | 13.99 ± 0.03 | 0.562 ± 0.001 |      10 |
| LSTM (shared, wide grid) | speed+tod              | 15min     | 2.873 ± 0.004 | 5.707 ± 0.015 | 7.73 ± 0.04  | 0.825 ± 0.001 |      10 |
| LSTM (shared, wide grid) | speed+tod              | 30min     | 3.315 ± 0.007 | 6.908 ± 0.025 | 9.51 ± 0.07  | 0.744 ± 0.002 |      10 |
| LSTM (shared, wide grid) | speed+tod              | 60min     | 3.813 ± 0.015 | 8.088 ± 0.033 | 11.54 ± 0.07 | 0.648 ± 0.003 |      10 |
| GRU (shared, wide grid)  | speed+tod              | 15min     | 2.882 ± 0.004 | 5.689 ± 0.012 | 7.75 ± 0.04  | 0.826 ± 0.001 |      10 |
| GRU (shared, wide grid)  | speed+tod              | 30min     | 3.322 ± 0.004 | 6.885 ± 0.019 | 9.53 ± 0.05  | 0.745 ± 0.001 |      10 |
| GRU (shared, wide grid)  | speed+tod              | 60min     | 3.828 ± 0.007 | 8.084 ± 0.016 | 11.57 ± 0.10 | 0.649 ± 0.001 |      10 |
| STGCN                    | speed+tod              | 15min     | 2.749 ± 0.006 | 5.302 ± 0.013 | 7.21 ± 0.04  | 0.849 ± 0.001 |      10 |
| STGCN                    | speed+tod              | 30min     | 3.138 ± 0.009 | 6.377 ± 0.023 | 8.74 ± 0.06  | 0.781 ± 0.002 |      10 |
| STGCN                    | speed+tod              | 60min     | 3.579 ± 0.014 | 7.461 ± 0.035 | 10.49 ± 0.11 | 0.701 ± 0.003 |      10 |
| STGCN + day of week      | speed+tod+dow          | 15min     | 2.744 ± 0.009 | 5.312 ± 0.025 | 7.29 ± 0.05  | 0.848 ± 0.001 |       3 |
| STGCN + day of week      | speed+tod+dow          | 30min     | 3.105 ± 0.007 | 6.346 ± 0.021 | 8.82 ± 0.05  | 0.784 ± 0.001 |       3 |
| STGCN + day of week      | speed+tod+dow          | 60min     | 3.488 ± 0.010 | 7.307 ± 0.020 | 10.45 ± 0.13 | 0.713 ± 0.002 |       3 |
| STID                     | speed+tod+dow          | 15min     | 2.822 ± 0.008 | 5.571 ± 0.023 | 7.70 ± 0.06  | 0.833 ± 0.001 |      10 |
| STID                     | speed+tod+dow          | 30min     | 3.191 ± 0.011 | 6.599 ± 0.034 | 9.35 ± 0.09  | 0.766 ± 0.002 |      10 |
| STID                     | speed+tod+dow          | 60min     | 3.554 ± 0.014 | 7.517 ± 0.030 | 10.93 ± 0.14 | 0.696 ± 0.002 |      10 |
| Graph WaveNet            | speed+tod+dow          | 15min     | 2.706 ± 0.007 | 5.184 ± 0.016 | 7.03 ± 0.05  | 0.856 ± 0.001 |      10 |
| Graph WaveNet            | speed+tod+dow          | 30min     | 3.074 ± 0.012 | 6.194 ± 0.025 | 8.52 ± 0.08  | 0.794 ± 0.002 |      10 |
| Graph WaveNet            | speed+tod+dow          | 60min     | 3.490 ± 0.016 | 7.254 ± 0.033 | 10.16 ± 0.13 | 0.717 ± 0.003 |      10 |
| PatchSTG                 | speed+tod+dow          | 15min     | 2.739 ± 0.005 | 5.287 ± 0.011 | 7.22 ± 0.06  | 0.850 ± 0.001 |      10 |
| PatchSTG                 | speed+tod+dow          | 30min     | 3.083 ± 0.004 | 6.265 ± 0.014 | 8.64 ± 0.07  | 0.789 ± 0.001 |      10 |
| PatchSTG                 | speed+tod+dow          | 60min     | 3.438 ± 0.006 | 7.178 ± 0.013 | 10.05 ± 0.09 | 0.723 ± 0.001 |      10 |
| STAEformer               | speed+tod+dow          | 15min     | 2.687 ± 0.011 | 5.205 ± 0.033 | 6.96 ± 0.05  | 0.854 ± 0.002 |      10 |
| STAEformer               | speed+tod+dow          | 30min     | 3.019 ± 0.016 | 6.175 ± 0.050 | 8.29 ± 0.09  | 0.795 ± 0.003 |      10 |
| STAEformer               | speed+tod+dow          | 60min     | 3.391 ± 0.016 | 7.162 ± 0.059 | 9.77 ± 0.09  | 0.724 ± 0.005 |      10 |
| Chronos-Bolt (12w)       | speed (zero-shot, 1h)  | 15min     | 3.550         | 7.370         | 8.61         | 0.708         |       1 |
| Chronos-Bolt (12w)       | speed (zero-shot, 1h)  | 30min     | 4.707         | 9.743         | 11.80        | 0.490         |       1 |
| Chronos-Bolt (12w)       | speed (zero-shot, 1h)  | 60min     | 6.726         | 13.369        | 17.39        | 0.039         |       1 |
| Chronos-Bolt (288w)      | speed (zero-shot, 24h) | 15min     | 3.231         | 6.234         | 8.55         | 0.791         |       1 |
| Chronos-Bolt (288w)      | speed (zero-shot, 24h) | 30min     | 3.949         | 7.825         | 11.09        | 0.671         |       1 |
| Chronos-Bolt (288w)      | speed (zero-shot, 24h) | 60min     | 5.043         | 9.879         | 14.80        | 0.476         |       1 |

Published reference rows for METR-LA (not comparable row-by-row; different heads, losses and baselines):

| Model (published, lineage A)   | Horizon   |   MAE |   RMSE |   MAPE (%) |
|:-------------------------------|:----------|------:|-------:|-----------:|
| HA (DCRNN T1)                  | 15min     |  4.16 |   7.8  |      13    |
| HA (DCRNN T1)                  | 30min     |  4.16 |   7.8  |      13    |
| HA (DCRNN T1)                  | 60min     |  4.16 |   7.8  |      13    |
| ARIMA_Kal (DCRNN T1)           | 15min     |  3.99 |   8.21 |       9.6  |
| ARIMA_Kal (DCRNN T1)           | 30min     |  5.15 |  10.45 |      12.7  |
| ARIMA_Kal (DCRNN T1)           | 60min     |  6.9  |  13.23 |      17.4  |
| FC-LSTM (DCRNN T1)             | 15min     |  3.44 |   6.3  |       9.6  |
| FC-LSTM (DCRNN T1)             | 30min     |  3.77 |   7.23 |      10.9  |
| FC-LSTM (DCRNN T1)             | 60min     |  4.37 |   8.69 |      13.2  |
| STGCN (Graph WaveNet T2)       | 15min     |  2.88 |   5.74 |       7.62 |
| STGCN (Graph WaveNet T2)       | 30min     |  3.47 |   7.24 |       9.57 |
| STGCN (Graph WaveNet T2)       | 60min     |  4.59 |   9.4  |      12.7  |
| DCRNN (DCRNN T1)               | 15min     |  2.77 |   5.38 |       7.3  |
| DCRNN (DCRNN T1)               | 30min     |  3.15 |   6.45 |       8.8  |
| DCRNN (DCRNN T1)               | 60min     |  3.6  |   7.59 |      10.5  |
| DGCRN (DGCRN T3)               | 15min     |  2.62 |   5.01 |       6.63 |
| DGCRN (DGCRN T3)               | 30min     |  2.99 |   6.05 |       8.02 |
| DGCRN (DGCRN T3)               | 60min     |  3.44 |   7.19 |       9.73 |

### Table R2 — PeMS-BAY (project results, test split)

All metric columns are means over seeds; ± is the standard deviation over seeds (neural models only). Compare Phase 2A `speed+tod+dow` models against `STGCN + day of week` (same 9 input channels; 3 seeds) as well as 2-channel `STGCN` (`speed+tod`, 10 seeds).

| Model                    | Inputs        | Horizon   | MAE           | RMSE          | MAPE (%)    | R²            |   Seeds |
|:-------------------------|:--------------|:----------|:--------------|:--------------|:------------|:--------------|--------:|
| HA                       | tow           | 15min     | 2.632         | 5.230         | 6.18        | 0.706         |       1 |
| HA                       | tow           | 30min     | 2.631         | 5.229         | 6.18        | 0.706         |       1 |
| HA                       | tow           | 60min     | 2.630         | 5.226         | 6.17        | 0.706         |       1 |
| Persistence              | speed         | 15min     | 1.593         | 3.391         | 3.24        | 0.876         |       1 |
| Persistence              | speed         | 30min     | 2.175         | 4.957         | 4.65        | 0.736         |       1 |
| Persistence              | speed         | 60min     | 3.044         | 6.994         | 6.83        | 0.474         |       1 |
| ARIMA(6,1,2)             | speed         | 15min     | 1.629         | 3.291         | 3.30        | 0.884         |       1 |
| ARIMA(6,1,2)             | speed         | 30min     | 2.220         | 4.830         | 4.78        | 0.749         |       1 |
| ARIMA(6,1,2)             | speed         | 60min     | 3.094         | 6.800         | 7.01        | 0.503         |       1 |
| ARIMA(3,0,1)             | speed         | 15min     | 1.635         | 3.237         | 3.41        | 0.887         |       1 |
| ARIMA(3,0,1)             | speed         | 30min     | 2.264         | 4.674         | 5.10        | 0.765         |       1 |
| ARIMA(3,0,1)             | speed         | 60min     | 3.197         | 6.346         | 7.72        | 0.567         |       1 |
| Ridge (12 lags + HA)     | speed+tow     | 15min     | 1.592         | 3.082         | 3.38        | 0.898         |       1 |
| Ridge (12 lags + HA)     | speed+tow     | 30min     | 2.040         | 4.088         | 4.57        | 0.820         |       1 |
| Ridge (12 lags + HA)     | speed+tow     | 60min     | 2.386         | 4.759         | 5.51        | 0.756         |       1 |
| LSTM (shared)            | speed+tod     | 15min     | 1.401 ± 0.001 | 3.013 ± 0.002 | 2.93 ± 0.01 | 0.902 ± 0.000 |      10 |
| LSTM (shared)            | speed+tod     | 30min     | 1.849 ± 0.002 | 4.228 ± 0.005 | 4.21 ± 0.01 | 0.808 ± 0.000 |      10 |
| LSTM (shared)            | speed+tod     | 60min     | 2.382 ± 0.003 | 5.476 ± 0.012 | 5.92 ± 0.01 | 0.678 ± 0.001 |      10 |
| GRU (shared)             | speed+tod     | 15min     | 1.403 ± 0.001 | 3.015 ± 0.003 | 2.94 ± 0.01 | 0.902 ± 0.000 |      10 |
| GRU (shared)             | speed+tod     | 30min     | 1.854 ± 0.002 | 4.234 ± 0.004 | 4.23 ± 0.02 | 0.807 ± 0.000 |      10 |
| GRU (shared)             | speed+tod     | 60min     | 2.393 ± 0.004 | 5.493 ± 0.010 | 5.94 ± 0.03 | 0.676 ± 0.001 |      10 |
| LSTM (shared, wide grid) | speed+tod     | 15min     | 1.352 ± 0.004 | 2.902 ± 0.016 | 2.88 ± 0.02 | 0.910 ± 0.001 |      10 |
| LSTM (shared, wide grid) | speed+tod     | 30min     | 1.714 ± 0.006 | 3.987 ± 0.028 | 3.93 ± 0.03 | 0.829 ± 0.002 |      10 |
| LSTM (shared, wide grid) | speed+tod     | 60min     | 2.040 ± 0.006 | 4.808 ± 0.021 | 4.89 ± 0.03 | 0.751 ± 0.002 |      10 |
| GRU (shared, wide grid)  | speed+tod     | 15min     | 1.351 ± 0.001 | 2.888 ± 0.009 | 2.88 ± 0.01 | 0.910 ± 0.001 |      10 |
| GRU (shared, wide grid)  | speed+tod     | 30min     | 1.711 ± 0.004 | 3.961 ± 0.022 | 3.92 ± 0.03 | 0.831 ± 0.002 |      10 |
| GRU (shared, wide grid)  | speed+tod     | 60min     | 2.041 ± 0.006 | 4.798 ± 0.022 | 4.87 ± 0.04 | 0.752 ± 0.002 |      10 |
| STGCN                    | speed+tod     | 15min     | 1.327 ± 0.004 | 2.784 ± 0.009 | 2.80 ± 0.02 | 0.917 ± 0.001 |      10 |
| STGCN                    | speed+tod     | 30min     | 1.648 ± 0.005 | 3.768 ± 0.017 | 3.74 ± 0.03 | 0.847 ± 0.001 |      10 |
| STGCN                    | speed+tod     | 60min     | 1.925 ± 0.007 | 4.484 ± 0.021 | 4.56 ± 0.04 | 0.784 ± 0.002 |      10 |
| STGCN + day of week      | speed+tod+dow | 15min     | 1.331 ± 0.003 | 2.792 ± 0.006 | 2.81 ± 0.01 | 0.916 ± 0.000 |       3 |
| STGCN + day of week      | speed+tod+dow | 30min     | 1.651 ± 0.003 | 3.764 ± 0.008 | 3.73 ± 0.01 | 0.848 ± 0.001 |       3 |
| STGCN + day of week      | speed+tod+dow | 60min     | 1.920 ± 0.002 | 4.460 ± 0.003 | 4.49 ± 0.01 | 0.786 ± 0.000 |       3 |

Published reference rows for PeMS-BAY (not comparable row-by-row; different heads, losses and baselines):

| Model (published, lineage A)   | Horizon   |   MAE |   RMSE |   MAPE (%) |
|:-------------------------------|:----------|------:|-------:|-----------:|
| HA (DCRNN T1)                  | 15min     |  2.88 |   5.59 |       6.8  |
| HA (DCRNN T1)                  | 30min     |  2.88 |   5.59 |       6.8  |
| HA (DCRNN T1)                  | 60min     |  2.88 |   5.59 |       6.8  |
| ARIMA_Kal (DCRNN T1)           | 15min     |  1.62 |   3.3  |       3.5  |
| ARIMA_Kal (DCRNN T1)           | 30min     |  2.33 |   4.76 |       5.4  |
| ARIMA_Kal (DCRNN T1)           | 60min     |  3.38 |   6.5  |       8.3  |
| FC-LSTM (DCRNN T1)             | 15min     |  2.05 |   4.19 |       4.8  |
| FC-LSTM (DCRNN T1)             | 30min     |  2.2  |   4.55 |       5.2  |
| FC-LSTM (DCRNN T1)             | 60min     |  2.37 |   4.96 |       5.7  |
| STGCN (Graph WaveNet T2)       | 15min     |  1.36 |   2.96 |       2.9  |
| STGCN (Graph WaveNet T2)       | 30min     |  1.81 |   4.27 |       4.17 |
| STGCN (Graph WaveNet T2)       | 60min     |  2.49 |   5.69 |       5.79 |
| DCRNN (DCRNN T1)               | 15min     |  1.38 |   2.95 |       2.9  |
| DCRNN (DCRNN T1)               | 30min     |  1.74 |   3.97 |       3.9  |
| DCRNN (DCRNN T1)               | 60min     |  2.07 |   4.74 |       4.9  |
| DGCRN (DGCRN T3)               | 15min     |  1.28 |   2.69 |       2.66 |
| DGCRN (DGCRN T3)               | 30min     |  1.59 |   3.63 |       3.55 |
| DGCRN (DGCRN T3)               | 60min     |  1.89 |   4.42 |       4.43 |

### Table R3 — relative MAE improvement of STGCN (%), (MAE_B - MAE_STGCN) / MAE_B

| Dataset   | Horizon   |   vs HA |   vs Persistence |   vs ARIMA(6,1,2) |   vs Ridge (12 lags + HA) |   vs LSTM (shared) |   vs GRU (shared) |   vs LSTM (shared, wide grid) |   vs GRU (shared, wide grid) |
|:----------|:----------|--------:|-----------------:|------------------:|--------------------------:|-------------------:|------------------:|------------------------------:|-----------------------------:|
| METR-LA   | 15min     |    34.3 |             21.4 |              16.4 |                      13.7 |                9   |               9.2 |                           4.3 |                          4.6 |
| METR-LA   | 30min     |    25.1 |             25.4 |              22.6 |                      14.1 |               13.7 |              14.1 |                           5.3 |                          5.6 |
| METR-LA   | 60min     |    14.5 |             33.5 |              32.1 |                      11.6 |               20.6 |              21.2 |                           6.1 |                          6.5 |
| PeMS-BAY  | 15min     |    49.6 |             16.7 |              18.5 |                      16.6 |                5.3 |               5.4 |                           1.8 |                          1.8 |
| PeMS-BAY  | 30min     |    37.4 |             24.2 |              25.8 |                      19.2 |               10.8 |              11.1 |                           3.8 |                          3.7 |
| PeMS-BAY  | 60min     |    26.8 |             36.8 |              37.8 |                      19.3 |               19.2 |              19.5 |                           5.6 |                          5.7 |
