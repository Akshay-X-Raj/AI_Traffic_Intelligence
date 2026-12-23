# E6 weather result: season confound (note added 27 Nov 2026)

E6 found that adding precipitation, temperature and wind makes PeMS-BAY STGCN about 1 % worse on the test split
(`ablation_eval.md`). Here is why that result says little about whether weather matters for traffic.

**1. Weather and season are mixed up by the chronological split.** The splits are by time (70/10/20). Training covers
1 Jan – 7 May 2017, which is the Bay Area's wet, cool season. Validation and test cover 7 May – 30 June, which is dry
and warm.

| split | dates | rainy cells | mean temperature | 95th percentile temperature |
|---|---|---|---|---|
| train | 1 Jan – 7 May | 20.9 % | 12.3 °C | 20.0 °C |
| validation | 7 – 25 May | 1.0 % | 17.3 °C | 28.0 °C |
| test | 25 May – 30 Jun | 2.4 % | 19.1 °C | 29.8 °C |

Cells are sensor × 5-minute steps covering each split's windows. Weather comes from the Open-Meteo hourly
reanalysis, mapped to the 325 sensors (6 grid cells).

- **Rain:** the model learns its rain effect almost only from training data. The test split has too little rain to show a benefit.
- **Temperature:** temperature mostly tracks the time of year. At test time it goes beyond the training range: 11.5 % of test cells are hotter than that sensor's training 99th percentile, and 2.1 % are hotter than its training maximum. Inputs outside the training range are a plausible cause of the small loss.

**2. Validation shows no effect either way.** Best validation MAE, plain STGCN vs STGCN + weather, seeds 0–2
(from `done.json`; no test data involved):

| seed | plain | + weather | change |
|---|---|---|---|
| 0 | 1.5786 | 1.5800 | −0.09 % |
| 1 | 1.5790 | 1.5855 | −0.42 % |
| 2 | 1.5837 | 1.5771 | +0.41 % |

**What to write in the report.** E6 tests weather on a dry early-summer test period after a wet-season training
period. It shows that the coarse hourly weather inputs do not help in that setting. It does not show that weather is
irrelevant to traffic.

A fair test would need rain in the test period. Options:
- a year with rain in May–June
- a test split taken from the wet season
- a rain-stratified evaluation over several years

The project has none of these because PeMS-BAY covers only January–June 2017. A cheaper partial fix is to drop
temperature (a season proxy) and keep precipitation only. The project has not run this.
