"""Sensor-speed slices for each routing strategy (blueprint 13.3, 13.8), shared by the E9 replay and the API.

A strategy's slices are sensor speeds [K, S] in mph: slice k = the speed assumed for the k-th 5-minute step after
departure (K = 1 means static). Only information available at departure is used, except by the oracle.
  free-flow         free-flow speed per sensor (85th percentile of training speeds)
  reactive          filled observation at departure, frozen
  single-horizon    STGCN 15-min forecast, static
  HA predictive     observation at departure, then the time-of-week mean (training rows)
  STGCN predictive  observation, STGCN steps 1-6 (30 min), then the time-of-week mean
  STGCN + NLP       the same with the E4 nine-channel incident model
  oracle            the filled true speeds of every slice
Forecasts are clipped to [5 mph, 1.1 x free-flow].
"""
from __future__ import annotations

import numpy as np

KMAX = 24          # slices 0..24 (2 h)
H_FCST = 6         # forecast slices used (30 min)
MODELS = {"stgcn": "stgcn_lr0.001_batch32_dropout0.0_K3_kt3_gateglu_s0",
          "stgcn_nlp": "stgcn_lr0.001_batch32_dropout0.0_K3_kt3_gateglu_speed-tod-inc_full_s0"}
STRATS = ["free-flow", "reactive", "single-horizon", "HA predictive", "STGCN predictive", "STGCN + NLP predictive", "oracle"]


class SliceBuilder:
    def __init__(self, filled, ha_tab, tow, ff_s, preds: dict, anchors):
        """filled [T, S]; ha_tab [2016, S]; tow [T]; ff_s [S]; preds: model key -> y_hat [n_anchors, >= H_FCST, S]."""
        self.filled, self.ha_tab, self.tow, self.ff_s, self.preds = filled, ha_tab, tow, ff_s, preds
        self.arow = {int(x): i for i, x in enumerate(anchors)}
        self.cap = 1.1 * ff_s

    def forecast(self, key, an, steps):
        yh = self.preds[key][self.arow[int(an)]][np.asarray(steps) - 1]
        return np.clip(yh.astype(np.float64), 5.0, self.cap)

    def slices(self, name: str, an: int, kmax: int = KMAX) -> np.ndarray:
        rows = an + np.arange(kmax + 1)
        obs = self.filled[an][None]
        haf = self.ha_tab[self.tow[rows]]
        if name == "free-flow":
            return self.ff_s[None]
        if name == "reactive":
            return obs
        if name == "single-horizon":
            return self.forecast("stgcn", an, [3])
        if name == "HA predictive":
            return np.vstack([obs, haf[1:]])
        if name in ("STGCN predictive", "STGCN + NLP predictive"):
            key = "stgcn" if name == "STGCN predictive" else "stgcn_nlp"
            return np.vstack([obs, self.forecast(key, an, range(1, H_FCST + 1)), haf[H_FCST + 1:]])
        if name == "oracle":
            return self.filled[rows]
        raise KeyError(name)
