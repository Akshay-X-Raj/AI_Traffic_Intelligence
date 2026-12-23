"""Historical Average (blueprint 7.2): mean observed speed of the same 5-minute time-of-week slot in the
training split; the prediction for a target time is its slot mean. Univariate, no recent observations used."""
from __future__ import annotations

import numpy as np
import pandas as pd


def slot_of(timestamps: np.ndarray) -> np.ndarray:
    ts = pd.DatetimeIndex(timestamps)
    return (ts.dayofweek * 288 + ts.hour * 12 + ts.minute // 5).to_numpy()


class HistoricalAverage:
    def fit(self, speed: np.ndarray, mask: np.ndarray, timestamps: np.ndarray, train_rows: int) -> "HistoricalAverage":
        s = slot_of(timestamps[:train_rows])
        v = np.where(mask[:train_rows], speed[:train_rows], np.nan)
        prof = pd.DataFrame(v).groupby(s).mean()                    # (<=2016 slots, N), NaN-aware mean
        prof = prof.reindex(range(2016))
        fallback = np.nanmean(v, axis=0)                            # sensor mean if a slot is never observed
        self.profile = prof.fillna(pd.Series(fallback)).to_numpy(np.float32)
        return self

    def predict(self, timestamps: np.ndarray) -> np.ndarray:
        return self.profile[slot_of(timestamps)]                    # (len, N)
