"""GPU-resident window access for the processed traffic datasets (blueprint 10.1).

The processed arrays (datasets/processed/<name>/) are loaded once; a batch of windows is gathered by index
arithmetic, so no window tensor is ever materialised on disk. Semantics are identical to
scripts/traffic_common.load_window (asserted in tests/test_windows.py):
  X (B, 12, N, C): channel 0 = z-scored speed with missing inputs set to 0 (the training mean),
                   channel 1 = time of day in [0, 1)
  Y (B, 12, N) speed in mph at rows t+1..t+12,  M (B, 12, N) observation mask.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from src import PROC

N_IN, N_OUT = 12, 12
INC_CHANNELS = ["incident_active", "severity", "type_accident", "type_other", "lanes_blocked", "road_closed",
                "elapsed", "proximity", "n_active"]


def incident_channels(name: str, variant: str, shape) -> list[np.ndarray]:
    """Dense incident channels (T, N) for PeMS-BAY from datasets/processed/incidents_bay_2017/channels/<variant>.parquet
    (built by src.nlp.build_incident_channels). variant: full | structured | shuffled | lookahead (9 channels) or
    flag (incident_active only, from the full file). Absent incident = 0 (blueprint 12.6). Only the 12 input steps of a
    window ever see these channels, so no future incident information enters the model (blueprint 12.7, rule 5)."""
    import pandas as pd

    if name != "pems_bay":
        raise ValueError("incident channels exist only for PeMS-BAY (METR-LA has no incident data)")
    cols = ["incident_active"] if variant == "flag" else INC_CHANNELS
    sp = pd.read_parquet(PROC / "incidents_bay_2017" / "channels" / f"{'full' if variant == 'flag' else variant}.parquet")
    t, n = sp["t_idx"].to_numpy(), sp["node_idx"].to_numpy()
    out = []
    for c in cols:
        a = np.zeros(shape, np.float32)
        a[t, n] = sp[c].to_numpy(np.float32)
        out.append(a)
    return out


def weather_channels(name: str, shape) -> list[np.ndarray]:
    """Three z-scored weather channels (precipitation, temperature, wind; Open-Meteo reanalysis, hourly values held to
    5-minute steps, step t uses the last completed hour) for PeMS-BAY, scaled with means/stds fitted on the training
    rows only (datasets/processed/weather/weather_scaler.json). Experiment E6."""
    if name != "pems_bay":
        raise ValueError("weather channels exist only for PeMS-BAY")
    d = PROC / "weather"
    w = np.load(d / "weather_5min.npy")
    sc = json.loads((d / "weather_scaler.json").read_text())
    order = json.loads((d / "weather_summary.json").read_text())["channel_order"]
    assert w.shape[:2] == tuple(shape), (w.shape, shape)
    return [((w[..., i] - sc[c]["mean"]) / sc[c]["std"]).astype(np.float32) for i, c in enumerate(order)]


class TrafficData:
    def __init__(self, name: str, channels: tuple[str, ...] = ("speed", "tod"), device: str = "cuda"):
        d = PROC / name
        self.name = name
        speed = np.load(d / "speed.npy")
        mask = np.load(d / "mask.npy")
        self.scaler = json.loads((d / "scaler.json").read_text())
        self.mean, self.std = float(self.scaler["mean"]), float(self.scaler["std"])
        feats = []
        for c in channels:
            if c == "speed":
                feats.append(np.where(mask, (speed - self.mean) / self.std, 0.0))
            elif c == "tod":
                feats.append(np.broadcast_to(np.load(d / "time_of_day.npy")[:, None], speed.shape))
            elif c == "dow":  # 7 one-hot channels, 0 = Monday (experiment X2; day_of_week.npy from preprocessing)
                dow = np.load(d / "day_of_week.npy").astype(np.int64)
                feats.extend(np.broadcast_to((dow == k).astype(np.float32)[:, None], speed.shape) for k in range(7))
            elif c == "weather":
                feats.extend(weather_channels(name, speed.shape))
            elif c.startswith("inc_"):
                feats.extend(incident_channels(name, c[4:], speed.shape))
            else:
                raise ValueError(f"unknown channel {c}")
        self.channels = channels
        self.T, self.N = speed.shape
        self.C = len(feats)
        self.device = device
        self.x = torch.from_numpy(np.stack(feats, -1).astype(np.float32)).to(device)
        self.y = torch.from_numpy(speed.astype(np.float32)).to(device)
        self.m = torch.from_numpy(mask).to(device)
        self.anchors = {k: np.load(d / f"anchors_{k}.npy").astype(np.int64) for k in ("train", "val", "test")}
        if os.environ.get("TRAFFIC_SMOKE_ANCHORS"):  # kaggle/kaggle_jobs.py smoke test only: a few windows per split
            n = int(os.environ["TRAFFIC_SMOKE_ANCHORS"])
            self.anchors = {k: v[:n] for k, v in self.anchors.items()}
        self.timestamps = np.load(d / "timestamps.npy")
        self._in = torch.arange(-N_IN + 1, 1, device=device)
        self._out = torch.arange(1, N_OUT + 1, device=device)

    def batch(self, a: torch.Tensor):
        """a: (B,) int64 anchor rows on self.device -> X (B,12,N,C), Y (B,12,N), M (B,12,N)."""
        xi = a[:, None] + self._in
        yi = a[:, None] + self._out
        return self.x[xi], self.y[yi], self.m[yi]

    def targets(self, split: str):
        """Ground truth (n, 12, N) mph and mask for a split, as numpy (for non-neural baselines)."""
        a = torch.as_tensor(self.anchors[split], device=self.device)
        yi = a[:, None] + self._out
        return self.y[yi].cpu().numpy(), self.m[yi].cpu().numpy()
