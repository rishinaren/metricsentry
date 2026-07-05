"""Synthetic labeled server-metric generator (committed to the repo).

Produces a univariate time series resembling a server metric (CPU %, request
latency, ...): a daily seasonal component + slow drift + noise, with injected
anomalies of three kinds:

  * spike     - a short, sharp excursion (a few points)
  * level     - a sustained shift in the mean (a segment)
  * variance  - a burst of elevated noise (a segment)

Each injected anomaly is emitted as a (start, end) window, mirroring the way
the Numenta Anomaly Benchmark labels anomalies as time windows. This is the
committed fallback so the pipeline is runnable with zero network access.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


@dataclass
class SyntheticConfig:
    n_points: int = 8000
    step_seconds: int = 60
    seasonal_period: int = 288  # one "day" if step is 5 min; arbitrary here
    seasonal_amp: float = 8.0
    drift_amp: float = 3.0
    noise_std: float = 1.2
    base: float = 45.0
    n_anomalies: int = 24
    seed: int = 1234
    start: datetime = datetime(2024, 1, 1, 0, 0, 0)


def generate(cfg: SyntheticConfig | None = None) -> tuple[pd.DataFrame, list[tuple[datetime, datetime]]]:
    """Return (dataframe, anomaly_windows).

    dataframe columns: timestamp (datetime), value (float), is_anomaly (0/1)
    anomaly_windows: list of (start_ts, end_ts) inclusive windows.
    """
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_points

    t = np.arange(n)
    seasonal = cfg.seasonal_amp * np.sin(2 * np.pi * t / cfg.seasonal_period)
    # smooth random-walk drift, bounded
    drift = np.cumsum(rng.normal(0, 0.05, n))
    drift = cfg.drift_amp * (drift - drift.mean()) / (drift.std() + 1e-9)
    noise = rng.normal(0, cfg.noise_std, n)
    value = cfg.base + seasonal + drift + noise

    labels = np.zeros(n, dtype=int)
    windows: list[tuple[datetime, datetime]] = []

    # Space anomalies out; avoid the warm-up region so windows have history.
    kinds = ["spike", "level", "variance"]
    margin = cfg.seasonal_period
    candidates = np.linspace(margin, n - margin, cfg.n_anomalies + 2, dtype=int)[1:-1]

    for i, center in enumerate(candidates):
        kind = kinds[i % len(kinds)]
        if kind == "spike":
            width = int(rng.integers(2, 5))
            s, e = center, min(n - 1, center + width)
            sign = 1 if rng.random() > 0.3 else -1
            value[s:e + 1] += sign * rng.uniform(12, 22, e - s + 1)
        elif kind == "level":
            width = int(rng.integers(30, 60))
            s, e = center, min(n - 1, center + width)
            value[s:e + 1] += rng.uniform(9, 15)
        else:  # variance
            width = int(rng.integers(25, 50))
            s, e = center, min(n - 1, center + width)
            value[s:e + 1] += rng.normal(0, 8, e - s + 1)
        labels[s:e + 1] = 1
        ts_s = cfg.start + timedelta(seconds=int(s) * cfg.step_seconds)
        ts_e = cfg.start + timedelta(seconds=int(e) * cfg.step_seconds)
        windows.append((ts_s, ts_e))

    timestamps = [cfg.start + timedelta(seconds=int(i) * cfg.step_seconds) for i in range(n)]
    df = pd.DataFrame({"timestamp": timestamps, "value": value, "is_anomaly": labels})
    return df, windows


if __name__ == "__main__":  # small manual smoke check
    df, wins = generate()
    print(df.head())
    print(f"points={len(df)} anomalies={int(df.is_anomaly.sum())} windows={len(wins)}")
