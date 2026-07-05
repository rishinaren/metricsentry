"""Assemble train/val/test feature matrices from NAB or the synthetic corpus.

Splitting is CHRONOLOGICAL within each stream (train = earliest 60%, val = next
20%, test = last 20%) so evaluation never sees the future. Windows are built per
stream so a window never straddles two different metrics. Matrices from all
streams are concatenated.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import WINDOW
from .features import build_matrix


@dataclass
class Split:
    X: np.ndarray
    y: np.ndarray

    def __len__(self) -> int:
        return len(self.y)


@dataclass
class Dataset:
    train: Split
    val: Split
    test: Split
    source: str  # "nab" or "synthetic"
    n_streams: int
    window: int

    def describe(self) -> dict:
        def rate(s: Split):
            return float(s.y.mean()) if len(s) else 0.0
        return {
            "source": self.source,
            "n_streams": self.n_streams,
            "window": self.window,
            "train_rows": len(self.train), "train_anom_rate": rate(self.train),
            "val_rows": len(self.val), "val_anom_rate": rate(self.val),
            "test_rows": len(self.test), "test_anom_rate": rate(self.test),
        }


def _split_stream(df: pd.DataFrame, window: int):
    df = df.sort_values("timestamp").reset_index(drop=True)
    n = len(df)
    i1, i2 = int(n * 0.6), int(n * 0.8)
    parts = {}
    for name, seg in (("train", df.iloc[:i1]), ("val", df.iloc[i1:i2]), ("test", df.iloc[i2:])):
        X, y, _ = build_matrix(seg["value"].to_numpy(), seg["is_anomaly"].to_numpy(), window)
        parts[name] = (X, y)
    return parts


def _load_corpus(prefer_nab: bool):
    """Return (dict[name->df], source_str). Falls back to synthetic on any error."""
    if prefer_nab:
        try:
            from .nab import fetch_corpus
            corpus, _ = fetch_corpus()
            # basic sanity: need some anomalies
            if corpus and sum(int(d.is_anomaly.sum()) for d in corpus.values()) > 0:
                return corpus, "nab"
        except Exception as exc:  # noqa: BLE001 -- fall back on any network/parse error
            print(f"[dataset] NAB fetch failed ({exc}); using synthetic corpus")
    from .synthetic import SyntheticConfig, generate
    corpus = {}
    for k, seed in enumerate([1234, 5678, 9012, 3456, 7890]):
        df, _ = generate(SyntheticConfig(seed=seed))
        corpus[f"synthetic_{k}"] = df
    return corpus, "synthetic"


def dataset_from_long_frame(df: pd.DataFrame, source: str = "batch", window: int = WINDOW) -> Dataset:
    """Build a Dataset from a single long frame with a 'metric' column.

    Columns required: metric, timestamp, value, is_anomaly. Used by the Airflow
    retrain step, which reads an ingested batch from parquet.
    """
    agg = {"train": ([], []), "val": ([], []), "test": ([], [])}
    metrics = sorted(df["metric"].unique())
    for m in metrics:
        sub = df[df["metric"] == m]
        parts = _split_stream(sub, window)
        for name, (X, y) in parts.items():
            if len(y):
                agg[name][0].append(X)
                agg[name][1].append(y)

    def stack(name):
        Xs, ys = agg[name]
        if not Xs:
            from .features import N_FEATURES
            return Split(np.empty((0, N_FEATURES)), np.empty((0,), dtype=int))
        return Split(np.vstack(Xs), np.concatenate(ys))

    return Dataset(stack("train"), stack("val"), stack("test"), source, len(metrics), window)


def build_dataset(prefer_nab: bool = True, window: int = WINDOW) -> Dataset:
    corpus, source = _load_corpus(prefer_nab)
    agg = {"train": ([], []), "val": ([], []), "test": ([], [])}
    for df in corpus.values():
        parts = _split_stream(df, window)
        for name, (X, y) in parts.items():
            if len(y):
                agg[name][0].append(X)
                agg[name][1].append(y)

    def stack(name):
        Xs, ys = agg[name]
        if not Xs:
            from .features import N_FEATURES
            return Split(np.empty((0, N_FEATURES)), np.empty((0,), dtype=int))
        return Split(np.vstack(Xs), np.concatenate(ys))

    return Dataset(stack("train"), stack("val"), stack("test"), source, len(corpus), window)
