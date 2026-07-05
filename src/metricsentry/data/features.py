"""Causal sliding-window featurization.

A window is the last W raw samples ending at time t (inclusive). Every feature
is computed from that window only, so there is no look-ahead leakage: the same
function runs identically in offline training and in the online Spark scorer.

Feature vector (fixed length, order matters -- models depend on it):
    0  last value (the current sample)
    1  window mean
    2  window std
    3  window min
    4  window max
    5  range (max-min)
    6  last - mean               (deviation of current point)
    7  z-score of last           (last-mean)/std
    8  first difference          (last - prev)
    9  mean absolute difference  (avg |x_i - x_{i-1}|)
    10 slope                     (linear-fit slope over window)
    11 last / (mean+eps)         (relative level)
"""
from __future__ import annotations

import numpy as np

FEATURE_NAMES = [
    "last", "mean", "std", "min", "max", "range",
    "dev_from_mean", "zscore", "diff1", "mean_abs_diff", "slope", "rel_level",
]
N_FEATURES = len(FEATURE_NAMES)
_EPS = 1e-9


def featurize_window(window: np.ndarray) -> np.ndarray:
    """window: 1-D array of length W (oldest..newest). Returns N_FEATURES vector."""
    w = np.asarray(window, dtype=np.float64)
    n = w.shape[0]
    last = w[-1]
    mean = w.mean()
    std = w.std()
    wmin = w.min()
    wmax = w.max()
    diffs = np.diff(w) if n > 1 else np.array([0.0])
    prev = w[-2] if n > 1 else last
    # linear slope via least squares over the index axis
    x = np.arange(n, dtype=np.float64)
    slope = np.polyfit(x, w, 1)[0] if n > 1 else 0.0
    return np.array([
        last,
        mean,
        std,
        wmin,
        wmax,
        wmax - wmin,
        last - mean,
        (last - mean) / (std + _EPS),
        last - prev,
        np.abs(diffs).mean(),
        slope,
        last / (mean + _EPS),
    ], dtype=np.float64)


def featurize_batch(windows: np.ndarray) -> np.ndarray:
    """Vectorized featurization of many windows at once.

    windows: 2-D array [n, W] (each row oldest..newest).
    Returns [n, N_FEATURES]. Equivalent to calling featurize_window per row but
    without a Python loop -- this is what the streaming scorer uses per batch.
    """
    W = np.asarray(windows, dtype=np.float64)
    n, w = W.shape
    last = W[:, -1]
    mean = W.mean(axis=1)
    std = W.std(axis=1)
    wmin = W.min(axis=1)
    wmax = W.max(axis=1)
    prev = W[:, -2] if w > 1 else last
    diffs = np.diff(W, axis=1) if w > 1 else np.zeros((n, 1))
    mean_abs_diff = np.abs(diffs).mean(axis=1)
    # least-squares slope over index axis, vectorized
    x = np.arange(w, dtype=np.float64)
    xm = x.mean()
    denom = ((x - xm) ** 2).sum()
    slope = ((W - mean[:, None]) * (x - xm)).sum(axis=1) / (denom + _EPS)
    return np.column_stack([
        last, mean, std, wmin, wmax, wmax - wmin,
        last - mean, (last - mean) / (std + _EPS),
        last - prev, mean_abs_diff, slope, last / (mean + _EPS),
    ]).astype(np.float64)


def build_matrix(values: np.ndarray, labels: np.ndarray, window: int):
    """Slide over a full series; emit (X, y) for every position with >= window
    samples of history. Label of a window is the label of its final point.

    Returns (X [m, N_FEATURES], y [m], end_index [m]).
    """
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    n = values.shape[0]
    if n < window:
        return (np.empty((0, N_FEATURES)), np.empty((0,), dtype=int), np.empty((0,), dtype=int))
    m = n - window + 1
    X = np.empty((m, N_FEATURES), dtype=np.float64)
    y = np.empty((m,), dtype=int)
    idx = np.empty((m,), dtype=int)
    for i in range(m):
        end = i + window
        X[i] = featurize_window(values[i:end])
        y[i] = labels[end - 1]
        idx[i] = end - 1
    return X, y, idx
