"""F1 on windowed labels.

We use *point-F1 over window-expanded labels*: NAB (and the synthetic
generator) mark anomalies as time windows; every timestamp inside a window is
label 1. We then score each windowed sample and compute precision/recall/F1 at
the point level. This is simpler than NAB's asymmetric scoring profile and is
fully documented in BENCHMARKS.md so numbers are comparable across models.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PRF1:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int
    tn: int
    threshold: float

    def as_dict(self) -> dict:
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "threshold": self.threshold,
        }


def prf1(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> PRF1:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return PRF1(precision, recall, f1, tp, fp, fn, tn, threshold)


def best_threshold(y_true: np.ndarray, scores: np.ndarray, n_steps: int = 200) -> PRF1:
    """Sweep thresholds over the score range, return the PRF1 maximizing F1.

    The threshold is chosen on the data passed in -- callers pick it on a
    validation split and then apply it unchanged to the held-out test split.
    """
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    lo, hi = float(np.min(scores)), float(np.max(scores))
    if hi <= lo:
        return prf1(y_true, np.zeros_like(y_true), threshold=hi)
    best = None
    for thr in np.linspace(lo, hi, n_steps):
        res = prf1(y_true, (scores >= thr).astype(int), threshold=float(thr))
        if best is None or res.f1 > best.f1:
            best = res
    return best


def f1_at(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> PRF1:
    return prf1(y_true, (np.asarray(scores) >= threshold).astype(int), threshold=threshold)
