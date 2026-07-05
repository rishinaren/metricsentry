"""IsolationForest baseline (scikit-learn), unsupervised.

Trained on all training windows (it does not use labels). The anomaly score is
the negated decision_function so that higher = more anomalous, matching the
convention used by the AE and the ensemble.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest


class IFBaseline:
    def __init__(self, n_estimators: int = 200, contamination: float = "auto", seed: int = 42):
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=seed,
            n_jobs=2,
        )
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "IFBaseline":
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-9
        self.model.fit((X - self.mean_) / self.std_)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self.mean_) / self.std_
        # decision_function: higher = more normal. Negate so higher = anomaly.
        return -self.model.decision_function(Xs)
