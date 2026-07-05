"""Supervised XGBoost classifier over the feature vector.

Uses labeled windows. scale_pos_weight handles the heavy class imbalance
(anomalies are a small minority). Outputs a calibrated-ish probability used by
the ensemble.
"""
from __future__ import annotations

import numpy as np
import xgboost as xgb


class XGBModel:
    def __init__(self, seed: int = 13):
        self.seed = seed
        self.model: xgb.XGBClassifier | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "XGBModel":
        y = np.asarray(y, dtype=int)
        pos = max(int(y.sum()), 1)
        neg = max(int((y == 0).sum()), 1)
        self.model = xgb.XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=neg / pos,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=2,
            random_state=self.seed,
        )
        self.model.fit(X, y)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Probability of the anomaly class (higher = more anomalous)."""
        assert self.model is not None, "model not fitted"
        return self.model.predict_proba(X)[:, 1]

    def save(self, path: str) -> None:
        self.model.save_model(path)

    @classmethod
    def load(cls, path: str) -> "XGBModel":
        m = cls()
        booster = xgb.XGBClassifier()
        booster.load_model(path)
        m.model = booster
        return m
