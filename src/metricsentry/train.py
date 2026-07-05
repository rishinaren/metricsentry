"""Train the ensemble + IsolationForest baseline and evaluate F1 on holdout.

This is the heart of the retrain step. It:
  1. builds the dataset (NAB or synthetic),
  2. fits the ensemble (AE on normal train windows + XGBoost on labeled train),
  3. fits the IsolationForest baseline,
  4. picks each model's decision threshold on the VALIDATION split (max-F1),
  5. applies the frozen thresholds to the held-out TEST split,
  6. reports F1 for ensemble vs baseline and the delta,
  7. saves the ensemble artifacts for serving.

Every number returned here is a real measurement over the test split.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from .data.dataset import Dataset, build_dataset
from .metrics.f1 import PRF1, best_threshold, f1_at
from .models.baseline import IFBaseline
from .models.ensemble import Ensemble


@dataclass
class TrainResult:
    dataset_desc: dict
    ensemble_test: PRF1
    baseline_test: PRF1
    ensemble_val: PRF1
    baseline_val: PRF1
    delta_f1: float
    train_seconds: float
    model_dir: str

    def as_dict(self) -> dict:
        return {
            "dataset": self.dataset_desc,
            "ensemble_test": self.ensemble_test.as_dict(),
            "baseline_test": self.baseline_test.as_dict(),
            "ensemble_val": self.ensemble_val.as_dict(),
            "baseline_val": self.baseline_val.as_dict(),
            "delta_f1": self.delta_f1,
            "train_seconds": self.train_seconds,
            "model_dir": self.model_dir,
        }


def train_and_evaluate(model_dir: str | Path, prefer_nab: bool = True,
                       dataset: Dataset | None = None) -> TrainResult:
    t0 = time.time()
    ds = dataset or build_dataset(prefer_nab=prefer_nab)

    # --- ensemble ---
    ens = Ensemble().fit(ds.train.X, ds.train.y)
    val_scores = ens.score(ds.val.X)
    ens_val = best_threshold(ds.val.y, val_scores)
    ens.set_threshold(ens_val.threshold)
    test_scores = ens.score(ds.test.X)
    ens_test = f1_at(ds.test.y, test_scores, ens.threshold_)

    # --- baseline (IsolationForest) ---
    iforest = IFBaseline().fit(ds.train.X)
    if_val_scores = iforest.score(ds.val.X)
    if_val = best_threshold(ds.val.y, if_val_scores)
    if_test_scores = iforest.score(ds.test.X)
    if_test = f1_at(ds.test.y, if_test_scores, if_val.threshold)

    model_dir = Path(model_dir)
    ens.save(model_dir)
    (model_dir / "train_report.json").write_text(json.dumps({
        "dataset": ds.describe(),
        "ensemble_test_f1": ens_test.f1,
        "baseline_test_f1": if_test.f1,
        "threshold": ens.threshold_,
    }, indent=2))

    return TrainResult(
        dataset_desc=ds.describe(),
        ensemble_test=ens_test,
        baseline_test=if_test,
        ensemble_val=ens_val,
        baseline_val=if_val,
        delta_f1=ens_test.f1 - if_test.f1,
        train_seconds=time.time() - t0,
        model_dir=str(model_dir),
    )
