"""Engine import + tiny end-to-end train/eval on the committed fixture.

Exercises the whole modelling path (AE + XGBoost ensemble, IsolationForest
baseline, threshold selection, F1) on a small CSV so it runs in seconds without
Spark, Airflow, MLflow or the network.
"""
from pathlib import Path

import numpy as np
import pandas as pd

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_series.csv"


def test_engine_imports():
    # 'engine imports' gate: these must import cleanly.
    import metricsentry.models.autoencoder  # noqa: F401
    import metricsentry.models.baseline  # noqa: F401
    import metricsentry.models.ensemble  # noqa: F401
    import metricsentry.models.xgb_model  # noqa: F401
    import metricsentry.train  # noqa: F401


def test_tiny_end_to_end_f1_is_valid():
    from metricsentry.data.dataset import Dataset, Split, _split_stream
    from metricsentry.metrics.f1 import best_threshold, f1_at
    from metricsentry.models.baseline import IFBaseline
    from metricsentry.models.ensemble import Ensemble

    df = pd.read_csv(FIXTURE, parse_dates=["timestamp"])
    parts = _split_stream(df, window=16)
    ds = Dataset(Split(*parts["train"]), Split(*parts["val"]), Split(*parts["test"]),
                 "fixture", 1, 16)

    ens = Ensemble().fit(ds.train.X, ds.train.y)
    v = best_threshold(ds.val.y, ens.score(ds.val.X))
    ens.set_threshold(v.threshold)
    ens_f1 = f1_at(ds.test.y, ens.score(ds.test.X), ens.threshold_).f1

    iforest = IFBaseline().fit(ds.train.X)
    ifv = best_threshold(ds.val.y, iforest.score(ds.val.X))
    if_f1 = f1_at(ds.test.y, iforest.score(ds.test.X), ifv.threshold).f1

    assert 0.0 <= ens_f1 <= 1.0
    assert 0.0 <= if_f1 <= 1.0


def test_ensemble_save_load_roundtrip(tmp_path):
    from metricsentry.data.features import N_FEATURES
    from metricsentry.models.ensemble import Ensemble

    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, N_FEATURES))
    y = (rng.random(300) < 0.15).astype(int)
    ens = Ensemble().fit(X, y)
    ens.set_threshold(0.5)
    before = ens.score(X[:20])
    ens.save(tmp_path)
    loaded = Ensemble.load(tmp_path)
    after = loaded.score(X[:20])
    assert np.allclose(before, after, atol=1e-6)
    assert loaded.threshold_ == 0.5
