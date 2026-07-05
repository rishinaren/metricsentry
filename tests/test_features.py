"""Featurizer tests: batch/loop equivalence and no-leakage window shape."""
import numpy as np

from metricsentry.data.features import (
    N_FEATURES,
    build_matrix,
    featurize_batch,
    featurize_window,
)


def test_feature_vector_length():
    w = np.arange(32, dtype=float)
    assert featurize_window(w).shape == (N_FEATURES,)


def test_batch_matches_loop():
    rng = np.random.default_rng(0)
    windows = rng.normal(size=(50, 32))
    loop = np.array([featurize_window(w) for w in windows])
    batch = featurize_batch(windows)
    assert np.allclose(loop, batch, atol=1e-8)


def test_build_matrix_shapes_and_causality():
    values = np.arange(100, dtype=float)
    labels = np.zeros(100, dtype=int)
    labels[-1] = 1
    X, y, idx = build_matrix(values, labels, window=10)
    assert X.shape == (91, N_FEATURES)
    assert y.shape == (91,)
    # last window ends at the final index and carries its label
    assert idx[-1] == 99
    assert y[-1] == 1
    # 'last' feature equals the window's final raw value (causal)
    assert X[0, 0] == values[9]
