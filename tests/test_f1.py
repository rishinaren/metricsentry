"""F1 metric tests on known values and on a tiny committed fixture."""
import numpy as np

from metricsentry.metrics.f1 import best_threshold, f1_at, prf1


def test_prf1_known_values():
    y = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([1, 0, 0, 1, 1, 0])
    r = prf1(y, p)
    # tp=2, fp=1, fn=1
    assert r.tp == 2 and r.fp == 1 and r.fn == 1
    assert abs(r.precision - 2 / 3) < 1e-9
    assert abs(r.recall - 2 / 3) < 1e-9
    assert abs(r.f1 - 2 / 3) < 1e-9


def test_perfect_prediction():
    y = np.array([0, 1, 1, 0])
    r = prf1(y, y)
    assert r.f1 == 1.0


def test_all_negative_prediction_zero_f1():
    y = np.array([0, 1, 1, 0])
    r = prf1(y, np.zeros_like(y))
    assert r.f1 == 0.0


def test_best_threshold_recovers_separable_scores():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    best = best_threshold(y, scores)
    assert best.f1 == 1.0
    assert 0.3 < best.threshold <= 0.7


def test_f1_at_threshold_monotone_fixture():
    # scores where a mid threshold gives a specific, checkable F1
    y = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.4, 0.6, 0.1])
    r = f1_at(y, scores, threshold=0.5)
    # preds: [1,0,1,0] -> tp=1, fp=1, fn=1
    assert r.tp == 1 and r.fp == 1 and r.fn == 1
    assert abs(r.f1 - 0.5) < 1e-9
