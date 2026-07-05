"""Data-quality validator tests (fast, dependency-light)."""
import numpy as np
import pandas as pd

from metricsentry.validation.validators import (
    check_nulls,
    check_schema,
    check_timestamp_monotonic,
    check_value_range,
    validate_frame,
)


def _good_frame(n=200):
    ts = pd.date_range("2024-01-01", periods=n, freq="min")
    v = np.linspace(0, 10, n)
    lab = np.zeros(n, dtype=int)
    lab[50:60] = 1
    return pd.DataFrame({"timestamp": ts, "value": v, "is_anomaly": lab})


def test_good_frame_passes():
    assert validate_frame(_good_frame()).ok


def test_missing_column_fails_schema():
    df = _good_frame().drop(columns=["value"])
    assert not check_schema(df).passed


def test_nulls_detected():
    df = _good_frame()
    df.loc[3, "value"] = np.nan
    assert not check_nulls(df).passed
    assert not validate_frame(df).ok


def test_non_finite_value_fails_range():
    df = _good_frame()
    df.loc[10, "value"] = np.inf
    assert not check_value_range(df).passed


def test_out_of_range_fails():
    df = _good_frame()
    df.loc[10, "value"] = 5e6
    assert not check_value_range(df).passed


def test_non_monotonic_timestamp_fails():
    df = _good_frame()
    df = df.iloc[::-1].reset_index(drop=True)
    assert not check_timestamp_monotonic(df).passed


def test_report_summary_contains_overall():
    rep = validate_frame(_good_frame())
    assert "OVERALL" in rep.summary()
    assert rep.as_dict()["ok"] is True
