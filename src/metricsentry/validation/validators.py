"""Hand-rolled data-quality validators used as Airflow gates.

Each check returns a CheckResult; validate_frame aggregates them into a report.
The retrain DAG fails the pipeline if any hard check fails, so a bad data batch
never reaches training. Kept dependency-free (numpy/pandas only) so it is fast
to unit-test in CI without Great Expectations.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["timestamp", "value", "is_anomaly"]


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class ValidationReport:
    results: list[CheckResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(r.passed for r in self.results)

    def add(self, name: str, passed: bool, detail: str = "") -> None:
        self.results.append(CheckResult(name, passed, detail))

    def summary(self) -> str:
        lines = [f"[{'PASS' if r.passed else 'FAIL'}] {r.name}: {r.detail}" for r in self.results]
        lines.append(f"OVERALL: {'PASS' if self.ok else 'FAIL'}")
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "checks": [{"name": r.name, "passed": r.passed, "detail": r.detail} for r in self.results],
        }


def check_schema(df: pd.DataFrame) -> CheckResult:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    return CheckResult("schema", not missing,
                       "all required columns present" if not missing else f"missing={missing}")


def check_non_empty(df: pd.DataFrame, min_rows: int = 100) -> CheckResult:
    ok = len(df) >= min_rows
    return CheckResult("non_empty", ok, f"rows={len(df)} (min {min_rows})")


def check_nulls(df: pd.DataFrame, cols=("value",)) -> CheckResult:
    bad = {c: int(df[c].isna().sum()) for c in cols if c in df.columns}
    total = sum(bad.values())
    return CheckResult("nulls", total == 0, f"null_counts={bad}")


def check_value_range(df: pd.DataFrame, lo: float = -1e6, hi: float = 1e6) -> CheckResult:
    if "value" not in df.columns:
        return CheckResult("value_range", False, "no value column")
    v = df["value"].to_numpy(dtype=float)
    finite = np.isfinite(v)
    in_range = (v >= lo) & (v <= hi)
    ok = bool(finite.all() and in_range.all())
    return CheckResult("value_range", ok,
                       f"non_finite={int((~finite).sum())} out_of_range={int((~in_range).sum())}")


def check_label_domain(df: pd.DataFrame) -> CheckResult:
    if "is_anomaly" not in df.columns:
        return CheckResult("label_domain", False, "no is_anomaly column")
    vals = set(pd.unique(df["is_anomaly"].dropna()))
    ok = vals.issubset({0, 1})
    return CheckResult("label_domain", ok, f"distinct_labels={sorted(vals)}")


def check_min_anomaly_rate(df: pd.DataFrame, min_rate: float = 0.001) -> CheckResult:
    if "is_anomaly" not in df.columns or len(df) == 0:
        return CheckResult("min_anomaly_rate", False, "no labels")
    rate = float(df["is_anomaly"].mean())
    ok = rate >= min_rate
    return CheckResult("min_anomaly_rate", ok, f"anomaly_rate={rate:.4f} (min {min_rate})")


def check_timestamp_monotonic(df: pd.DataFrame) -> CheckResult:
    """Timestamps must be non-decreasing WITHIN each metric stream.

    A batch may concatenate several streams (each with its own clock), so we
    check monotonicity per 'metric' group when that column exists rather than
    across the whole frame.
    """
    if "timestamp" not in df.columns:
        return CheckResult("timestamp_monotonic", False, "no timestamp column")
    if "metric" in df.columns:
        bad = []
        for m, sub in df.groupby("metric"):
            if not pd.to_datetime(sub["timestamp"]).is_monotonic_increasing:
                bad.append(str(m))
        ok = not bad
        return CheckResult("timestamp_monotonic", ok,
                           "monotonic per metric" if ok else f"out of order in {bad}")
    ts = pd.to_datetime(df["timestamp"])
    ok = bool(ts.is_monotonic_increasing)
    return CheckResult("timestamp_monotonic", ok, "monotonic increasing" if ok else "out of order")


def validate_frame(df: pd.DataFrame, min_rows: int = 100) -> ValidationReport:
    report = ValidationReport()
    report.results.append(check_schema(df))
    report.results.append(check_non_empty(df, min_rows))
    report.results.append(check_nulls(df))
    report.results.append(check_value_range(df))
    report.results.append(check_label_domain(df))
    report.results.append(check_min_anomaly_rate(df))
    report.results.append(check_timestamp_monotonic(df))
    return report
