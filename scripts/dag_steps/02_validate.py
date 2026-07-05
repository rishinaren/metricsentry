#!/usr/bin/env python
"""DAG step 2: data-quality gate.

Runs the hand-rolled validators over the ingested batch. Exits non-zero if any
check fails, which fails the Airflow task and stops the pipeline before a bad
batch can reach training.
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from metricsentry.validation.validators import validate_frame


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()

    df = pd.read_parquet(args.data)
    report = validate_frame(df, min_rows=500)
    print(report.summary())
    if not report.ok:
        print("[validate] DATA QUALITY GATE FAILED")
        sys.exit(1)
    print("[validate] data-quality gate passed")


if __name__ == "__main__":
    main()
