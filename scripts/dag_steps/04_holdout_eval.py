#!/usr/bin/env python
"""DAG step 4: holdout-eval gate.

Reads the retrain report and enforces two quality gates before a model is even
considered for promotion:
  * ensemble holdout F1 >= MIN_F1 (absolute floor),
  * ensemble must beat the IsolationForest baseline on the same holdout.
Fails the task (exit 1) if either gate fails.
"""
from __future__ import annotations

import argparse
import json
import sys

MIN_F1 = 0.40


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    args = ap.parse_args()

    rep = json.loads(open(args.report).read())
    ens_f1 = rep["ensemble_test"]["f1"]
    base_f1 = rep["baseline_test"]["f1"]
    print(f"[holdout] ensemble_F1={ens_f1:.4f} baseline_F1={base_f1:.4f} "
          f"delta={ens_f1 - base_f1:+.4f} floor={MIN_F1}")

    if ens_f1 < MIN_F1:
        print(f"[holdout] GATE FAILED: ensemble F1 {ens_f1:.4f} < floor {MIN_F1}")
        sys.exit(1)
    if ens_f1 <= base_f1:
        print("[holdout] GATE FAILED: ensemble does not beat baseline")
        sys.exit(1)
    print("[holdout] holdout-eval gate passed")


if __name__ == "__main__":
    main()
