#!/usr/bin/env python
"""DAG step 5: MLflow registry promotion (champion vs challenger).

Logs the freshly trained challenger to MLflow, registers a new model version,
and compares its holdout F1 against the current champion's. Promotes (moves the
``champion`` alias) ONLY if the challenger wins. Writes promotion.json for the
deploy step.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--decision", required=True)
    args = ap.parse_args()

    rep = json.loads(open(args.report).read())
    challenger_f1 = rep["ensemble_test"]["f1"]

    from metricsentry.registry.mlflow_utils import log_challenger, register_and_maybe_promote

    params = {
        "source": rep["dataset"]["source"],
        "window": rep["dataset"]["window"],
        "n_streams": rep["dataset"]["n_streams"],
        "threshold": rep["ensemble_test"]["threshold"],
    }
    metrics = {
        "test_f1": challenger_f1,
        "test_precision": rep["ensemble_test"]["precision"],
        "test_recall": rep["ensemble_test"]["recall"],
        "baseline_test_f1": rep["baseline_test"]["f1"],
    }
    run_id = log_challenger(args.model_dir, metrics, params)
    decision = register_and_maybe_promote(run_id, challenger_f1)
    decision["run_id"] = run_id

    Path(args.decision).parent.mkdir(parents=True, exist_ok=True)
    Path(args.decision).write_text(json.dumps(decision, indent=2))
    print(f"[promote] challenger_f1={challenger_f1:.4f} "
          f"champion_f1_before={decision['champion_f1_before']} "
          f"PROMOTED={decision['promoted']} "
          f"champion_version_after={decision['champion_version_after']}")


if __name__ == "__main__":
    main()
