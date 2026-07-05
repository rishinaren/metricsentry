#!/usr/bin/env python
"""DAG step 3: retrain the ensemble + baseline on the validated batch.

Trains from the ingested parquet (not a fresh corpus fetch) so the gate that
ran in step 2 governs exactly the data used here. Saves the ensemble artifacts
and an eval.json report consumed by later steps.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from metricsentry.data.dataset import dataset_from_long_frame
from metricsentry.train import train_and_evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()

    df = pd.read_parquet(args.data)
    source = "nab" if df["metric"].astype(str).str.contains("/").any() else "synthetic"
    ds = dataset_from_long_frame(df, source=source)
    res = train_and_evaluate(args.model_dir, dataset=ds)

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(res.as_dict(), indent=2))
    e, b = res.ensemble_test, res.baseline_test
    print(f"[retrain] source={source} ensemble_F1={e.f1:.4f} baseline_F1={b.f1:.4f} "
          f"delta={res.delta_f1:+.4f} model_dir={args.model_dir}")


if __name__ == "__main__":
    main()
