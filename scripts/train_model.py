#!/usr/bin/env python
"""Train the ensemble + baseline, print the F1 report, save the model.

Usage:
    python scripts/train_model.py --model-dir <dir> [--nab|--synthetic]
"""
from __future__ import annotations

import argparse
import json

from metricsentry.train import train_and_evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--nab", action="store_true", help="prefer the NAB corpus")
    src.add_argument("--synthetic", action="store_true", help="use the committed synthetic corpus")
    ap.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = ap.parse_args()

    prefer_nab = bool(args.nab)  # default False -> synthetic (primary benchmark)
    res = train_and_evaluate(args.model_dir, prefer_nab=prefer_nab)

    if args.json:
        print(json.dumps(res.as_dict(), indent=2))
        return

    d = res.dataset_desc
    print(f"source={d['source']} streams={d['n_streams']} window={d['window']}")
    print(f"train_rows={d['train_rows']} val_rows={d['val_rows']} test_rows={d['test_rows']} "
          f"test_anom_rate={d['test_anom_rate']:.4f}")
    print("-" * 64)
    e, b = res.ensemble_test, res.baseline_test
    print(f"ENSEMBLE   test F1={e.f1:.4f}  P={e.precision:.4f}  R={e.recall:.4f}  thr={e.threshold:.4f}")
    print(f"ISOFOREST  test F1={b.f1:.4f}  P={b.precision:.4f}  R={b.recall:.4f}  thr={b.threshold:.4f}")
    print(f"DELTA F1 (ensemble - IF) = {res.delta_f1:+.4f}  ({res.delta_f1 * 100:+.1f} points)")
    print(f"train_seconds={res.train_seconds:.1f}  saved_to={res.model_dir}")


if __name__ == "__main__":
    main()
