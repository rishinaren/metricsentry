#!/usr/bin/env python
"""F1 benchmark: ensemble vs IsolationForest on the SAME labeled test windows.

Runs the primary corpus (synthetic, committed) and, if reachable, the NAB
real-data cross-check. Prints both F1 tables and the deltas. Every number is a
live measurement over the held-out test split.
"""
from __future__ import annotations

import argparse
import json

from metricsentry.train import train_and_evaluate


def _run(tag: str, prefer_nab: bool, model_dir: str):
    res = train_and_evaluate(model_dir, prefer_nab=prefer_nab)
    d = res.dataset_desc
    e, b = res.ensemble_test, res.baseline_test
    print(f"\n=== {tag} (source={d['source']}) ===")
    print(f"streams={d['n_streams']} window={d['window']} "
          f"train={d['train_rows']} val={d['val_rows']} test={d['test_rows']} "
          f"test_anom_rate={d['test_anom_rate']:.4f}")
    print(f"{'model':<12}{'F1':>8}{'precision':>11}{'recall':>9}{'tp':>7}{'fp':>7}{'fn':>7}")
    print(f"{'ensemble':<12}{e.f1:>8.4f}{e.precision:>11.4f}{e.recall:>9.4f}{e.tp:>7}{e.fp:>7}{e.fn:>7}")
    print(f"{'isoforest':<12}{b.f1:>8.4f}{b.precision:>11.4f}{b.recall:>9.4f}{b.tp:>7}{b.fp:>7}{b.fn:>7}")
    print(f"delta_f1 = {res.delta_f1:+.4f}  ({res.delta_f1 * 100:+.1f} points)  "
          f"n_test_windows={d['test_rows']}")
    return {"tag": tag, **res.as_dict()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="write JSON results here")
    ap.add_argument("--skip-nab", action="store_true")
    args = ap.parse_args()

    results = []
    results.append(_run("PRIMARY: synthetic corpus", prefer_nab=False,
                        model_dir="/home/user/metricsentry_work/models/eval_synth"))
    if not args.skip_nab:
        try:
            results.append(_run("CROSS-CHECK: NAB real corpus", prefer_nab=True,
                                model_dir="/home/user/metricsentry_work/models/eval_nab"))
        except Exception as exc:  # noqa: BLE001
            print(f"\n[NAB cross-check skipped: {exc}]")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
