#!/usr/bin/env python
"""DAG step 1: ingest a metrics batch and stage it as parquet.

Pulls the NAB corpus when reachable, otherwise the committed synthetic
generator. Writes a long frame (metric,timestamp,value,is_anomaly).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefer-nab", action="store_true")
    args = ap.parse_args()

    frames = []
    source = "synthetic"
    if args.prefer_nab:
        try:
            from metricsentry.data.nab import fetch_corpus
            corpus, _ = fetch_corpus()
            for name, df in corpus.items():
                df = df.copy()
                df["metric"] = name
                frames.append(df)
            source = "nab"
        except Exception as exc:  # noqa: BLE001
            print(f"[ingest] NAB unavailable ({exc}); using synthetic")

    if not frames:
        from metricsentry.data.synthetic import SyntheticConfig, generate
        for k, seed in enumerate([1234, 5678, 9012, 3456, 7890]):
            df, _ = generate(SyntheticConfig(seed=seed))
            df = df.copy()
            df["metric"] = f"synthetic_{k}"
            frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print(f"[ingest] source={source} rows={len(out)} metrics={out['metric'].nunique()} "
          f"anomalies={int(out['is_anomaly'].sum())} -> {args.out}")


if __name__ == "__main__":
    main()
