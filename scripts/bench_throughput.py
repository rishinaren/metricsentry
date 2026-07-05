#!/usr/bin/env python
"""Throughput benchmark: events/sec through Kafka -> Spark -> ensemble scoring.

Two phases:
  1. Pre-load the metrics topic with N windowed events (from the synthetic test
     streams). Reports the load rate too.
  2. Run the Spark scorer in availableNow mode (drains all available data then
     stops). events/sec = rows_processed / spark_wall_seconds.

All figures are measured from real runs; nothing is hard-coded.
"""
from __future__ import annotations

import argparse
import json
import time
import uuid

from metricsentry.config import KAFKA
from metricsentry.data.synthetic import SyntheticConfig, generate
from metricsentry.streaming.producer import events_from_frame, make_producer
from metricsentry.streaming.spark_scorer import run


def preload(topic: str, target: int) -> tuple[int, float]:
    producer = make_producer()
    sent = 0
    t0 = time.time()
    seed = 1000
    while sent < target:
        # full, large synthetic streams for volume; realistic metric shape
        df, _ = generate(SyntheticConfig(seed=seed, n_points=20000))
        for ev in events_from_frame(df, f"bench_{seed}"):
            producer.send(topic, ev)
            sent += 1
            if sent >= target:
                break
        seed += 1
    producer.flush()
    producer.close()
    return sent, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--events", type=int, default=50000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    # unique topic per run so availableNow drains exactly our events
    topic = f"metricsentry.metrics.bench.{uuid.uuid4().hex[:8]}"
    KAFKA.metrics_topic = topic
    print(f"[throughput] preloading {args.events} events into {topic} ...")
    sent, load_s = preload(topic, args.events)
    print(f"[throughput] loaded {sent} events in {load_s:.2f}s "
          f"({sent / load_s:,.0f} events/sec producer-side)")

    stats_path = f"/tmp/ms_thru_{uuid.uuid4().hex[:6]}.json"
    print("[throughput] starting Spark scorer (availableNow drain) ...")
    stats = run(args.model_dir, mode="availableNow", stats_path=stats_path,
                starting_offsets="earliest")

    wall = stats["wall_seconds"]
    rows = stats["rows"]
    eps = rows / wall if wall else 0.0
    result = {
        "events_loaded": sent,
        "producer_events_per_sec": sent / load_s,
        "spark_rows_processed": rows,
        "spark_batches": stats["batches"],
        "spark_alerts": stats["alerts"],
        "spark_wall_seconds": wall,
        "end_to_end_events_per_sec": eps,
    }
    print("\n=== THROUGHPUT RESULT ===")
    print(json.dumps(result, indent=2))
    print(f"\nKafka->Spark->ensemble throughput = {eps:,.0f} events/sec "
          f"({rows} rows in {wall:.2f}s across {stats['batches']} micro-batches)")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
