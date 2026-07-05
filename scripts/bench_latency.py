#!/usr/bin/env python
"""Alert-latency benchmark.

Injects labeled anomalies into the live stream and measures the wall-clock time
from event emission (emit_ts, stamped by the producer) to alert emission
(alert_ts, stamped by the Spark scorer when it publishes the alert). Reports the
p50/p95/p99 of that distribution over the anomaly events that were caught.

Orchestration:
  1. spawn the Spark scorer as a subprocess in continuous mode (startingOffsets
     = latest, so it only sees events produced after it subscribes),
  2. warm up: trickle events until the scorer's stats show it is consuming,
  3. inject a labeled anomaly stream at a fixed rate, stamping emit_ts,
  4. consume the alerts topic, join on event_id, compute latencies,
  5. tear down the scorer.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid

# Unique topics for isolation; set BEFORE importing metricsentry.config.
_SUFFIX = uuid.uuid4().hex[:8]
os.environ.setdefault("KAFKA_METRICS_TOPIC", f"metricsentry.metrics.lat.{_SUFFIX}")
os.environ.setdefault("KAFKA_ALERTS_TOPIC", f"metricsentry.alerts.lat.{_SUFFIX}")

import numpy as np  # noqa: E402

from metricsentry.config import KAFKA  # noqa: E402
from metricsentry.data.synthetic import SyntheticConfig, generate  # noqa: E402
from metricsentry.streaming.producer import events_from_frame, make_producer  # noqa: E402


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--rate", type=float, default=200.0, help="events/sec injected")
    ap.add_argument("--anomaly-events", type=int, default=300)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import subprocess

    stats_path = f"/tmp/ms_lat_stats_{_SUFFIX}.json"
    env = dict(os.environ)
    scorer = subprocess.Popen(
        [sys.executable, "-m", "metricsentry.streaming.spark_scorer",
         "--model-dir", args.model_dir, "--mode", "continuous",
         "--processing-time", "0 seconds", "--max-seconds", "180",
         "--stats-path", stats_path, "--starting-offsets", "latest"],
        env=env,
    )

    def scorer_rows() -> int:
        try:
            return json.loads(open(stats_path).read()).get("rows", 0)
        except Exception:
            return -1

    print("[latency] waiting for Spark scorer to come up ...")
    producer = make_producer()
    # build a warmup frame (normal) and an anomaly-carrying frame
    warm_df, _ = generate(SyntheticConfig(seed=2468))
    warm_df = warm_df.iloc[int(len(warm_df) * 0.8):]
    warm_events = list(events_from_frame(warm_df, "warmup"))

    # warm up until the scorer reports it has consumed some rows
    deadline = time.time() + 120
    wi = 0
    while scorer_rows() <= 0 and time.time() < deadline:
        for _ in range(50):
            producer.send(KAFKA.metrics_topic, warm_events[wi % len(warm_events)])
            wi += 1
        producer.flush()
        time.sleep(1.0)
    if scorer_rows() <= 0:
        print("[latency] scorer never consumed; aborting")
        scorer.terminate()
        sys.exit(1)
    print(f"[latency] scorer live (rows so far={scorer_rows()}); injecting anomalies ...")

    # anomaly stream: a synthetic frame filtered to anomaly points + some context
    anom_df, _ = generate(SyntheticConfig(seed=9999, n_anomalies=60))
    events = list(events_from_frame(anom_df, "inject"))
    anomaly_events = [e for e in events if e["label"] == 1][: args.anomaly_events]

    interval = 1.0 / args.rate
    sent_index = {}
    for e in anomaly_events:
        e["emit_ts"] = int(time.time() * 1000)
        producer.send(KAFKA.metrics_topic, e)
        sent_index[e["event_id"]] = e["emit_ts"]
        time.sleep(interval)
    producer.flush()
    producer.close()
    print(f"[latency] injected {len(anomaly_events)} anomaly events; consuming alerts ...")

    from kafka import KafkaConsumer
    consumer = KafkaConsumer(
        KAFKA.alerts_topic,
        bootstrap_servers=KAFKA.brokers.split(","),
        value_deserializer=lambda b: json.loads(b.decode()),
        auto_offset_reset="earliest",
        consumer_timeout_ms=15000,
        group_id=f"lat-consumer-{_SUFFIX}",
    )
    latencies = []
    caught = 0
    for msg in consumer:
        a = msg.value
        if a["event_id"] in sent_index:
            latencies.append(a["alert_ts"] - a["emit_ts"])
            caught += 1
        if caught >= len(anomaly_events):
            break
    consumer.close()

    scorer.terminate()
    try:
        scorer.wait(timeout=30)
    except Exception:
        scorer.kill()

    lat = np.array(latencies, dtype=float)
    result = {
        "injected_anomalies": len(anomaly_events),
        "alerts_matched": int(caught),
        "recall_on_injected": caught / len(anomaly_events) if anomaly_events else 0.0,
        "rate_events_per_sec": args.rate,
        "latency_ms_p50": pct(lat, 50),
        "latency_ms_p95": pct(lat, 95),
        "latency_ms_p99": pct(lat, 99),
        "latency_ms_min": float(lat.min()) if len(lat) else None,
        "latency_ms_max": float(lat.max()) if len(lat) else None,
        "latency_ms_mean": float(lat.mean()) if len(lat) else None,
    }
    print("\n=== LATENCY RESULT ===")
    print(json.dumps(result, indent=2))
    print(f"\nalert latency: p50={result['latency_ms_p50']:.0f}ms "
          f"p95={result['latency_ms_p95']:.0f}ms p99={result['latency_ms_p99']:.0f}ms "
          f"(matched {caught}/{len(anomaly_events)})")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
