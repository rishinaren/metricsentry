"""Spark Structured Streaming scoring stage.

Reads metric events from Kafka, featurizes the causal window carried by each
event, scores it with the loaded ensemble, and writes anomalies to the alerts
topic. Runs in local mode with a small driver so it fits the shared box.

Scoring happens in foreachBatch: each micro-batch is pulled to the driver as a
pandas frame (batches are small), featurized with the vectorized batch
featurizer, and scored with the ensemble in one shot. Alerts are produced back
to Kafka with an alert_ts wall-clock stamp so the latency benchmark can measure
event.emit_ts -> alert.alert_ts end to end.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..config import CHECKPOINT_DIR, KAFKA, SPARK_DRIVER_MEMORY, SPARK_MASTER
from ..data.features import featurize_batch
from ..models.ensemble import Ensemble

KAFKA_PKG = "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1"
EVENT_SCHEMA = (
    "event_id string, metric string, ts long, emit_ts long, "
    "value double, window array<double>, label int"
)


def get_spark(app_name: str = "metricsentry-scorer"):
    from pyspark.sql import SparkSession
    ivy = str(CHECKPOINT_DIR / "ivy")
    Path(ivy).mkdir(parents=True, exist_ok=True)
    return (
        SparkSession.builder
        .appName(app_name)
        .master(SPARK_MASTER)
        .config("spark.jars.packages", KAFKA_PKG)
        .config("spark.jars.ivy", ivy)
        .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.adaptive.enabled", "false")
        .getOrCreate()
    )


def score_pandas(pdf, ensemble: Ensemble):
    """Score a pandas batch. Returns (alerts_list, n_rows)."""
    if pdf.empty:
        return [], 0
    windows = np.array([np.asarray(w, dtype=np.float64) for w in pdf["window"].to_list()])
    feats = featurize_batch(windows)
    scores = ensemble.score(feats)
    is_alert = scores >= ensemble.threshold_
    now_ms = int(time.time() * 1000)
    alerts = []
    for i in np.nonzero(is_alert)[0]:
        r = pdf.iloc[int(i)]
        alerts.append({
            "event_id": r["event_id"],
            "metric": r["metric"],
            "ts": int(r["ts"]),
            "emit_ts": int(r["emit_ts"]),
            "alert_ts": now_ms,
            "score": float(scores[int(i)]),
            "value": float(r["value"]),
            "label": int(r["label"]),
        })
    return alerts, len(pdf)


def run(model_dir: str, mode: str = "availableNow", processing_time: str = "0 seconds",
        max_seconds: float = 120.0, stats_path: str | None = None,
        starting_offsets: str = "earliest"):
    """Run the streaming scorer.

    mode: "availableNow" drains all currently-available data then stops (used by
    the throughput benchmark). "continuous" keeps running with a processing-time
    trigger until max_seconds elapses (used by the latency benchmark).
    """
    from pyspark.sql.functions import col, from_json

    ensemble = Ensemble.load(model_dir)
    spark = get_spark()
    spark.sparkContext.setLogLevel("WARN")

    stats = {"batches": 0, "rows": 0, "alerts": 0, "t_start": time.time()}
    from kafka import KafkaProducer
    producer = KafkaProducer(
        bootstrap_servers=KAFKA.brokers.split(","),
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        linger_ms=5, acks=1,
    )

    def foreach_batch(batch_df, epoch_id):
        pdf = batch_df.select(
            from_json(col("value").cast("string"), EVENT_SCHEMA).alias("d")
        ).select("d.*").toPandas()
        alerts, n = score_pandas(pdf, ensemble)
        for a in alerts:
            producer.send(KAFKA.alerts_topic, a)
        if alerts:
            producer.flush()
        stats["batches"] += 1
        stats["rows"] += n
        stats["alerts"] += len(alerts)
        if stats_path:
            Path(stats_path).write_text(json.dumps(stats))

    src = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", KAFKA.brokers)
        .option("subscribe", KAFKA.metrics_topic)
        .option("startingOffsets", starting_offsets)
        .option("maxOffsetsPerTrigger", "20000")
        .load()
    )
    ckpt = str(CHECKPOINT_DIR / f"scorer_{int(time.time())}")
    writer = (
        src.writeStream.foreachBatch(foreach_batch)
        .option("checkpointLocation", ckpt)
    )

    if mode == "availableNow":
        q = writer.trigger(availableNow=True).start()
        q.awaitTermination()
    else:
        q = writer.trigger(processingTime=processing_time).start()
        deadline = time.time() + max_seconds
        while q.isActive and time.time() < deadline:
            time.sleep(0.5)
        q.stop()

    stats["t_end"] = time.time()
    stats["wall_seconds"] = stats["t_end"] - stats["t_start"]
    if stats_path:
        Path(stats_path).write_text(json.dumps(stats))
    producer.flush()
    producer.close()
    spark.stop()
    return stats


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--mode", default="availableNow")
    p.add_argument("--processing-time", default="0 seconds")
    p.add_argument("--max-seconds", type=float, default=120.0)
    p.add_argument("--stats-path", default=None)
    p.add_argument("--starting-offsets", default="earliest")
    a = p.parse_args()
    out = run(a.model_dir, a.mode, a.processing_time, a.max_seconds, a.stats_path, a.starting_offsets)
    print(json.dumps(out, indent=2))
