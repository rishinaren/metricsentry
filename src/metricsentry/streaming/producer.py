"""Kafka producer for server-metric events.

Each event carries the causal window (the last W raw samples ending at the
current point) so the Spark scorer is stateless per record -- this mirrors an
edge agent that buffers recent samples and ships them with each reading. The
window uses only past+current values, so there is no look-ahead leakage.

Event schema (JSON):
    event_id  str    unique id
    metric    str    stream name
    ts        int    metric timestamp, ms since epoch
    emit_ts   int    wall-clock emit time, ms since epoch (for latency)
    value     float  current reading
    window    [float] length-W causal window (oldest..newest)
    label     int    ground-truth anomaly flag (evaluation only)
"""
from __future__ import annotations

import json
import time
import uuid
from collections import deque

import numpy as np
import pandas as pd

from ..config import KAFKA, WINDOW


def make_producer(brokers: str | None = None):
    from kafka import KafkaProducer
    return KafkaProducer(
        bootstrap_servers=(brokers or KAFKA.brokers).split(","),
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        linger_ms=5,
        acks=1,
        batch_size=64 * 1024,
    )


def events_from_frame(df: pd.DataFrame, metric: str, window: int = WINDOW):
    """Yield event dicts from a (timestamp,value,is_anomaly) frame."""
    buf: deque[float] = deque(maxlen=window)
    vals = df["value"].to_numpy(dtype=float)
    labels = df["is_anomaly"].to_numpy(dtype=int) if "is_anomaly" in df else np.zeros(len(df), int)
    ts = pd.to_datetime(df["timestamp"]).astype("int64") // 1_000_000  # ms
    for i in range(len(df)):
        buf.append(float(vals[i]))
        if len(buf) < window:
            continue
        yield {
            "event_id": uuid.uuid4().hex,
            "metric": metric,
            "ts": int(ts.iloc[i]),
            "emit_ts": int(time.time() * 1000),
            "value": float(vals[i]),
            "window": [round(x, 6) for x in buf],
            "label": int(labels[i]),
        }


def publish_frame(df: pd.DataFrame, metric: str, topic: str | None = None,
                  window: int = WINDOW, rate: float | None = None,
                  brokers: str | None = None) -> int:
    """Publish all windowed events from a frame. Returns count sent.

    rate: if set, throttle to ~rate events/sec (used by the latency bench).
    """
    topic = topic or KAFKA.metrics_topic
    producer = make_producer(brokers)
    sent = 0
    interval = 1.0 / rate if rate else 0.0
    for ev in events_from_frame(df, metric, window):
        producer.send(topic, ev)
        sent += 1
        if interval:
            time.sleep(interval)
    producer.flush()
    producer.close()
    return sent
