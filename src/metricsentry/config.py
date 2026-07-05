"""Central configuration, read from environment with sane defaults.

Nothing secret lives here. Optional integrations degrade gracefully when their
env vars are absent (see .env.example).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


# Work dir lives OUTSIDE the repo so data/checkpoints/models are never committed.
WORK_DIR = Path(_env("METRICSENTRY_WORK", "/home/user/metricsentry_work"))
DATA_DIR = WORK_DIR / "data"
MODEL_DIR = Path(_env("METRICSENTRY_MODEL_DIR", str(WORK_DIR / "models")))
CHECKPOINT_DIR = WORK_DIR / "checkpoints"

# Sliding-window featurization. A window of W raw samples -> one feature vector.
WINDOW = int(_env("METRICSENTRY_WINDOW", "32"))


@dataclass
class KafkaConfig:
    brokers: str = field(default_factory=lambda: _env("KAFKA_BROKERS", "127.0.0.1:59092"))
    metrics_topic: str = field(default_factory=lambda: _env("KAFKA_METRICS_TOPIC", "metricsentry.metrics"))
    alerts_topic: str = field(default_factory=lambda: _env("KAFKA_ALERTS_TOPIC", "metricsentry.alerts"))


@dataclass
class MLflowConfig:
    # The model registry (versions + champion alias) needs a DB-backed store, so
    # we default to sqlite. The docker-compose stack points this at the MLflow
    # tracking server instead. Artifacts are written under a separate root.
    tracking_uri: str = field(
        default_factory=lambda: _env("MLFLOW_TRACKING_URI", f"sqlite:///{WORK_DIR / 'mlflow' / 'mlflow.db'}")
    )
    artifact_root: str = field(
        default_factory=lambda: _env("MLFLOW_ARTIFACT_ROOT", f"file://{WORK_DIR / 'mlflow' / 'artifacts'}")
    )
    experiment: str = field(default_factory=lambda: _env("MLFLOW_EXPERIMENT", "metricsentry"))
    registered_model: str = field(
        default_factory=lambda: _env("MLFLOW_REGISTERED_MODEL", "metricsentry-ensemble")
    )


KAFKA = KafkaConfig()
MLFLOW = MLflowConfig()

# Spark local mode: small driver, 2 cores. Keeps us well under the shared box RAM.
SPARK_DRIVER_MEMORY = _env("SPARK_DRIVER_MEMORY", "1g")
SPARK_MASTER = _env("SPARK_MASTER", "local[2]")


def ensure_dirs() -> None:
    for d in (WORK_DIR, DATA_DIR, MODEL_DIR, CHECKPOINT_DIR):
        d.mkdir(parents=True, exist_ok=True)
