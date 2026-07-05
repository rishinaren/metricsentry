"""Thin MLflow wrapper for the champion/challenger promotion loop.

The ensemble is logged as an artifact directory (not a flavored pyfunc -- we
keep serialization in our own hands so the Spark job loads it with zero MLflow
dependency). Promotion compares a freshly trained challenger against the current
champion on the SAME holdout F1 and only promotes when the challenger wins.

Uses the MLflow file store by default (MLFLOW_TRACKING_URI=file://...), so it
runs with no server. The docker-compose stack swaps in a real tracking server.
"""
from __future__ import annotations

from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from ..config import MLFLOW


def _client() -> MlflowClient:
    mlflow.set_tracking_uri(MLFLOW.tracking_uri)
    return MlflowClient()


def _ensure_experiment() -> None:
    """Create the experiment with an explicit artifact root if it is missing.

    With a sqlite tracking store the default artifact location is a cwd-relative
    ./mlruns, which is fragile; pin it under the configured artifact root.
    """
    Path(MLFLOW.artifact_root.replace("file://", "")).mkdir(parents=True, exist_ok=True)
    client = MlflowClient()
    exp = client.get_experiment_by_name(MLFLOW.experiment)
    if exp is None:
        client.create_experiment(MLFLOW.experiment, artifact_location=MLFLOW.artifact_root)


def start_run(run_name: str):
    mlflow.set_tracking_uri(MLFLOW.tracking_uri)
    Path(MLFLOW.tracking_uri.replace("sqlite:///", "")).parent.mkdir(parents=True, exist_ok=True)
    _ensure_experiment()
    mlflow.set_experiment(MLFLOW.experiment)
    return mlflow.start_run(run_name=run_name)


def log_challenger(model_dir: str | Path, metrics: dict, params: dict) -> str:
    """Log a challenger run. Returns the run_id."""
    with start_run("challenger") as run:
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        mlflow.log_artifacts(str(model_dir), artifact_path="ensemble")
        return run.info.run_id


def register_and_maybe_promote(run_id: str, challenger_f1: float, metric_key: str = "test_f1") -> dict:
    """Register the run's model, compare to the current champion, promote if better.

    Returns a decision dict with champion/challenger F1 and whether it promoted.
    """
    client = _client()
    name = MLFLOW.registered_model
    try:
        client.create_registered_model(name)
    except Exception:  # already exists
        pass

    source = f"runs:/{run_id}/ensemble"
    mv = client.create_model_version(name=name, source=source, run_id=run_id)

    # find the current champion (the version aliased "champion"), if any
    champion_f1 = None
    champion_version = None
    try:
        champ = client.get_model_version_by_alias(name, "champion")
        champion_version = champ.version
        run = client.get_run(champ.run_id)
        champion_f1 = run.data.metrics.get(metric_key)
    except Exception:
        champion_f1 = None

    promote = champion_f1 is None or challenger_f1 > champion_f1
    if promote:
        client.set_registered_model_alias(name, "champion", mv.version)
    return {
        "registered_model": name,
        "challenger_version": mv.version,
        "challenger_f1": challenger_f1,
        "champion_version_before": champion_version,
        "champion_f1_before": champion_f1,
        "promoted": promote,
        "champion_version_after": mv.version if promote else champion_version,
    }


def download_champion(dst: str | Path) -> Path | None:
    """Download the champion ensemble artifacts to dst. Returns path or None."""
    client = _client()
    name = MLFLOW.registered_model
    try:
        champ = client.get_model_version_by_alias(name, "champion")
    except Exception:
        return None
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    local = client.download_artifacts(champ.run_id, "ensemble", str(dst))
    return Path(local)
