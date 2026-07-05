"""MetricSentry retrain / promote DAG.

One full MLOps cycle, gated end to end:

    ingest_batch -> data_quality_gate -> retrain -> holdout_eval
                 -> registry_promote (champion vs challenger) -> deploy

The DAG shells out to the project venv (``METRICSENTRY_PYTHON``) so Airflow's own
environment stays isolated from torch / spark / mlflow. Each task is a thin
BashOperator around a step script under ``scripts/dag_steps``; XComs carry the
model dir and the promotion decision between tasks.

Demonstrated locally with ``airflow dags test metricsentry_retrain <date>``
(LocalExecutor, no webserver). The docker-compose stack runs the same DAG under
a full Airflow + MLflow + Kafka + Spark deployment.
"""
from __future__ import annotations

import os
from datetime import datetime

from airflow.operators.bash import BashOperator

from airflow import DAG

REPO = os.environ.get("METRICSENTRY_REPO", "/home/user/GSI-chatbot/portfolio/metricsentry")
PY = os.environ.get("METRICSENTRY_PYTHON", "/home/user/metricsentry_work/.venv/bin/python")
WORK = os.environ.get("METRICSENTRY_WORK", "/home/user/metricsentry_work")
STEPS = f"{REPO}/scripts/dag_steps"

# each run gets its own model dir keyed by the Airflow run_id
RUN_MODEL_DIR = f"{WORK}/dag_runs/{{{{ run_id | replace(':', '_') | replace('+', '_') }}}}"

default_args = {"owner": "metricsentry", "retries": 0}

with DAG(
    dag_id="metricsentry_retrain",
    description="Data-quality-gated retrain, holdout eval, MLflow promotion, deploy.",
    schedule=None,
    start_date=datetime(2024, 1, 1),
    catchup=False,
    default_args=default_args,
    tags=["mlops", "anomaly-detection"],
) as dag:
    common_env = (
        f'export METRICSENTRY_WORK="{WORK}"; '
        f'export PYTHONPATH="{REPO}/src"; '
        f'export MODEL_DIR="{RUN_MODEL_DIR}"; '
    )

    ingest_batch = BashOperator(
        task_id="ingest_batch",
        bash_command=f'{common_env} {PY} {STEPS}/01_ingest.py --out "$MODEL_DIR/data.parquet"',
    )

    data_quality_gate = BashOperator(
        task_id="data_quality_gate",
        bash_command=f'{common_env} {PY} {STEPS}/02_validate.py --data "$MODEL_DIR/data.parquet"',
    )

    retrain = BashOperator(
        task_id="retrain",
        bash_command=f'{common_env} {PY} {STEPS}/03_retrain.py --data "$MODEL_DIR/data.parquet" '
                     f'--model-dir "$MODEL_DIR/model" --report "$MODEL_DIR/eval.json"',
    )

    holdout_eval = BashOperator(
        task_id="holdout_eval",
        bash_command=f'{common_env} {PY} {STEPS}/04_holdout_eval.py --report "$MODEL_DIR/eval.json"',
    )

    registry_promote = BashOperator(
        task_id="registry_promote",
        bash_command=f'{common_env} {PY} {STEPS}/05_promote.py --model-dir "$MODEL_DIR/model" '
                     f'--report "$MODEL_DIR/eval.json" --decision "$MODEL_DIR/promotion.json"',
    )

    deploy = BashOperator(
        task_id="deploy",
        bash_command=f'{common_env} {PY} {STEPS}/06_deploy.py --model-dir "$MODEL_DIR/model" '
                     f'--decision "$MODEL_DIR/promotion.json" --serving-dir "{WORK}/models/serving"',
    )

    ingest_batch >> data_quality_gate >> retrain >> holdout_eval >> registry_promote >> deploy
