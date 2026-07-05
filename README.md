# MetricSentry

A hobby server fell over silently one weekend. Nothing paged, nothing alerted;
I found out on Monday from the logs. MetricSentry is the pipeline that would
have caught it — and an excuse to build the full training-to-production loop,
not just a model: streaming ingest, an ensemble scorer, and an MLOps loop that
retrains, gates on data quality, promotes only when a challenger actually beats
the champion, and redeploys into the live scorer.

It reads a stream of server-metric readings from Kafka, scores each one for
anomalies with a PyTorch autoencoder + XGBoost ensemble running inside Spark
Structured Streaming, and emits alerts back to Kafka. An Airflow DAG runs the
retrain/promote/deploy cycle around it, tracked in MLflow.

## What it does

- **Ingest** — server-metric events on Kafka (`metricsentry.metrics`). Each
  event carries the causal sliding window of recent samples, so scoring is
  stateless per record.
- **Score** — Spark Structured Streaming consumes the topic, featurizes each
  window, runs the ensemble, and writes anomalies to `metricsentry.alerts`.
- **Models** — a small autoencoder (reconstruction error) + XGBoost (supervised)
  ensembled; **IsolationForest** as the baseline to beat.
- **MLOps loop** — Airflow: data-quality gate → retrain → holdout eval →
  MLflow champion/challenger promotion → deploy the promoted model into the
  scorer.

## Architecture

```
                        server-metric events
                                 │
                                 ▼
                    ┌────────────────────────┐
                    │  Kafka  metricsentry.*  │   (native broker, KRaft)
                    └────────────────────────┘
                          │ metrics topic
                          ▼
        ┌──────────────────────────────────────────┐
        │      Spark Structured Streaming scorer     │
        │  from_json → featurize(window) → ensemble  │
        │        AE recon-error ⊕ XGBoost prob        │
        └──────────────────────────────────────────┘
                          │ score ≥ threshold
                          ▼
                    ┌──────────────┐
                    │ alerts topic │ ──► downstream / paging
                    └──────────────┘

   MLOps loop (Airflow DAG: metricsentry_retrain)
   ────────────────────────────────────────────────────────────────
   ingest ─► data-quality gate ─► retrain ─► holdout eval ─► promote ─► deploy
   (NAB/     (schema/null/range/  (AE+XGB   (F1 floor &     (MLflow    (write
    synth)    label/monotonic)     +IF)      beat-baseline)  champion    serving
                    │                            │            alias)      model)
                    ▼ fail → stop                ▼ fail → stop            │
                                                                         ▼
                                          promoted model ─────────► Spark scorer
```

The scorer loads whatever the deploy step wrote to the serving directory, so a
promotion in the training loop becomes the live model on the next scorer start.

## Results (measured, not aspirational)

Full commands and raw output in [BENCHMARKS.md](BENCHMARKS.md).

| metric | target | measured |
|---|---|---|
| throughput (Kafka→Spark→ensemble) | 5,000 ev/s | **6,802 ev/s** (300k events, 44.1 s) |
| ensemble F1 vs IsolationForest | +18 pts | **0.6679 vs 0.5852 = +8.3 pts** (7,845 windows) |
| alert latency | < 2 s | **p50 1.59 s**, p95 2.13 s, p99 2.20 s |

Honest notes: throughput clears the target; the F1 delta is a real **+8.3
points** (not the hoped-for +18) — but the ensemble also beats each of its own
components (AE-only 0.605, XGB-only 0.578) and the baseline (0.585); latency
meets the target at p50 but the tail sits just over 2 s because of Spark
micro-batch overhead on a shared CPU box.

F1 is **point-F1 over windowed labels** (NAB-style windows expanded to
per-timestamp labels), thresholds tuned on validation and frozen for test. The
primary corpus is a committed synthetic generator; NAB is fetched as a
real-data cross-check (both reported in full).

## Quickstart

```bash
# 0) deps live OUTSIDE the repo (data/models/checkpoints are gitignored)
python -m venv /home/user/metricsentry_work/.venv
source /home/user/metricsentry_work/.venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[spark,mlflow,kafka,dev]"
cp .env.example .env          # defaults reuse the native Kafka broker on :59092

# 1) create topics (native Kafka already running on 127.0.0.1:59092)
kafka-topics.sh --bootstrap-server 127.0.0.1:59092 --create --topic metricsentry.metrics --partitions 3 --replication-factor 1
kafka-topics.sh --bootstrap-server 127.0.0.1:59092 --create --topic metricsentry.alerts  --partitions 3 --replication-factor 1

# 2) train + save the serving model, print the F1 report
python scripts/train_model.py --model-dir /home/user/metricsentry_work/models/champion --synthetic

# 3) run the benchmarks
python scripts/eval_f1.py
python scripts/bench_throughput.py --model-dir /home/user/metricsentry_work/models/champion --events 300000
python scripts/bench_latency.py    --model-dir /home/user/metricsentry_work/models/champion --rate 200

# 4) one full MLOps cycle end to end (LocalExecutor, no webserver)
export AIRFLOW_HOME=/home/user/metricsentry_work/airflow_home
export AIRFLOW__CORE__DAGS_FOLDER=$PWD/airflow/dags
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export METRICSENTRY_PYTHON=/home/user/metricsentry_work/.venv/bin/python
# (Airflow itself is installed in a separate venv; the DAG shells to the one above)
airflow db migrate
airflow dags test metricsentry_retrain 2024-01-01
```

### Run the streaming scorer directly

```bash
python -m metricsentry.streaming.spark_scorer \
  --model-dir /home/user/metricsentry_work/models/serving \
  --mode continuous --processing-time "1 seconds"
```

## Full stack with Docker

`docker-compose.yml` brings up Kafka + MLflow (tracking server) + Airflow
(LocalExecutor on Postgres) + the Spark scorer, all from the bundled
`Dockerfile`. The benchmarks in this repo were measured against **native**
process-local services (the build box has no Docker daemon); compose is the
"run it anywhere" deployment of the same components.

```bash
docker compose up -d kafka kafka-setup mlflow postgres
docker compose up airflow-init
docker compose up -d airflow-scheduler airflow-webserver scorer   # UI on :8110
```

## Layout

```
src/metricsentry/
  data/        synthetic generator, NAB fetcher, featurizer, dataset splits
  models/      autoencoder (torch), xgb_model, ensemble, baseline (IsolationForest)
  metrics/     point-F1 over windowed labels
  validation/  hand-rolled data-quality validators (Airflow gates)
  streaming/   Kafka producer, Spark Structured Streaming scorer
  registry/    MLflow champion/challenger promotion
  train.py     train ensemble + baseline, evaluate F1 on holdout
scripts/       train_model, eval_f1, bench_throughput, bench_latency, dag_steps/
airflow/dags/  metricsentry_retrain.py
tests/         validators, F1, features, engine (fast; CI-safe)
```

## Design notes

See [DECISIONS.md](DECISIONS.md) for the choices and trade-offs (why point-F1,
why the window is shipped with each event, why synthetic is primary, why two
venvs, why sqlite for the MLflow registry, and what I would do with more time).

MIT licensed.
