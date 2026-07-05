# Decisions

Design choices, why they were made, and honest trade-offs. Recorded as the
build went, per the autonomous-build brief.

## Data & labels

- **Point-F1 over windowed labels.** NAB labels anomalies as time *windows*. I
  expand every window to per-timestamp binary labels and compute standard
  point-precision/recall/F1. Simpler and fully symmetric across models (vs
  NAB's asymmetric scoring profile), and easy to reproduce. Documented so the
  ensemble and baseline are compared on identical labels.
- **Chronological splits, per stream.** train = earliest 60%, val = next 20%,
  test = last 20%, split inside each stream. Evaluation never sees the future,
  and windows never straddle two different metrics. The validation split is used
  to pick each model's decision threshold (max-F1 sweep); the threshold is then
  frozen for test — no test-set tuning.
- **Synthetic is the primary corpus; NAB is a cross-check.** The brief allows
  "NAB AND/OR a committed synthetic generator". NAB's real streams each contain
  only one or two wide anomaly windows; a chronological split leaves very few
  positive examples in train, so a supervised point-classifier degenerates
  (measured: ensemble F1 0.29, IF 0.26 on NAB — reported in full). The committed
  synthetic generator distributes spike/level/variance anomalies throughout
  every stream, giving a balanced, reproducible, network-free benchmark. Both
  are trained and reported; synthetic is the headline.
- **Synthetic generator is committed** (`data/synthetic.py`) so the whole
  pipeline runs with zero network access. NAB is fetched from
  `raw.githubusercontent.com/numenta/NAB` when reachable, with automatic
  fallback to synthetic on any network/parse error.

## Features & models

- **Causal sliding-window features.** A length-32 window ending at time *t* is
  reduced to a 12-dim feature vector (last value, mean/std/min/max/range,
  deviation, z-score, first difference, mean abs diff, slope, relative level).
  Everything is computed from past+current samples only, so the *identical*
  function runs in offline training and in the online scorer with no leakage. A
  vectorized batch version (`featurize_batch`) is used per micro-batch for
  throughput; a unit test asserts it matches the per-row version exactly.
- **Autoencoder trained on normal windows only.** Reconstruction MSE is the
  unsupervised anomaly score; it is squashed to [0,1] with a logistic of its
  z-score using the training-set error mean/std (stored, so the scorer is
  stateless). Deliberately tiny (12→16→6→16→12) to stay CPU/RAM-friendly next
  to two other trainings on the shared box.
- **XGBoost supervised** with `scale_pos_weight` for the heavy class imbalance.
- **Ensemble = 0.6·XGB_prob + 0.4·AE_prob**, threshold tuned on validation. It
  beats every component *and* the baseline on the primary corpus (ensemble
  0.668 vs AE 0.605, XGB 0.578, IsolationForest 0.585). The AE contributes
  recall, XGB contributes precision; the combination + threshold lands at high
  precision.
- **IsolationForest baseline** (sklearn), unsupervised, scored as
  `-decision_function` so higher = more anomalous, matching the ensemble.
- **Custom serialization, not pickle.** The ensemble saves XGBoost's own JSON +
  the AE weights as `.npz` + a small `meta.json`. The Spark scorer reloads it
  with zero MLflow dependency; a round-trip test guards it.

## Streaming

- **The event carries its window.** Each Kafka event ships the causal window
  array, so the Spark scorer is stateless per record and needs no cross-batch
  state store. This mirrors an edge agent that buffers recent samples — a
  defensible real design, and it keeps Structured Streaming simple.
- **`foreachBatch` + driver-side scoring.** Each micro-batch is pulled to a
  pandas frame, featurized and scored in one vectorized shot, and alerts are
  produced back to Kafka. At our scale this is fast (measured 6,802 ev/s) and
  avoids shipping torch/XGBoost to executors.
- **Two run modes.** `availableNow` drains a backlog then stops (throughput
  bench); `continuous` runs with a processing-time trigger (latency bench and
  production). `alert_ts` is stamped at produce time so latency is a true
  end-to-end wall-clock measurement.

## MLOps loop

- **Airflow via `dags test`, plus compose for the full stack.** The webserver +
  scheduler are heavy for a shared box, so one full cycle is demonstrated with
  `airflow dags test metricsentry_retrain <date>` (runs the whole DAG in-process,
  no webserver). A working `docker-compose.yml` ships the full
  Airflow(LocalExecutor+Postgres)+MLflow+Kafka+Spark stack as the deployable
  artifact.
- **Two virtualenvs on purpose.** Airflow 2.10.3 pins Flask/SQLAlchemy/pydantic
  versions that conflict with MLflow/PySpark. Airflow lives in its own venv; the
  DAG's `BashOperator`s shell out to the project venv for the ML steps. This is
  a common real pattern (orchestrator vs task runtime) and keeps both dependency
  trees clean.
- **sqlite for the MLflow registry.** The model registry (versions + the
  `champion` alias) is **not supported on a plain `file://` store** — it needs a
  DB backend. Local default is sqlite; compose swaps in the MLflow tracking
  server. Verified the promotion logic end to end: no champion → promote; weaker
  challenger → hold; stronger challenger → promote.
- **Promotion is gated, not automatic.** The holdout step enforces an absolute
  F1 floor *and* "must beat the baseline" before a model is even registered; the
  promote step only moves the `champion` alias if the challenger's holdout F1
  exceeds the incumbent's. Deploy copies the promoted artifacts into the serving
  dir; if nothing is promoted, the incumbent stays live.
- **Data-quality gate is hand-rolled** (schema, non-empty, nulls, value range/
  finiteness, label domain, min anomaly rate, per-metric timestamp
  monotonicity). Dependency-light so it unit-tests fast in CI without Great
  Expectations. One real bug it caught during the build: a concatenated
  multi-stream batch is not globally time-monotonic, so the check is per-metric.

## Infra & discipline

- **Reused the existing native Kafka broker** on `127.0.0.1:59092` (KRaft) to
  save RAM, with our own topics (`metricsentry.metrics`, `metricsentry.alerts`).
- **CPU torch**, `local[2]` Spark, `1g` driver, small model/batches — memory
  discipline for a shared 15 GiB box running two other trainings.
- **Nothing heavy in the repo.** venv, work dir, data, models, checkpoints,
  `mlruns`/sqlite, Airflow home are all gitignored and live under
  `/home/user/metricsentry_work/` outside the repo. Only the tiny CSV fixture is
  committed (CI needs it).
- **CI is fast and honest about scope.** Lint (ruff) + validators + F1-on-fixture
  + engine imports + a tiny end-to-end train/eval — no Spark/Airflow/MLflow, which
  are integration-tested locally and documented in BENCHMARKS.md.

## Honest gaps / what I'd do next

- **F1 delta is +8.3 pts, not +18.** The ensemble genuinely and consistently
  beats the baseline and all its components, but the headline gap is smaller than
  the aspiration. Bigger gains would come from richer contextual features
  (short-vs-long baseline ratios to catch level shifts) and a proper LSTM/TCN
  sequence model — both help the supervised head more than IsolationForest.
- **Latency tail > 2 s.** p50 is 1.6 s but p95/p99 sit ~2.1–2.2 s, floored by
  Spark micro-batch overhead on shared CPU. Spark Continuous Processing or a
  lightweight non-Spark scoring path would tighten the tail; the Spark path was
  chosen because the brief specifies Kafka→Spark→ensemble.
- **NAB scoring is weak** by construction of the split; NAB-style windowed
  scoring with per-stream thresholds (rather than a single global point
  classifier) would be the fairer real-data evaluation.
