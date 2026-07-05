# Benchmarks

Every number below is the raw output of a command run on the build machine.
Commands are shown; nothing is hand-edited or extrapolated. Where a target was
not met, the real measurement is reported and flagged.

## Environment

| | |
|---|---|
| Machine | shared 4 vCPU / 15 GiB RAM Linux box, CPU-only (no GPU) |
| Concurrency | two other ML trainings were running during these runs |
| Kafka | Apache Kafka 3.7.1 (KRaft), native, **reused** broker on `127.0.0.1:59092` |
| Spark | PySpark 3.5.1, local mode `local[2]`, `spark.driver.memory=1g` |
| Torch | CPU wheel (`torch` from the cpu index) |
| Python | 3.11 |
| Connector | `org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1` (Maven, cached in work dir) |

### Datasets

Anomalies are labelled as time **windows** (NAB convention). We expand each
window to per-timestamp binary labels and report **point-F1 over the windowed
labels**. Splits are **chronological within each stream** (train = earliest
60%, val = next 20%, test = last 20%); a window (W=32 samples) never straddles
two streams. Each model's decision threshold is chosen on the **validation**
split (max-F1 sweep) and then frozen and applied unchanged to **test**.

| corpus | role | streams | raw rows | anomaly points | test windows | test anomaly rate |
|---|---|---|---|---|---|---|
| **synthetic** (committed generator) | **primary** | 5 | 40,000 | 3,554 | 7,845 | 7.93% |
| **NAB** (numenta/NAB, fetched) | cross-check | 6 | 30,480 | 3,047 | 5,913 | 17.30% |

NAB streams used: `realAWSCloudwatch/{ec2_cpu_utilization_5f5533, ec2_cpu_utilization_24ae8d,
rds_cpu_utilization_e47b3b}`, `artificialWithAnomaly/{art_daily_jumpsup, art_daily_flatmiddle}`,
`realKnownCause/nyc_taxi`, with labels from `labels/combined_windows.json`.

Synthetic is the primary benchmark because NAB's few, large single-window
anomalies per stream make chronological-split point-classification degenerate
(see the NAB numbers below). Both are reported in full.

---

## 1. F1: ensemble vs IsolationForest

```
$ python scripts/eval_f1.py

=== PRIMARY: synthetic corpus (source=synthetic) ===
streams=5 window=32 train=23845 val=7845 test=7845 test_anom_rate=0.0793
model             F1  precision   recall     tp     fp     fn
ensemble      0.6679     0.8050   0.5707    355     86    267
isoforest     0.5852     0.5775   0.5932    369    270    253
delta_f1 = +0.0827  (+8.3 points)  n_test_windows=7845

=== CROSS-CHECK: NAB real corpus (source=nab) ===
streams=6 window=32 train=18101 val=5908 test=5913 test_anom_rate=0.1730
model             F1  precision   recall     tp     fp     fn
ensemble      0.2947     0.1729   0.9990   1022   4890      1
isoforest     0.2596     0.1573   0.7419    759   4065    264
delta_f1 = +0.0351  (+3.5 points)  n_test_windows=5913
```

**Result.** On the primary (synthetic) corpus the ensemble scores **F1 0.6679**
vs IsolationForest **0.5852** — a **+8.3 point** delta over 7,845 labelled test
windows. This is **short of the aspirational +18 point target**; +8.3 is the
real, deterministic delta. On NAB both models are weak (ensemble 0.29, IF 0.26,
+3.5 pts); NAB's single wide windows per stream leave few positive examples in
the chronological train split, so the supervised head collapses toward a
high-recall / low-precision predictor.

### The ensemble beats every one of its components

Same protocol, primary corpus, scoring each signal on its own:

```
$ python - (component breakdown, synthetic corpus)
IsolationForest  F1=0.5852 P=0.577 R=0.593 thr=0.058
AE-only          F1=0.6045 P=0.471 R=0.844 thr=0.572
XGB-only         F1=0.5775 P=0.550 R=0.608 thr=0.060
Ensemble         F1=0.6679 P=0.805 R=0.571 thr=0.422

ENSEMBLE vs IF delta = +8.3 pts
ENSEMBLE vs XGB-only delta = +9.0 pts
```

The autoencoder is high-recall/low-precision, XGBoost is balanced; combining
them (0.6·XGB + 0.4·AE) and re-tuning the threshold yields the high-precision
0.668 that beats AE-only (0.605), XGB-only (0.578) and IsolationForest (0.585).

---

## 2. Throughput: Kafka -> Spark -> ensemble scoring

Pre-load N windowed events into a fresh topic, then drain them through the Spark
scorer in `availableNow` mode. `events/sec = rows_processed / spark_wall_seconds`
(wall time is measured after the Spark session is up, so it excludes JVM start).

```
$ python scripts/bench_throughput.py --model-dir <champion> --events 300000

[throughput] loaded 300000 events in 70.05s (4,283 events/sec producer-side)
[throughput] starting Spark scorer (availableNow drain) ...
{
  "events_loaded": 300000,
  "producer_events_per_sec": 4282.83055002824,
  "spark_rows_processed": 300000,
  "spark_batches": 16,
  "spark_alerts": 13474,
  "spark_wall_seconds": 44.1031653881073,
  "end_to_end_events_per_sec": 6802.232841112509
}

Kafka->Spark->ensemble throughput = 6,802 events/sec (300000 rows in 44.10s across 16 micro-batches)
```

**Result: 6,802 events/sec** end to end (300,000 events scored in 44.1 s across
16 micro-batches, 13,474 alerts emitted). This **exceeds the 5,000 events/sec
target**. Scoring per micro-batch is: `from_json` in Spark -> `toPandas` ->
vectorized featurization -> ensemble `predict` -> alerts produced back to Kafka.
Small backlogs are startup-dominated (2,000 events measured 270 ev/s in a single
batch); the number above is the steady-state figure over a large backlog.

---

## 3. Alert latency

Spawn the scorer in continuous mode (`startingOffsets=latest`), warm up until it
is consuming, then inject labelled anomalies stamped with `emit_ts`. The scorer
stamps `alert_ts` when it publishes each alert; latency = `alert_ts - emit_ts`.

```
$ python scripts/bench_latency.py --model-dir <champion> --rate 200 --anomaly-events 300

{
  "injected_anomalies": 300,
  "alerts_matched": 242,
  "recall_on_injected": 0.8066666666666666,
  "rate_events_per_sec": 200.0,
  "latency_ms_p50": 1589.5,
  "latency_ms_p95": 2134.75,
  "latency_ms_p99": 2197.54,
  "latency_ms_min": 612.0,
  "latency_ms_max": 2210.0,
  "latency_ms_mean": 1448.4380165289256
}

alert latency: p50=1590ms p95=2135ms p99=2198ms (matched 242/300)
```

**Result: p50 = 1,590 ms, p95 = 2,135 ms, p99 = 2,198 ms** (min 612 ms, mean
1,448 ms). **p50 is under the 2 s target; the p95/p99 tail is marginally over**
(~2.1–2.2 s). The floor is one Spark micro-batch cycle on a shared CPU box; the
tail is events that land just after a batch starts and wait for the next one.
242 of 300 injected anomalies were caught (recall 0.807, consistent with the
model's recall on held-out data).

---

## Targets vs measured (honest)

| target | measured | met? |
|---|---|---|
| 5,000 events/sec | **6,802 events/sec** | yes |
| ensemble beats IF by 18 F1 pts | **+8.3 pts** (0.6679 vs 0.5852) | no — real delta is +8.3 |
| alert latency < 2 s | **p50 1.59 s**, p95 2.13 s, p99 2.20 s | partial — p50 yes, tail no |

## Reproduce

```bash
source /home/user/metricsentry_work/.venv/bin/activate
export KAFKA_BROKERS=127.0.0.1:59092

# train + save the serving model
python scripts/train_model.py --model-dir $METRICSENTRY_WORK/models/champion --synthetic

# 1) F1 (synthetic primary + NAB cross-check)
python scripts/eval_f1.py

# 2) throughput
python scripts/bench_throughput.py --model-dir $METRICSENTRY_WORK/models/champion --events 300000

# 3) latency
python scripts/bench_latency.py --model-dir $METRICSENTRY_WORK/models/champion --rate 200 --anomaly-events 300
```
