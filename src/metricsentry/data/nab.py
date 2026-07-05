"""Fetch a slice of the Numenta Anomaly Benchmark (NAB) corpus.

NAB stores each stream as a CSV (timestamp,value) under data/<group>/<file>.csv
and labels the anomalies as time *windows* in labels/combined_windows.json. We
pull a handful of streams from raw.githubusercontent.com and convert the
combined windows into per-timestamp binary labels.

If the network is unavailable the caller falls back to the committed synthetic
generator; nothing here raises on import.
"""
from __future__ import annotations

import io
import json
from datetime import datetime

import pandas as pd
import requests

RAW = "https://raw.githubusercontent.com/numenta/NAB/master"

# A small, representative subset (real-world + artificial-with-anomaly groups).
DEFAULT_FILES = [
    "realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv",
    "realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv",
    "realAWSCloudwatch/rds_cpu_utilization_e47b3b.csv",
    "artificialWithAnomaly/art_daily_jumpsup.csv",
    "artificialWithAnomaly/art_daily_flatmiddle.csv",
    "realKnownCause/nyc_taxi.csv",
]


def _get(url: str, timeout: int = 30) -> requests.Response:
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r


def fetch_labels(timeout: int = 30) -> dict[str, list[list[str]]]:
    url = f"{RAW}/labels/combined_windows.json"
    return json.loads(_get(url, timeout).text)


def fetch_stream(rel_path: str, windows: list[list[str]], timeout: int = 30) -> pd.DataFrame:
    """Return dataframe with timestamp,value,is_anomaly for one NAB stream."""
    url = f"{RAW}/data/{rel_path}"
    csv = _get(url, timeout).text
    df = pd.read_csv(io.StringIO(csv), parse_dates=["timestamp"])
    df["is_anomaly"] = 0
    for w in windows:
        s = datetime.fromisoformat(w[0])
        e = datetime.fromisoformat(w[1])
        mask = (df["timestamp"] >= s) & (df["timestamp"] <= e)
        df.loc[mask, "is_anomaly"] = 1
    return df[["timestamp", "value", "is_anomaly"]]


def fetch_corpus(files: list[str] | None = None, timeout: int = 30):
    """Fetch several NAB streams. Returns (dict[name -> df], labels_dict).

    Raises on network failure so the caller can fall back to synthetic.
    """
    files = files or DEFAULT_FILES
    labels = fetch_labels(timeout)
    out: dict[str, pd.DataFrame] = {}
    for rel in files:
        wins = labels.get(rel, [])
        out[rel] = fetch_stream(rel, wins, timeout)
    return out, labels


if __name__ == "__main__":
    corpus, _ = fetch_corpus()
    for name, df in corpus.items():
        print(f"{name}: rows={len(df)} anomalies={int(df.is_anomaly.sum())}")
