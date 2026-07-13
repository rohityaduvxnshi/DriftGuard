"""Measure p50/p95/p99 inference latency on CPU — real numbers, this machine.

Two measurements:
  [model-only]   raw XGBoost single-row predict (pure inference cost)
  [http]         end-to-end POST /predict against a running server (adds FastAPI
                 validation + JSON serialization + network loopback)

Usage:
  python -m scripts.benchmark_latency --n 2000
  python -m scripts.benchmark_latency --n 1000 --http http://127.0.0.1:8000/predict
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request

import numpy as np

from src import data
from src.train import load_model


def _percentiles(lat_ms: list[float]) -> dict:
    a = np.array(lat_ms)
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
    }


def _sample_payload() -> dict:
    _, _, te = data.chronological_split(data.load_dataset())
    return json.loads(te[data.FEATURES].iloc[[0]].to_json(orient="records"))[0]


def bench_model(n: int, warmup: int = 100) -> dict:
    model = load_model()
    import pandas as pd

    X = pd.DataFrame([_sample_payload()])[data.FEATURES]
    for _ in range(warmup):
        model.predict(X)
    lat = []
    for _ in range(n):
        t = time.perf_counter()
        model.predict(X)
        lat.append((time.perf_counter() - t) * 1000)
    return _percentiles(lat)


def bench_http(url: str, n: int, warmup: int = 50) -> dict:
    payload = json.dumps(_sample_payload()).encode()

    def call():
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}
        )
        urllib.request.urlopen(req, timeout=10).read()

    for _ in range(warmup):
        call()
    lat = []
    for _ in range(n):
        t = time.perf_counter()
        call()
        lat.append((time.perf_counter() - t) * 1000)
    return _percentiles(lat)


def _fmt(tag: str, p: dict) -> str:
    return (
        f"[{tag}] n={p['n']}  p50={p['p50']:.3f}ms  p95={p['p95']:.3f}ms  "
        f"p99={p['p99']:.3f}ms  mean={p['mean']:.3f}ms  max={p['max']:.3f}ms"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--http", default=None, help="POST /predict URL")
    args = ap.parse_args()

    print(_fmt("model-only", bench_model(args.n)))
    if args.http:
        print(_fmt("http /predict", bench_http(args.http, min(args.n, 1000))))
