"""Measure /predict latency against a running API (p50 / p95 / p99).

Run with the stack up and a model loaded:
  python -m fraud.serving.benchmark                       # batch sizes 1 and 1000
  python -m fraud.serving.benchmark --batch-sizes 1 100 1000 --requests 200

Timing is client-side round trip (HTTP + JSON + model), so it is what a caller of
the API actually waits. The server-side model time alone is in the Prometheus
histogram fraud_predict_latency_seconds.

Rows are sampled from data/processed/train.csv, never test.csv (reserved for
production validation). Every request is also written to the prediction log, and
because the rows come from the training distribution they do not look like drift
to the Evidently report, which uses train.csv as its reference.
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import requests

from fraud import config


def percentiles(latencies_ms: list[float]) -> dict[str, float]:
    """Return p50, p95 and p99 of a list of latencies, in milliseconds."""
    values = np.asarray(latencies_ms, dtype=float)
    return {f"p{q}": float(np.percentile(values, q)) for q in (50, 95, 99)}


def time_requests(url: str, rows: list[dict], n_requests: int, warmup: int = 5) -> list[float]:
    """POST the same batch n_requests times and return each round trip in ms.

    The first `warmup` requests are sent but not timed: the first calls pay one-off
    costs (connection setup, lazy imports, model caches) that would skew p95.
    """
    session = requests.Session()  # reuse one connection, like a real client would
    payload = {"transactions": rows}
    latencies = []
    for i in range(warmup + n_requests):
        start = time.perf_counter()
        resp = session.post(f"{url}/predict", json=payload, timeout=60)
        elapsed_ms = (time.perf_counter() - start) * 1000
        resp.raise_for_status()  # a 4xx/5xx would make the timing meaningless
        if i >= warmup:
            latencies.append(elapsed_ms)
    return latencies


def main() -> None:
    """Benchmark each batch size and print a small latency table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=os.getenv("FRAUD_API_URL", "http://localhost:8000"))
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 1000])
    parser.add_argument("--requests", type=int, default=100, help="timed requests per batch size")
    args = parser.parse_args()

    health = requests.get(f"{args.url}/health", timeout=10).json()
    if health.get("status") != "ok":
        raise SystemExit(f"API has no model loaded ({health}). Train, then POST /reload first.")

    train = pd.read_csv(config.TRAIN_PATH)[config.FEATURES]
    print(f"Model version {health['model_version']}, {args.requests} timed requests per batch size")
    print(f"{'batch':>6} {'p50 ms':>8} {'p95 ms':>8} {'p99 ms':>8}")
    for size in args.batch_sizes:
        rows = train.sample(size, random_state=config.RANDOM_STATE).to_dict(orient="records")
        stats = percentiles(time_requests(args.url, rows, args.requests))
        print(f"{size:>6} {stats['p50']:>8.1f} {stats['p95']:>8.1f} {stats['p99']:>8.1f}")


if __name__ == "__main__":
    main()
