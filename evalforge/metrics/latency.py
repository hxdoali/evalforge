"""Inference latency and throughput metrics."""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np

from evalforge.core.registry import metric


@metric("latency_p50")
def latency_p50(y_true: np.ndarray, y_pred: np.ndarray, **kwargs: Any) -> float:
    """P50 (median) latency. Expects kwargs['latencies'] as a list of per-sample times."""
    latencies = kwargs.get("latencies")
    if latencies is None:
        return 0.0
    return float(np.percentile(latencies, 50))


@metric("latency_p95")
def latency_p95(y_true: np.ndarray, y_pred: np.ndarray, **kwargs: Any) -> float:
    """P95 latency."""
    latencies = kwargs.get("latencies")
    if latencies is None:
        return 0.0
    return float(np.percentile(latencies, 95))


@metric("latency_p99")
def latency_p99(y_true: np.ndarray, y_pred: np.ndarray, **kwargs: Any) -> float:
    """P99 latency."""
    latencies = kwargs.get("latencies")
    if latencies is None:
        return 0.0
    return float(np.percentile(latencies, 99))


def benchmark_inference(
    predict_fn: Callable,
    inputs: list[Any],
    warmup_runs: int = 5,
    n_runs: int = 100,
) -> dict[str, float]:
    """Benchmark a prediction function's latency and throughput.

    Returns dict with p50, p95, p99 latencies (in ms) and throughput (samples/sec).
    """
    for _ in range(warmup_runs):
        predict_fn(inputs[0] if inputs else None)

    latencies: list[float] = []
    for inp in inputs[:n_runs]:
        start = time.perf_counter()
        predict_fn(inp)
        elapsed = time.perf_counter() - start
        latencies.append(elapsed * 1000)

    lat = np.array(latencies)
    total_time_sec = sum(latencies) / 1000
    throughput = len(latencies) / total_time_sec if total_time_sec > 0 else 0.0

    return {
        "p50_ms": float(np.percentile(lat, 50)),
        "p95_ms": float(np.percentile(lat, 95)),
        "p99_ms": float(np.percentile(lat, 99)),
        "mean_ms": float(np.mean(lat)),
        "std_ms": float(np.std(lat)),
        "throughput_per_sec": round(throughput, 2),
        "n_samples": len(latencies),
    }
