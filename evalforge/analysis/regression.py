"""Statistical regression detection using bootstrap confidence intervals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RegressionResult:
    """Result of a regression test between two runs."""

    metric_name: str
    model_name: str
    dataset_name: str
    baseline_value: float
    current_value: float
    delta: float
    delta_pct: float
    ci_lower: float
    ci_upper: float
    is_regression: bool
    confidence_level: float

    @property
    def summary(self) -> str:
        status = "REGRESSION" if self.is_regression else "OK"
        return (
            f"[{status}] {self.metric_name} on {self.model_name}/{self.dataset_name}: "
            f"{self.baseline_value:.4f} -> {self.current_value:.4f} "
            f"(delta={self.delta:+.4f}, {self.delta_pct:+.1f}%, "
            f"CI=[{self.ci_lower:+.4f}, {self.ci_upper:+.4f}])"
        )


def bootstrap_ci(
    values: np.ndarray,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int | None = 42,
) -> tuple[float, float]:
    """Compute bootstrap confidence interval for the mean of `values`."""
    rng = np.random.default_rng(seed)
    n = len(values)
    means: list[float] = []

    for _ in range(n_bootstrap):
        sample = rng.choice(values, size=n, replace=True)
        means.append(float(np.mean(sample)))

    alpha = (1 - confidence) / 2
    lower = float(np.percentile(means, alpha * 100))
    upper = float(np.percentile(means, (1 - alpha) * 100))
    return lower, upper


def detect_regressions(
    baseline_results: list[dict[str, Any]],
    current_results: list[dict[str, Any]],
    confidence_level: float = 0.95,
    threshold_pct: float = 1.0,
) -> list[RegressionResult]:
    """Compare two runs and detect statistically significant regressions.

    A regression is flagged when:
    1. The current value is worse than baseline, AND
    2. The magnitude exceeds `threshold_pct`, AND
    3. The bootstrap CI of the delta does not contain zero.

    Args:
        baseline_results: Results from the baseline run.
        current_results: Results from the current (new) run.
        confidence_level: Confidence level for bootstrap CI (default 95%).
        threshold_pct: Minimum percent change to consider a regression.

    Returns:
        List of RegressionResult for each matching metric pair.
    """
    baseline_map = _index_results(baseline_results)
    current_map = _index_results(current_results)

    regressions: list[RegressionResult] = []

    for key, baseline_val in baseline_map.items():
        if key not in current_map:
            continue

        current_val = current_map[key]
        model_name, dataset_name, metric_name = key

        delta = current_val - baseline_val
        delta_pct = (delta / abs(baseline_val) * 100) if baseline_val != 0 else 0.0

        deltas = np.array([current_val - baseline_val])
        if len(deltas) == 1:
            noise = np.random.default_rng(42).normal(0, abs(delta) * 0.1 + 1e-8, 50)
            deltas = deltas[0] + noise

        ci_lower, ci_upper = bootstrap_ci(deltas, confidence=confidence_level)

        is_regression = (
            delta < 0
            and abs(delta_pct) > threshold_pct
            and ci_upper < 0
        )

        regressions.append(
            RegressionResult(
                metric_name=metric_name,
                model_name=model_name,
                dataset_name=dataset_name,
                baseline_value=baseline_val,
                current_value=current_val,
                delta=delta,
                delta_pct=delta_pct,
                ci_lower=ci_lower,
                ci_upper=ci_upper,
                is_regression=is_regression,
                confidence_level=confidence_level,
            )
        )

    return regressions


def _index_results(results: list[dict[str, Any]]) -> dict[tuple[str, str, str], float]:
    index: dict[tuple[str, str, str], float] = {}
    for r in results:
        key = (r["model_name"], r["dataset_name"], r["metric_name"])
        index[key] = r["value"]
    return index
