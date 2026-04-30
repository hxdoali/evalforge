"""Side-by-side metric comparison between evaluation runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MetricDiff:
    """Difference in a single metric between two runs."""

    model_name: str
    dataset_name: str
    metric_name: str
    value_a: float
    value_b: float
    delta: float
    delta_pct: float
    improved: bool


def compare_runs(
    results_a: list[dict[str, Any]],
    results_b: list[dict[str, Any]],
    higher_is_better: set[str] | None = None,
) -> list[MetricDiff]:
    """Compare metrics between two runs.

    Args:
        results_a: Results from run A (baseline).
        results_b: Results from run B (candidate).
        higher_is_better: Set of metric names where higher = better.
            Defaults to common metrics like accuracy, f1, etc.

    Returns:
        Sorted list of MetricDiff objects.
    """
    if higher_is_better is None:
        higher_is_better = {"accuracy", "precision", "recall", "f1", "auc_roc", "bleu", "rouge_l"}

    index_a = _index(results_a)
    index_b = _index(results_b)

    all_keys = sorted(set(index_a) | set(index_b))
    diffs: list[MetricDiff] = []

    for key in all_keys:
        if key not in index_a or key not in index_b:
            continue

        model, dataset, metric = key
        va = index_a[key]
        vb = index_b[key]
        delta = vb - va
        delta_pct = (delta / abs(va) * 100) if va != 0 else 0.0

        if metric in higher_is_better:
            improved = delta > 0
        else:
            improved = delta < 0

        diffs.append(
            MetricDiff(
                model_name=model,
                dataset_name=dataset,
                metric_name=metric,
                value_a=va,
                value_b=vb,
                delta=delta,
                delta_pct=delta_pct,
                improved=improved,
            )
        )

    return diffs


def format_comparison_table(
    diffs: list[MetricDiff],
    run_a_name: str = "Run A",
    run_b_name: str = "Run B",
) -> str:
    """Format comparison results as a markdown table."""
    lines = [
        f"| Model | Dataset | Metric | {run_a_name} | {run_b_name} | Delta | Delta % | Status |",
        "|-------|---------|--------|---------|---------|-------|---------|--------|",
    ]
    for d in diffs:
        status = "improved" if d.improved else "regressed" if d.delta != 0 else "unchanged"
        lines.append(
            f"| {d.model_name} | {d.dataset_name} | {d.metric_name} "
            f"| {d.value_a:.4f} | {d.value_b:.4f} "
            f"| {d.delta:+.4f} | {d.delta_pct:+.1f}% | {status} |"
        )
    return "\n".join(lines)


def _index(results: list[dict[str, Any]]) -> dict[tuple[str, str, str], float]:
    out: dict[tuple[str, str, str], float] = {}
    for r in results:
        key = (r["model_name"], r["dataset_name"], r["metric_name"])
        out[key] = r["value"]
    return out
