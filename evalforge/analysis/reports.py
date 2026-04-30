"""Evaluation report generation in Markdown and HTML."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jinja2 import Template

from evalforge.analysis.comparison import MetricDiff, format_comparison_table
from evalforge.analysis.regression import RegressionResult

MARKDOWN_TEMPLATE = """\
# Evaluation Report: {{ run_id }}

**Generated:** {{ timestamp }}

## Summary

- **Models evaluated:** {{ models | join(", ") }}
- **Datasets:** {{ datasets | join(", ") }}
- **Metrics:** {{ metrics | join(", ") }}
- **Total evaluations:** {{ results | length }}

## Results

| Model | Dataset | Metric | Value | Samples | Time (s) |
|-------|---------|--------|-------|---------|----------|
{% for r in results -%}
| {{ r.model_name }} | {{ r.dataset_name }} | {{ r.metric_name }} | {{ "%.4f"|format(r.value) }} | {{ r.samples_evaluated }} | {{ "%.3f"|format(r.elapsed_seconds) }} |
{% endfor %}
{% if regressions %}
## Regression Analysis

{% for reg in regressions -%}
- {{ reg.summary }}
{% endfor %}
{% endif %}
{% if comparison_table %}
## Comparison

{{ comparison_table }}
{% endif %}
"""

HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Eval Report: {{ run_id }}</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; color: #1a1a1a; }
  h1 { border-bottom: 2px solid #2563eb; padding-bottom: 0.5rem; }
  table { border-collapse: collapse; width: 100%; margin: 1rem 0; }
  th, td { padding: 0.5rem; border: 1px solid #e5e7eb; text-align: left; }
  th { background: #f9fafb; font-weight: 600; }
  tr:nth-child(even) { background: #f9fafb; }
  .regression { color: #dc2626; font-weight: 600; }
  .improved { color: #16a34a; font-weight: 600; }
  .summary { background: #eff6ff; padding: 1rem; border-radius: 0.5rem; margin: 1rem 0; }
</style>
</head>
<body>
<h1>Evaluation Report: {{ run_id }}</h1>
<p><em>Generated: {{ timestamp }}</em></p>

<div class="summary">
  <strong>Models:</strong> {{ models | join(", ") }}<br>
  <strong>Datasets:</strong> {{ datasets | join(", ") }}<br>
  <strong>Metrics:</strong> {{ metrics | join(", ") }}<br>
  <strong>Total evaluations:</strong> {{ results | length }}
</div>

<h2>Results</h2>
<table>
<tr><th>Model</th><th>Dataset</th><th>Metric</th><th>Value</th><th>Samples</th><th>Time (s)</th></tr>
{% for r in results -%}
<tr><td>{{ r.model_name }}</td><td>{{ r.dataset_name }}</td><td>{{ r.metric_name }}</td><td>{{ "%.4f"|format(r.value) }}</td><td>{{ r.samples_evaluated }}</td><td>{{ "%.3f"|format(r.elapsed_seconds) }}</td></tr>
{% endfor -%}
</table>

{% if regressions %}
<h2>Regression Analysis</h2>
<ul>
{% for reg in regressions -%}
<li class="{{ 'regression' if reg.is_regression else 'improved' }}">{{ reg.summary }}</li>
{% endfor -%}
</ul>
{% endif %}

</body>
</html>
"""


def generate_report(
    run_id: str,
    results: list[dict[str, Any]],
    regressions: list[RegressionResult] | None = None,
    comparison_diffs: list[MetricDiff] | None = None,
    comparison_labels: tuple[str, str] = ("Baseline", "Current"),
    fmt: str = "markdown",
) -> str:
    """Generate an evaluation report.

    Args:
        run_id: Identifier for this evaluation run.
        results: List of result dicts from ResultStore.
        regressions: Optional regression detection results.
        comparison_diffs: Optional comparison diffs.
        comparison_labels: Labels for comparison columns.
        fmt: Output format — "markdown" or "html".
    """
    models = sorted({r["model_name"] for r in results})
    datasets = sorted({r["dataset_name"] for r in results})
    metrics = sorted({r["metric_name"] for r in results})

    comparison_table = ""
    if comparison_diffs:
        comparison_table = format_comparison_table(
            comparison_diffs, comparison_labels[0], comparison_labels[1]
        )

    context = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "models": models,
        "datasets": datasets,
        "metrics": metrics,
        "results": results,
        "regressions": regressions or [],
        "comparison_table": comparison_table,
    }

    template_str = HTML_TEMPLATE if fmt == "html" else MARKDOWN_TEMPLATE
    template = Template(template_str)
    return template.render(**context)


def save_report(content: str, path: str | Path) -> Path:
    """Write report content to a file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return p
