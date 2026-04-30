# evalforge

A scalable ML model evaluation engine with async parallel execution, statistical regression detection, and a plugin architecture.

`evalforge` provides the infrastructure ML teams need to evaluate hundreds of model variants across multiple benchmarks — fast, reliably, and with automatic regression detection.

## Features

- **Async parallel evaluation** — Evaluate model × dataset × metric combinations concurrently via `asyncio` + `ProcessPoolExecutor`
- **Statistical regression detection** — Bootstrap confidence intervals catch real degradations vs. noise
- **Plugin architecture** — Decorator-based registration for custom models, datasets, and metrics
- **Streaming data** — Batch-yielding dataset loaders that never load entire datasets into memory
- **Structured storage** — SQLite-backed result store with run versioning and full query support
- **Built-in metrics** — Classification (accuracy, precision, recall, F1, AUC-ROC), generation (BLEU, ROUGE-L), and latency (P50/P95/P99)
- **CLI + Python API** — Use from the command line or import directly
- **Report generation** — Markdown and HTML evaluation reports with comparison tables

## Installation

```bash
pip install -e ".[dev]"
```

## Quick Start

### Python API

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from evalforge import Runner, EvalConfig, Registry
from evalforge.core.config import ModelConfig, DatasetConfig, MetricConfig
from evalforge.models.adapter import SklearnAdapter
from evalforge.datasets.loader import ArrayDatasetLoader
from evalforge.storage.backend import ResultStore

import evalforge.metrics.classification  # registers built-in metrics

# Prepare data
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train and register a model
clf = RandomForestClassifier(n_estimators=50, random_state=42)
clf.fit(X_train, y_train)
Registry.register_model("random_forest", SklearnAdapter(clf))

# Register dataset
Registry.register_dataset("iris_test", ArrayDatasetLoader(X_test, y_test, batch_size=16))

# Configure and run
config = EvalConfig(
    models=[ModelConfig(name="random_forest")],
    datasets=[DatasetConfig(name="iris_test")],
    metrics=[MetricConfig(name="accuracy"), MetricConfig(name="f1")],
    run_name="my-eval",
)

store = ResultStore("results.db")
runner = Runner(config, store=store)
results = runner.run_sequential()

for r in results:
    print(f"{r.metric_name}: {r.value:.4f}")
```

### Custom Metrics

```python
from evalforge import metric

@metric("custom_mape")
def mean_absolute_pct_error(y_true, y_pred):
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))
```

### Regression Detection

```python
from evalforge import compare_runs, detect_regressions

baseline = store.get_run_results("run-v1")
candidate = store.get_run_results("run-v2")

regressions = detect_regressions(baseline, candidate, threshold_pct=2.0)
for r in regressions:
    if r.is_regression:
        print(r.summary)
```

### CLI

```bash
# Run evaluation from config
evalforge run eval.yaml --db results.db

# Compare two runs
evalforge compare run-v1 run-v2 --threshold 2.0

# Generate a report
evalforge report run-v2 --format html -o report.html

# List all runs
evalforge list
```

### YAML Config

```yaml
models:
  - random_forest
  - logistic_regression
datasets:
  - name: iris_test
    batch_size: 32
metrics:
  - accuracy
  - f1
  - precision
max_workers: 4
run_name: experiment-001
```

## Architecture

```
evalforge/
  core/
    runner.py        # Async parallel orchestrator (asyncio + ProcessPool)
    registry.py      # Decorator-based plugin registry
    config.py        # YAML config parsing and validation
  metrics/
    base.py          # Metric protocol
    classification.py # Accuracy, F1, Precision, Recall, AUC-ROC
    generation.py    # BLEU, ROUGE-L
    latency.py       # P50/P95/P99 inference latency
  models/
    adapter.py       # Model adapter protocol + sklearn/PyTorch/callable adapters
  datasets/
    loader.py        # Streaming batch loaders (array, CSV)
  storage/
    backend.py       # SQLite result store with run versioning
  analysis/
    regression.py    # Bootstrap CI regression detection
    comparison.py    # Side-by-side metric comparison
    reports.py       # Markdown/HTML report generation
  cli.py             # Click CLI
```

## Running Tests

```bash
pytest tests/ -v
```

## Examples

```bash
# Evaluate sklearn classifiers on Iris
python examples/evaluate_classifier.py

# Compare two model versions and detect regressions
python examples/compare_models.py
```

## License

MIT
