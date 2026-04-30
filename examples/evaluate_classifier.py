"""Example: Evaluate a scikit-learn classifier on the Iris dataset.

Demonstrates registering a model, dataset, and running evaluation
with built-in classification metrics.

Usage:
    python examples/evaluate_classifier.py
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from evalforge.core.config import DatasetConfig, EvalConfig, MetricConfig, ModelConfig
from evalforge.core.registry import Registry
from evalforge.core.runner import Runner
from evalforge.datasets.loader import ArrayDatasetLoader
from evalforge.models.adapter import SklearnAdapter
from evalforge.storage.backend import ResultStore

import evalforge.metrics.classification  # noqa: F401  (registers metrics)


def main() -> None:
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    rf = RandomForestClassifier(n_estimators=50, random_state=42)
    rf.fit(X_train, y_train)
    Registry.register_model("random_forest", SklearnAdapter(rf))

    lr = LogisticRegression(max_iter=200, random_state=42)
    lr.fit(X_train, y_train)
    Registry.register_model("logistic_regression", SklearnAdapter(lr))

    loader = ArrayDatasetLoader(X_test, y_test, batch_size=16)
    Registry.register_dataset("iris_test", loader)

    config = EvalConfig(
        models=[
            ModelConfig(name="random_forest"),
            ModelConfig(name="logistic_regression"),
        ],
        datasets=[DatasetConfig(name="iris_test")],
        metrics=[
            MetricConfig(name="accuracy"),
            MetricConfig(name="precision"),
            MetricConfig(name="recall"),
            MetricConfig(name="f1"),
        ],
        run_name="iris-eval-v1",
    )

    store = ResultStore("example_results.db")
    runner = Runner(config, store=store)
    results = runner.run_sequential()

    print(f"\n{'='*60}")
    print(f"  Evaluation Run: {runner.run_id}")
    print(f"{'='*60}\n")

    for r in results:
        print(f"  {r.model_name:25s} | {r.metric_name:12s} | {r.value:.4f} | {r.elapsed_seconds:.3f}s")

    print(f"\n  Total: {len(results)} evaluations")
    print(f"  Results stored in: example_results.db")
    store.close()


if __name__ == "__main__":
    main()
