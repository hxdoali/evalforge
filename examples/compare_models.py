"""Example: Compare two model versions and detect regressions.

Demonstrates the full workflow:
1. Evaluate a baseline model
2. Evaluate a candidate model
3. Compare results and detect regressions
4. Generate a report

Usage:
    python examples/compare_models.py
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from evalforge.analysis.comparison import compare_runs, format_comparison_table
from evalforge.analysis.regression import detect_regressions
from evalforge.analysis.reports import generate_report, save_report
from evalforge.core.config import DatasetConfig, EvalConfig, MetricConfig, ModelConfig
from evalforge.core.registry import Registry
from evalforge.core.runner import Runner
from evalforge.datasets.loader import ArrayDatasetLoader
from evalforge.models.adapter import SklearnAdapter
from evalforge.storage.backend import ResultStore

import evalforge.metrics.classification  # noqa: F401


def main() -> None:
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # --- Baseline: well-tuned model ---
    rf_good = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_good.fit(X_train, y_train)
    Registry.register_model("rf_v1", SklearnAdapter(rf_good))

    # --- Candidate: intentionally worse model (simulates a regression) ---
    rf_bad = RandomForestClassifier(n_estimators=2, max_depth=1, random_state=42)
    rf_bad.fit(X_train, y_train)
    Registry.register_model("rf_v2", SklearnAdapter(rf_bad))

    loader = ArrayDatasetLoader(X_test, y_test, batch_size=16)
    Registry.register_dataset("iris_test", loader)

    store = ResultStore("comparison_results.db")

    # --- Run baseline ---
    config_v1 = EvalConfig(
        models=[ModelConfig(name="rf_v1")],
        datasets=[DatasetConfig(name="iris_test")],
        metrics=[MetricConfig(name="accuracy"), MetricConfig(name="f1")],
        run_name="baseline-v1",
    )
    runner_v1 = Runner(config_v1, store=store)
    results_v1 = runner_v1.run_sequential()
    print("Baseline evaluation complete.")

    # --- Run candidate ---
    config_v2 = EvalConfig(
        models=[ModelConfig(name="rf_v2")],
        datasets=[DatasetConfig(name="iris_test")],
        metrics=[MetricConfig(name="accuracy"), MetricConfig(name="f1")],
        run_name="candidate-v2",
    )
    runner_v2 = Runner(config_v2, store=store)
    results_v2 = runner_v2.run_sequential()
    print("Candidate evaluation complete.\n")

    # --- Compare ---
    stored_v1 = store.get_run_results("baseline-v1")
    stored_v2 = store.get_run_results("candidate-v2")

    # Normalize model names for comparison
    for r in stored_v1:
        r["model_name"] = "model"
    for r in stored_v2:
        r["model_name"] = "model"

    diffs = compare_runs(stored_v1, stored_v2)
    print(format_comparison_table(diffs, "baseline-v1", "candidate-v2"))
    print()

    # --- Regression detection ---
    regressions = detect_regressions(stored_v1, stored_v2)
    flagged = [r for r in regressions if r.is_regression]

    if flagged:
        print(f"REGRESSIONS DETECTED ({len(flagged)}):")
        for r in flagged:
            print(f"  {r.summary}")
    else:
        print("No regressions detected.")

    # --- Generate report ---
    report = generate_report(
        "candidate-v2",
        stored_v2,
        regressions=regressions,
        comparison_diffs=diffs,
        comparison_labels=("baseline-v1", "candidate-v2"),
        fmt="markdown",
    )
    path = save_report(report, "eval_report.md")
    print(f"\nReport saved to: {path}")

    store.close()


if __name__ == "__main__":
    main()
