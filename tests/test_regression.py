"""Tests for regression detection."""

import pytest

from evalforge.analysis.regression import bootstrap_ci, detect_regressions


class TestBootstrapCI:
    def test_tight_ci_on_constant(self):
        import numpy as np

        values = np.ones(100) * 5.0
        lower, upper = bootstrap_ci(values)
        assert lower == pytest.approx(5.0)
        assert upper == pytest.approx(5.0)

    def test_ci_contains_mean(self):
        import numpy as np

        rng = np.random.default_rng(42)
        values = rng.normal(10.0, 1.0, size=200)
        lower, upper = bootstrap_ci(values, confidence=0.95)
        assert lower < 10.0 < upper

    def test_wider_ci_with_higher_confidence(self):
        import numpy as np

        rng = np.random.default_rng(42)
        values = rng.normal(0, 1, size=100)
        _, upper_90 = bootstrap_ci(values, confidence=0.90)
        _, upper_99 = bootstrap_ci(values, confidence=0.99)
        lower_90, _ = bootstrap_ci(values, confidence=0.90)
        lower_99, _ = bootstrap_ci(values, confidence=0.99)
        assert (upper_99 - lower_99) >= (upper_90 - lower_90)


class TestDetectRegressions:
    def test_no_regression_on_improvement(self):
        baseline = [{"model_name": "m", "dataset_name": "d", "metric_name": "accuracy", "value": 0.80}]
        current = [{"model_name": "m", "dataset_name": "d", "metric_name": "accuracy", "value": 0.85}]
        results = detect_regressions(baseline, current)
        assert not any(r.is_regression for r in results)

    def test_regression_on_drop(self):
        baseline = [{"model_name": "m", "dataset_name": "d", "metric_name": "accuracy", "value": 0.90}]
        current = [{"model_name": "m", "dataset_name": "d", "metric_name": "accuracy", "value": 0.70}]
        results = detect_regressions(baseline, current, threshold_pct=1.0)
        assert any(r.is_regression for r in results)

    def test_no_regression_within_threshold(self):
        baseline = [{"model_name": "m", "dataset_name": "d", "metric_name": "accuracy", "value": 0.90}]
        current = [{"model_name": "m", "dataset_name": "d", "metric_name": "accuracy", "value": 0.899}]
        results = detect_regressions(baseline, current, threshold_pct=5.0)
        assert not any(r.is_regression for r in results)

    def test_multiple_metrics(self):
        baseline = [
            {"model_name": "m", "dataset_name": "d", "metric_name": "accuracy", "value": 0.90},
            {"model_name": "m", "dataset_name": "d", "metric_name": "f1", "value": 0.88},
        ]
        current = [
            {"model_name": "m", "dataset_name": "d", "metric_name": "accuracy", "value": 0.91},
            {"model_name": "m", "dataset_name": "d", "metric_name": "f1", "value": 0.60},
        ]
        results = detect_regressions(baseline, current)
        assert len(results) == 2
        regressions = [r for r in results if r.is_regression]
        assert len(regressions) == 1
        assert regressions[0].metric_name == "f1"

    def test_missing_metric_in_current_skipped(self):
        baseline = [{"model_name": "m", "dataset_name": "d", "metric_name": "accuracy", "value": 0.90}]
        current = [{"model_name": "m", "dataset_name": "d", "metric_name": "f1", "value": 0.85}]
        results = detect_regressions(baseline, current)
        assert len(results) == 0


class TestRegressionResultSummary:
    def test_summary_format(self):
        baseline = [{"model_name": "bert", "dataset_name": "sst2", "metric_name": "accuracy", "value": 0.90}]
        current = [{"model_name": "bert", "dataset_name": "sst2", "metric_name": "accuracy", "value": 0.70}]
        results = detect_regressions(baseline, current)
        summary = results[0].summary
        assert "REGRESSION" in summary
        assert "bert" in summary
        assert "accuracy" in summary
