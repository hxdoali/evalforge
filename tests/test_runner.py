"""Tests for the evaluation runner."""

import numpy as np
import pytest

from evalforge.core.config import EvalConfig, ModelConfig, DatasetConfig, MetricConfig
from evalforge.core.registry import Registry
from evalforge.core.runner import Runner
from evalforge.core.types import EvalResult
from evalforge.datasets.loader import ArrayDatasetLoader
from evalforge.models.adapter import CallableAdapter


@pytest.fixture(autouse=True)
def setup_registry():
    """Register a simple model, dataset, and metric for testing."""
    Registry.clear()

    adapter = CallableAdapter(lambda x: (x.sum(axis=1) > 0).astype(int))
    Registry.register_model("test_model", adapter)

    rng = np.random.default_rng(42)
    X = rng.standard_normal((100, 4))
    y = (X.sum(axis=1) > 0).astype(int)
    loader = ArrayDatasetLoader(X, y, batch_size=32)
    Registry.register_dataset("test_dataset", loader)

    def simple_accuracy(y_true, y_pred):
        return float(np.mean(y_true == y_pred))
    Registry.register_metric("test_accuracy", simple_accuracy)

    yield
    Registry.clear()


class TestRunner:
    def test_run_sequential(self):
        config = EvalConfig(
            models=[ModelConfig(name="test_model")],
            datasets=[DatasetConfig(name="test_dataset")],
            metrics=[MetricConfig(name="test_accuracy")],
        )
        runner = Runner(config)
        results = runner.run_sequential()

        assert len(results) == 1
        assert results[0].model_name == "test_model"
        assert results[0].dataset_name == "test_dataset"
        assert results[0].metric_name == "test_accuracy"
        assert results[0].value == pytest.approx(1.0)
        assert results[0].samples_evaluated == 100
        assert results[0].elapsed_seconds > 0

    def test_run_multiple_metrics(self):
        def always_half(y_true, y_pred):
            return 0.5

        Registry.register_metric("half_metric", always_half)

        config = EvalConfig(
            models=[ModelConfig(name="test_model")],
            datasets=[DatasetConfig(name="test_dataset")],
            metrics=[
                MetricConfig(name="test_accuracy"),
                MetricConfig(name="half_metric"),
            ],
        )
        runner = Runner(config)
        results = runner.run_sequential()
        assert len(results) == 2

        values = {r.metric_name: r.value for r in results}
        assert values["test_accuracy"] == pytest.approx(1.0)
        assert values["half_metric"] == pytest.approx(0.5)

    def test_run_with_store(self, tmp_path):
        from evalforge.storage.backend import ResultStore

        store = ResultStore(tmp_path / "test.db")
        config = EvalConfig(
            models=[ModelConfig(name="test_model")],
            datasets=[DatasetConfig(name="test_dataset")],
            metrics=[MetricConfig(name="test_accuracy")],
        )
        runner = Runner(config, store=store)
        results = runner.run_sequential()

        stored = store.get_run_results(runner.run_id)
        assert len(stored) == 1
        assert stored[0]["value"] == pytest.approx(1.0)
        store.close()


class TestConfig:
    def test_from_dict(self):
        raw = {
            "models": ["bert", "gpt"],
            "datasets": [{"name": "sst2", "batch_size": 32}],
            "metrics": ["accuracy"],
            "max_workers": 2,
        }
        config = EvalConfig.from_dict(raw)
        assert len(config.models) == 2
        assert config.models[0].name == "bert"
        assert config.datasets[0].batch_size == 32
        assert config.max_workers == 2

    def test_missing_key_raises(self):
        with pytest.raises(ValueError, match="Missing"):
            EvalConfig.from_dict({"models": ["a"]})

    def test_from_yaml(self, tmp_path):
        yaml_content = """
models:
  - bert
datasets:
  - name: sst2
    batch_size: 32
metrics:
  - accuracy
  - f1
"""
        p = tmp_path / "eval.yaml"
        p.write_text(yaml_content)
        config = EvalConfig.from_yaml(p)
        assert len(config.metrics) == 2
