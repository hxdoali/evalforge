"""Tests for the plugin registry."""

import pytest

from evalforge.core.registry import Registry, metric, model_adapter, dataset_loader


@pytest.fixture(autouse=True)
def clean_registry():
    """Clear the registry before each test."""
    Registry.clear()
    yield
    Registry.clear()


class TestRegistryMetrics:
    def test_register_and_retrieve(self):
        @metric("test_accuracy")
        def acc(y_true, y_pred):
            return 1.0

        fn = Registry.get_metric("test_accuracy")
        assert fn(None, None) == 1.0

    def test_duplicate_raises(self):
        @metric("dup_metric")
        def m1(y_true, y_pred):
            return 0.0

        with pytest.raises(ValueError, match="already registered"):
            @metric("dup_metric")
            def m2(y_true, y_pred):
                return 0.0

    def test_missing_raises(self):
        with pytest.raises(KeyError, match="not found"):
            Registry.get_metric("nonexistent")

    def test_list_metrics(self):
        @metric("m1")
        def m1(y, p):
            return 0.0

        @metric("m2")
        def m2(y, p):
            return 0.0

        assert sorted(Registry.list_metrics()) == ["m1", "m2"]


class TestRegistryModels:
    def test_register_model(self):
        @model_adapter("test_model")
        class FakeModel:
            def predict(self, x):
                return x

        model = Registry.get_model("test_model")
        assert model is FakeModel

    def test_list_models(self):
        Registry.register_model("a", "model_a")
        Registry.register_model("b", "model_b")
        assert sorted(Registry.list_models()) == ["a", "b"]


class TestRegistryDatasets:
    def test_register_dataset(self):
        @dataset_loader("test_ds")
        def load():
            return iter([])

        fn = Registry.get_dataset("test_ds")
        assert fn is not None
