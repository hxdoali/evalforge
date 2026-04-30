"""Plugin registry with decorator-based registration for models, datasets, and metrics."""

from __future__ import annotations

import functools
from typing import Any, Callable


class Registry:
    """Central registry for evaluation components.

    Supports decorator-based registration so users can plug in custom
    models, metrics, and dataset loaders without modifying library code.
    """

    _metrics: dict[str, Callable] = {}
    _models: dict[str, Any] = {}
    _datasets: dict[str, Callable] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls._metrics = {}
        cls._models = {}
        cls._datasets = {}

    @classmethod
    def register_metric(cls, name: str, fn: Callable) -> None:
        if name in cls._metrics:
            raise ValueError(f"Metric '{name}' is already registered")
        cls._metrics[name] = fn

    @classmethod
    def register_model(cls, name: str, adapter: Any) -> None:
        if name in cls._models:
            raise ValueError(f"Model '{name}' is already registered")
        cls._models[name] = adapter

    @classmethod
    def register_dataset(cls, name: str, loader: Callable) -> None:
        if name in cls._datasets:
            raise ValueError(f"Dataset '{name}' is already registered")
        cls._datasets[name] = loader

    @classmethod
    def get_metric(cls, name: str) -> Callable:
        if name not in cls._metrics:
            raise KeyError(f"Metric '{name}' not found. Available: {list(cls._metrics)}")
        return cls._metrics[name]

    @classmethod
    def get_model(cls, name: str) -> Any:
        if name not in cls._models:
            raise KeyError(f"Model '{name}' not found. Available: {list(cls._models)}")
        return cls._models[name]

    @classmethod
    def get_dataset(cls, name: str) -> Callable:
        if name not in cls._datasets:
            raise KeyError(f"Dataset '{name}' not found. Available: {list(cls._datasets)}")
        return cls._datasets[name]

    @classmethod
    def list_metrics(cls) -> list[str]:
        return list(cls._metrics)

    @classmethod
    def list_models(cls) -> list[str]:
        return list(cls._models)

    @classmethod
    def list_datasets(cls) -> list[str]:
        return list(cls._datasets)

    @classmethod
    def clear(cls) -> None:
        cls._metrics.clear()
        cls._models.clear()
        cls._datasets.clear()


def metric(name: str) -> Callable:
    """Decorator to register a metric function.

    Usage::

        @metric("accuracy")
        def accuracy(y_true, y_pred):
            return (y_true == y_pred).mean()
    """
    def decorator(fn: Callable) -> Callable:
        Registry.register_metric(name, fn)

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)
        return wrapper
    return decorator


def model_adapter(name: str) -> Callable:
    """Decorator to register a model adapter."""
    def decorator(cls_or_fn: Any) -> Any:
        Registry.register_model(name, cls_or_fn)
        return cls_or_fn
    return decorator


def dataset_loader(name: str) -> Callable:
    """Decorator to register a dataset loader."""
    def decorator(fn: Callable) -> Callable:
        Registry.register_dataset(name, fn)

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)
        return wrapper
    return decorator
