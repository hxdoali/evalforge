"""evalforge — A scalable ML model evaluation engine."""

__version__ = "0.1.0"

from evalforge.core.registry import Registry, metric, model_adapter, dataset_loader
from evalforge.core.runner import Runner
from evalforge.core.config import EvalConfig
from evalforge.core.types import EvalResult
from evalforge.models.adapter import ModelAdapter
from evalforge.datasets.loader import DatasetLoader
from evalforge.storage.backend import ResultStore
from evalforge.analysis.comparison import compare_runs
from evalforge.analysis.regression import detect_regressions

__all__ = [
    "Registry",
    "Runner",
    "EvalConfig",
    "ModelAdapter",
    "DatasetLoader",
    "ResultStore",
    "metric",
    "model_adapter",
    "dataset_loader",
    "compare_runs",
    "detect_regressions",
]
