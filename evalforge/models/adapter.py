"""Model adapter protocol and built-in adapters."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class ModelAdapter(Protocol):
    """Protocol for model adapters.

    Any object with a `predict` method can serve as a model adapter,
    making it easy to wrap PyTorch, sklearn, or custom models.
    """

    def predict(self, x: Any) -> np.ndarray: ...


class SklearnAdapter:
    """Adapter wrapping a scikit-learn estimator."""

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def predict(self, x: Any) -> np.ndarray:
        return np.asarray(self.estimator.predict(x))

    def predict_proba(self, x: Any) -> np.ndarray:
        return np.asarray(self.estimator.predict_proba(x))


class CallableAdapter:
    """Adapter wrapping any callable (function, lambda, or model with __call__)."""

    def __init__(self, fn: Any) -> None:
        self._fn = fn

    def predict(self, x: Any) -> np.ndarray:
        return np.asarray(self._fn(x))


class PyTorchAdapter:
    """Adapter wrapping a PyTorch nn.Module for CPU inference."""

    def __init__(self, module: Any, postprocess: Any = None) -> None:
        self.module = module
        self.postprocess = postprocess
        self.module.eval()

    def predict(self, x: Any) -> np.ndarray:
        import torch

        with torch.no_grad():
            if not isinstance(x, torch.Tensor):
                x = torch.tensor(x, dtype=torch.float32)
            output = self.module(x)
            if self.postprocess:
                output = self.postprocess(output)
            if isinstance(output, torch.Tensor):
                return output.cpu().numpy()
            return np.asarray(output)
