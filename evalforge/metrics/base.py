"""Base metric protocol and utilities."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Metric(Protocol):
    """Protocol that all metric functions must satisfy.

    A metric takes ground-truth and predicted arrays and returns a scalar score.
    """

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray, **kwargs: Any) -> float: ...


def validate_inputs(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate and coerce metric inputs to numpy arrays."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError(
            f"Shape mismatch: y_true has {y_true.shape[0]} samples, "
            f"y_pred has {y_pred.shape[0]} samples"
        )
    if y_true.shape[0] == 0:
        raise ValueError("Cannot compute metric on empty arrays")
    return y_true, y_pred
