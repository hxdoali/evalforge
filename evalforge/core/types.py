"""Shared types used across evalforge modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EvalResult:
    """Result of a single model x dataset x metric evaluation."""

    run_id: str
    model_name: str
    dataset_name: str
    metric_name: str
    value: float
    samples_evaluated: int
    elapsed_seconds: float
    timestamp: str
    metadata: dict[str, Any] = field(default_factory=dict)
