"""Evaluation configuration parsing and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class MetricConfig:
    name: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelConfig:
    name: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    batch_size: int = 64


@dataclass(frozen=True)
class EvalConfig:
    """Top-level evaluation configuration.

    Can be loaded from a YAML file or constructed programmatically::

        config = EvalConfig.from_yaml("eval.yaml")
        config = EvalConfig(
            models=[ModelConfig(name="bert")],
            datasets=[DatasetConfig(name="sst2")],
            metrics=[MetricConfig(name="accuracy")],
        )
    """

    models: list[ModelConfig]
    datasets: list[DatasetConfig]
    metrics: list[MetricConfig]
    max_workers: int = 4
    output_dir: str = "./eval_results"
    run_name: str | None = None
    tags: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> EvalConfig:
        with open(path) as f:
            raw = yaml.safe_load(f)

        return cls._from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> EvalConfig:
        return cls._from_dict(raw)

    @classmethod
    def _from_dict(cls, raw: dict[str, Any]) -> EvalConfig:
        _validate_keys(raw, {"models", "datasets", "metrics"})

        models = [_parse_component(m, ModelConfig) for m in raw["models"]]
        datasets = [_parse_component(d, DatasetConfig) for d in raw["datasets"]]
        metrics = [_parse_component(m, MetricConfig) for m in raw["metrics"]]

        return cls(
            models=models,
            datasets=datasets,
            metrics=metrics,
            max_workers=raw.get("max_workers", 4),
            output_dir=raw.get("output_dir", "./eval_results"),
            run_name=raw.get("run_name"),
            tags=raw.get("tags", {}),
        )


def _validate_keys(raw: dict[str, Any], required: set[str]) -> None:
    missing = required - set(raw)
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")


def _parse_component(entry: str | dict[str, Any], cls: type) -> Any:
    if isinstance(entry, str):
        return cls(name=entry)
    if isinstance(entry, dict):
        name = entry.pop("name", None)
        if name is None:
            raise ValueError(f"Component entry must have a 'name' key: {entry}")
        return cls(name=name, **entry)
    raise TypeError(f"Expected str or dict, got {type(entry)}")
