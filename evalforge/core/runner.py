"""Async parallel evaluation orchestrator."""

from __future__ import annotations

import asyncio
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from evalforge.core.config import EvalConfig
from evalforge.core.registry import Registry
from evalforge.core.types import EvalResult

__all__ = ["Runner", "EvalResult"]


def _evaluate_single(
    model_name: str,
    dataset_name: str,
    metric_name: str,
    run_id: str,
) -> EvalResult:
    """Run one (model, dataset, metric) evaluation in a worker process."""
    model = Registry.get_model(model_name)
    dataset_loader = Registry.get_dataset(dataset_name)
    metric_fn = Registry.get_metric(metric_name)

    all_y_true: list[np.ndarray] = []
    all_y_pred: list[np.ndarray] = []
    total_samples = 0

    start = time.perf_counter()

    for batch in dataset_loader():
        x_batch, y_batch = batch
        y_pred = model.predict(x_batch)
        all_y_true.append(np.asarray(y_batch))
        all_y_pred.append(np.asarray(y_pred))
        total_samples += len(y_batch)

    y_true_all = np.concatenate(all_y_true)
    y_pred_all = np.concatenate(all_y_pred)
    score = metric_fn(y_true_all, y_pred_all)
    elapsed = time.perf_counter() - start

    return EvalResult(
        run_id=run_id,
        model_name=model_name,
        dataset_name=dataset_name,
        metric_name=metric_name,
        value=float(score),
        samples_evaluated=total_samples,
        elapsed_seconds=round(elapsed, 4),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


class Runner:
    """Async parallel evaluation runner.

    Evaluates all (model x dataset x metric) combinations concurrently
    using a process pool, then stores results.

    Usage::

        runner = Runner(config)
        results = await runner.run()
        # or synchronously:
        results = runner.run_sync()
    """

    def __init__(
        self,
        config: EvalConfig,
        store: ResultStore | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.run_id = config.run_name or f"run-{uuid.uuid4().hex[:8]}"

    async def run(self) -> list[EvalResult]:
        """Execute all evaluations concurrently."""
        loop = asyncio.get_running_loop()

        tasks: list[tuple[str, str, str]] = []
        for m in self.config.models:
            for d in self.config.datasets:
                for metric in self.config.metrics:
                    tasks.append((m.name, d.name, metric.name))

        results: list[EvalResult] = []
        with ProcessPoolExecutor(max_workers=self.config.max_workers) as pool:
            futures = [
                loop.run_in_executor(
                    pool,
                    _evaluate_single,
                    model_name,
                    dataset_name,
                    metric_name,
                    self.run_id,
                )
                for model_name, dataset_name, metric_name in tasks
            ]
            results = await asyncio.gather(*futures)

        if self.store:
            for r in results:
                self.store.save_result(r)

        return list(results)

    def run_sync(self) -> list[EvalResult]:
        """Synchronous wrapper around async run."""
        return asyncio.run(self.run())

    def run_sequential(self) -> list[EvalResult]:
        """Run evaluations sequentially (useful for debugging or when
        model/dataset objects can't be pickled across processes)."""
        results: list[EvalResult] = []
        for m in self.config.models:
            for d in self.config.datasets:
                for metric_cfg in self.config.metrics:
                    result = _evaluate_single(
                        m.name, d.name, metric_cfg.name, self.run_id,
                    )
                    results.append(result)

        if self.store:
            for r in results:
                self.store.save_result(r)

        return results
