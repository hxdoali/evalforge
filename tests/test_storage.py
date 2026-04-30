"""Tests for SQLite result storage."""

import tempfile
from pathlib import Path

import pytest

from evalforge.core.types import EvalResult
from evalforge.storage.backend import ResultStore


@pytest.fixture
def store(tmp_path):
    db = tmp_path / "test.db"
    s = ResultStore(db)
    yield s
    s.close()


@pytest.fixture
def sample_result():
    return EvalResult(
        run_id="run-001",
        model_name="bert",
        dataset_name="sst2",
        metric_name="accuracy",
        value=0.92,
        samples_evaluated=1000,
        elapsed_seconds=1.5,
        timestamp="2026-01-01T00:00:00Z",
    )


class TestResultStore:
    def test_save_and_retrieve(self, store, sample_result):
        store.save_result(sample_result)
        results = store.get_run_results("run-001")
        assert len(results) == 1
        assert results[0]["value"] == pytest.approx(0.92)
        assert results[0]["model_name"] == "bert"

    def test_multiple_results(self, store):
        for i, metric in enumerate(["accuracy", "f1", "precision"]):
            store.save_result(
                EvalResult(
                    run_id="run-002",
                    model_name="bert",
                    dataset_name="sst2",
                    metric_name=metric,
                    value=0.9 + i * 0.01,
                    samples_evaluated=500,
                    elapsed_seconds=1.0,
                    timestamp="2026-01-01T00:00:00Z",
                )
            )
        results = store.get_run_results("run-002")
        assert len(results) == 3

    def test_run_ids(self, store, sample_result):
        store.save_result(sample_result)
        r2 = EvalResult(
            run_id="run-002",
            model_name="bert",
            dataset_name="sst2",
            metric_name="f1",
            value=0.88,
            samples_evaluated=500,
            elapsed_seconds=1.0,
            timestamp="2026-01-02T00:00:00Z",
        )
        store.save_result(r2)
        ids = store.get_run_ids()
        assert len(ids) == 2

    def test_metric_history(self, store):
        for i in range(3):
            store.save_result(
                EvalResult(
                    run_id=f"run-{i:03d}",
                    model_name="bert",
                    dataset_name="sst2",
                    metric_name="accuracy",
                    value=0.9 + i * 0.01,
                    samples_evaluated=1000,
                    elapsed_seconds=1.0,
                    timestamp=f"2026-01-0{i+1}T00:00:00Z",
                )
            )
        history = store.get_metric_history("bert", "sst2", "accuracy")
        assert len(history) == 3
        assert history[0]["value"] < history[2]["value"]

    def test_delete_run(self, store, sample_result):
        store.save_result(sample_result)
        store.delete_run("run-001")
        assert store.get_run_results("run-001") == []

    def test_upsert_on_duplicate(self, store, sample_result):
        store.save_result(sample_result)
        updated = EvalResult(
            run_id="run-001",
            model_name="bert",
            dataset_name="sst2",
            metric_name="accuracy",
            value=0.95,
            samples_evaluated=1000,
            elapsed_seconds=1.2,
            timestamp="2026-01-01T00:01:00Z",
        )
        store.save_result(updated)
        results = store.get_run_results("run-001")
        assert len(results) == 1
        assert results[0]["value"] == pytest.approx(0.95)
