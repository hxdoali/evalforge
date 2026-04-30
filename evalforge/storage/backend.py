"""SQLite-based result storage with run versioning and metadata."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evalforge.core.types import EvalResult


class ResultStore:
    """Persistent storage for evaluation results.

    Uses SQLite for zero-dependency storage with full query support.
    Results are keyed by run_id and can be retrieved individually or
    compared across runs.
    """

    def __init__(self, db_path: str | Path = "evalforge_results.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                tags TEXT DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                value REAL NOT NULL,
                samples_evaluated INTEGER NOT NULL,
                elapsed_seconds REAL NOT NULL,
                timestamp TEXT NOT NULL,
                metadata TEXT DEFAULT '{}',
                FOREIGN KEY (run_id) REFERENCES runs(run_id),
                UNIQUE(run_id, model_name, dataset_name, metric_name)
            );

            CREATE INDEX IF NOT EXISTS idx_results_run ON results(run_id);
            CREATE INDEX IF NOT EXISTS idx_results_model ON results(model_name);
            CREATE INDEX IF NOT EXISTS idx_results_metric ON results(metric_name);
        """)
        self._conn.commit()

    def save_result(self, result: EvalResult, tags: dict[str, str] | None = None) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO runs (run_id, created_at, tags) VALUES (?, ?, ?)",
            (result.run_id, datetime.now(timezone.utc).isoformat(), json.dumps(tags or {})),
        )
        self._conn.execute(
            """INSERT OR REPLACE INTO results
               (run_id, model_name, dataset_name, metric_name, value,
                samples_evaluated, elapsed_seconds, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                result.run_id,
                result.model_name,
                result.dataset_name,
                result.metric_name,
                result.value,
                result.samples_evaluated,
                result.elapsed_seconds,
                result.timestamp,
                json.dumps(result.metadata),
            ),
        )
        self._conn.commit()

    def get_run_results(self, run_id: str) -> list[dict[str, Any]]:
        cursor = self._conn.execute(
            "SELECT * FROM results WHERE run_id = ? ORDER BY model_name, dataset_name, metric_name",
            (run_id,),
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_run_ids(self) -> list[str]:
        cursor = self._conn.execute("SELECT run_id FROM runs ORDER BY created_at DESC")
        return [row["run_id"] for row in cursor.fetchall()]

    def get_metric_history(
        self, model_name: str, dataset_name: str, metric_name: str
    ) -> list[dict[str, Any]]:
        """Retrieve the history of a specific metric across all runs."""
        cursor = self._conn.execute(
            """SELECT run_id, value, timestamp, elapsed_seconds
               FROM results
               WHERE model_name = ? AND dataset_name = ? AND metric_name = ?
               ORDER BY timestamp""",
            (model_name, dataset_name, metric_name),
        )
        return [dict(row) for row in cursor.fetchall()]

    def delete_run(self, run_id: str) -> None:
        self._conn.execute("DELETE FROM results WHERE run_id = ?", (run_id,))
        self._conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
