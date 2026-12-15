"""SQLite persistence for synthetic data generation jobs."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional


class JobRepository:
    """Lightweight SQLite store for TimeGAN generation job records."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS generation_jobs (
                    job_id TEXT PRIMARY KEY,
                    scenario TEXT NOT NULL,
                    num_sequences INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    output_file TEXT,
                    dataset_name TEXT,
                    row_count INTEGER,
                    error_message TEXT
                )
                """
            )
            conn.commit()

    def ping(self) -> bool:
        with self._connect() as conn:
            conn.execute("SELECT 1").fetchone()
        return True

    def create_job(
        self,
        job_id: str,
        scenario: str,
        num_sequences: int,
        status: str = "running",
    ) -> Dict[str, object]:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO generation_jobs (
                    job_id, scenario, num_sequences, status, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (job_id, scenario, num_sequences, status, created_at),
            )
            conn.commit()
        return self.get_job(job_id)  # type: ignore[return-value]

    def complete_job(
        self,
        job_id: str,
        output_file: str,
        dataset_name: str,
        row_count: int,
    ) -> Dict[str, object]:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE generation_jobs
                SET status = 'completed',
                    output_file = ?,
                    dataset_name = ?,
                    row_count = ?,
                    error_message = NULL
                WHERE job_id = ?
                """,
                (output_file, dataset_name, row_count, job_id),
            )
            conn.commit()
        return self.get_job(job_id)  # type: ignore[return-value]

    def fail_job(self, job_id: str, error_message: str) -> Dict[str, object]:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE generation_jobs
                SET status = 'failed',
                    error_message = ?
                WHERE job_id = ?
                """,
                (error_message, job_id),
            )
            conn.commit()
        return self.get_job(job_id)  # type: ignore[return-value]

    def get_job(self, job_id: str) -> Optional[Dict[str, object]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM generation_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def list_jobs(self, limit: int = 50) -> List[Dict[str, object]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM generation_jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
