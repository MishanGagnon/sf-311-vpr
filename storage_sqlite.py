"""SQLite persistence layer for SF311 case embeddings."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Sequence

import numpy as np

from fetch_sf311 import SF311Case

CASE_EMBEDDINGS_TABLE = "case_embeddings"
DESIRED_COLUMNS = [
    "service_request_id",
    "requested_datetime",
    "lat",
    "long",
    "media_url",
    "address",
    "service_name",
    "service_subtype",
    "status",
    "embedding",
    "embedding_dim",
    "failure_reason",
    "run_id",
    "created_at",
]


@dataclass(frozen=True)
class SuccessRecord:
    case: SF311Case
    embedding: np.ndarray
    run_id: str
    created_at: str


@dataclass(frozen=True)
class FailureRecord:
    case: SF311Case
    failure_reason: str
    run_id: str
    created_at: str


def utcnow_iso8601() -> str:
    """Return current UTC timestamp in ISO8601 format with trailing Z."""
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class SQLiteEmbeddingStore:
    """Persistence helper for case embedding records."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "SQLiteEmbeddingStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def initialize_schema(self) -> None:
        if not self._table_exists(CASE_EMBEDDINGS_TABLE):
            self._create_schema()
            self.conn.commit()
            return

        existing_columns = self._table_columns(CASE_EMBEDDINGS_TABLE)
        if existing_columns != DESIRED_COLUMNS:
            self._migrate_schema(existing_columns)
        else:
            self._create_indexes()
            self.conn.commit()

    def _table_exists(self, table_name: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table_name,),
        ).fetchone()
        return row is not None

    def _table_columns(self, table_name: str) -> list[str]:
        rows = self.conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        return [str(row["name"]) for row in rows]

    def _create_schema(self) -> None:
        self.conn.executescript(
            f"""
            CREATE TABLE IF NOT EXISTS {CASE_EMBEDDINGS_TABLE} (
                service_request_id TEXT PRIMARY KEY,
                requested_datetime TEXT NOT NULL,
                lat REAL NOT NULL,
                long REAL NOT NULL,
                media_url TEXT NOT NULL,
                address TEXT,
                service_name TEXT,
                service_subtype TEXT,
                status TEXT NOT NULL CHECK(status IN ('SUCCESS','FAILED')),
                embedding BLOB,
                embedding_dim INTEGER,
                failure_reason TEXT,
                run_id TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self._create_indexes()

    def _create_indexes(self) -> None:
        self.conn.executescript(
            f"""
            CREATE INDEX IF NOT EXISTS idx_case_embeddings_requested_datetime
            ON {CASE_EMBEDDINGS_TABLE} (requested_datetime);

            CREATE INDEX IF NOT EXISTS idx_case_embeddings_status
            ON {CASE_EMBEDDINGS_TABLE} (status);
            """
        )

    def _migrate_schema(self, existing_columns: list[str]) -> None:
        temp_table = f"{CASE_EMBEDDINGS_TABLE}_legacy"
        common_columns = [column for column in DESIRED_COLUMNS if column in existing_columns]

        self.conn.execute("BEGIN")
        try:
            self.conn.execute(f"ALTER TABLE {CASE_EMBEDDINGS_TABLE} RENAME TO {temp_table}")
            self._create_schema()

            if common_columns:
                columns_sql = ", ".join(common_columns)
                self.conn.execute(
                    f"""
                    INSERT OR IGNORE INTO {CASE_EMBEDDINGS_TABLE} ({columns_sql})
                    SELECT {columns_sql}
                    FROM {temp_table}
                    """
                )
            self.conn.execute(f"DROP TABLE {temp_table}")
            self._create_indexes()
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def get_existing_ids(self, request_ids: Sequence[str], chunk_size: int = 500) -> set[str]:
        if not request_ids:
            return set()

        existing: set[str] = set()
        for start in range(0, len(request_ids), chunk_size):
            chunk = request_ids[start : start + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            query = f"""
                SELECT service_request_id
                FROM {CASE_EMBEDDINGS_TABLE}
                WHERE service_request_id IN ({placeholders})
            """
            rows = self.conn.execute(query, tuple(chunk)).fetchall()
            existing.update(str(row["service_request_id"]) for row in rows)
        return existing

    def insert_success_records(self, records: list[SuccessRecord]) -> int:
        if not records:
            return 0

        rows: list[tuple] = []
        for record in records:
            vector = np.asarray(record.embedding, dtype=np.float32).reshape(-1)
            rows.append(
                (
                    record.case.service_request_id,
                    record.case.requested_datetime,
                    record.case.lat,
                    record.case.long,
                    record.case.media_url,
                    record.case.address,
                    record.case.service_name,
                    record.case.service_subtype,
                    "SUCCESS",
                    vector.tobytes(),
                    int(vector.shape[0]),
                    None,
                    record.run_id,
                    record.created_at,
                )
            )

        before = self.conn.total_changes
        self.conn.executemany(
            f"""
            INSERT OR IGNORE INTO {CASE_EMBEDDINGS_TABLE} (
                service_request_id,
                requested_datetime,
                lat,
                long,
                media_url,
                address,
                service_name,
                service_subtype,
                status,
                embedding,
                embedding_dim,
                failure_reason,
                run_id,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()
        return self.conn.total_changes - before

    def insert_failure_records(self, records: list[FailureRecord]) -> int:
        if not records:
            return 0

        rows: list[tuple] = []
        for record in records:
            rows.append(
                (
                    record.case.service_request_id,
                    record.case.requested_datetime,
                    record.case.lat,
                    record.case.long,
                    record.case.media_url,
                    record.case.address,
                    record.case.service_name,
                    record.case.service_subtype,
                    "FAILED",
                    None,
                    None,
                    record.failure_reason,
                    record.run_id,
                    record.created_at,
                )
            )

        before = self.conn.total_changes
        self.conn.executemany(
            f"""
            INSERT OR IGNORE INTO {CASE_EMBEDDINGS_TABLE} (
                service_request_id,
                requested_datetime,
                lat,
                long,
                media_url,
                address,
                service_name,
                service_subtype,
                status,
                embedding,
                embedding_dim,
                failure_reason,
                run_id,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()
        return self.conn.total_changes - before
