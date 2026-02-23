"""SQLite persistence layer for SF311 case embeddings."""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Sequence

import numpy as np

from .fetch_sf311 import SF311Case

CASE_EMBEDDINGS_TABLE = "case_embeddings"
logger = logging.getLogger(__name__)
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


@dataclass(frozen=True)
class NeighborMatch:
    service_request_id: str
    requested_datetime: str
    lat: float
    long: float
    media_url: str
    address: str | None
    service_name: str | None
    service_subtype: str | None
    distance: float


@dataclass(frozen=True)
class ExistingRecord:
    service_request_id: str
    status: str
    media_url: str
    failure_reason: str | None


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
        self._sqlite_vec_loaded = False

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

    def enable_sqlite_vec(self, *, required: bool = False) -> bool:
        """Load sqlite-vec extension functions into this SQLite connection."""
        if self._sqlite_vec_loaded:
            return True

        try:
            import sqlite_vec  # type: ignore
        except Exception as exc:
            if required:
                raise RuntimeError(
                    "sqlite-vec is not installed. Install it with `uv add sqlite-vec`."
                ) from exc
            logger.warning("sqlite-vec not installed: %s", exc)
            return False

        try:
            self.conn.enable_load_extension(True)
        except Exception as exc:
            if required:
                raise RuntimeError(
                    "This Python/SQLite build cannot load extensions. "
                    "Use a build that supports SQLite extensions."
                ) from exc
            logger.warning("SQLite extension loading not available: %s", exc)
            return False

        try:
            sqlite_vec.load(self.conn)
            self._sqlite_vec_loaded = True
            return True
        except Exception as exc:
            if required:
                raise RuntimeError(f"Failed to load sqlite-vec extension: {exc}") from exc
            logger.warning("Failed to load sqlite-vec extension: %s", exc)
            return False
        finally:
            try:
                self.conn.enable_load_extension(False)
            except Exception:
                pass

    def get_existing_ids(self, request_ids: Sequence[str], chunk_size: int = 500) -> set[str]:
        existing_records = self.get_existing_records(request_ids, chunk_size=chunk_size)
        return set(existing_records.keys())

    def get_existing_records(
        self,
        request_ids: Sequence[str],
        chunk_size: int = 500,
    ) -> dict[str, ExistingRecord]:
        if not request_ids:
            return {}

        existing: dict[str, ExistingRecord] = {}
        for start in range(0, len(request_ids), chunk_size):
            chunk = request_ids[start : start + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            query = f"""
                SELECT service_request_id, status, media_url, failure_reason
                FROM {CASE_EMBEDDINGS_TABLE}
                WHERE service_request_id IN ({placeholders})
            """
            rows = self.conn.execute(query, tuple(chunk)).fetchall()
            for row in rows:
                request_id = str(row["service_request_id"])
                existing[request_id] = ExistingRecord(
                    service_request_id=request_id,
                    status=str(row["status"]),
                    media_url=str(row["media_url"]),
                    failure_reason=row["failure_reason"],
                )
        return existing

    def delete_records_by_ids(self, request_ids: Sequence[str], chunk_size: int = 500) -> int:
        if not request_ids:
            return 0

        before = self.conn.total_changes
        for start in range(0, len(request_ids), chunk_size):
            chunk = request_ids[start : start + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            self.conn.execute(
                f"""
                DELETE FROM {CASE_EMBEDDINGS_TABLE}
                WHERE service_request_id IN ({placeholders})
                """,
                tuple(chunk),
            )
        self.conn.commit()
        return self.conn.total_changes - before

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

    def get_success_embedding(self, service_request_id: str) -> np.ndarray | None:
        """Return a float32 embedding for a successful request id, or None."""
        row = self.conn.execute(
            f"""
            SELECT embedding, embedding_dim
            FROM {CASE_EMBEDDINGS_TABLE}
            WHERE service_request_id = ?
              AND status = 'SUCCESS'
              AND embedding IS NOT NULL
            """,
            (service_request_id,),
        ).fetchone()
        if row is None:
            return None

        embedding_blob = row["embedding"]
        embedding_dim = row["embedding_dim"]
        if embedding_blob is None or embedding_dim is None:
            return None

        vector = np.frombuffer(embedding_blob, dtype=np.float32, count=int(embedding_dim))
        if vector.size != int(embedding_dim):
            raise RuntimeError(
                f"Corrupt embedding for service_request_id={service_request_id}: "
                f"expected {embedding_dim} float32 values, got {vector.size}"
            )
        return vector.copy()

    def query_nearest_neighbors(
        self,
        query_embedding: np.ndarray,
        *,
        limit: int = 10,
        metric: str = "l2",
        exclude_service_request_id: str | None = None,
    ) -> list[NeighborMatch]:
        """Return nearest embeddings using sqlite-vec distance functions."""
        if limit <= 0:
            raise ValueError("limit must be > 0")
        if not self.enable_sqlite_vec(required=True):
            raise RuntimeError("sqlite-vec is not enabled")

        query_vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if query_vec.size == 0:
            raise ValueError("query_embedding must have at least one element")

        distance_function_by_metric = {
            "l2": "vec_distance_L2",
            "l1": "vec_distance_L1",
            "cosine": "vec_distance_cosine",
        }
        if metric not in distance_function_by_metric:
            raise ValueError("metric must be one of: l2, l1, cosine")
        distance_function = distance_function_by_metric[metric]

        exclude_sql = ""
        params: list[object] = [query_vec, int(query_vec.size)]
        if exclude_service_request_id is not None:
            exclude_sql = "AND service_request_id != ?"
            params.append(exclude_service_request_id)
        params.append(limit)

        rows = self.conn.execute(
            f"""
            SELECT
                service_request_id,
                requested_datetime,
                lat,
                long,
                media_url,
                address,
                service_name,
                service_subtype,
                {distance_function}(embedding, ?) AS distance
            FROM {CASE_EMBEDDINGS_TABLE}
            WHERE status = 'SUCCESS'
              AND embedding IS NOT NULL
              AND embedding_dim = ?
              {exclude_sql}
            ORDER BY distance ASC
            LIMIT ?
            """,
            tuple(params),
        ).fetchall()

        return [
            NeighborMatch(
                service_request_id=str(row["service_request_id"]),
                requested_datetime=str(row["requested_datetime"]),
                lat=float(row["lat"]),
                long=float(row["long"]),
                media_url=str(row["media_url"]),
                address=row["address"],
                service_name=row["service_name"],
                service_subtype=row["service_subtype"],
                distance=float(row["distance"]),
            )
            for row in rows
        ]

    def query_neighbors_for_request_id(
        self,
        service_request_id: str,
        *,
        limit: int = 10,
        metric: str = "l2",
    ) -> list[NeighborMatch]:
        """Find nearest neighbors to an existing successful request embedding."""
        query_embedding = self.get_success_embedding(service_request_id)
        if query_embedding is None:
            raise ValueError(
                f"No successful embedding found for service_request_id={service_request_id}"
            )
        return self.query_nearest_neighbors(
            query_embedding,
            limit=limit,
            metric=metric,
            exclude_service_request_id=service_request_id,
        )
