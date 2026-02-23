from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sf311_vpr.fetch_sf311 import SF311Case
from sf311_vpr.storage_sqlite import DESIRED_COLUMNS, FailureRecord, SQLiteEmbeddingStore, SuccessRecord


def _make_case(idx: int) -> SF311Case:
    return SF311Case(
        service_request_id=f"req-{idx}",
        requested_datetime="2026-02-22T00:00:00.000",
        lat=37.77,
        long=-122.42,
        media_url=f"https://example.com/{idx}.jpg",
        address=f"{idx} Main St",
        service_name="Street and Sidewalk Cleaning",
        service_subtype="garbage_and_debris",
    )


class StorageSQLiteTests(unittest.TestCase):
    def test_schema_round_trip_success_and_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "embeddings.sqlite3"
            with SQLiteEmbeddingStore(db_path) as store:
                store.initialize_schema()

                success = SuccessRecord(
                    case=_make_case(1),
                    embedding=np.array([0.1, 0.2, 0.3], dtype=np.float32),
                    run_id="run-1",
                    created_at="2026-02-22T01:00:00Z",
                )
                failure = FailureRecord(
                    case=_make_case(2),
                    failure_reason="download timeout",
                    run_id="run-1",
                    created_at="2026-02-22T01:00:01Z",
                )

                self.assertEqual(store.insert_success_records([success]), 1)
                self.assertEqual(store.insert_failure_records([failure]), 1)

                rows = store.conn.execute(
                    "SELECT * FROM case_embeddings ORDER BY service_request_id ASC"
                ).fetchall()

                self.assertEqual(len(rows), 2)

                success_row = rows[0]
                self.assertEqual(success_row["service_request_id"], "req-1")
                self.assertEqual(success_row["status"], "SUCCESS")
                self.assertEqual(success_row["embedding_dim"], 3)
                self.assertIsNotNone(success_row["embedding"])

                failure_row = rows[1]
                self.assertEqual(failure_row["service_request_id"], "req-2")
                self.assertEqual(failure_row["status"], "FAILED")
                self.assertEqual(failure_row["failure_reason"], "download timeout")
                self.assertIsNone(failure_row["embedding"])
                self.assertIsNone(failure_row["embedding_dim"])
                self.assertNotIn("case_json", success_row.keys())
                self.assertNotIn("embedding_dtype", success_row.keys())
                self.assertNotIn("embedding_model", success_row.keys())

    def test_get_existing_ids_is_chunked_and_correct(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "embeddings.sqlite3"
            with SQLiteEmbeddingStore(db_path) as store:
                store.initialize_schema()

                failures = [
                    FailureRecord(
                        case=_make_case(idx),
                        failure_reason="failed",
                        run_id="run-chunk",
                        created_at="2026-02-22T02:00:00Z",
                    )
                    for idx in range(1, 751)
                ]
                inserted = store.insert_failure_records(failures)
                self.assertEqual(inserted, 750)

                mixed_ids = [f"req-{idx}" for idx in range(1, 1001)]
                existing = store.get_existing_ids(mixed_ids, chunk_size=500)

                self.assertEqual(len(existing), 750)
                self.assertIn("req-1", existing)
                self.assertIn("req-750", existing)
                self.assertNotIn("req-900", existing)

    def test_initialize_schema_migrates_legacy_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "embeddings.sqlite3"
            with sqlite3.connect(db_path) as conn:
                conn.executescript(
                    """
                    CREATE TABLE case_embeddings (
                        service_request_id TEXT PRIMARY KEY,
                        requested_datetime TEXT NOT NULL,
                        lat REAL NOT NULL,
                        long REAL NOT NULL,
                        media_url TEXT NOT NULL,
                        address TEXT,
                        service_name TEXT,
                        service_subtype TEXT,
                        case_json TEXT NOT NULL,
                        status TEXT NOT NULL,
                        embedding BLOB,
                        embedding_dim INTEGER,
                        embedding_dtype TEXT,
                        embedding_model TEXT NOT NULL,
                        failure_reason TEXT,
                        run_id TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    INSERT INTO case_embeddings (
                        service_request_id, requested_datetime, lat, long, media_url,
                        address, service_name, service_subtype, case_json, status,
                        embedding, embedding_dim, embedding_dtype, embedding_model,
                        failure_reason, run_id, created_at
                    ) VALUES (
                        'req-legacy', '2026-02-22T00:00:00.000', 37.77, -122.42, 'https://example.com/legacy.jpg',
                        '1 Main St', 'Street and Sidewalk Cleaning', 'garbage_and_debris', '{}', 'FAILED',
                        NULL, NULL, NULL, 'gmberton/MegaLoc:get_trained_model',
                        'legacy failure', 'legacy-run', '2026-02-22T01:00:00Z'
                    );
                    """
                )

            with SQLiteEmbeddingStore(db_path) as store:
                store.initialize_schema()
                columns = [row["name"] for row in store.conn.execute("PRAGMA table_info(case_embeddings)")]
                self.assertEqual(columns, DESIRED_COLUMNS)
                existing = store.get_existing_ids(["req-legacy"])
                self.assertEqual(existing, {"req-legacy"})

    def test_query_neighbors_for_request_id_uses_sqlite_vec(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "embeddings.sqlite3"
            with SQLiteEmbeddingStore(db_path) as store:
                store.initialize_schema()
                store.insert_success_records(
                    [
                        SuccessRecord(
                            case=_make_case(1),
                            embedding=np.array([0.0, 0.0, 0.0], dtype=np.float32),
                            run_id="run-neigh",
                            created_at="2026-02-22T03:00:00Z",
                        ),
                        SuccessRecord(
                            case=_make_case(2),
                            embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                            run_id="run-neigh",
                            created_at="2026-02-22T03:00:01Z",
                        ),
                    ]
                )

                try:
                    matches = store.query_neighbors_for_request_id(
                        "req-1",
                        limit=5,
                        metric="l2",
                    )
                except RuntimeError as exc:
                    self.assertIn("sqlite-vec", str(exc))
                    return

                self.assertTrue(matches)
                self.assertEqual(matches[0].service_request_id, "req-2")


if __name__ == "__main__":
    unittest.main()
