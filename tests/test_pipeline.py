from __future__ import annotations

import sqlite3
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from fetch_sf311 import SF311Case
from pipeline import run_embedding_ingest


class _MediaResponse:
    def __init__(self, content: bytes):
        self.content = content

    def raise_for_status(self) -> None:
        return None


class _FakeDownloadSession:
    def __init__(self, responses: dict[str, bytes | Exception], counter: dict[str, int]):
        self._responses = responses
        self._counter = counter

    def get(self, url: str, timeout: float, allow_redirects: bool) -> _MediaResponse:
        self._counter["calls"] += 1
        payload = self._responses[url]
        if isinstance(payload, Exception):
            raise payload
        return _MediaResponse(payload)

    def close(self) -> None:
        return None


def _make_case(request_id: str, media_url: str) -> SF311Case:
    return SF311Case(
        service_request_id=request_id,
        requested_datetime="2026-02-22T01:00:00.000",
        lat=37.77,
        long=-122.42,
        media_url=media_url,
        address="1 Main St",
        service_name="Street and Sidewalk Cleaning",
        service_subtype="garbage_and_debris",
    )


def _make_png_bytes(rgb: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (4, 4), color=rgb)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _fetch_once(cases: list[SF311Case]):
    def _fetch_page(
        *,
        offset: int,
        limit: int,
        order: str,
        start_requested_datetime: str,
        end_requested_datetime: str,
    ) -> list[SF311Case]:
        if offset == 0:
            return list(cases)
        return []

    return _fetch_page


def _fake_embed_from_bytes(images: list[bytes], batch_size: int = 16, log_timings: bool = False) -> np.ndarray:
    vectors = [np.full((4,), idx + 1, dtype=np.float32) for idx, _ in enumerate(images)]
    return np.vstack(vectors)


class PipelineTests(unittest.TestCase):
    def test_pipeline_happy_path_idempotency_and_in_memory_behavior(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "embeddings.sqlite3"
            case_a = _make_case("req-a", "https://example.com/a.png")
            case_b = _make_case("req-b", "https://example.com/b.png")
            cases = [case_a, case_b]

            media_payloads = {
                case_a.media_url: _make_png_bytes((255, 0, 0)),
                case_b.media_url: _make_png_bytes((0, 255, 0)),
            }

            counter_first = {"calls": 0}
            summary_first = run_embedding_ingest(
                db_path=db_path,
                last_days=1,
                last_hours=None,
                start_datetime=None,
                end_datetime=None,
                page_limit=10,
                embed_batch_size=2,
                order="newest",
                fetch_page_fn=_fetch_once(cases),
                embed_from_bytes_fn=_fake_embed_from_bytes,
                session_factory=lambda: _FakeDownloadSession(media_payloads, counter_first),
            )

            self.assertEqual(summary_first.fetched_cases, 2)
            self.assertEqual(summary_first.embedded_success, 2)
            self.assertEqual(summary_first.failed_terminal, 0)
            self.assertEqual(summary_first.skipped_existing, 0)
            self.assertEqual(counter_first["calls"], 2)

            with sqlite3.connect(db_path) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT service_request_id, status, embedding_dim FROM case_embeddings ORDER BY service_request_id"
                ).fetchall()
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["status"], "SUCCESS")
            self.assertEqual(rows[1]["status"], "SUCCESS")
            self.assertEqual(rows[0]["embedding_dim"], 4)
            self.assertEqual(rows[1]["embedding_dim"], 4)

            created_files = list(Path(tmp_dir).iterdir())
            image_suffixes = {".jpg", ".jpeg", ".png", ".webp"}
            self.assertFalse(any(path.suffix.lower() in image_suffixes for path in created_files))

            counter_second = {"calls": 0}
            summary_second = run_embedding_ingest(
                db_path=db_path,
                last_days=1,
                last_hours=None,
                start_datetime=None,
                end_datetime=None,
                page_limit=10,
                embed_batch_size=2,
                order="newest",
                fetch_page_fn=_fetch_once(cases),
                embed_from_bytes_fn=_fake_embed_from_bytes,
                session_factory=lambda: _FakeDownloadSession(media_payloads, counter_second),
            )

            self.assertEqual(summary_second.embedded_success, 0)
            self.assertEqual(summary_second.failed_terminal, 0)
            self.assertEqual(summary_second.skipped_existing, 2)
            self.assertEqual(counter_second["calls"], 0)

    def test_failed_download_is_terminal_and_not_retried(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "embeddings.sqlite3"
            case = _make_case("req-fail", "https://example.com/bad.png")
            bad_payloads = {case.media_url: b"not-an-image"}

            counter_first = {"calls": 0}
            summary_first = run_embedding_ingest(
                db_path=db_path,
                last_days=1,
                last_hours=None,
                start_datetime=None,
                end_datetime=None,
                page_limit=10,
                embed_batch_size=2,
                order="newest",
                fetch_page_fn=_fetch_once([case]),
                embed_from_bytes_fn=_fake_embed_from_bytes,
                session_factory=lambda: _FakeDownloadSession(bad_payloads, counter_first),
            )

            self.assertEqual(summary_first.embedded_success, 0)
            self.assertEqual(summary_first.failed_terminal, 1)
            self.assertEqual(counter_first["calls"], 1)

            with sqlite3.connect(db_path) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    "SELECT status, failure_reason, embedding FROM case_embeddings WHERE service_request_id = ?",
                    ("req-fail",),
                ).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row["status"], "FAILED")
            self.assertIsNone(row["embedding"])
            self.assertTrue(row["failure_reason"])

            counter_second = {"calls": 0}
            summary_second = run_embedding_ingest(
                db_path=db_path,
                last_days=1,
                last_hours=None,
                start_datetime=None,
                end_datetime=None,
                page_limit=10,
                embed_batch_size=2,
                order="newest",
                fetch_page_fn=_fetch_once([case]),
                embed_from_bytes_fn=_fake_embed_from_bytes,
                session_factory=lambda: _FakeDownloadSession(bad_payloads, counter_second),
            )

            self.assertEqual(summary_second.embedded_success, 0)
            self.assertEqual(summary_second.failed_terminal, 0)
            self.assertEqual(summary_second.skipped_existing, 1)
            self.assertEqual(counter_second["calls"], 0)


if __name__ == "__main__":
    unittest.main()
