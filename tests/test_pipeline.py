from __future__ import annotations

import sqlite3
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from sf311_vpr.fetch_sf311 import SF311Case
from sf311_vpr.pipeline import run_embedding_ingest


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


def _noop_media_resolver(*, case: SF311Case, session, timeout_s: float) -> str | None:
    return None


def _http_500_error() -> requests.HTTPError:
    response = requests.Response()
    response.status_code = 500
    response.url = "https://data.sfgov.org/resource/vw6y-z8j6.json"
    return requests.HTTPError("500 Server Error", response=response)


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

    def test_transient_page_fetch_error_retries_and_recovers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "embeddings.sqlite3"
            case = _make_case("req-retry", "https://example.com/retry.png")
            media_payloads = {case.media_url: _make_png_bytes((123, 33, 90))}
            fetch_calls = {"count": 0}

            def flaky_fetch_page(
                *,
                offset: int,
                limit: int,
                order: str,
                start_requested_datetime: str,
                end_requested_datetime: str,
            ) -> list[SF311Case]:
                fetch_calls["count"] += 1
                if fetch_calls["count"] == 1:
                    raise _http_500_error()
                if offset == 0:
                    return [case]
                return []

            summary = run_embedding_ingest(
                db_path=db_path,
                last_days=1,
                last_hours=None,
                start_datetime=None,
                end_datetime=None,
                page_limit=10,
                embed_batch_size=1,
                order="newest",
                page_fetch_retries=2,
                page_fetch_backoff_s=0.0,
                fetch_page_fn=flaky_fetch_page,
                embed_from_bytes_fn=_fake_embed_from_bytes,
                session_factory=lambda: _FakeDownloadSession(media_payloads, {"calls": 0}),
            )

            self.assertGreaterEqual(fetch_calls["count"], 2)
            self.assertEqual(summary.fetched_cases, 1)
            self.assertEqual(summary.embedded_success, 1)

    def test_persistent_page_fetch_error_stops_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "embeddings.sqlite3"

            def failing_fetch_page(
                *,
                offset: int,
                limit: int,
                order: str,
                start_requested_datetime: str,
                end_requested_datetime: str,
            ) -> list[SF311Case]:
                raise _http_500_error()

            summary = run_embedding_ingest(
                db_path=db_path,
                last_days=1,
                last_hours=None,
                start_datetime=None,
                end_datetime=None,
                page_limit=10,
                embed_batch_size=1,
                order="newest",
                page_fetch_retries=1,
                page_fetch_backoff_s=0.0,
                fetch_page_fn=failing_fetch_page,
                embed_from_bytes_fn=_fake_embed_from_bytes,
                session_factory=lambda: _FakeDownloadSession({}, {"calls": 0}),
            )

            self.assertEqual(summary.fetched_cases, 0)
            self.assertEqual(summary.pages, 0)
            self.assertEqual(summary.embedded_success, 0)
            self.assertEqual(summary.failed_terminal, 0)

    def test_retry_failed_reason_reprocesses_matching_terminal_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "embeddings.sqlite3"
            case = _make_case("req-retry-failed", "https://example.com/retry-failed.png")

            first_payloads = {case.media_url: b"not-an-image"}
            summary_first = run_embedding_ingest(
                db_path=db_path,
                last_days=1,
                last_hours=None,
                start_datetime=None,
                end_datetime=None,
                page_limit=10,
                embed_batch_size=1,
                order="newest",
                fetch_page_fn=_fetch_once([case]),
                embed_from_bytes_fn=_fake_embed_from_bytes,
                resolve_media_url_fn=_noop_media_resolver,
                session_factory=lambda: _FakeDownloadSession(first_payloads, {"calls": 0}),
            )
            self.assertEqual(summary_first.failed_terminal, 1)
            self.assertEqual(summary_first.embedded_success, 0)

            second_payloads = {case.media_url: _make_png_bytes((11, 22, 33))}
            summary_second = run_embedding_ingest(
                db_path=db_path,
                last_days=1,
                last_hours=None,
                start_datetime=None,
                end_datetime=None,
                page_limit=10,
                embed_batch_size=1,
                order="newest",
                fetch_page_fn=_fetch_once([case]),
                embed_from_bytes_fn=_fake_embed_from_bytes,
                resolve_media_url_fn=_noop_media_resolver,
                retry_failed_reason_substrings=["cannot identify image file"],
                session_factory=lambda: _FakeDownloadSession(second_payloads, {"calls": 0}),
            )

            self.assertEqual(summary_second.embedded_success, 1)
            self.assertEqual(summary_second.failed_terminal, 0)
            self.assertEqual(summary_second.skipped_existing, 0)

            with sqlite3.connect(db_path) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    "SELECT status, embedding, failure_reason FROM case_embeddings WHERE service_request_id = ?",
                    ("req-retry-failed",),
                ).fetchone()
            self.assertEqual(row["status"], "SUCCESS")
            self.assertIsNotNone(row["embedding"])
            self.assertIsNone(row["failure_reason"])

    def test_retry_stitched_media_failures_reprocesses_matching_failed_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "embeddings.sqlite3"
            stitched_url = (
                "https://spot-sf-res.cloudinary.com/image/upload/c_limit,h_748,w_364//"
                "l_v1771553536:san-francisco:production:lptavjiht82sklnnfcpy/"
                "c_limit,h_748,w_364/fl_layer_apply,g_north_west,x_394/"
                "v1771553535/san-francisco/production/huo5izzpihyqhxlf5xiq.jpg"
            )
            case = _make_case("req-retry-stitched", stitched_url)

            first_payloads = {case.media_url: RuntimeError("synthetic stitched download failure")}
            summary_first = run_embedding_ingest(
                db_path=db_path,
                last_days=1,
                last_hours=None,
                start_datetime=None,
                end_datetime=None,
                page_limit=10,
                embed_batch_size=1,
                order="newest",
                fetch_page_fn=_fetch_once([case]),
                embed_from_bytes_fn=_fake_embed_from_bytes,
                resolve_media_url_fn=_noop_media_resolver,
                session_factory=lambda: _FakeDownloadSession(first_payloads, {"calls": 0}),
            )
            self.assertEqual(summary_first.failed_terminal, 1)
            self.assertEqual(summary_first.embedded_success, 0)

            second_payloads = {case.media_url: _make_png_bytes((44, 55, 66))}
            summary_second = run_embedding_ingest(
                db_path=db_path,
                last_days=1,
                last_hours=None,
                start_datetime=None,
                end_datetime=None,
                page_limit=10,
                embed_batch_size=1,
                order="newest",
                fetch_page_fn=_fetch_once([case]),
                embed_from_bytes_fn=_fake_embed_from_bytes,
                resolve_media_url_fn=_noop_media_resolver,
                retry_stitched_media_failures=True,
                session_factory=lambda: _FakeDownloadSession(second_payloads, {"calls": 0}),
            )

            self.assertEqual(summary_second.embedded_success, 1)
            self.assertEqual(summary_second.failed_terminal, 0)
            self.assertEqual(summary_second.skipped_existing, 0)

            with sqlite3.connect(db_path) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    "SELECT status, embedding, failure_reason FROM case_embeddings WHERE service_request_id = ?",
                    ("req-retry-stitched",),
                ).fetchone()
            self.assertEqual(row["status"], "SUCCESS")
            self.assertIsNotNone(row["embedding"])
            self.assertIsNone(row["failure_reason"])

    def test_retry_stitched_media_reprocesses_success_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "embeddings.sqlite3"
            stitched_url = (
                "https://spot-sf-res.cloudinary.com/image/upload/c_limit,h_748,w_364//"
                "l_v1771553536:san-francisco:production:lptavjiht82sklnnfcpy/"
                "c_limit,h_748,w_364/fl_layer_apply,g_north_west,x_394/"
                "v1771553535/san-francisco/production/huo5izzpihyqhxlf5xiq.jpg"
            )
            case = _make_case("req-retry-success-stitched", stitched_url)

            first_payloads = {case.media_url: _make_png_bytes((90, 20, 20))}
            summary_first = run_embedding_ingest(
                db_path=db_path,
                last_days=1,
                last_hours=None,
                start_datetime=None,
                end_datetime=None,
                page_limit=10,
                embed_batch_size=1,
                order="newest",
                fetch_page_fn=_fetch_once([case]),
                embed_from_bytes_fn=_fake_embed_from_bytes,
                resolve_media_url_fn=_noop_media_resolver,
                session_factory=lambda: _FakeDownloadSession(first_payloads, {"calls": 0}),
            )
            self.assertEqual(summary_first.embedded_success, 1)
            self.assertEqual(summary_first.skipped_existing, 0)

            second_payloads = {case.media_url: _make_png_bytes((20, 90, 20))}
            summary_second = run_embedding_ingest(
                db_path=db_path,
                last_days=1,
                last_hours=None,
                start_datetime=None,
                end_datetime=None,
                page_limit=10,
                embed_batch_size=1,
                order="newest",
                fetch_page_fn=_fetch_once([case]),
                embed_from_bytes_fn=_fake_embed_from_bytes,
                resolve_media_url_fn=_noop_media_resolver,
                retry_stitched_media_failures=True,
                session_factory=lambda: _FakeDownloadSession(second_payloads, {"calls": 0}),
            )

            self.assertEqual(summary_second.embedded_success, 1)
            self.assertEqual(summary_second.skipped_existing, 0)

    def test_verint_media_url_can_be_resolved_before_download(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "embeddings.sqlite3"
            verint_url = (
                "https://sanfrancisco.form.us.empro.verintcloudservices.com/form/auto/"
                "download_attachments?caseid=req-verint&formref=ABCD"
            )
            resolved_url = "https://example.com/resolved.png"
            case = _make_case("req-verint", verint_url)
            payloads = {resolved_url: _make_png_bytes((200, 10, 20))}

            def resolver(*, case: SF311Case, session, timeout_s: float) -> str | None:
                if "download_attachments" in case.media_url:
                    return resolved_url
                return None

            summary = run_embedding_ingest(
                db_path=db_path,
                last_days=1,
                last_hours=None,
                start_datetime=None,
                end_datetime=None,
                page_limit=10,
                embed_batch_size=1,
                order="newest",
                fetch_page_fn=_fetch_once([case]),
                embed_from_bytes_fn=_fake_embed_from_bytes,
                resolve_media_url_fn=resolver,
                session_factory=lambda: _FakeDownloadSession(payloads, {"calls": 0}),
            )

            self.assertEqual(summary.embedded_success, 1)
            with sqlite3.connect(db_path) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    "SELECT media_url, status FROM case_embeddings WHERE service_request_id = ?",
                    ("req-verint",),
                ).fetchone()
            self.assertEqual(row["status"], "SUCCESS")
            self.assertEqual(row["media_url"], resolved_url)


if __name__ == "__main__":
    unittest.main()
