"""Pipeline orchestration for incremental SF311 embedding ingestion."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Callable

import numpy as np
import requests
from PIL import Image

from fetch_sf311 import SF311Case, fetch_sf311_page
from storage_sqlite import FailureRecord, SQLiteEmbeddingStore, SuccessRecord, utcnow_iso8601
from time_windows import resolve_time_window

logger = logging.getLogger(__name__)

FetchPageFn = Callable[..., list[SF311Case]]
EmbedFromBytesFn = Callable[..., np.ndarray]
SessionFactory = Callable[[], requests.Session]


@dataclass(frozen=True)
class IngestRunSummary:
    run_id: str
    start_requested_datetime: str
    end_requested_datetime: str
    fetched_cases: int
    pages: int
    skipped_existing: int
    embedded_success: int
    failed_terminal: int
    elapsed_s: float


def _request_id_span(cases: list[SF311Case]) -> str:
    if not cases:
        return "none"
    first = cases[0].service_request_id
    last = cases[-1].service_request_id
    if first == last:
        return first
    return f"{first}..{last}"


def _truncate_reason(reason: str, max_len: int = 500) -> str:
    if len(reason) <= max_len:
        return reason
    return reason[: max_len - 3] + "..."


def _is_retryable_fetch_error(exc: Exception) -> bool:
    if isinstance(exc, (requests.Timeout, requests.ConnectionError)):
        return True
    if isinstance(exc, requests.HTTPError):
        response = exc.response
        if response is None:
            return False
        return response.status_code in {408, 425, 429, 500, 502, 503, 504}
    return False


def _fetch_page_with_retries(
    *,
    fetch_page_fn: FetchPageFn,
    offset: int,
    limit: int,
    order: str,
    start_requested_datetime: str,
    end_requested_datetime: str,
    max_retries: int,
    backoff_s: float,
) -> list[SF311Case]:
    last_exc: Exception | None = None
    attempts = max_retries + 1
    for attempt in range(1, attempts + 1):
        try:
            return fetch_page_fn(
                offset=offset,
                limit=limit,
                order=order,
                start_requested_datetime=start_requested_datetime,
                end_requested_datetime=end_requested_datetime,
            )
        except Exception as exc:
            last_exc = exc
            if attempt >= attempts or not _is_retryable_fetch_error(exc):
                raise

            sleep_s = backoff_s * (2 ** (attempt - 1))
            logger.warning(
                "SF311 page fetch failed (attempt=%s/%s offset=%s limit=%s): %s. Retrying in %.2fs",
                attempt,
                attempts,
                offset,
                limit,
                exc,
                sleep_s,
            )
            time.sleep(sleep_s)

    if last_exc is not None:
        raise last_exc
    return []


def _download_image_bytes(session: requests.Session, case: SF311Case, timeout_s: float) -> bytes:
    response = session.get(case.media_url, timeout=timeout_s, allow_redirects=True)
    response.raise_for_status()
    content = response.content

    # Validate image bytes before sending them to the embedding model.
    with Image.open(BytesIO(content)) as img_in:
        img_in.convert("RGB")

    return content


def _embed_and_persist_batch(
    *,
    store: SQLiteEmbeddingStore,
    cases: list[SF311Case],
    image_bytes_batch: list[bytes],
    embed_batch_size: int,
    run_id: str,
    flush_reason: str,
    embed_from_bytes_fn: EmbedFromBytesFn,
) -> tuple[int, int]:
    logger.info(
        "Embedding batch start run_id=%s reason=%s batch_size=%s request_id_span=%s",
        run_id,
        flush_reason,
        len(cases),
        _request_id_span(cases),
    )
    try:
        embeddings = embed_from_bytes_fn(
            image_bytes_batch,
            batch_size=embed_batch_size,
            log_timings=False,
        )
        if embeddings.shape[0] != len(cases):
            raise RuntimeError(
                "Embedding output mismatch: "
                f"expected {len(cases)} rows, got {embeddings.shape[0]}"
            )
        embedding_dim = int(embeddings.shape[1]) if embeddings.ndim > 1 else int(embeddings.size)
        logger.info(
            "Embedding batch computed run_id=%s reason=%s batch_size=%s embedding_dim=%s request_id_span=%s",
            run_id,
            flush_reason,
            len(cases),
            embedding_dim,
            _request_id_span(cases),
        )

        created_at = utcnow_iso8601()
        success_records = [
            SuccessRecord(
                case=case,
                embedding=embeddings[idx],
                run_id=run_id,
                created_at=created_at,
            )
            for idx, case in enumerate(cases)
        ]
        inserted = store.insert_success_records(success_records)
        logger.info(
            "Batch persisted run_id=%s reason=%s attempted=%s inserted_success=%s request_id_span=%s",
            run_id,
            flush_reason,
            len(cases),
            inserted,
            _request_id_span(cases),
        )
        return inserted, 0
    except Exception as exc:
        reason = _truncate_reason(f"embedding_error: {exc}")
        logger.warning("Embedding batch failed for %s cases: %s", len(cases), reason)

        created_at = utcnow_iso8601()
        failure_records = [
            FailureRecord(
                case=case,
                failure_reason=reason,
                run_id=run_id,
                created_at=created_at,
            )
            for case in cases
        ]
        inserted = store.insert_failure_records(failure_records)
        logger.warning(
            "Batch persisted as failures run_id=%s reason=%s attempted=%s inserted_failed=%s request_id_span=%s",
            run_id,
            flush_reason,
            len(cases),
            inserted,
            _request_id_span(cases),
        )
        return 0, inserted


def run_embedding_ingest(
    *,
    db_path: str | Path,
    last_days: int | None,
    last_hours: int | None,
    start_datetime: str | None,
    end_datetime: str | None,
    page_limit: int = 500,
    embed_batch_size: int = 16,
    order: str = "newest",
    max_cases: int | None = None,
    request_timeout_s: float = 3.0,
    page_fetch_retries: int = 3,
    page_fetch_backoff_s: float = 0.75,
    fetch_page_fn: FetchPageFn = fetch_sf311_page,
    embed_from_bytes_fn: EmbedFromBytesFn | None = None,
    session_factory: SessionFactory = requests.Session,
) -> IngestRunSummary:
    """Run incremental SF311 ingest for a requested time window."""
    if page_limit <= 0:
        raise ValueError("page_limit must be > 0")
    if embed_batch_size <= 0:
        raise ValueError("embed_batch_size must be > 0")
    if max_cases is not None and max_cases <= 0:
        raise ValueError("max_cases must be > 0 when provided")
    if page_fetch_retries < 0:
        raise ValueError("page_fetch_retries must be >= 0")
    if page_fetch_backoff_s < 0:
        raise ValueError("page_fetch_backoff_s must be >= 0")
    if order not in {"newest", "oldest"}:
        raise ValueError("order must be 'newest' or 'oldest'")

    window = resolve_time_window(
        last_days=last_days,
        last_hours=last_hours,
        start_datetime=start_datetime,
        end_datetime=end_datetime,
    )
    if embed_from_bytes_fn is None:
        # Lazy import keeps non-embedding tests usable even when torch isn't installed.
        from embeddings import get_embeddings_from_bytes_batched

        embed_from_bytes_fn = get_embeddings_from_bytes_batched

    run_id = str(uuid.uuid4())
    t0 = time.perf_counter()

    logger.info(
        "Starting ingest run_id=%s window=[%s, %s) db=%s page_limit=%s embed_batch_size=%s order=%s",
        run_id,
        window.start_requested_datetime,
        window.end_requested_datetime,
        db_path,
        page_limit,
        embed_batch_size,
        order,
    )

    fetched_cases = 0
    pages = 0
    skipped_existing = 0
    embedded_success = 0
    failed_terminal = 0

    pending_cases: list[SF311Case] = []
    pending_images: list[bytes] = []

    with SQLiteEmbeddingStore(db_path) as store:
        store.initialize_schema()

        session = session_factory()
        try:
            offset = 0
            while True:
                if max_cases is not None and fetched_cases >= max_cases:
                    break

                try:
                    page_cases = _fetch_page_with_retries(
                        fetch_page_fn=fetch_page_fn,
                        offset=offset,
                        limit=page_limit,
                        order=order,
                        start_requested_datetime=window.start_requested_datetime,
                        end_requested_datetime=window.end_requested_datetime,
                        max_retries=page_fetch_retries,
                        backoff_s=page_fetch_backoff_s,
                    )
                except Exception as exc:
                    if not isinstance(exc, (requests.RequestException, RuntimeError)):
                        raise
                    logger.error(
                        "Stopping ingest run_id=%s due to SF311 page fetch failure at offset=%s "
                        "after retries=%s: %s",
                        run_id,
                        offset,
                        page_fetch_retries,
                        exc,
                    )
                    break
                if not page_cases:
                    break

                pages += 1
                offset += len(page_cases)

                if max_cases is not None:
                    remaining = max_cases - fetched_cases
                    page_cases = page_cases[:remaining]

                fetched_cases += len(page_cases)
                request_ids = [case.service_request_id for case in page_cases]
                existing_ids = store.get_existing_ids(request_ids)
                skipped_existing += len(existing_ids)

                to_process = [case for case in page_cases if case.service_request_id not in existing_ids]

                page_failures: list[FailureRecord] = []
                download_attempts = 0
                download_successes = 0
                for case in to_process:
                    download_attempts += 1
                    try:
                        image_bytes = _download_image_bytes(session, case, timeout_s=request_timeout_s)
                    except Exception as exc:
                        page_failures.append(
                            FailureRecord(
                                case=case,
                                failure_reason=_truncate_reason(str(exc)),
                                run_id=run_id,
                                created_at=utcnow_iso8601(),
                            )
                        )
                        continue

                    pending_cases.append(case)
                    pending_images.append(image_bytes)
                    download_successes += 1

                    if len(pending_images) >= embed_batch_size:
                        batch_cases = pending_cases[:embed_batch_size]
                        batch_images = pending_images[:embed_batch_size]
                        del pending_cases[:embed_batch_size]
                        del pending_images[:embed_batch_size]

                        inserted_success, inserted_failures = _embed_and_persist_batch(
                            store=store,
                            cases=batch_cases,
                            image_bytes_batch=batch_images,
                            embed_batch_size=embed_batch_size,
                            run_id=run_id,
                            flush_reason="buffer_full",
                            embed_from_bytes_fn=embed_from_bytes_fn,
                        )
                        embedded_success += inserted_success
                        failed_terminal += inserted_failures

                inserted_page_failures = store.insert_failure_records(page_failures)
                failed_terminal += inserted_page_failures
                logger.info(
                    "Download stage complete run_id=%s page=%s attempted=%s downloaded=%s failed=%s embedding_buffer_size=%s",
                    run_id,
                    pages,
                    download_attempts,
                    download_successes,
                    inserted_page_failures,
                    len(pending_images),
                )
                if inserted_page_failures:
                    logger.info(
                        "Persisted download failures run_id=%s page=%s inserted_failed=%s",
                        run_id,
                        pages,
                        inserted_page_failures,
                    )

                logger.info(
                    "Progress run_id=%s page=%s fetched=%s skipped_existing=%s embedded_success=%s failed_terminal=%s",
                    run_id,
                    pages,
                    fetched_cases,
                    skipped_existing,
                    embedded_success,
                    failed_terminal,
                )

            if pending_images:
                inserted_success, inserted_failures = _embed_and_persist_batch(
                    store=store,
                    cases=pending_cases,
                    image_bytes_batch=pending_images,
                    embed_batch_size=embed_batch_size,
                    run_id=run_id,
                    flush_reason="final_flush",
                    embed_from_bytes_fn=embed_from_bytes_fn,
                )
                embedded_success += inserted_success
                failed_terminal += inserted_failures
        finally:
            close = getattr(session, "close", None)
            if callable(close):
                close()

    elapsed_s = time.perf_counter() - t0
    summary = IngestRunSummary(
        run_id=run_id,
        start_requested_datetime=window.start_requested_datetime,
        end_requested_datetime=window.end_requested_datetime,
        fetched_cases=fetched_cases,
        pages=pages,
        skipped_existing=skipped_existing,
        embedded_success=embedded_success,
        failed_terminal=failed_terminal,
        elapsed_s=elapsed_s,
    )
    logger.info(
        "Completed ingest run_id=%s fetched=%s pages=%s skipped_existing=%s embedded_success=%s "
        "failed_terminal=%s elapsed=%.2fs",
        summary.run_id,
        summary.fetched_cases,
        summary.pages,
        summary.skipped_existing,
        summary.embedded_success,
        summary.failed_terminal,
        summary.elapsed_s,
    )
    return summary
