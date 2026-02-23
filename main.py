"""CLI entry point for solve-sf-vpr."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from sf311_vpr.pipeline import run_embedding_ingest
from sf311_vpr.storage_sqlite import SQLiteEmbeddingStore


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SF311 embedding ingestion CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser(
        "ingest",
        help="Fetch SF311 cases, compute in-memory embeddings, and persist to SQLite",
    )
    ingest.add_argument(
        "--db-path",
        type=Path,
        default=Path(__file__).parent / "data" / "sf311_embeddings.sqlite3",
        help="Path to SQLite database file",
    )
    ingest.add_argument(
        "--last-days",
        type=int,
        default=None,
        help="Rolling window in days ending at runtime (mutually exclusive with explicit start/end)",
    )
    ingest.add_argument(
        "--last-hours",
        type=int,
        default=None,
        help="Rolling window in hours ending at runtime (mutually exclusive with days/explicit start/end)",
    )
    ingest.add_argument(
        "--start-datetime",
        type=str,
        default=None,
        help="Inclusive start datetime (ISO8601)",
    )
    ingest.add_argument(
        "--end-datetime",
        type=str,
        default=None,
        help="Exclusive end datetime (ISO8601)",
    )
    ingest.add_argument("--page-limit", type=int, default=500, help="Rows requested per SF311 API page")
    ingest.add_argument("--embed-batch-size", type=int, default=16, help="Embedding inference batch size")
    ingest.add_argument("--order", choices=("newest", "oldest"), default="newest")
    ingest.add_argument("--max-cases", type=int, default=None, help="Optional cap on fetched cases for this run")
    ingest.add_argument(
        "--request-timeout-s",
        type=float,
        default=3.0,
        help="Per-image download timeout in seconds",
    )
    ingest.add_argument(
        "--page-fetch-retries",
        type=int,
        default=3,
        help="Retries for transient SF311 page-fetch failures (5xx/429/timeouts)",
    )
    ingest.add_argument(
        "--page-fetch-backoff-s",
        type=float,
        default=0.75,
        help="Initial backoff delay in seconds for page-fetch retries",
    )
    ingest.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
    )
    ingest.add_argument(
        "--retry-failed-reason-contains",
        action="append",
        default=None,
        help=(
            "Retry previously FAILED records whose failure_reason contains this substring "
            "(case-insensitive). Can be provided multiple times."
        ),
    )
    ingest.add_argument(
        "--retry-cannot-identify-image-failures",
        action="store_true",
        help="Retry previously FAILED records with 'cannot identify image file' failure reason",
    )
    ingest.add_argument(
        "--retry-stitched-media-failures",
        action="store_true",
        help="Retry previously processed records whose media_url is a stitched Cloudinary URL",
    )

    neighbors = subparsers.add_parser(
        "neighbors",
        help="Find nearest embedding neighbors for a stored service_request_id (sqlite-vec required)",
    )
    neighbors.add_argument(
        "--db-path",
        type=Path,
        default=Path(__file__).parent / "data" / "sf311_embeddings.sqlite3",
        help="Path to SQLite database file",
    )
    neighbors.add_argument(
        "--service-request-id",
        required=True,
        help="Service request id whose embedding will be used as the query vector",
    )
    neighbors.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Number of nearest neighbors to return",
    )
    neighbors.add_argument(
        "--metric",
        choices=("l2", "l1", "cosine"),
        default="l2",
        help="Distance metric implemented by sqlite-vec",
    )
    neighbors.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
    )

    web = subparsers.add_parser(
        "web",
        help="Run a local web UI for image upload and nearest-neighbor search",
    )
    web.add_argument(
        "--db-path",
        type=Path,
        default=Path(__file__).parent / "data" / "sf311_embeddings.sqlite3",
        help="Path to SQLite database file",
    )
    web.add_argument("--host", type=str, default="127.0.0.1", help="Web server bind host")
    web.add_argument("--port", type=int, default=8000, help="Web server port")
    web.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
    )

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.command == "ingest":
        retry_reason_substrings = list(args.retry_failed_reason_contains or [])
        if args.retry_cannot_identify_image_failures:
            retry_reason_substrings.append("cannot identify image file")

        try:
            summary = run_embedding_ingest(
                db_path=args.db_path,
                last_days=args.last_days,
                last_hours=args.last_hours,
                start_datetime=args.start_datetime,
                end_datetime=args.end_datetime,
                page_limit=args.page_limit,
                embed_batch_size=args.embed_batch_size,
                order=args.order,
                max_cases=args.max_cases,
                request_timeout_s=args.request_timeout_s,
                page_fetch_retries=args.page_fetch_retries,
                page_fetch_backoff_s=args.page_fetch_backoff_s,
                retry_failed_reason_substrings=retry_reason_substrings or None,
                retry_stitched_media_failures=args.retry_stitched_media_failures,
            )
        except ValueError as exc:
            parser.error(str(exc))
            return
        except Exception as exc:
            logging.getLogger(__name__).error("Ingest failed: %s", exc)
            raise SystemExit(1)

        logging.getLogger(__name__).info(
            "Run summary run_id=%s window=[%s, %s) fetched=%s skipped=%s success=%s failed=%s elapsed=%.2fs",
            summary.run_id,
            summary.start_requested_datetime,
            summary.end_requested_datetime,
            summary.fetched_cases,
            summary.skipped_existing,
            summary.embedded_success,
            summary.failed_terminal,
            summary.elapsed_s,
        )
    elif args.command == "neighbors":
        with SQLiteEmbeddingStore(args.db_path) as store:
            store.initialize_schema()
            try:
                matches = store.query_neighbors_for_request_id(
                    args.service_request_id,
                    limit=args.limit,
                    metric=args.metric,
                )
            except (ValueError, RuntimeError) as exc:
                parser.error(str(exc))
                return

        logger = logging.getLogger(__name__)
        logger.info(
            "Nearest neighbors for service_request_id=%s metric=%s limit=%s",
            args.service_request_id,
            args.metric,
            args.limit,
        )
        if not matches:
            logger.info("No neighbors found.")
            return
        for idx, match in enumerate(matches, start=1):
            logger.info(
                "%s. request_id=%s distance=%.6f requested_datetime=%s service=%s subtype=%s",
                idx,
                match.service_request_id,
                match.distance,
                match.requested_datetime,
                match.service_name,
                match.service_subtype,
            )
    elif args.command == "web":
        try:
            from sf311_vpr.web_app import run_web_app
        except ModuleNotFoundError as exc:
            parser.error(f"Missing web dependency: {exc}. Install with `uv add flask`.")
            return

        run_web_app(
            db_path=args.db_path,
            host=args.host,
            port=args.port,
        )


if __name__ == "__main__":
    main()
