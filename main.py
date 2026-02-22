"""CLI entry point for solve-sf-vpr."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from pipeline import run_embedding_ingest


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
            )
        except ValueError as exc:
            parser.error(str(exc))
            return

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


if __name__ == "__main__":
    main()
