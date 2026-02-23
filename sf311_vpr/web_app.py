"""Flask web UI for uploading a query image and returning nearest SF311 neighbors."""

from __future__ import annotations

import base64
import logging
from pathlib import Path

import numpy as np
from flask import Flask, render_template, request

from .storage_sqlite import NeighborMatch, SQLiteEmbeddingStore

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path(__file__).parent / "data" / "sf311_embeddings.sqlite3"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
ALLOWED_METRICS = {"l2", "l1", "cosine"}


def _infer_mime_type(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    if suffix == ".webp":
        return "image/webp"
    return "image/jpeg"


def _embed_single_image(image_bytes: bytes) -> np.ndarray:
    # Lazy import keeps CLI commands lightweight unless embedding is requested.
    from .embeddings import get_embeddings_from_bytes_batched

    embeddings = get_embeddings_from_bytes_batched([image_bytes], batch_size=1, log_timings=False)
    return embeddings[0]


def _parse_limit(raw_value: str | None, *, default: int = 8, max_limit: int = 30) -> int:
    if raw_value is None or raw_value.strip() == "":
        return default
    parsed = int(raw_value)
    return max(1, min(parsed, max_limit))


def _query_neighbors_for_upload(
    *,
    db_path: Path,
    image_bytes: bytes,
    limit: int,
    metric: str,
) -> list[NeighborMatch]:
    query_embedding = _embed_single_image(image_bytes)
    with SQLiteEmbeddingStore(db_path) as store:
        store.initialize_schema()
        return store.query_nearest_neighbors(
            query_embedding,
            limit=limit,
            metric=metric,
        )


def create_web_app(db_path: Path = DEFAULT_DB_PATH) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    app.config["DB_PATH"] = Path(db_path)

    @app.get("/")
    def index() -> str:
        return render_template(
            "index.html",
            matches=None,
            error=None,
            query_preview=None,
            metric="cosine",
            limit=8,
        )

    @app.post("/search")
    def search() -> str:
        uploaded = request.files.get("query_image")
        metric = request.form.get("metric", "cosine").strip().lower()

        try:
            limit = _parse_limit(request.form.get("limit"))
        except ValueError:
            return render_template(
                "index.html",
                matches=None,
                error="Limit must be an integer.",
                query_preview=None,
                metric=metric,
                limit=8,
            )

        if metric not in ALLOWED_METRICS:
            return render_template(
                "index.html",
                matches=None,
                error="Metric must be one of l2, l1, or cosine.",
                query_preview=None,
                metric="cosine",
                limit=limit,
            )

        if uploaded is None or not uploaded.filename:
            return render_template(
                "index.html",
                matches=None,
                error="Upload an image before searching.",
                query_preview=None,
                metric=metric,
                limit=limit,
            )

        image_bytes = uploaded.read()
        if not image_bytes:
            return render_template(
                "index.html",
                matches=None,
                error="Uploaded file is empty.",
                query_preview=None,
                metric=metric,
                limit=limit,
            )

        mime_type = _infer_mime_type(uploaded.filename)
        query_preview = f"data:{mime_type};base64,{base64.b64encode(image_bytes).decode('ascii')}"

        try:
            matches = _query_neighbors_for_upload(
                db_path=app.config["DB_PATH"],
                image_bytes=image_bytes,
                limit=limit,
                metric=metric,
            )
        except Exception as exc:
            logger.exception("Neighbor search failed")
            return render_template(
                "index.html",
                matches=None,
                error=str(exc),
                query_preview=query_preview,
                metric=metric,
                limit=limit,
            )

        return render_template(
            "index.html",
            matches=matches,
            error=None,
            query_preview=query_preview,
            metric=metric,
            limit=limit,
        )

    return app


def run_web_app(*, db_path: Path = DEFAULT_DB_PATH, host: str = "127.0.0.1", port: int = 8000) -> None:
    app = create_web_app(db_path=db_path)
    app.run(host=host, port=port, debug=False)
