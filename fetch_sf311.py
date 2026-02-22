"""SF311 API client and case parsing helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests

SF311_API_URL = "https://data.sfgov.org/resource/vw6y-z8j6.json"


@dataclass(frozen=True)
class SF311Case:
    """Parsed SF311 case from the SODA API."""

    service_request_id: str
    requested_datetime: str
    lat: float
    long: float
    media_url: str
    address: str | None
    service_name: str | None
    service_subtype: str | None

    @classmethod
    def from_api_row(cls, row: dict[str, Any]) -> "SF311Case | None":
        """Parse a raw API row into SF311Case. Returns None when row is invalid."""
        try:
            request_id = str(row["service_request_id"])
            lat = float(row["lat"])
            lon = float(row["long"])
        except (KeyError, TypeError, ValueError):
            return None

        media = row.get("media_url")
        if isinstance(media, dict):
            media_url = media.get("url")
        elif isinstance(media, str):
            media_url = media
        else:
            return None

        if not isinstance(media_url, str) or not media_url:
            return None
        if not request_id:
            return None
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            return None

        return cls(
            service_request_id=request_id,
            requested_datetime=str(row.get("requested_datetime", "")),
            lat=lat,
            long=lon,
            media_url=media_url,
            address=row.get("address") if isinstance(row.get("address"), str) else None,
            service_name=row.get("service_name") if isinstance(row.get("service_name"), str) else None,
            service_subtype=row.get("service_subtype") if isinstance(row.get("service_subtype"), str) else None,
        )


def _build_where_clause(
    start_requested_datetime: str | None,
    end_requested_datetime: str | None,
) -> str:
    clauses = [
        "media_url is not null",
        "lat is not null",
        "long is not null",
    ]
    if start_requested_datetime:
        clauses.append(f"requested_datetime >= '{start_requested_datetime}'")
    if end_requested_datetime:
        clauses.append(f"requested_datetime < '{end_requested_datetime}'")
    return " and ".join(clauses)


def fetch_sf311_page(
    offset: int = 0,
    limit: int = 1000,
    order: str = "newest",
    start_requested_datetime: str | None = None,
    end_requested_datetime: str | None = None,
    session: requests.Session | None = None,
    timeout_s: float = 45,
) -> list[SF311Case]:
    """Fetch a page of SF311 cases from the SODA API.

    Args:
        offset: Number of rows to skip (for pagination).
        limit: Max rows per request.
        order: "newest" or "oldest" for requested_datetime ordering.
        start_requested_datetime: Optional lower bound (inclusive).
        end_requested_datetime: Optional upper bound (exclusive).
        session: Optional requests session for connection reuse.
        timeout_s: Request timeout in seconds.

    Returns:
        List of parsed SF311Case. Invalid rows are skipped.
    """
    if order not in {"newest", "oldest"}:
        raise ValueError("order must be 'newest' or 'oldest'")

    order_by = "requested_datetime DESC" if order == "newest" else "requested_datetime ASC"
    params = {
        "$select": (
            "service_request_id,requested_datetime,lat,long,media_url,"
            "address,service_name,service_subtype"
        ),
        "$where": _build_where_clause(start_requested_datetime, end_requested_datetime),
        "$order": order_by,
        "$limit": str(limit),
        "$offset": str(offset),
    }

    client = session or requests
    response = client.get(SF311_API_URL, params=params, timeout=timeout_s)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise RuntimeError(f"Unexpected API payload type: {type(payload)!r}")

    parsed: list[SF311Case] = []
    for row in payload:
        if isinstance(row, dict):
            case = SF311Case.from_api_row(row)
            if case is not None:
                parsed.append(case)
    return parsed
