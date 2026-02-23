"""SF311 API client and case parsing helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import os
import re
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import requests

SF311_API_URL = "https://mobile311.sfgov.org/open311/v2/requests.json"
SF311_CASE_API_URL_TEMPLATE = "https://mobile311.sfgov.org/open311/v2/requests/{service_request_id}.json"
OPEN311_MAX_PER_PAGE = 100
VERINT_DOWNLOAD_ATTACHMENTS_PATTERN = "verintcloudservices.com/form/auto/download_attachments"

_CLOUDINARY_HOST_FRAGMENT = "spot-sf-res.cloudinary.com"
_CLOUDINARY_UPLOAD_PATH = "/image/upload/"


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
            media_url = None

        if not media_url:
            photos = row.get("photos")
            if isinstance(photos, list):
                for photo in photos:
                    if isinstance(photo, dict):
                        maybe_url = photo.get("media_url")
                        if isinstance(maybe_url, str) and maybe_url:
                            media_url = maybe_url
                            break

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


def _to_open311_timestamp(value: str | None) -> str | None:
    if value is None:
        return None
    candidate = value.strip()
    if not candidate:
        return None
    if candidate.endswith("Z"):
        candidate = candidate[:-1] + "+00:00"
    parsed = datetime.fromisoformat(candidate)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    else:
        parsed = parsed.astimezone(UTC)
    return parsed.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _resolve_cloudinary_composite_primary_url(media_url: str) -> str | None:
    """Return base image URL for Cloudinary layered/composite URLs.

    Example:
        .../image/upload/.../l_v123:folder:img2/.../v122/folder/img1.jpg
    resolves to:
        .../image/upload/v122/folder/img1.jpg
    """
    parsed = urlsplit(media_url)
    if _CLOUDINARY_HOST_FRAGMENT not in parsed.netloc:
        return None
    if _CLOUDINARY_UPLOAD_PATH not in parsed.path:
        return None
    if "/l_v" not in parsed.path:
        return None

    version_matches = list(re.finditer(r"/v(?P<version>\d+)/", parsed.path))
    if not version_matches:
        return None
    last = version_matches[-1]
    version = last.group("version")
    tail = parsed.path[last.end() :]
    if not tail:
        return None

    new_path = f"{_CLOUDINARY_UPLOAD_PATH}v{version}/{tail}"
    return urlunsplit((parsed.scheme, parsed.netloc, new_path, parsed.query, ""))


def is_cloudinary_stitched_media_url(media_url: str) -> bool:
    return _resolve_cloudinary_composite_primary_url(media_url) is not None


def is_verint_download_attachments_url(url: str) -> bool:
    return VERINT_DOWNLOAD_ATTACHMENTS_PATTERN in url


def _parse_primary_photo_url_from_extended_attributes(row: dict[str, Any]) -> str | None:
    extended = row.get("extended_attributes")
    if not isinstance(extended, dict):
        return None
    photos = extended.get("photos")
    if not isinstance(photos, list):
        return None

    photo_candidates: list[tuple[str, str]] = []
    for photo in photos:
        if not isinstance(photo, dict):
            continue
        media_url = photo.get("media_url")
        if not isinstance(media_url, str) or not media_url:
            continue
        created_at = photo.get("created_at")
        if isinstance(created_at, str):
            sort_key = created_at
        else:
            sort_key = "9999-12-31T23:59:59Z"
        photo_candidates.append((sort_key, media_url))

    if not photo_candidates:
        return None
    photo_candidates.sort(key=lambda item: item[0])
    return photo_candidates[0][1]


def resolve_case_primary_media_url(
    case: SF311Case,
    *,
    session: requests.Session | None = None,
    timeout_s: float = 45.0,
) -> str | None:
    """Resolve a direct media URL for cases whose media link is a Verint attachments page.

    Returns:
        Resolved direct image URL when available, otherwise None.
    """
    cloudinary_primary = _resolve_cloudinary_composite_primary_url(case.media_url)
    if cloudinary_primary is not None:
        return cloudinary_primary

    if not is_verint_download_attachments_url(case.media_url):
        return None

    client = session or requests
    params: dict[str, str] = {"extensions": "true"}
    api_key = os.getenv("SF311_OPEN311_API_KEY")
    if api_key:
        params["api_key"] = api_key

    case_url = SF311_CASE_API_URL_TEMPLATE.format(service_request_id=case.service_request_id)
    response = client.get(case_url, params=params, timeout=timeout_s)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
        return None
    row = payload[0]

    photo_url = _parse_primary_photo_url_from_extended_attributes(row)
    if photo_url:
        return photo_url

    fallback_case = SF311Case.from_api_row(row)
    if fallback_case is not None:
        return fallback_case.media_url
    return None


def fetch_sf311_page(
    offset: int = 0,
    limit: int = 1000,
    order: str = "newest",
    start_requested_datetime: str | None = None,
    end_requested_datetime: str | None = None,
    session: requests.Session | None = None,
    timeout_s: float = 45,
) -> list[SF311Case]:
    """Fetch a page of SF311 cases from the Mobile311 Open311 API.

    Args:
        offset: Number of rows to skip.
        limit: Max rows to return.
        order: Kept for API compatibility with pipeline callers.
        start_requested_datetime: Optional lower bound (inclusive).
        end_requested_datetime: Optional upper bound (exclusive).
        session: Optional requests session for connection reuse.
        timeout_s: Request timeout in seconds.

    Returns:
        List of parsed SF311Case. Invalid rows are skipped.
    """
    if offset < 0:
        raise ValueError("offset must be >= 0")
    if limit <= 0:
        raise ValueError("limit must be > 0")
    if order not in {"newest", "oldest"}:
        raise ValueError("order must be 'newest' or 'oldest'")

    client = session or requests
    parsed: list[SF311Case] = []
    remaining_rows = limit
    per_page = min(limit, OPEN311_MAX_PER_PAGE)
    page = (offset // per_page) + 1
    skip_in_first_page = offset % per_page

    start_date = _to_open311_timestamp(start_requested_datetime)
    end_date = _to_open311_timestamp(end_requested_datetime)
    api_key = os.getenv("SF311_OPEN311_API_KEY")

    while remaining_rows > 0:
        params: dict[str, str] = {
            "per_page": str(per_page),
            "page": str(page),
        }
        if start_date is not None:
            params["start_date"] = start_date
        if end_date is not None:
            params["end_date"] = end_date
        if api_key:
            params["api_key"] = api_key

        response = client.get(SF311_API_URL, params=params, timeout=timeout_s)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            raise RuntimeError(f"Unexpected API payload type: {type(payload)!r}")
        if not payload:
            break

        page_rows = payload
        if skip_in_first_page:
            if skip_in_first_page >= len(page_rows):
                skip_in_first_page -= len(page_rows)
                page_rows = []
            else:
                page_rows = page_rows[skip_in_first_page:]
                skip_in_first_page = 0

        if page_rows:
            take_rows = page_rows[:remaining_rows]
            remaining_rows -= len(take_rows)
            for row in take_rows:
                if isinstance(row, dict):
                    case = SF311Case.from_api_row(row)
                    if case is not None:
                        parsed.append(case)

        if len(payload) < per_page:
            break
        page += 1
    return parsed
