"""Helpers for resolving ingest time windows."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta


@dataclass(frozen=True)
class TimeWindow:
    start_requested_datetime: str
    end_requested_datetime: str


def _parse_datetime(value: str) -> datetime:
    candidate = value.strip()
    if candidate.endswith("Z"):
        candidate = candidate[:-1] + "+00:00"
    parsed = datetime.fromisoformat(candidate)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _to_sf311_timestamp(value: datetime) -> str:
    utc_value = value.astimezone(UTC).replace(tzinfo=None, microsecond=0)
    return utc_value.strftime("%Y-%m-%dT%H:%M:%S.000")


def resolve_time_window(
    *,
    last_days: int | None,
    last_hours: int | None,
    start_datetime: str | None,
    end_datetime: str | None,
    now: datetime | None = None,
) -> TimeWindow:
    """Resolve CLI time window arguments into SF311-compatible timestamps."""
    relative_modes = [last_days is not None, last_hours is not None]
    if sum(relative_modes) > 1:
        raise ValueError("Use only one of --last-days or --last-hours")
    if (last_days is not None or last_hours is not None) and (start_datetime or end_datetime):
        raise ValueError("Use either --last-days/--last-hours or --start-datetime/--end-datetime, not both")

    if last_days is None and last_hours is None and (not start_datetime or not end_datetime):
        raise ValueError(
            "Provide one of --last-days, --last-hours, or both --start-datetime and --end-datetime"
        )

    if last_days is not None:
        if last_days <= 0:
            raise ValueError("--last-days must be > 0")
        end_dt = now.astimezone(UTC) if now is not None else datetime.now(UTC)
        if end_dt.tzinfo is None:
            end_dt = end_dt.replace(tzinfo=UTC)
        start_dt = end_dt - timedelta(days=last_days)
    elif last_hours is not None:
        if last_hours <= 0:
            raise ValueError("--last-hours must be > 0")
        end_dt = now.astimezone(UTC) if now is not None else datetime.now(UTC)
        if end_dt.tzinfo is None:
            end_dt = end_dt.replace(tzinfo=UTC)
        start_dt = end_dt - timedelta(hours=last_hours)
    else:
        assert start_datetime is not None and end_datetime is not None
        start_dt = _parse_datetime(start_datetime)
        end_dt = _parse_datetime(end_datetime)

    if start_dt >= end_dt:
        raise ValueError("start datetime must be earlier than end datetime")

    return TimeWindow(
        start_requested_datetime=_to_sf311_timestamp(start_dt),
        end_requested_datetime=_to_sf311_timestamp(end_dt),
    )
