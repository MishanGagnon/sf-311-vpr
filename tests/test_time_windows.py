from __future__ import annotations

import unittest
from datetime import UTC, datetime

from sf311_vpr.time_windows import resolve_time_window


class TimeWindowTests(unittest.TestCase):
    def test_last_days_resolves_to_rolling_window(self) -> None:
        now = datetime(2026, 2, 22, 12, 0, 0, tzinfo=UTC)
        window = resolve_time_window(
            last_days=1,
            last_hours=None,
            start_datetime=None,
            end_datetime=None,
            now=now,
        )

        self.assertEqual(window.start_requested_datetime, "2026-02-21T12:00:00.000")
        self.assertEqual(window.end_requested_datetime, "2026-02-22T12:00:00.000")

    def test_explicit_start_end_validation(self) -> None:
        with self.assertRaises(ValueError):
            resolve_time_window(
                last_days=None,
                last_hours=None,
                start_datetime="2026-02-22T10:00:00",
                end_datetime="2026-02-22T09:00:00",
            )

    def test_last_days_mutually_exclusive_with_explicit_window(self) -> None:
        with self.assertRaises(ValueError):
            resolve_time_window(
                last_days=2,
                last_hours=None,
                start_datetime="2026-02-20T00:00:00",
                end_datetime="2026-02-22T00:00:00",
            )

    def test_last_hours_resolves_to_rolling_window(self) -> None:
        now = datetime(2026, 2, 22, 12, 0, 0, tzinfo=UTC)
        window = resolve_time_window(
            last_days=None,
            last_hours=1,
            start_datetime=None,
            end_datetime=None,
            now=now,
        )
        self.assertEqual(window.start_requested_datetime, "2026-02-22T11:00:00.000")
        self.assertEqual(window.end_requested_datetime, "2026-02-22T12:00:00.000")

    def test_last_hours_mutually_exclusive_with_last_days(self) -> None:
        with self.assertRaises(ValueError):
            resolve_time_window(
                last_days=1,
                last_hours=1,
                start_datetime=None,
                end_datetime=None,
            )


if __name__ == "__main__":
    unittest.main()
