from __future__ import annotations

import unittest

from fetch_sf311 import SF311_API_URL, fetch_sf311_page


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self._payload


class _CapturingSession:
    def __init__(self, payload):
        self._payload = payload
        self.last_url = None
        self.last_params = None
        self.last_timeout = None

    def get(self, url, params, timeout):
        self.last_url = url
        self.last_params = params
        self.last_timeout = timeout
        return _FakeResponse(self._payload)


class FetchSF311Tests(unittest.TestCase):
    def test_fetch_page_applies_datetime_filters_and_parses_rows(self) -> None:
        payload = [
            {
                "service_request_id": "req-1",
                "requested_datetime": "2026-02-22T01:00:00.000",
                "lat": "37.77",
                "long": "-122.42",
                "media_url": {"url": "https://example.com/1.jpg"},
                "address": "1 Main St",
                "service_name": "Street and Sidewalk Cleaning",
                "service_subtype": "garbage_and_debris",
            },
            {
                "service_request_id": "bad-no-media",
                "requested_datetime": "2026-02-22T01:10:00.000",
                "lat": "37.77",
                "long": "-122.42",
                "media_url": None,
            },
        ]
        session = _CapturingSession(payload)

        cases = fetch_sf311_page(
            offset=20,
            limit=10,
            order="newest",
            start_requested_datetime="2026-02-21T00:00:00.000",
            end_requested_datetime="2026-02-22T00:00:00.000",
            session=session,
            timeout_s=33,
        )

        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].service_request_id, "req-1")
        self.assertEqual(session.last_url, SF311_API_URL)
        self.assertEqual(session.last_timeout, 33)
        self.assertEqual(session.last_params["$offset"], "20")
        self.assertEqual(session.last_params["$limit"], "10")
        self.assertIn("requested_datetime >= '2026-02-21T00:00:00.000'", session.last_params["$where"])
        self.assertIn("requested_datetime < '2026-02-22T00:00:00.000'", session.last_params["$where"])


if __name__ == "__main__":
    unittest.main()
