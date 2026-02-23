from __future__ import annotations

import unittest

from sf311_vpr.fetch_sf311 import (
    SF311_API_URL,
    SF311Case,
    fetch_sf311_page,
    is_cloudinary_stitched_media_url,
    resolve_case_primary_media_url,
)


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
        self.calls = 0

    def get(self, url, params, timeout):
        self.calls += 1
        self.last_url = url
        self.last_params = params
        self.last_timeout = timeout
        return _FakeResponse(self._payload)


class FetchSF311Tests(unittest.TestCase):
    def test_fetch_page_applies_datetime_filters_and_parses_rows(self) -> None:
        payload = [
            {
                "service_request_id": "req-1",
                "requested_datetime": "2026-02-22T01:00:00Z",
                "lat": "37.77",
                "long": "-122.42",
                "media_url": "https://example.com/1.jpg",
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
        self.assertEqual(session.calls, 1)
        self.assertEqual(session.last_timeout, 33)
        self.assertEqual(session.last_params["page"], "3")
        self.assertEqual(session.last_params["per_page"], "10")
        self.assertEqual(session.last_params["start_date"], "2026-02-21T00:00:00Z")
        self.assertEqual(session.last_params["end_date"], "2026-02-22T00:00:00Z")

    def test_fetch_page_accepts_photo_media_fallback(self) -> None:
        payload = [
            {
                "service_request_id": "req-photo",
                "requested_datetime": "2026-02-22T01:00:00Z",
                "lat": "37.77",
                "long": "-122.42",
                "photos": [{"media_url": "https://example.com/from-photos.jpg"}],
            }
        ]
        session = _CapturingSession(payload)

        cases = fetch_sf311_page(
            offset=0,
            limit=10,
            order="newest",
            start_requested_datetime="2026-02-21T00:00:00.000",
            end_requested_datetime="2026-02-22T00:00:00.000",
            session=session,
            timeout_s=33,
        )

        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].service_request_id, "req-photo")
        self.assertEqual(cases[0].media_url, "https://example.com/from-photos.jpg")

    def test_resolve_case_primary_media_url_uses_first_extended_photo(self) -> None:
        payload = [
            {
                "service_request_id": "req-1",
                "requested_datetime": "2026-02-22T01:00:00Z",
                "lat": "37.77",
                "long": "-122.42",
                "media_url": "https://example.com/transformed.jpg",
                "extended_attributes": {
                    "photos": [
                        {
                            "media_url": "https://example.com/photo-b.jpg",
                            "created_at": "2026-02-22T01:00:02Z",
                        },
                        {
                            "media_url": "https://example.com/photo-a.jpg",
                            "created_at": "2026-02-22T01:00:01Z",
                        },
                    ]
                },
            }
        ]
        session = _CapturingSession(payload)
        case = SF311Case(
            service_request_id="req-1",
            requested_datetime="2026-02-22T01:00:00Z",
            lat=37.77,
            long=-122.42,
            media_url=(
                "https://sanfrancisco.form.us.empro.verintcloudservices.com/form/auto/"
                "download_attachments?caseid=req-1&formref=X"
            ),
            address=None,
            service_name=None,
            service_subtype=None,
        )

        resolved = resolve_case_primary_media_url(case, session=session, timeout_s=12)

        self.assertEqual(resolved, "https://example.com/photo-a.jpg")
        self.assertIn("/requests/req-1.json", session.last_url)
        self.assertEqual(session.last_params["extensions"], "true")
        self.assertEqual(session.last_timeout, 12)

    def test_resolve_case_primary_media_url_for_cloudinary_composite(self) -> None:
        session = _CapturingSession([])
        case = SF311Case(
            service_request_id="req-layered",
            requested_datetime="2026-02-22T01:00:00Z",
            lat=37.77,
            long=-122.42,
            media_url=(
                "https://spot-sf-res.cloudinary.com/image/upload/c_limit,h_748,w_364//"
                "l_v1771553536:san-francisco:production:lptavjiht82sklnnfcpy/"
                "c_limit,h_748,w_364/fl_layer_apply,g_north_west,x_394/"
                "v1771553535/san-francisco/production/huo5izzpihyqhxlf5xiq.jpg"
            ),
            address=None,
            service_name=None,
            service_subtype=None,
        )

        resolved = resolve_case_primary_media_url(case, session=session, timeout_s=12)

        self.assertEqual(
            resolved,
            "https://spot-sf-res.cloudinary.com/image/upload/"
            "v1771553535/san-francisco/production/huo5izzpihyqhxlf5xiq.jpg",
        )
        self.assertEqual(session.calls, 0)
        self.assertTrue(is_cloudinary_stitched_media_url(case.media_url))


if __name__ == "__main__":
    unittest.main()
