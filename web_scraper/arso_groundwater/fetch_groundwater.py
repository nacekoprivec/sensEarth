"""Fetch ARSO pod_arhiv daily CSV for one groundwater station."""

from __future__ import annotations

from datetime import datetime, timezone
from urllib.parse import urlencode

import requests

from arso_groundwater.station import GroundwaterStation
from utils import request_with_retry

DAILY_CSV_BASE = "https://vode.arso.gov.si/hidarhiv/pod_arhiv_tab.php"


def _validate_request(
    station: GroundwaterStation,
    year_from: int,
    year_to: int,
) -> str:
    if not isinstance(station, GroundwaterStation):
        raise ValueError("station must be a GroundwaterStation record")
    if not station.aquifer:
        raise ValueError(
            f"Station {station.station_id!r} has no aquifer/location for p_vodotok"
        )
    if (
        isinstance(year_from, bool)
        or not isinstance(year_from, int)
        or isinstance(year_to, bool)
        or not isinstance(year_to, int)
    ):
        raise ValueError("year_from and year_to must be integers")
    current_year = datetime.now(timezone.utc).year
    year_max = current_year + 1
    if (
        year_from < 1900
        or year_to > year_max
        or year_from > year_to
    ):
        raise ValueError(
            f"years must satisfy 1900 <= year_from <= year_to <= {year_max}"
        )
    return station.aquifer


def build_daily_csv_url(
    station: GroundwaterStation,
    year_from: int,
    year_to: int,
) -> str:
    """Build the pod_arhiv CSV export URL for an inclusive year range."""
    aquifer = _validate_request(station, year_from, year_to)
    query = urlencode(
        {
            "p_vodotok": aquifer,
            "p_postaja": station.station_id,
            "p_od_leto": str(year_from),
            "p_do_leto": str(year_to),
            "b_oddo_CSV": "Izvoz dnevnih vrednosti v CSV",
        }
    )
    return f"{DAILY_CSV_BASE}?{query}"


def fetch_daily_csv(
    station: GroundwaterStation,
    year_from: int,
    year_to: int,
    timeout: int = 60,
) -> bytes:
    """Download a pod_arhiv CSV export; HTTP errors are retried by the helper."""
    url = build_daily_csv_url(station, year_from, year_to)
    response = request_with_retry(requests.get, url, timeout=timeout)
    content = response.content
    content_type = (response.headers.get("content-type") or "").lower()
    preview = content[:200].decode("utf-8", errors="replace")
    if "text/html" in content_type or preview.lstrip().startswith("<"):
        raise RuntimeError(
            "ARSO groundwater archive returned HTML instead of CSV "
            f"(content-type={content_type!r}, preview={preview!r})"
        )
    return content
