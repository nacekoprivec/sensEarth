"""Tests for the ARSO groundwater archive URL and CSV parser."""

from unittest.mock import MagicMock, patch
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlparse

from arso_groundwater.daily_csv import (
    ABSOLUTE_LEVEL_COLUMN,
    parse_daily_csv,
)
from arso_groundwater.fetch_groundwater import (
    DAILY_CSV_BASE,
    build_daily_csv_url,
    fetch_daily_csv,
)
from arso_groundwater.station import GroundwaterStation


SAMPLE_CSV = (
    "Datum;Nivo v absolutnih kotah (m n.m.)\r\n"
    "01.01.1960\r\n"
    "02.01.1960;214.8\r\n"
    "03.01.1960;214.65\r\n"
).encode("utf-8")


def _station(aquifer="Apaško polje"):
    return GroundwaterStation.from_mapping(
        {
            "station_id": "010061",
            "name": "Sample well",
            "archive_label": "Sample well (010061)",
            "aquifer": aquifer,
            "longitude": 14.5,
            "latitude": 46.0,
        }
    )


def test_url_uses_pod_csv_parameters_and_station_identity():
    url = build_daily_csv_url(_station(), 1960, 1962)
    parsed = urlparse(url)
    query = parse_qs(parsed.query)

    assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == DAILY_CSV_BASE
    assert query == {
        "p_vodotok": ["Apaško polje"],
        "p_postaja": ["010061"],
        "p_od_leto": ["1960"],
        "p_do_leto": ["1962"],
        "b_oddo_CSV": ["Izvoz dnevnih vrednosti v CSV"],
    }


def test_url_requires_location_and_valid_inclusive_years():
    current_year = datetime.now(timezone.utc).year
    for station, start, end, expected in (
        (_station(aquifer=None), 1960, 1960, "p_vodotok"),
        (_station(), 1961, 1960, "year_from"),
        (_station(), True, 1960, "integers"),
        (_station(), 1899, 1900, "1900"),
        (_station(), 1960, current_year + 2, "years must satisfy"),
    ):
        try:
            build_daily_csv_url(station, start, end)
            assert False, "expected ValueError"
        except ValueError as exc:
            assert expected in str(exc)


def test_fetch_uses_retry_helper_and_returns_csv_bytes():
    response = MagicMock()
    response.content = SAMPLE_CSV
    response.headers = {"content-type": "text/plain;charset=UTF-8"}

    with patch(
        "arso_groundwater.fetch_groundwater.request_with_retry",
        return_value=response,
    ) as request:
        content = fetch_daily_csv(_station(), 1960, 1960, timeout=12)

    assert content == SAMPLE_CSV
    assert request.call_args.args[0]
    assert request.call_args.args[1] == build_daily_csv_url(_station(), 1960, 1960)
    assert request.call_args.kwargs["timeout"] == 12


def test_fetch_rejects_html_maintenance_response_with_http_200():
    response = MagicMock()
    response.content = (
        b"\n\n<html><body>GIS/archive temporarily unavailable</body></html>"
    )
    response.headers = {"content-type": "text/html; charset=UTF-8"}

    with patch(
        "arso_groundwater.fetch_groundwater.request_with_retry",
        return_value=response,
    ):
        try:
            fetch_daily_csv(_station(), 1960, 1960)
            assert False, "expected RuntimeError"
        except RuntimeError as exc:
            assert "HTML instead of CSV" in str(exc)
            assert "temporarily unavailable" in str(exc)


def test_fetch_rejects_html_even_if_content_type_is_misreported():
    response = MagicMock()
    response.content = b"<html>maintenance</html>"
    response.headers = {"content-type": "text/plain"}

    with patch(
        "arso_groundwater.fetch_groundwater.request_with_retry",
        return_value=response,
    ):
        try:
            fetch_daily_csv(_station(), 1960, 1960)
            assert False, "expected RuntimeError"
        except RuntimeError as exc:
            assert "HTML instead of CSV" in str(exc)


def test_parser_keeps_populated_days_and_counts_date_only_rows():
    result = parse_daily_csv(SAMPLE_CSV)

    assert result["headers"] == ["Datum", ABSOLUTE_LEVEL_COLUMN]
    assert result["measurements"] == [
        {
            "timestamp_utc": "1960-01-02 00:00:00",
            "value": 214.8,
            "source_column": ABSOLUTE_LEVEL_COLUMN,
        },
        {
            "timestamp_utc": "1960-01-03 00:00:00",
            "value": 214.65,
            "source_column": ABSOLUTE_LEVEL_COLUMN,
        },
    ]
    assert result["stats"] == {
        "seen": 3,
        "kept": 2,
        "skipped_empty": 1,
        "skipped_bad_ts": 0,
        "skipped_bad_value": 0,
    }


def test_parser_accepts_decimal_comma_and_rejects_non_finite_values():
    raw = (
        f"Datum;{ABSOLUTE_LEVEL_COLUMN}\n"
        "01.01.1960;214,8\n"
        "02.01.1960;NaN\n"
        "03.01.1960;Infinity\n"
    ).encode("utf-8")

    result = parse_daily_csv(raw)

    assert [item["value"] for item in result["measurements"]] == [214.8]
    assert result["stats"]["skipped_bad_value"] == 2


def test_parser_accepts_header_only_empty_export():
    raw = f"Datum;{ABSOLUTE_LEVEL_COLUMN}\r\n".encode("utf-8")

    result = parse_daily_csv(raw)

    assert result["measurements"] == []
    assert result["stats"]["seen"] == 0


def test_parser_rejects_missing_or_irrelevant_columns():
    for raw in (
        b"Datum;Some other level\r\n01.01.1960;2.5\r\n",
        b"Date;Nivo v absolutnih kotah (m n.m.)\r\n01.01.1960;2.5\r\n",
        b"",
    ):
        try:
            parse_daily_csv(raw)
            assert False, "expected ValueError"
        except ValueError as exc:
            assert "header" in str(exc) or "columns" in str(exc)


def test_parser_counts_invalid_dates_values_and_rejects_duplicate_days():
    raw = (
        f"Datum;{ABSOLUTE_LEVEL_COLUMN}\r\n"
        "not-a-date;214.8\r\n"
        "02.01.1960;bad\r\n"
    ).encode("utf-8")
    result = parse_daily_csv(raw)
    assert result["stats"]["skipped_bad_ts"] == 1
    assert result["stats"]["skipped_bad_value"] == 1

    duplicate_days = (
        f"Datum;{ABSOLUTE_LEVEL_COLUMN}\r\n"
        "02.01.1960;214.8\r\n"
        "02.01.1960;214.9\r\n"
    ).encode("utf-8")
    try:
        parse_daily_csv(duplicate_days)
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "duplicate date" in str(exc)


if __name__ == "__main__":
    test_url_uses_pod_csv_parameters_and_station_identity()
    test_url_requires_location_and_valid_inclusive_years()
    test_fetch_uses_retry_helper_and_returns_csv_bytes()
    test_fetch_rejects_html_maintenance_response_with_http_200()
    test_fetch_rejects_html_even_if_content_type_is_misreported()
    test_parser_keeps_populated_days_and_counts_date_only_rows()
    test_parser_accepts_decimal_comma_and_rejects_non_finite_values()
    test_parser_accepts_header_only_empty_export()
    test_parser_rejects_missing_or_irrelevant_columns()
    test_parser_counts_invalid_dates_values_and_rejects_duplicate_days()
    print("ok")
