"""Tests for the groundwater historic import runner."""

from unittest.mock import patch

from arso_groundwater.registration import build_registration_payload
from arso_groundwater.runner import run
from arso_groundwater.station import GroundwaterStation


_CSV = (
    "Datum;Nivo v absolutnih kotah (m n.m.)\r\n"
    "01.01.1960\r\n"
    "02.01.1960;214.8\r\n"
    "03.01.1960;214.65\r\n"
).encode("utf-8")


def _station(station_id="010061"):
    return GroundwaterStation.from_mapping(
        {
            "station_id": station_id,
            "name": "Sample well",
            "archive_label": "Sample well (010061)",
            "aquifer": "Apaško polje",
            "longitude": 14.5,
            "latitude": 46.0,
        }
    )


def _catalog(stations):
    return stations, {"catalog_source": "fixture", "station_count": len(stations)}


def test_dry_run_fetches_and_reports_without_registration_or_ingest():
    station = _station()
    with (
        patch(
            "arso_groundwater.runner.load_groundwater_catalog",
            return_value=_catalog([station]),
        ),
        patch("arso_groundwater.runner.fetch_daily_csv", return_value=_CSV),
        patch("arso_groundwater.runner.assert_source_column_available") as provenance,
        patch("arso_groundwater.runner.register_groundwater_stations") as register,
        patch("arso_groundwater.runner.send_measurement_chunks") as ingest,
    ):
        result = run(
            station_id=station.station_id,
            year_from=1960,
            year_to=1960,
            dry_run=True,
        )

    provenance.assert_not_called()
    register.assert_not_called()
    ingest.assert_not_called()
    report = result["reports"][0]
    assert result["dry_run"] is True
    assert report["source"] == "historic:arso:groundwater:010061"
    assert report["stats"]["skipped_empty"] == 1
    assert report["stats"]["ready_to_ingest"] == 2
    assert all(
        item["sensor_hash"] == report["sensor_hash"] for item in report["sample"]
    )
    assert all(item["source"] == report["source"] for item in report["sample"])


def test_ingest_checks_provenance_registers_then_sends_measurements():
    station = _station()
    sensor_hash = build_registration_payload([station])["sensors"][0]["sensor_hash"]
    with (
        patch(
            "arso_groundwater.runner.load_groundwater_catalog",
            return_value=_catalog([station]),
        ),
        patch("arso_groundwater.runner.fetch_daily_csv", return_value=_CSV),
        patch("arso_groundwater.runner.assert_source_column_available") as provenance,
        patch(
            "arso_groundwater.runner.register_groundwater_stations",
            return_value={"nodes": {}, "sensors": {sensor_hash: 88}},
        ) as register,
        patch(
            "arso_groundwater.runner.send_measurement_chunks",
            return_value=([], 2),
        ) as ingest,
    ):
        result = run(
            station_id=station.station_id,
            year_from=1960,
            year_to=1960,
            dry_run=False,
            api_url="http://middleware/",
            chunk_size=1,
        )

    provenance.assert_called_once_with("http://middleware")
    register.assert_called_once_with("http://middleware", [station])
    ingest.assert_called_once()
    assert ingest.call_args.args[0] == "http://middleware"
    measurements = ingest.call_args.args[1]
    assert len(measurements) == 2
    assert all(item["sensor_hash"] == sensor_hash for item in measurements)
    assert all(item["source"] == "historic:arso:groundwater:010061" for item in measurements)
    assert result["reports"][0]["sensor_id"] == 88
    assert result["totals"]["ingested"] == 2


def test_out_of_range_dates_are_excluded_before_ingest():
    station = _station()
    archive = (
        "Datum;Nivo v absolutnih kotah (m n.m.)\r\n"
        "31.12.1960;214.8\r\n"
        "01.01.1961;214.9\r\n"
    ).encode("utf-8")
    with (
        patch(
            "arso_groundwater.runner.load_groundwater_catalog",
            return_value=_catalog([station]),
        ),
        patch("arso_groundwater.runner.fetch_daily_csv", return_value=archive),
    ):
        result = run(
            station_id=station.station_id,
            year_from=1960,
            year_to=1960,
            dry_run=True,
        )

    assert result["totals"]["ready"] == 1
    assert result["reports"][0]["stats"]["skipped_out_of_range"] == 1


def test_registration_failure_prevents_archive_fetch_and_ingest():
    station = _station()
    with (
        patch(
            "arso_groundwater.runner.load_groundwater_catalog",
            return_value=_catalog([station]),
        ),
        patch("arso_groundwater.runner.assert_source_column_available"),
        patch(
            "arso_groundwater.runner.register_groundwater_stations",
            side_effect=RuntimeError("partial registration"),
        ),
        patch("arso_groundwater.runner.fetch_daily_csv") as fetch,
        patch("arso_groundwater.runner.send_measurement_chunks") as ingest,
    ):
        result = run(
            station_id=station.station_id,
            year_from=1960,
            year_to=1960,
            dry_run=False,
        )

    fetch.assert_not_called()
    ingest.assert_not_called()
    assert result["totals"]["failed_stations"] == 1
    assert "partial registration" in result["reports"][0]["error"]


def test_single_station_must_exist_in_selected_catalog():
    with patch(
        "arso_groundwater.runner.load_groundwater_catalog",
        return_value=_catalog([_station()]),
    ):
        try:
            run(station_id="missing", year_from=1960, year_to=1960)
            assert False, "expected ValueError"
        except ValueError as exc:
            assert "not found" in str(exc)


if __name__ == "__main__":
    test_dry_run_fetches_and_reports_without_registration_or_ingest()
    test_ingest_checks_provenance_registers_then_sends_measurements()
    test_out_of_range_dates_are_excluded_before_ingest()
    test_registration_failure_prevents_archive_fetch_and_ingest()
    test_single_station_must_exist_in_selected_catalog()
    print("ok")
