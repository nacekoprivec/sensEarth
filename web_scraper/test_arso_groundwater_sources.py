"""Tests for selectable groundwater station catalog sources."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from arso_groundwater.catalog import stations_from_feature_collection
from arso_groundwater.sources import (
    CATALOG_SOURCE_ARSO_GIS,
    CATALOG_SOURCE_JSON,
    load_groundwater_catalog,
)
from arso_groundwater.station import GroundwaterStation


def _record(station_id="01094", longitude=16.1):
    return {
        "station_id": station_id,
        "name": "Benica",
        "archive_label": "Benica (Ben - 2/14)",
        "aquifer": "Apaško polje",
        "longitude": longitude,
        "latitude": 46.5,
        "water_body_id": "VTPodV_1001",
    }


def _gis_feature_collection():
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [14.5, 46.0]},
                "properties": {
                    "SIFRA_MM": "65020",
                    "IME_MM": "Preserje (0430)",
                    "LOKACIJA": "Dolina Kamniške Bistrice",
                    "VTPODV_ID": "VTPodV_1001",
                    "OBJECTID": 23,
                },
            }
        ],
    }


def _write_json_catalog(path: Path, records):
    path.write_text(json.dumps({"stations": records}), encoding="utf-8")


def test_arso_gis_source_adapts_catalog_dicts_to_station_records():
    records, source_report = stations_from_feature_collection(
        _gis_feature_collection(), source="fixture"
    )
    with patch(
        "arso_groundwater.sources.load_groundwater_stations",
        return_value=(records, source_report),
    ):
        stations, report = load_groundwater_catalog(source=CATALOG_SOURCE_ARSO_GIS)

    assert stations == [
        GroundwaterStation.from_mapping(
            {
                "station_id": "65020",
                "name": "Preserje",
                "archive_label": "Preserje (0430)",
                "aquifer": "Dolina Kamniške Bistrice",
                "longitude": 14.5,
                "latitude": 46.0,
                "water_body_id": "VTPodV_1001",
            }
        )
    ]
    assert report["catalog_source"] == CATALOG_SOURCE_ARSO_GIS
    assert report["source_report"]["source"] == "fixture"


def test_json_source_loads_and_sorts_normalized_records():
    with TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "stations.json"
        _write_json_catalog(path, [_record("65020"), _record("01094")])

        stations, report = load_groundwater_catalog(
            source=CATALOG_SOURCE_JSON, json_path=path
        )

    assert [station.station_id for station in stations] == ["01094", "65020"]
    assert report["catalog_source"] == CATALOG_SOURCE_JSON
    assert report["station_count"] == 2


def test_json_source_rejects_duplicate_station_ids():
    with TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "stations.json"
        _write_json_catalog(path, [_record(), _record()])

        try:
            load_groundwater_catalog(source=CATALOG_SOURCE_JSON, json_path=path)
            assert False, "expected ValueError"
        except ValueError as exc:
            assert "duplicate station_id" in str(exc)


def test_json_source_rejects_invalid_station_before_returning_catalog():
    with TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "stations.json"
        _write_json_catalog(path, [_record(), _record("65020", longitude=181)])

        try:
            load_groundwater_catalog(source=CATALOG_SOURCE_JSON, json_path=path)
            assert False, "expected ValueError"
        except ValueError as exc:
            assert "index 1" in str(exc)
            assert "longitude" in str(exc)


def test_json_source_rejects_missing_or_malformed_catalog():
    with TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "stations.json"
        path.write_text("{", encoding="utf-8")
        try:
            load_groundwater_catalog(source=CATALOG_SOURCE_JSON, json_path=path)
            assert False, "expected ValueError"
        except ValueError as exc:
            assert "Invalid JSON" in str(exc)

        path.write_text(json.dumps({"features": []}), encoding="utf-8")
        try:
            load_groundwater_catalog(source=CATALOG_SOURCE_JSON, json_path=path)
            assert False, "expected ValueError"
        except ValueError as exc:
            assert "'stations' list" in str(exc)


def test_catalog_source_arguments_are_explicit():
    try:
        load_groundwater_catalog(source=CATALOG_SOURCE_JSON)
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "json_path is required" in str(exc)

    try:
        load_groundwater_catalog(source=CATALOG_SOURCE_ARSO_GIS, json_path="unused.json")
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "only valid" in str(exc)

    try:
        load_groundwater_catalog(source="unknown")
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "Unsupported groundwater catalog source" in str(exc)


if __name__ == "__main__":
    test_arso_gis_source_adapts_catalog_dicts_to_station_records()
    test_json_source_loads_and_sorts_normalized_records()
    test_json_source_rejects_duplicate_station_ids()
    test_json_source_rejects_invalid_station_before_returning_catalog()
    test_json_source_rejects_missing_or_malformed_catalog()
    test_catalog_source_arguments_are_explicit()
    print("ok")
