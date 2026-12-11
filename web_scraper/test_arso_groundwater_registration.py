"""Tests for groundwater registration payloads and mocked middleware calls."""

from unittest.mock import MagicMock, patch

from arso_groundwater.registration import (
    GROUNDWATER_SENSOR_TYPE,
    GROUNDWATER_UNIT,
    build_registration_payload,
    register_groundwater_stations,
)
from arso_groundwater.station import GroundwaterStation


def _station(
    station_id="01094",
    name="Benica",
    archive_label="Benica (Ben - 2/14)",
    aquifer="Apaško polje",
):
    return GroundwaterStation.from_mapping(
        {
            "station_id": station_id,
            "name": name,
            "archive_label": archive_label,
            "aquifer": aquifer,
            "longitude": 16.1,
            "latitude": 46.5,
            "water_body_id": "VTPodV_1001",
        }
    )


def test_payload_has_one_node_and_absolute_level_sensor():
    payload = build_registration_payload([_station()])

    assert len(payload["nodes"]) == 1
    assert len(payload["sensors"]) == 1
    node = payload["nodes"][0]
    sensor = payload["sensors"][0]
    assert node["longitude"] == sensor["longitude"] == 16.1
    assert node["latitude"] == sensor["latitude"] == 46.5
    assert node["altitude"] is None
    assert sensor["altitude"] is None
    assert sensor["sensor_type"]["name"] == GROUNDWATER_SENSOR_TYPE
    assert sensor["sensor_type"]["unit"] == GROUNDWATER_UNIT
    assert sensor["sensor_type"]["value_min"] is None
    assert sensor["sensor_type"]["value_max"] is None
    assert sensor["metadata"] == {
        "sifra": "01094",
        "archive_label": "Benica (Ben - 2/14)",
        "aquifer": "Apaško polje",
        "water_body_id": "VTPodV_1001",
    }


def test_hashes_are_station_stable_and_entity_specific():
    first = build_registration_payload([_station("01094")])
    repeated = build_registration_payload([_station("01094", name="Updated name")])
    other_station = build_registration_payload([_station("65020")])

    assert first["nodes"][0]["node_hash"] == repeated["nodes"][0]["node_hash"]
    assert first["sensors"][0]["sensor_hash"] == repeated["sensors"][0]["sensor_hash"]
    assert first["nodes"][0]["node_hash"] != first["sensors"][0]["sensor_hash"]
    assert first["nodes"][0]["node_hash"] != other_station["nodes"][0]["node_hash"]
    assert first["sensors"][0]["sensor_hash"] != other_station["sensors"][0]["sensor_hash"]


def test_payload_rejects_empty_duplicate_and_overlong_labels():
    try:
        build_registration_payload([])
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "no stations" in str(exc)

    try:
        build_registration_payload([_station(), _station()])
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "Duplicate station_id" in str(exc)

    try:
        build_registration_payload([_station(name="x" * 65)])
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "64-character" in str(exc)


def test_register_posts_expected_payload_and_accepts_complete_response():
    station = _station()
    payload = build_registration_payload([station])
    response = MagicMock()
    response.json.return_value = {
        "nodes": {payload["nodes"][0]["node_hash"]: 11},
        "sensors": {payload["sensors"][0]["sensor_hash"]: 22},
    }

    with patch(
        "arso_groundwater.registration.request_with_retry",
        return_value=response,
    ) as request:
        result = register_groundwater_stations("http://middleware/", [station])

    request.assert_called_once()
    assert request.call_args.args[0]
    assert request.call_args.args[1] == "http://middleware/register"
    assert request.call_args.kwargs["json"] == payload
    assert result == response.json.return_value


def test_register_rejects_partial_or_malformed_responses():
    station = _station()
    partial_response = MagicMock()
    partial_response.json.return_value = {
        "nodes": {},
        "sensors": {},
        "failed_sensors": [{"sensor_hash": "failed", "error": "db"}],
    }
    with patch(
        "arso_groundwater.registration.request_with_retry",
        return_value=partial_response,
    ):
        try:
            register_groundwater_stations("http://middleware", [station])
            assert False, "expected RuntimeError"
        except RuntimeError as exc:
            assert "incomplete" in str(exc)

    malformed_response = MagicMock()
    malformed_response.json.return_value = {"nodes": {}, "sensors": []}
    with patch(
        "arso_groundwater.registration.request_with_retry",
        return_value=malformed_response,
    ):
        try:
            register_groundwater_stations("http://middleware", [station])
            assert False, "expected RuntimeError"
        except RuntimeError as exc:
            assert "mappings" in str(exc)


if __name__ == "__main__":
    test_payload_has_one_node_and_absolute_level_sensor()
    test_hashes_are_station_stable_and_entity_specific()
    test_payload_rejects_empty_duplicate_and_overlong_labels()
    test_register_posts_expected_payload_and_accepts_complete_response()
    test_register_rejects_partial_or_malformed_responses()
    print("ok")
