"""Tests for the source-neutral groundwater station record."""

from arso_groundwater.station import GroundwaterStation


def _record(**overrides):
    record = {
        "station_id": "01094",
        "name": "Benica",
        "archive_label": "Benica (Ben - 2/14)",
        "aquifer": "Apaško polje",
        "longitude": 16.1,
        "latitude": 46.5,
        "water_body_id": "VTPodV_1001",
        "gis_objectid": 123,
    }
    record.update(overrides)
    return record


def test_record_normalizes_common_station_fields():
    station = GroundwaterStation.from_mapping(_record())

    assert station.station_id == "01094"
    assert station.name == "Benica"
    assert station.archive_label == "Benica (Ben - 2/14)"
    assert station.aquifer == "Apaško polje"
    assert station.longitude == 16.1
    assert station.latitude == 46.5
    assert station.water_body_id == "VTPodV_1001"
    assert "gis_objectid" not in station.to_dict()


def test_record_trims_text_and_defaults_archive_label():
    station = GroundwaterStation.from_mapping(
        _record(name="  Benica ", archive_label=" ", aquifer=" Apaško polje ")
    )

    assert station.name == "Benica"
    assert station.archive_label == "Benica"
    assert station.aquifer == "Apaško polje"


def test_record_preserves_leading_zero_station_id():
    station = GroundwaterStation.from_mapping(_record(station_id=" 001094 "))

    assert station.station_id == "001094"


def test_record_rejects_missing_identity_or_name():
    for overrides, expected in (
        ({"station_id": ""}, "station_id"),
        ({"station_id": 1094}, "station_id"),
        ({"name": " "}, "name"),
    ):
        try:
            GroundwaterStation.from_mapping(_record(**overrides))
            assert False, "expected ValueError"
        except ValueError as exc:
            assert expected in str(exc)


def test_record_rejects_invalid_coordinates():
    for overrides, expected in (
        ({"longitude": float("nan")}, "longitude"),
        ({"longitude": 181}, "longitude"),
        ({"latitude": "not-a-number"}, "latitude"),
        ({"latitude": True}, "latitude"),
    ):
        try:
            GroundwaterStation.from_mapping(_record(**overrides))
            assert False, "expected ValueError"
        except ValueError as exc:
            assert expected in str(exc)


if __name__ == "__main__":
    test_record_normalizes_common_station_fields()
    test_record_trims_text_and_defaults_archive_label()
    test_record_preserves_leading_zero_station_id()
    test_record_rejects_missing_identity_or_name()
    test_record_rejects_invalid_coordinates()
    print("ok")
