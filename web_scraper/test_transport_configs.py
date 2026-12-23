import json

from enricher import Enricher
from extractors.json_extractor import JSONExtractor
from mapper import Mapper
from utils import load_configs, normalize_timestamp


def test_bicikelj_nested_stations_and_utc_timestamp():
    config, mapping = load_configs(selected=["bicikelj"])[0]
    payload = {"network": {"stations": [{
        "id": "bike-station", "name": "Station", "latitude": 46.05,
        "longitude": 14.51, "free_bikes": 0, "empty_slots": 20,
        "timestamp": "2026-12-14T14:13:45.563146+00:00Z",
    }]}}
    records = JSONExtractor().extract(json.dumps(payload).encode(), config["root_tag"])
    record = Enricher().enrich_record(Mapper(mapping).map_record(records[0]))
    assert record["node"]["node_serial"] == "bike-station"
    measurements = [sensor["measurements"][0] for sensor in record["sensors"]]
    assert [measurement["value"] for measurement in measurements] == [0, 20]
    assert normalize_timestamp(measurements[0]["timestamp_utc"]) == "2026-12-14 14:13:45"
    assert normalize_timestamp("2026-12-14T15:13:45+01:00") == "2026-12-14 14:13:45"
