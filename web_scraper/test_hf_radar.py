import json

from extractors.hf_radar_extractor import HFRadarExtractor
from mapper import Mapper
from enricher import Enricher
from utils import load_configs, normalize_timestamp


def test_piran_radial_current_quality_and_direction():
    config, mapping = load_configs(selected=["piran_hf_radar_radial"])[0]
    timestamp = "2026-12-23T09:30:00Z"
    data = {"table": {
        "columnNames": ["time", "depth", "latitude", "longitude", "RDVA", "DRVA", "QCflag"],
        "rows": [
            [timestamp, 0, 45.54, 13.56, -0.5, 90, 1],
            [timestamp, 0, 45.54, 13.57, 0.5, 90, 2],
            [timestamp, 0, 45.54, 13.58, 0, 90, 1],
            [timestamp, 0, 45.54, 13.59, 0.2, 90, 4],
            [timestamp, 0, 45.54, 13.60, None, None, None],
        ],
    }}
    records = HFRadarExtractor().extract(json.dumps(data).encode(), config["root_tag"])
    assert len(records) == 3
    assert [r["velocity"] for r in records] == [-0.5, 0.5, 0]
    assert [r["direction"] for r in records] == [270, 90, None]
    assert len({r["grid_cell_id"] for r in records}) == 3
    record = Enricher().enrich_record(Mapper(mapping).map_record(records[0]))
    assert record["node"]["latitude"] == 45.54
    assert record["node"]["longitude"] == 13.56
    assert record["sensors"][0]["measurements"][0]["value"] == -0.5
    assert normalize_timestamp(record["sensors"][1]["measurements"][0]["timestamp_utc"]) == "2026-12-23 09:30:00"


def test_total_current_uses_true_north_bearing():
    data = {"table": {
        "columnNames": ["time", "depth", "latitude", "longitude", "EWCT", "NSCT", "QCflag"],
        "rows": [
            ["2026-12-23T09:00:00Z", 0, 45.55, 13.55, 3, 4, 1],
            ["2026-12-23T09:00:00Z", 0, 45.55, 13.56, -1, 0, 1],
            ["2026-12-23T09:00:00Z", 0, 45.55, 13.57, 0, 0, 1],
        ],
    }}
    records = HFRadarExtractor().extract(json.dumps(data).encode())
    assert records[0]["velocity"] == 5
    assert abs(records[0]["direction"] - 36.87) < 0.01
    assert records[1]["direction"] == 270
    assert records[2]["direction"] is None
