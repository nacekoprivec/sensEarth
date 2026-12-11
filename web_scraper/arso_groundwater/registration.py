"""Build and submit idempotent groundwater station registration payloads."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List

import requests

from arso_groundwater.station import GroundwaterStation
from utils import request_with_retry

GROUNDWATER_SENSOR_TYPE = "groundwater_level_absolute"
GROUNDWATER_PHENOMENON = "Groundwater Level (absolute elevation)"
GROUNDWATER_UNIT = "m n.m."
_NODE_LABEL = "ARSO groundwater station"
_DATABASE_LABEL_LIMIT = 64


def _entity_hash(entity_type: str, station_id: str) -> str:
    identity = f"sensearth:arso:groundwater:{entity_type}:{station_id}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def build_registration_payload(
    stations: List[GroundwaterStation],
) -> Dict[str, List[Dict[str, Any]]]:
    """Create one middleware node and absolute-level sensor per station."""
    if not stations:
        raise ValueError("Cannot build a registration payload with no stations")

    nodes: List[Dict[str, Any]] = []
    sensors: List[Dict[str, Any]] = []
    seen_ids = set()

    for station in stations:
        if not isinstance(station, GroundwaterStation):
            raise ValueError("stations must contain GroundwaterStation records")
        if station.station_id in seen_ids:
            raise ValueError(f"Duplicate station_id {station.station_id!r}")
        if len(station.name) > _DATABASE_LABEL_LIMIT:
            raise ValueError(
                f"Station {station.station_id!r} name exceeds the "
                f"{_DATABASE_LABEL_LIMIT}-character sensor label limit"
            )
        seen_ids.add(station.station_id)

        node_hash = _entity_hash("node", station.station_id)
        sensor_hash = _entity_hash("sensor:absolute-level", station.station_id)
        metadata = {"sifra": station.station_id}
        if station.archive_label != station.name:
            metadata["archive_label"] = station.archive_label
        if station.aquifer:
            metadata["aquifer"] = station.aquifer
        if station.water_body_id:
            metadata["water_body_id"] = station.water_body_id

        nodes.append(
            {
                "node_label": _NODE_LABEL,
                "node_hash": node_hash,
                "longitude": station.longitude,
                "latitude": station.latitude,
                "altitude": None,
                "description": (
                    f"ARSO groundwater station {station.name} "
                    f"(SIFRA_MM {station.station_id})"
                ),
            }
        )
        sensors.append(
            {
                "sensor_label": station.name,
                "sensor_hash": sensor_hash,
                "node_hash": node_hash,
                "sensor_type": {
                    "name": GROUNDWATER_SENSOR_TYPE,
                    "phenomenon": GROUNDWATER_PHENOMENON,
                    "unit": GROUNDWATER_UNIT,
                    "value_min": None,
                    "value_max": None,
                },
                "longitude": station.longitude,
                "latitude": station.latitude,
                "altitude": None,
                "sensor_description": (
                    "ARSO groundwater level measured as absolute elevation"
                ),
                "metadata": metadata,
            }
        )

    return {"nodes": nodes, "sensors": sensors}


def register_groundwater_stations(
    api_url: str,
    stations: List[GroundwaterStation],
) -> Dict[str, Any]:
    """POST registrations and fail if middleware reports partial registration."""
    payload = build_registration_payload(stations)
    endpoint = f"{api_url.rstrip('/')}/register"
    response = request_with_retry(
        requests.post,
        endpoint,
        json=payload,
        timeout=60,
    )
    try:
        body = response.json()
    except ValueError as exc:
        raise RuntimeError(f"/register returned non-JSON response: {exc}") from exc

    if not isinstance(body, dict):
        raise RuntimeError(f"Unexpected /register response type: {type(body)}")

    failed_nodes = body.get("failed_nodes") or []
    failed_sensors = body.get("failed_sensors") or []
    if failed_nodes or failed_sensors:
        raise RuntimeError(
            "Groundwater registration was incomplete: "
            f"failed_nodes={failed_nodes!r}, failed_sensors={failed_sensors!r}"
        )

    expected_nodes = {node["node_hash"] for node in payload["nodes"]}
    expected_sensors = {sensor["sensor_hash"] for sensor in payload["sensors"]}
    registered_nodes = body.get("nodes")
    registered_sensors = body.get("sensors")
    if not isinstance(registered_nodes, dict) or not isinstance(registered_sensors, dict):
        raise RuntimeError("/register response must contain node and sensor mappings")

    missing_nodes = expected_nodes - registered_nodes.keys()
    missing_sensors = expected_sensors - registered_sensors.keys()
    if missing_nodes or missing_sensors:
        raise RuntimeError(
            "Groundwater registration response omitted expected hashes: "
            f"nodes={sorted(missing_nodes)}, sensors={sorted(missing_sensors)}"
        )

    return body
