"""Select and normalize groundwater station catalog sources."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from arso_groundwater.catalog import load_groundwater_stations
from arso_groundwater.station import GroundwaterStation

CATALOG_SOURCE_ARSO_GIS = "arso_gis"
CATALOG_SOURCE_JSON = "json"


def _normalize_stations(
    records: List[Dict[str, Any]],
    *,
    source_name: str,
) -> List[GroundwaterStation]:
    if not records:
        raise ValueError(f"{source_name} catalog contains no stations")

    stations: List[GroundwaterStation] = []
    seen_ids = set()
    for index, record in enumerate(records):
        try:
            station = GroundwaterStation.from_mapping(record)
        except ValueError as exc:
            raise ValueError(
                f"{source_name} catalog station at index {index} is invalid: {exc}"
            ) from exc

        if station.station_id in seen_ids:
            raise ValueError(
                f"{source_name} catalog has duplicate station_id "
                f"{station.station_id!r}"
            )
        seen_ids.add(station.station_id)
        stations.append(station)

    return sorted(stations, key=lambda station: station.station_id)


def _read_json_catalog(path: Path) -> List[Dict[str, Any]]:
    try:
        body = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in groundwater catalog {path}: {exc}") from exc
    
    if not isinstance(body, dict) or not isinstance(body.get("stations"), list):
        raise ValueError(
            f"Groundwater JSON catalog {path} must be an object "
            "containing a 'stations' list"
        )
    return body["stations"]


def load_groundwater_catalog(
    *,
    source: str = CATALOG_SOURCE_ARSO_GIS,
    json_path: Optional[Union[str, Path]] = None,
) -> Tuple[List[GroundwaterStation], Dict[str, Any]]:
    """
    Load stations from ARSO GIS or an explicitly selected local JSON catalog.

    JSON catalog shape: {"stations": [{"station_id": ..., "name": ...,
    "longitude": ..., "latitude": ..., ...}]}.
    """
    if source == CATALOG_SOURCE_ARSO_GIS:
        if json_path is not None:
            raise ValueError("json_path is only valid when source='json'")
        records, source_report = load_groundwater_stations()
        stations = _normalize_stations(records, source_name=source)
        return stations, {
            "catalog_source": source,
            "station_count": len(stations),
            "source_report": source_report,
        }

    if source == CATALOG_SOURCE_JSON:
        if json_path is None:
            raise ValueError("json_path is required when source='json'")
        path = Path(json_path)
        records = _read_json_catalog(path)
        stations = _normalize_stations(records, source_name=f"JSON {path}")
        return stations, {
            "catalog_source": source,
            "catalog_path": str(path),
            "station_count": len(stations),
        }

    raise ValueError(
        f"Unsupported groundwater catalog source {source!r}; "
        f"choose {CATALOG_SOURCE_ARSO_GIS!r} or {CATALOG_SOURCE_JSON!r}"
    )
