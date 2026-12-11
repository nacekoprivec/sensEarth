"""Source-neutral groundwater station record."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


def _optional_text(value: Any, field: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string or None")
    return value.strip() or None


def _coordinate(value: Any, field: str, minimum: float, maximum: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a finite number")
    try:
        coordinate = float(value)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(f"{field} must be a finite number") from None
    if not math.isfinite(coordinate) or not minimum <= coordinate <= maximum:
        raise ValueError(f"{field} must be within [{minimum}, {maximum}]")
    return coordinate


@dataclass(frozen=True)
class GroundwaterStation:
    """Normalized station data independent of its catalog source."""

    station_id: str
    name: str
    archive_label: str
    aquifer: Optional[str]
    longitude: float
    latitude: float
    water_body_id: Optional[str] = None

    def __post_init__(self) -> None:
        station_id = _optional_text(self.station_id, "station_id")
        if station_id is None:
            raise ValueError("station_id must be a non-empty string")

        name = _optional_text(self.name, "name")
        if name is None:
            raise ValueError("name must be a non-empty string")

        archive_label = _optional_text(self.archive_label, "archive_label")
        object.__setattr__(self, "station_id", station_id)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "archive_label", archive_label or name)
        object.__setattr__(self, "aquifer", _optional_text(self.aquifer, "aquifer"))
        object.__setattr__(
            self,
            "longitude",
            _coordinate(self.longitude, "longitude", -180, 180),
        )
        object.__setattr__(
            self,
            "latitude",
            _coordinate(self.latitude, "latitude", -90, 90),
        )
        object.__setattr__(
            self,
            "water_body_id",
            _optional_text(self.water_body_id, "water_body_id"),
        )

    @classmethod
    def from_mapping(cls, record: Dict[str, Any]) -> "GroundwaterStation":
        """Validate a normalized record from a GIS, file, or other adapter."""
        if not isinstance(record, dict):
            raise ValueError("station record must be an object")

        return cls(
            station_id=record.get("station_id"),
            name=record.get("name"),
            archive_label=record.get("archive_label"),
            aquifer=record.get("aquifer"),
            longitude=record.get("longitude"),
            latitude=record.get("latitude"),
            water_body_id=record.get("water_body_id"),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return the normalized record as a plain mapping for existing helpers."""
        return asdict(self)
