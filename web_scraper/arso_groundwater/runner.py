"""Discover, register, and backfill ARSO groundwater stations."""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union

from logger import logger

from arso_groundwater.daily_csv import parse_daily_csv
from arso_groundwater.fetch_groundwater import build_daily_csv_url, fetch_daily_csv
from arso_groundwater.registration import (
    build_registration_payload,
    register_groundwater_stations,
)
from arso_groundwater.sources import (
    CATALOG_SOURCE_ARSO_GIS,
    load_groundwater_catalog,
)
from arso_groundwater.station import GroundwaterStation
from arso_historic.runner import assert_source_column_available, send_measurement_chunks


_YEAR_MIN = 1900


def default_api_url() -> str:
    return os.getenv("MIDDLEWARE_API", "http://localhost:5006").rstrip("/")


def _validate_run(
    year_from: int,
    year_to: int,
    chunk_size: int,
) -> None:
    if (
        isinstance(year_from, bool)
        or not isinstance(year_from, int)
        or isinstance(year_to, bool)
        or not isinstance(year_to, int)
    ):
        raise ValueError("years must be integers")
    current_year = datetime.now(timezone.utc).year
    year_max = current_year + 1
    if year_from < _YEAR_MIN or year_to > year_max or year_from > year_to:
        raise ValueError(
            f"years must satisfy {_YEAR_MIN} <= year_from <= year_to <= {year_max}"
        )
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")


def _source_tag(station_id: str) -> str:
    return f"historic:arso:groundwater:{station_id}"


def _empty_totals() -> Dict[str, Any]:
    return {
        "ok_stations": 0,
        "failed_stations": 0,
        "seen": 0,
        "kept": 0,
        "ready": 0,
        "ingested": 0,
        "skipped_empty": 0,
        "skipped_bad_ts": 0,
        "skipped_bad_value": 0,
        "skipped_out_of_range": 0,
        "duration_s": 0.0,
    }


def _measurement_payload(
    station: GroundwaterStation,
    parsed: Dict[str, Any],
    year_from: int,
    year_to: int,
) -> tuple[List[Dict[str, Any]], Dict[str, int]]:
    sensor = build_registration_payload([station])["sensors"][0]
    source = _source_tag(station.station_id)
    measurements = []
    stats = dict(parsed["stats"])
    stats["skipped_out_of_range"] = 0

    for measurement in parsed["measurements"]:
        year = int(measurement["timestamp_utc"][:4])
        if not year_from <= year <= year_to:
            stats["skipped_out_of_range"] += 1
            continue
        measurements.append(
            {
                "sensor_hash": sensor["sensor_hash"],
                "timestamp_utc": measurement["timestamp_utc"],
                "value": str(measurement["value"]),
                "source": source,
            }
        )
    return measurements, stats


def run(
    *,
    station_id: Optional[str] = None,
    year_from: int = _YEAR_MIN,
    year_to: Optional[int] = None,
    dry_run: bool = True,
    api_url: Optional[str] = None,
    chunk_size: int = 500,
    catalog_source: str = CATALOG_SOURCE_ARSO_GIS,
    catalog_json: Optional[Union[str, os.PathLike]] = None,
) -> Dict[str, Any]:
    """Run the groundwater historic import; dry-run is read-only."""
    started = time.monotonic()
    if year_to is None:
        year_to = datetime.now(timezone.utc).year
    _validate_run(year_from, year_to, chunk_size)

    api = (api_url or default_api_url()).rstrip("/")
    if not dry_run:
        assert_source_column_available(api)

    stations, catalog_report = load_groundwater_catalog(
        source=catalog_source,
        json_path=catalog_json,
    )
    if station_id is not None:
        station_id = station_id.strip()
        if not station_id:
            raise ValueError("station_id must not be empty")
        stations = [station for station in stations if station.station_id == station_id]
        if not stations:
            raise ValueError(
                f"Station {station_id!r} was not found in the selected catalog"
            )

    totals = _empty_totals()
    reports: List[Dict[str, Any]] = []

    for station in stations:
        source = _source_tag(station.station_id)
        report: Dict[str, Any] = {
            "station_id": station.station_id,
            "name": station.name,
            "source": source,
        }
        try:
            payload = build_registration_payload([station])
            sensor = payload["sensors"][0]
            report["sensor_hash"] = sensor["sensor_hash"]

            if not dry_run:
                registration = register_groundwater_stations(api, [station])
                report["sensor_id"] = registration["sensors"][sensor["sensor_hash"]]

            report["url"] = build_daily_csv_url(station, year_from, year_to)
            raw = fetch_daily_csv(station, year_from, year_to)
            parsed = parse_daily_csv(raw)
            measurements, stats = _measurement_payload(
                station,
                parsed,
                year_from,
                year_to,
            )
            report["headers"] = parsed["headers"]
            report["stats"] = {
                **stats,
                "ready_to_ingest": len(measurements),
            }
            report["sample"] = measurements[:5]

            totals["ok_stations"] += 1
            for key in (
                "seen",
                "kept",
                "skipped_empty",
                "skipped_bad_ts",
                "skipped_bad_value",
                "skipped_out_of_range",
            ):
                totals[key] += stats.get(key, 0)
            totals["ready"] += len(measurements)

            if not dry_run and measurements:
                _, inserted = send_measurement_chunks(
                    api,
                    measurements,
                    chunk_size=chunk_size,
                )
                totals["ingested"] += inserted
        except Exception as exc:
            totals["failed_stations"] += 1
            report["error"] = str(exc)
            logger.error(
                "[arso_groundwater] station=%s failed: %s",
                station.station_id,
                exc,
                exc_info=True,
            )
        reports.append(report)

    totals["duration_s"] = round(time.monotonic() - started, 3)
    return {
        "dry_run": dry_run,
        "year_from": year_from,
        "year_to": year_to,
        "catalog": catalog_report,
        "station_count": len(stations),
        "totals": totals,
        "reports": reports,
    }
