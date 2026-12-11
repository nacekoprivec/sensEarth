"""Parse the ARSO pod_arhiv absolute-groundwater-elevation CSV."""

from __future__ import annotations

import csv
import io
import math
from typing import Any, Dict, List

from arso_historic.daily_csv import parse_date_to_utc_midnight

DATE_COLUMN = "Datum"
ABSOLUTE_LEVEL_COLUMN = "Nivo v absolutnih kotah (m n.m.)"


def _decode_csv(raw: bytes) -> str:
    if not isinstance(raw, bytes):
        raise ValueError("ARSO groundwater archive response must be bytes")

    for encoding in ("utf-8-sig", "cp1250"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def _read_rows(raw: bytes) -> tuple[List[str], List[Dict[str, Any]]]:
    text = _decode_csv(raw)
    reader = csv.DictReader(io.StringIO(text), delimiter=";")
    headers = [header.strip() for header in (reader.fieldnames or [])]
    if not headers or any(not header for header in headers):
        raise ValueError("ARSO groundwater CSV is missing a valid header row")
    if len(set(headers)) != len(headers):
        raise ValueError(f"ARSO groundwater CSV has duplicate headers: {headers}")
    if DATE_COLUMN not in headers or ABSOLUTE_LEVEL_COLUMN not in headers:
        raise ValueError(
            "ARSO groundwater CSV must contain columns "
            f"{DATE_COLUMN!r} and {ABSOLUTE_LEVEL_COLUMN!r}; got {headers}"
        )

    rows = []
    for row_number, row in enumerate(reader, start=2):
        if None in row:
            raise ValueError(
                f"ARSO groundwater CSV row {row_number} has more fields than its header"
            )
        rows.append(
            {
                (key or "").strip(): (value or "").strip()
                for key, value in row.items()
            }
        )
    return headers, rows


def parse_daily_csv(raw: bytes) -> Dict[str, Any]:
    """
    Parse only the absolute-elevation column; blank values mean no observation.

    The archive uses date-only rows such as ``01.01.1960`` when no reading is
    available. Those rows are counted as empty and do not produce measurements.
    """
    headers, rows = _read_rows(raw)
    measurements: List[Dict[str, Any]] = []
    stats = {
        "seen": 0,
        "kept": 0,
        "skipped_empty": 0,
        "skipped_bad_ts": 0,
        "skipped_bad_value": 0,
    }
    seen_dates = set()

    for row in rows:
        if not any(row.values()):
            continue
        stats["seen"] += 1

        try:
            timestamp = parse_date_to_utc_midnight(row.get(DATE_COLUMN, ""))
        except ValueError:
            stats["skipped_bad_ts"] += 1
            continue

        raw_value = row.get(ABSOLUTE_LEVEL_COLUMN, "")
        if not raw_value:
            stats["skipped_empty"] += 1
            continue

        try:
            value = float(raw_value.replace(",", "."))
        except ValueError:
            stats["skipped_bad_value"] += 1
            continue
        if not math.isfinite(value):
            stats["skipped_bad_value"] += 1
            continue

        if timestamp in seen_dates:
            raise ValueError(
                f"ARSO groundwater CSV contains duplicate date {timestamp[:10]}"
            )
        seen_dates.add(timestamp)
        measurements.append(
            {
                "timestamp_utc": timestamp,
                "value": value,
                "source_column": ABSOLUTE_LEVEL_COLUMN,
            }
        )
        stats["kept"] += 1

    return {
        "headers": headers,
        "measurements": measurements,
        "stats": stats,
    }
