"""One-shot ARSO groundwater discovery and historic archive import."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from typing import Optional, Sequence

from arso_groundwater.runner import run
from arso_groundwater.sources import CATALOG_SOURCE_ARSO_GIS, CATALOG_SOURCE_JSON

_YEAR_MIN = 1900


def _exit_code(result: dict, dry_run: bool) -> int:
    if result["totals"]["failed_stations"] or result["station_count"] == 0:
        return 1
    if not dry_run and result["totals"]["ready"] and not result["totals"]["ingested"]:
        return 1
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    current_year = datetime.now(timezone.utc).year
    parser = argparse.ArgumentParser(
        description="Discover ARSO groundwater stations and import absolute levels"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and report only; no registration or measurement writes (default)",
    )
    mode.add_argument(
        "--ingest",
        action="store_true",
        help="Register stations and write measurements through middleware",
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--sifra", help="Single station ID from the selected catalog")
    selection.add_argument(
        "--all-stations",
        action="store_true",
        help="Process every station in the selected catalog",
    )
    parser.add_argument(
        "--from",
        dest="year_from",
        type=int,
        default=None,
        help=f"Start year inclusive (default: {_YEAR_MIN}; required with --all-stations)",
    )
    parser.add_argument(
        "--to",
        dest="year_to",
        type=int,
        default=current_year,
        help=f"End year inclusive (default: {current_year})",
    )
    parser.add_argument(
        "--catalog-source",
        choices=(CATALOG_SOURCE_ARSO_GIS, CATALOG_SOURCE_JSON),
        default=CATALOG_SOURCE_ARSO_GIS,
    )
    parser.add_argument(
        "--catalog-json",
        help="Path to a reviewed local JSON catalog (required for --catalog-source json)",
    )
    parser.add_argument(
        "--api",
        default=None,
        help="Middleware API base URL (default: MIDDLEWARE_API or localhost:5006)",
    )
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--json", action="store_true", help="Print full JSON report")
    args = parser.parse_args(argv)

    if args.all_stations and args.year_from is None:
        parser.error("--all-stations requires explicit --from to avoid accidental bulk fetch")

    year_from = args.year_from if args.year_from is not None else _YEAR_MIN
    if year_from < _YEAR_MIN or args.year_to > current_year + 1:
        parser.error(f"years must be in [{_YEAR_MIN}, {current_year + 1}]")
    if year_from > args.year_to:
        parser.error("--from must be <= --to")
    if args.chunk_size < 1:
        parser.error("--chunk-size must be >= 1")
    if args.catalog_source == CATALOG_SOURCE_JSON and not args.catalog_json:
        parser.error("--catalog-source json requires --catalog-json")
    if args.catalog_source == CATALOG_SOURCE_ARSO_GIS and args.catalog_json:
        parser.error("--catalog-json is only valid with --catalog-source json")

    dry_run = not args.ingest
    try:
        result = run(
            station_id=args.sifra,
            year_from=year_from,
            year_to=args.year_to,
            dry_run=dry_run,
            api_url=args.api,
            chunk_size=args.chunk_size,
            catalog_source=args.catalog_source,
            catalog_json=args.catalog_json,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return _exit_code(result, dry_run)

    mode_label = "DRY-RUN" if dry_run else "INGEST"
    for report in result["reports"]:
        if "error" in report:
            print(f"  sifra={report['station_id']} ERROR: {report['error']}")
            continue
        stats = report["stats"]
        print(
            f"  sifra={report['station_id']} "
            f"kept={stats['kept']} ready={stats['ready_to_ingest']} "
            f"empty={stats['skipped_empty']} bad_ts={stats['skipped_bad_ts']} "
            f"bad_value={stats['skipped_bad_value']} "
            f"out_of_range={stats['skipped_out_of_range']}"
        )
        print(
            f"    sensor_hash={report['sensor_hash']} "
            f"sensor_id={report.get('sensor_id', 'not registered in dry-run')}"
        )
        if report["sample"]:
            print(f"    sample: {report['sample'][:2]}")

    totals = result["totals"]
    print(
        f"[{mode_label}] stations={result['station_count']} "
        f"ok={totals['ok_stations']} failed={totals['failed_stations']} "
        f"years={year_from}-{args.year_to} ready={totals['ready']} "
        f"ingested={totals['ingested']} duration_s={totals['duration_s']:.1f}"
    )
    return _exit_code(result, dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
