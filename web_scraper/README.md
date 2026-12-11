# Web Scrapers

This module fetches, extracts, and maps external data sources into the SensEarth format.

## Overview

The web scraper consists of:
- **Fetcher**: Retrieves raw data from URLs.
- **Extractor**: Parses data based on format (XML, JSON, CSV, HTML).
- **Mapper**: Transforms extracted data into nodes and sensors.
- **Enricher**: Adds metadata like coordinates.
- **Scraper**: Orchestrates the process, handles state, and sends data to the API.

## Configuration

Each scraper uses a JSON config file in `configs/`. Example:

```json
{
  "scraper_config": {
    "name": "GorivaSI_Diesel_Scraper",
    "description": "Scraper for diesel fuel prices from goriva.si API",
    "target_url": "https://goriva.si/api/v1/search/?format=json&position=Ljubljana",
    "fetch_interval": 1800,
    "format": "json",
    "root_tag": "results"
  },
  "mapping_config": {
    "node": {
      "node_label": "Fuel_Station",
      "node_serial": "pk",
      "longitude": "lng",
      "latitude": "lat",
      "altitude": null
    },
    "sensors": [
      {
        "sensor_label": "name",
        "sensor_name": "Diesel Price Sensor",
        "longitude": "lng",
        "latitude": "lat",
        "altitude": null,
        "sensor_description": "Diesel fuel price from goriva.si",
        "measurements": [
          {
            "value": "prices.dizel",
            "timestamp_utc": null
          }
        ],
        "sensor_type": {
          "name": "diesel_price",
          "phenomenon": "Diesel Fuel Price",
          "unit": "EUR/L",
          "value_min": 0,
          "value_max": 5
        }
      }
    ]
  }
}
```

### Required Parameters

- **scraper_config**:
  - `name`: Unique scraper identifier.
  - `description`: Optional description.
  - `target_url`: URL to scrape.
  - `fetch_interval`: Seconds between fetches (0 for one-time).
  - `format`: Data format (json, xml, html, csv).
  - `root_tag`: Root element or delimiter for extraction.

- **mapping_config**:
  - **node**: Defines node structure.
    - `node_label`: Node name.
    - `node_serial`: Unique node ID.
    - `longitude`, `latitude`: Required coordinates.
    - `altitude`: Optional.
  - **sensors**: Array of sensor definitions.
    - `sensor_label`: Label from scraped data.
    - `sensor_name`: Sensor name.
    - `longitude`, `latitude`, `altitude`: Coordinates (can reference node fields).
    - `sensor_description`: Optional.
    - `measurements`: Array of measurements.
      - `value`: Path to value (e.g., "prices.dizel").
      - `timestamp_utc`: Timestamp path or null (uses scrape time).
    - `sensor_type`: Required type definition.
      - `name`: Type name.
      - `phenomenon`: Description.
      - `unit`: Unit of measurement.
      - `value_min`, `value_max`: Value range.

## Usage

Run with Docker Compose:

- **Normal scraping**: `docker compose run scraper python scraper.py`
- **Specific configs**: `docker compose run scraper python scraper.py --config config1 config2`
- **Historic CSV import**: `docker compose run scraper python historic_import.py --file ingest/data.csv`
- **ARSO historic (known sifra sensors)**:
  - Dry-run: `docker compose run scraper python arso_historic_import.py --dry-run --sifra 9275 --from 1994 --to 1994`
  - Ingest: `docker compose run scraper python arso_historic_import.py --ingest --sifra 9275 --from 1994 --to 1994`
- **ARSO groundwater historic import** (discovers and registers one absolute-level sensor per station):
  - Dry-run one station: `docker compose run --rm scraper python arso_groundwater_import.py --dry-run --sifra "<SIFRA_MM>" --from 1960 --to 1960 --catalog-source json --catalog-json "<container-path-to-reviewed-catalog.json>"`
  - Ingest one station: `docker compose run --rm scraper python arso_groundwater_import.py --ingest --sifra "<SIFRA_MM>" --from 1960 --to 1960 --catalog-source json --catalog-json "<container-path-to-reviewed-catalog.json>"`
  - Dry-run all stations: `docker compose run --rm scraper python arso_groundwater_import.py --dry-run --all-stations --from 1960 --to 1960 --catalog-source json --catalog-json "<container-path-to-reviewed-catalog.json>"`
  - Ingest all stations: `docker compose run --rm scraper python arso_groundwater_import.py --ingest --all-stations --from 1960 --to 1960 --catalog-source json --catalog-json "<container-path-to-reviewed-catalog.json>"`
- **Replay MinIO data**: `docker compose run scraper python minio_replay.py`

Historic and MinIO replay are separate entrypoints — they are not flags on `scraper.py`.
`arso_historic_import.py` only targets existing sensors with `metadata.sifra` (no `/register`).

`arso_groundwater_import.py` uses the layer-23 ARSO GIS catalog by default. When
that service is unavailable, an explicitly selected local JSON catalog can be
used with `--catalog-source json --catalog-json <path>`. The catalog file must
contain a top-level `stations` array of reviewed, real station records. Each
record uses `station_id` (the exact archive-compatible `SIFRA_MM` string),
`name`, `longitude`, and `latitude`; optional fields are `archive_label`,
`aquifer` (sent as archive parameter `p_vodotok`), and `water_body_id`.
Do not use test fixtures or invented station data for ingestion.

Dry-run is the default and reads the catalog/archive to report what would be
registered and ingested; it does not call middleware registration or ingest
endpoints. Ingest mode first checks measurement provenance, then registers each
station before fetching and sending its measurements. A station may remain
registered if its archive fetch subsequently fails; rerunning is safe because
the node and sensor hashes are stable. Groundwater measurements use source tags
of the form `historic:arso:groundwater:<SIFRA_MM>`.

For intentional bulk runs, `--all-stations` requires an explicit `--from` year.
The single-station option `--sifra` can also be used with `--catalog-source
arso_gis` when the GIS catalog is available. The JSON catalog path must be
readable from the process/container running the command.

## Directory Structure

```
web_scraper/
|- configs/             # JSON scraper configurations
|- extractors/          # Format-specific extractors (XML, JSON, CSV, HTML)
|- fetcher.py           # Fetches raw data
|- enricher.py          # Cleans and enriches data
|- mapper.py            # Maps data to nodes/sensors
|- scraper.py           # Continuous scraper loop
|- historic_import.py   # One-shot historic CSV import (generic file + config)
|- arso_historic_import.py  # One-shot ARSO archive → known sifra sensors
|- arso_historic/       # ARSO historic helpers (fetch/parse/guards)
|- arso_groundwater_import.py  # One-shot ARSO groundwater register + backfill
|- arso_groundwater/    # Groundwater catalog, registration, archive, and runner
|- minio_replay.py      # One-shot MinIO raw-object replay
|- state/               # Persistent state files (auto-generated)
|- README.md
```

