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
  - `format`: Data format (json, xml, html, csv, hf_radar for ERDDAP current grids).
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

### Coordinate provenance

Coordinates are geographic decimal degrees. All 17 LPT facilities, 15 SensWare locations (33 noise definitions), and 88 BicikeLJ stations in the live response were rechecked against their providers on 2026-12-23. The verification compared node and sensor coordinates with the original provider fields, including matching each SensWare measurement series to its location ID. LPT and SensWare coordinates matched exactly.

#### LPT parking facilities

The availability measurements come from the [LPT parking availability display](https://www.lpt.si/en/parking-facilities/parking-information/parking-availability-display). The coordinates in `configs/lpt_parking.json` come from the individual car park detail pages linked in that table. Each detail page includes a map marker as embedded JavaScript (`let markers = JSON.parse(...)`), with geographic `lat` and `lng` fields. The configured facility ID is based on the detail page URL slug. A facility is included only when its availability is numeric and its provider supplies coordinates. The values in the table below retain the precision stored in the config.

| Facility | Latitude | Longitude | Coordinate source |
| --- | ---: | ---: | --- |
| Bežigrad | 46.06250607325362 | 14.508283138275146 | [LPT detail page](https://www.lpt.si/en/parking-facilities/parking-locations-and-description/personal-vehicle-parking/bezigrad-en) |
| BS4/ I | 46.08702736029492 | 14.51415949137143 | [LPT detail page](https://www.lpt.si/en/parking-facilities/parking-locations-and-description/personal-vehicle-parking/bs4-i) |
| Dolenjska cesta (Strelišče) | 46.03929311664706 | 14.517512619495392 | [LPT detail page](https://www.lpt.si/en/parking-facilities/parking-locations-and-description/personal-vehicle-parking/dolenjska-cesta-strelisce) |
| Gosarjeva ulica | 46.07451080752406 | 14.518057107925415 | [LPT detail page](https://www.lpt.si/en/parking-facilities/parking-locations-and-description/personal-vehicle-parking/gosarjeva-ulica) |
| Gospodarsko razstavišče | 46.061856541009675 | 14.510096311569214 | [LPT detail page](https://www.lpt.si/en/parking-facilities/parking-locations-and-description/personal-vehicle-parking/gospodarsko-razstavisce) |
| Kranjčeva (Pop TV) | 46.07022356922593 | 14.522091150283813 | [LPT detail page](https://www.lpt.si/en/parking-facilities/parking-locations-and-description/personal-vehicle-parking/kranjceva-pop-tv) |
| Linhartova | 46.06290717826137 | 14.509214693022047 | [LPT detail page](https://www.lpt.si/en/parking-facilities/parking-locations-and-description/personal-vehicle-parking/linhartova) |
| Povšetova ulica | 46.0511346 | 14.5291011 | [LPT detail page](https://www.lpt.si/en/parking-facilities/parking-locations-and-description/personal-vehicle-parking/povsetova-ulica) |
| Tivoli I. | 46.0565273 | 14.5004928 | [LPT detail page](https://www.lpt.si/en/parking-facilities/parking-locations-and-description/personal-vehicle-parking/tivoli-i) |
| Tivoli II. | 46.059853923586026 | 14.497146606445312 | [LPT detail page](https://www.lpt.si/en/parking-facilities/parking-locations-and-description/personal-vehicle-parking/tivoli-ii) |
| Trg MDB | 46.0471536 | 14.4959492 | [LPT detail page](https://www.lpt.si/en/parking-facilities/parking-locations-and-description/personal-vehicle-parking/trg-mdb) |
| Trg prekomorskih brigad | 46.06857369999999 | 14.489327 | [LPT detail page](https://www.lpt.si/en/parking-facilities/parking-locations-and-description/personal-vehicle-parking/trg-prekomorskih-brigad) |
| Žale I. | 46.0686235 | 14.528837 | [LPT detail page](https://www.lpt.si/en/parking-facilities/parking-locations-and-description/personal-vehicle-parking/zale-i) |
| Žale II. | 46.06822 | 14.5330841 | [LPT detail page](https://www.lpt.si/en/parking-facilities/parking-locations-and-description/personal-vehicle-parking/zale-ii) |
| Žale III. - Soča | 46.0679672 | 14.5260283 | [LPT detail page](https://www.lpt.si/en/parking-facilities/parking-locations-and-description/personal-vehicle-parking/zale-iii-soca) |
| Žale IV. | 46.069503 | 14.5270498 | [LPT detail page](https://www.lpt.si/en/parking-facilities/parking-locations-and-description/personal-vehicle-parking/zale-iv) |
| Žale V. (Tomačevska cesta) | 46.0748004 | 14.5312624 | [LPT detail page](https://www.lpt.si/en/parking-facilities/parking-locations-and-description/personal-vehicle-parking/zale-v-tomacevska-cesta) |

#### SensWare environmental noise stations

The coordinates in `configs/sensware_noise.json` come from the public SensWare location API. Station IDs were discovered in the [public client list](https://iot.sensware.si/api/clients/get) and the municipal station map endpoint (`/api/locations/map?clientId=<municipality UUID>`). Each location's `latitude` and `longitude` were then read from its individual JSON location endpoint. Each measurement endpoint (`/api/dataseries/get?dataSerieId=<series ID>&culture=en`) was checked to ensure its `locationId` matches the location used in the configuration.

| Municipality | Station | Latitude | Longitude | Coordinate source |
| --- | --- | ---: | ---: | --- |
| Domžale | Tržnica zahod | 46.138402 | 14.594159 | [SensWare location JSON](https://iot.sensware.si/api/locations/location?locationId=7b09798e-b909-4379-e79d-08df1a2c6e4e) |
| Kranj | Mlaka | 46.273148 | 14.351654 | [SensWare location JSON](https://iot.sensware.si/api/locations/location?locationId=5d83beff-104a-481c-b843-08dd51ab5358) |
| Kranjska Gora | Mojstrana | 46.4605 | 13.9388 | [SensWare location JSON](https://iot.sensware.si/api/locations/location?locationId=70ba3d3b-5904-4efd-e8b3-08df43bcf410) |
| Kranjska Gora | Podbreg | 46.4835 | 13.7835 | [SensWare location JSON](https://iot.sensware.si/api/locations/location?locationId=dcfbc73d-4b9f-434e-77c5-08de7e979cae) |
| Litija | Gabrovka 2 | 46.001012 | 14.986537 | [SensWare location JSON](https://iot.sensware.si/api/locations/location?locationId=46382ecc-5977-452c-d75c-08df3f22ff7a) |
| Litija | Gabrovka | 46.00099 | 14.988211 | [SensWare location JSON](https://iot.sensware.si/api/locations/location?locationId=7cfa76b9-323e-41fb-6bc9-08dee1a4225b) |
| Piran | Kempinski | 45.514295 | 13.591149 | [SensWare location JSON](https://iot.sensware.si/api/locations/location?locationId=df5bb297-3ddd-4825-7700-08ddc38ee146) |
| Piran | Senčna pot | 45.514397 | 13.594741 | [SensWare location JSON](https://iot.sensware.si/api/locations/location?locationId=6b9c3834-fc52-4280-7702-08ddc38ee146) |
| Piran | Strma pot | 45.5128 | 13.5968 | [SensWare location JSON](https://iot.sensware.si/api/locations/location?locationId=11478b7f-f782-43c1-6bc8-08dee1a4225b) |
| Šenčur | Dom krajanov | 46.243288 | 14.418786 | [SensWare location JSON](https://iot.sensware.si/api/locations/location?locationId=68b5488a-ab1f-4c74-741a-08dd83181327) |
| Škofja Loka | Avtobusna postaja | 46.166985 | 14.306628 | [SensWare location JSON](https://iot.sensware.si/api/locations/location?locationId=58a0733e-e757-46a6-bb45-b0d100e7915e) |
| Škofja Loka | Godešič | 46.16635 | 14.353607 | [SensWare location JSON](https://iot.sensware.si/api/locations/location?locationId=c5d260a4-4f5c-4dcd-aada-b0d100e79161) |
| Žalec | Petrovče | 46.243347 | 15.189275 | [SensWare location JSON](https://iot.sensware.si/api/locations/location?locationId=dce2ce8e-2e01-45e3-9e16-b0d200b1cd36) |
| Žalec | Žalec - Rista Savina | 46.250806 | 15.157503 | [SensWare location JSON](https://iot.sensware.si/api/locations/location?locationId=0e3fc988-08b8-4e11-bcfc-b0d200b20242) |
| Zreče | Unior | 46.375058 | 15.388809 | [SensWare location JSON](https://iot.sensware.si/api/locations/location?locationId=401c434f-bc59-4a37-6636-08dddfb87acf) |

#### Coordinates supplied by other feeds

These sources carry coordinates in each station record, so the scraper maps them dynamically. All node and sensor coordinates matched their source fields in the live responses checked on 2026-12-23.

| Config | Coordinate fields | Source | Records checked |
| --- | --- | --- | ---: |
| `bicikelj.json` | `latitude`, `longitude` in `network.stations` | [CityBikes Ljubljana JSON](https://api.citybik.es/v2/networks/bicikelj) | 88 |
| `arso_meteo.json` | `domain_lat`, `domain_lon` | [ARSO weather observations](https://meteo.arso.gov.si/uploads/probase/www/observ/surface/text/sl/observation_si_latest.xml) | 20 |
| `air_quality_hourly.json` | `wgs84_sirina`, `wgs84_dolzina` | [ARSO hourly air quality XML](https://www.arso.gov.si/xml/zrak/ones_zrak_urni_podatki_zadnji.xml) | 24 |
| `hydrostation_hourly.json` | `wgs84_sirina`, `wgs84_dolzina` | [ARSO latest hydrological station XML](https://www.arso.gov.si/xml/vode/hidro_podatki_zadnji.xml) | 193 |
| `goriva_disel_scraper*.json` | `lat`, `lng` in `results` | [Goriva.si API (Ljubljana example)](https://goriva.si/api/v1/search/?format=json&position=Ljubljana) | 150 records across six queries |

The fixed historical station in `ingest_csv.json`, Mura at Gornja Radgona I (station 1060), was also matched to station `sifra=1060` in the same [ARSO hydrological XML](https://www.arso.gov.si/xml/vode/hidro_podatki_zadnji.xml). Both use latitude 46.68124, longitude 15.9953, and elevation 202.35 m.

LPT, SensWare and BicikeLJ do not supply a verified elevation for these locations. Their config altitude is null, which the current enricher converts to 0.0 as a storage default.

## Usage

### Transport feeds

- `bicikelj.json` polls the public [CityBikes Ljubljana feed](https://api.citybik.es/v2/networks/bicikelj) every five minutes for available bicycles and empty docks.

Run the BicikeLJ config with `docker compose run --build --rm scraper python scraper.py --config bicikelj`.

#### Tržič smart parking

`configs/trzic_parking.json` polls the [OnTime parking JSON API](https://api.ontime.si/api/v1/parking/?lat_min=46.35&lat_max=46.38&lng_min=14.29&lng_max=14.33&page_size=100) every five minutes. It maps `parking_id`, `name`, `lat`, `lng`, `occupancy`, `capacity` and the offset-aware `refreshed_date` directly from each record. The two measurements use the counts reported by OnTime. The endpoint and field names are described in the [OnTime API documentation](https://api.ontime.si/).

The live API returned four sites during verification. Their geographic coordinates match the rounded coordinates in the municipality's [smart parking API specification](https://www.trzic.si/doc/open-data-en/api-pametna-parkirisca.pdf?v=104).

| OnTime parking ID | Facility | Latitude | Longitude |
| ---: | --- | ---: | ---: |
| 1000 | Zdravstveni dom Tržič | 46.363996 | 14.307361 |
| 1001 | Cankarjeva cesta | 46.362983 | 14.309917 |
| 1002 | BPT | 46.360687 | 14.305828 |
| 1003 | Za Mošenikom | 46.364461 | 14.308 |

The municipality also documents Tržnica, DTO and Sokolnica. These three sites were absent from the queried OnTime response. The municipality's direct Telekom/Parquery API requires a bearer token. The OnTime endpoint returned data without authentication.

OnTime reports capacities of 70 at Cankarjeva and 46 at Za Mošenikom, while the municipality's specification lists 67 and 44 regular spaces respectively. The config retains OnTime's reported capacity and occupancy fields together, since the providers may count different categories of parking spaces.

Run the Tržič config with `docker compose run scraper python scraper.py --config trzic_parking`.

### Piran HF Radar

`configs/piran_hf_radar.json` polls two European HFR Node ERDDAP datasets every 30 minutes. Each request selects the latest available surface grid (`time=last`, `depth=0`) and reads latitude, longitude and UTC observation time directly from the provider. Each valid grid cell receives a stable location identity derived from the product, latitude, longitude and depth. The cells represent measured areas of the sea.

| Config | Measurements | Source |
| --- | --- | --- |
| `piran_hf_radar_radial` | Signed radial velocity (m/s) and direction of radial flow (degrees clockwise from true north) | [Piran radar radial dataset](https://erddap.hfrnode.eu/erddap/info/EUHFR_NRTcurrent_HFR-NAdr-PIRA_v3/index.html) |
| `piran_hf_radar_total` | Horizontal current speed (m/s) and direction of flow (degrees clockwise from true north) | [Gulf of Trieste total-vector dataset](https://erddap.hfrnode.eu/erddap/info/EUHFR_NRTcurrent_HFR-NAdr-Total_v3/index.html) |

The Piran dataset measures the component of motion along the radar beam. Its signed `RDVA` is positive away from the radar, so the extractor uses the published `DRVA` bearing for positive velocities and reverses it by 180 degrees for negative velocities. The total-vector dataset combines Piran with other regional radar sites. It derives current speed and direction from the eastward (`EWCT`) and northward (`NSCT`) components. Both products report 30-minute averages representative of the upper sea layer. Coverage extends across the Gulf of Trieste.

The extractor retains quality flags 1 and 2 (good and probably good data) and skips missing or invalid values. A zero velocity has no flow direction. Provider timestamps are retained in UTC. Grid coordinates are read directly from the ERDDAP data rows, with unknown altitude left null in the configuration. The data were collected and made freely available by the European HFR Node and its contributing organisations OGS, NIB, ARSO and ARPA FVG. Refer to the linked dataset metadata for attribution and licensing terms.

Run both products with `docker compose run --build --rm scraper python scraper.py --config piran_hf_radar`.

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

