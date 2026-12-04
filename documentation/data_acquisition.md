# Geospatial Data Acquisition

This guide covers downloading the source data used by the West Cairo EV-siting
environment. All commands are run from the repository root using the Python 3.12
environment managed by `uv`.

## Setup

Install the locked project dependencies:

```bash
uv sync --locked
```

The study-area bounding box, slug, output paths, and fetch retry/rate-limit settings
are read from `configs/env_config.yaml`. The default slug is `west-cairo-10km`.
Change the study area or raw output root there rather than editing source code.

## Fetch all sources

Run the complete fetch pipeline in its configured dependency order:

```bash
uv run ev-fetch --source all
```

The order is:

| Order | Source | Data/output | API key |
|---|---|---|---|
| 1 | `worldpop` | WorldPop constrained population GeoTIFF | Not required |
| 2 | `overture` | Overture places, road segments, 2D buildings, water, exclusions, and power infrastructure | Not required |
| 3 | `google_open_buildings` | High-confidence Google Open Buildings V3 2D footprints for Egypt | Not required |
| 4 | `augmented_buildings` | Conflated Google/Overture 2D footprints; requires both layers above | Not required |
| 5 | `openchargemap` | Existing public EV charging stations | Required for a non-empty response |

WorldPop and Overture are downloaded from their public datasets. Google Open
Buildings is queried from its public Egypt GeoParquet partition using DuckDB and
its spatial extensions. No account credentials are needed for these sources.

## OpenChargeMap API key

OpenChargeMap requires an API key to retrieve charging-station records. Request a
key from the [OpenChargeMap API page](https://openchargemap.org/site/develop/api).
Set it in the current shell:

```bash
export OPENCHARGEMAP_API_KEY="your-key"
uv run ev-fetch --source openchargemap
```

For local development, the key can instead be added to a repository-root `.env`
file (which should remain untracked):

```dotenv
OPENCHARGEMAP_API_KEY=your-key
```

If the key is not available, the source emits a warning and stores an empty response
so the rest of the workflow can still run. Because that response is cached, fetch
again with `--force` after setting a key:

```bash
uv run ev-fetch --source openchargemap --force
```

Do not put API keys in `configs/env_config.yaml`, source code, or committed files.

## Fetch one source or refresh cached data

Use `--source` to run a single source:

```bash
uv run ev-fetch --source worldpop
uv run ev-fetch --source overture
uv run ev-fetch --source google_open_buildings
uv run ev-fetch --source augmented_buildings
uv run ev-fetch --source openchargemap
```

`augmented_buildings` consumes the Google and Overture layers already in the shared
GeoPackage. Fetch those sources first if running it alone:

```bash
uv run ev-fetch --source overture
uv run ev-fetch --source google_open_buildings
uv run ev-fetch --source augmented_buildings
```

By default, sources reuse existing raw caches. Pass `--force` when the raw input
should be fetched or extracted again:

```bash
uv run ev-fetch --source overture --force
uv run ev-fetch --source google_open_buildings --force
uv run ev-fetch --source worldpop --force
```

For Overture, the cache includes `RELEASE.json` and one Parquet file per theme.
Cached theme files are reused when their recorded release and checksums are valid.
Google Open Buildings stores its bbox extract in GeoJSON. OpenChargeMap caches its
response as JSON. `--force` applies only to the selected source; it does not refresh
other sources.

## Output layout

All source data stays beneath the configured raw directory. With the default
configuration:

```text
data/raw/
├── worldpop/
│   └── egypt_population_constrained.tif
├── overture/
│   └── west-cairo-10km/
│       ├── RELEASE.json
│       └── *.parquet
├── google_open_buildings/
│   └── west-cairo-10km/
│       └── raw_buildings.geojson
├── augmented_buildings/
│   └── west-cairo-10km/
│       └── conflation_inputs.json
└── west-cairo-10km/
    ├── environment.gpkg
    └── manifest.json
```

`environment.gpkg` contains normalized vector layers in **EPSG:32636**. The
manifest records per-source raw paths, checksums, bounding boxes, row counts, and
normalized layer artifacts. This fetch pipeline does not write processed grid
arrays; those belong to the later processing stage.

The CLI displays progress bars for long Overture, Google Open Buildings, and
building-conflation operations, followed by a summary line for each completed
source.
