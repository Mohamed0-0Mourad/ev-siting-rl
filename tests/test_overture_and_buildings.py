"""Offline tests for Overture and 2D building-footprint sources."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pytest
from shapely.geometry import LineString, Point, box, mapping

from core import cli
from core.config import FetchPolicy, load_config
from core.entities import VectorLayer
from core.geo import BoundingBox
from sources import registry
from sources.augmented_buildings import AugmentedBuildingsSource
from sources.base import SourceRun
from sources.google_open_buildings import GoogleOBSource
from sources.overture import OvertureSource
from utils.crs import UTM36N_EPSG
from utils.io import RawGeoStore

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "env_config.yaml"
TEST_BBOX = BoundingBox(
    min_lon=30.0,
    min_lat=30.0,
    max_lon=30.02,
    max_lat=30.02,
    slug="buildings-test-area",
)


def _arrow_table(**values: list[object]) -> pa.Table:
    return pa.table(values)


def _overture_tables() -> dict[str, pa.Table]:
    polygon = box(30.004, 30.004, 30.008, 30.008).wkb
    road = LineString([(30.001, 30.001), (30.009, 30.009)]).wkb
    point = Point(30.006, 30.006).wkb
    return {
        "building": _arrow_table(
            id=["building-1"], geometry=[polygon], **{"class": ["building"]},
            subtype=["residential"], sources=["OSM"]
        ),
        "segment": _arrow_table(
            id=["road-1", "rail-1"],
            geometry=[road, road],
            **{"class": ["primary", "rail"]},
            subtype=["road", "rail"],
        ),
        "infrastructure": _arrow_table(
            id=["power-1"], geometry=[point], **{"class": ["substation"]}, subtype=["power"]
        ),
        "land_use": _arrow_table(
            id=["park-1", "other-1"],
            geometry=[polygon, polygon],
            **{"class": ["park", "residential"]},
            subtype=["park", "residential"],
        ),
        "water": _arrow_table(
            id=["water-1"], geometry=[polygon], **{"class": ["water"]}, subtype=["lake"]
        ),
        "place": _arrow_table(
            id=["fuel-1", "mall-1", "market-1", "fallback-1", "closed-1", "low-1"],
            geometry=[point] * 6,
            basic_category=["services", "retail", "retail", "commercial", "automotive", "retail"],
            taxonomy=[
                {"primary": "gas_station", "hierarchy": ["automotive"]},
                {"primary": "shopping_mall", "hierarchy": ["shopping"]},
                {"primary": "supermarket", "hierarchy": ["retail"]},
                {"primary": "generic_commercial", "hierarchy": []},
                {"primary": "dealer", "hierarchy": ["automotive"]},
                {"primary": "store", "hierarchy": ["shopping"]},
            ],
            confidence=[0.9, 0.9, 0.5, None, 0.9, 0.49],
            brand=[None] * 6,
            operating_status=[None, None, None, None, "permanently_closed", None],
        ),
    }


class _Reader:
    def __init__(self, table: pa.Table) -> None:
        self.table = table

    def read_all(self) -> pa.Table:
        return self.table


def test_overture_ingest_writes_expected_2d_layers_without_cell_data(tmp_path: Path) -> None:
    tables = _overture_tables()
    calls: list[tuple[str, tuple[float, ...], str]] = []

    def reader_factory(theme: str, *, bbox: tuple[float, ...], release: str) -> _Reader:
        calls.append((theme, bbox, release))
        return _Reader(tables[theme])

    raw_root = tmp_path / "data" / "raw"
    source = OvertureSource(raw_root=raw_root, reader_factory=reader_factory)
    run = source.ingest(TEST_BBOX)

    assert len(calls) == 6
    assert {call[0] for call in calls} == {
        "building", "segment", "infrastructure", "land_use", "water", "place"
    }
    assert all(call[2] == "2026-10-21.0" for call in calls)
    assert run.source_name == "overture"
    store = RawGeoStore(raw_root, TEST_BBOX.slug)
    expected_layers = {
        "overture_places",
        "overture_segments",
        "overture_buildings",
        "overture_water",
        "overture_exclusions",
        "overture_infrastructure",
    }
    assert set(store.read_manifest()["overture"]["row_counts"]) == expected_layers
    segments = store.read_vector_layer("overture_segments").gdf
    assert list(segments["overture_id"]) == ["road-1"]
    buildings = store.read_vector_layer("overture_buildings").gdf
    assert "height_m" not in buildings.columns
    assert buildings.loc[0, "source_dataset"] == "OSM"
    assert len(store.read_vector_layer("overture_exclusions").gdf) == 1
    assert len(store.read_vector_layer("overture_infrastructure").gdf) == 1
    places = store.read_vector_layer("overture_places").gdf.set_index("overture_id")
    assert set(places.index) == {"fuel-1", "mall-1", "market-1", "fallback-1"}
    assert places.loc["fuel-1", "primary_category"] == "gas_station"
    assert places.loc["mall-1", "primary_category"] == "shopping_mall"
    assert places.loc["mall-1", "l0_category"] == "shopping"
    assert places.loc["market-1", "primary_category"] == "supermarket"
    assert places.loc["market-1", "l0_category"] == "retail"
    assert pd.isna(places.loc["fallback-1", "l0_category"])
    assert all(
        store.read_vector_layer(layer).gdf.crs.to_epsg() == UTM36N_EPSG
        for layer in expected_layers
    )
    assert not (tmp_path / "data" / "processed").exists()


def test_google_open_buildings_query_filters_confidence_and_persists_clipped_areas(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    polygon = mapping(box(30.001, 30.001, 30.005, 30.005))

    class FakeConnection:
        def __init__(self) -> None:
            self.query = ""
            self.batches = [[(0.75, json.dumps(polygon)), (0.95, json.dumps(polygon))], []]

        def execute(self, query: str) -> FakeConnection:
            if "SELECT confidence" in query:
                self.query = query
            return self

        def fetchmany(self, _: int) -> list[tuple[float, str]]:
            return self.batches.pop(0)

        def close(self) -> None:
            pass

    connection = FakeConnection()
    monkeypatch.setitem(sys.modules, "duckdb", SimpleNamespace(connect=lambda: connection))
    source = GoogleOBSource(
        FetchPolicy(retries=0, backoff_seconds=0.01, rate_limit_per_second=1000),
        raw_root=tmp_path / "data" / "raw",
    )
    run = source.ingest(TEST_BBOX)

    assert "confidence >= 0.75" in connection.query
    assert run.source_name == "google_open_buildings"
    layer = RawGeoStore(tmp_path / "data" / "raw", TEST_BBOX.slug).read_vector_layer(
        "google_open_buildings"
    )
    assert list(layer.gdf["confidence"]) == [0.75, 0.95]
    assert (layer.gdf["area_in_meters"] > 0).all()
    assert layer.gdf.crs.to_epsg() == UTM36N_EPSG
    assert not any("height" in column.lower() for column in layer.gdf.columns)


def _polygon_frame(
        records: list[tuple[str, object]],
) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"id": [name for name, _ in records]},
        geometry=[geometry for _, geometry in records],
        crs=f"EPSG:{UTM36N_EPSG}",
    )


def test_augmented_buildings_overlap_proximity_ambiguity_and_gap_fill_are_2d() -> None:
    google = _polygon_frame(
        [
            ("overlap-google", box(0, 0, 10, 10)),
            ("proximity-google", box(30, 0, 32, 2)),
            ("ambiguous-google", box(60, 0, 70, 10)),
        ]
    )
    overture = gpd.GeoDataFrame(
        {
            "overture_id": ["o-overlap", "o-proximity", "o-ambiguous-a", "o-ambiguous-b", "o-gap"],
            "building_class": ["commercial"] * 5,
            "building_subtype": ["retail"] * 5,
        },
        geometry=[
            box(0, 0, 9, 10),
            box(34, 0, 36, 2),
            box(60, 0, 70, 10),
            box(60, 0, 70, 10),
            box(100, 0, 110, 10),
        ],
        crs=f"EPSG:{UTM36N_EPSG}",
    )

    result = AugmentedBuildingsSource()._conflate(google, overture)
    google_records = result[: len(google)]
    assert [record["match_method"] for record in google_records] == [
        "overlap",
        "proximity",
        "ambiguous",
    ]
    assert google_records[0]["overture_id"] == "o-overlap"
    assert google_records[1]["overture_id"] == "o-proximity"
    assert google_records[2]["overture_id"] is None
    gap_fill = [record for record in result if record["geometry_source"] == "overture_gap_fill"]
    assert [record["overture_id"] for record in gap_fill] == ["o-gap"]
    assert not any("height" in key.lower() or "floor" in key.lower() for key in result[0])


def test_augmented_buildings_without_overture_keeps_google_footprints(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    raw_root = tmp_path / "data" / "raw"
    store = RawGeoStore(raw_root, TEST_BBOX.slug)
    google = _polygon_frame([("google", box(0, 0, 5, 5))])
    google["confidence"] = 0.9
    store.write_vector_layer(VectorLayer(gdf=google, layer_name="google_open_buildings"))
    source = AugmentedBuildingsSource(raw_root=raw_root)

    run = source.ingest(TEST_BBOX)

    assert run.source_name == "augmented_buildings"
    augmented = store.read_vector_layer("augmented_buildings").gdf
    assert augmented.geometry.iloc[0].equals(google.geometry.iloc[0])
    assert augmented.loc[0, "overture_id"] is None
    assert not any("height" in column.lower() for column in augmented.columns)
    assert "null Overture attributes" in caplog.text


def test_cli_source_all_runs_in_required_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.ALL_SOURCES_ORDER == [
        "worldpop",
        "overture",
        "google_open_buildings",
        "augmented_buildings",
        "openchargemap",
    ]
    config = load_config(CONFIG_PATH)
    monkeypatch.setattr(cli, "load_config", lambda _: config)
    called: list[str] = []

    class StubSource:
        def __init__(self, name: str) -> None:
            self.name = name
            self.fetch_policy = None

        def ingest(self, bbox: BoundingBox, *, force: bool = False) -> SourceRun:
            del force
            called.append(self.name)
            raw_path = tmp_path / f"{self.name}.raw"
            raw_path.write_text(self.name, encoding="utf-8")
            return SourceRun.from_raw(self.name, raw_path, bbox.bounds_tuple)

    monkeypatch.setattr(
        registry,
        "get",
        lambda source_cls: StubSource(
            next(name for name, cls in cli.SOURCE_CLASSES.items() if cls is source_cls)
        ),
    )

    assert cli.main(["--config", str(CONFIG_PATH), "--source", "all"]) == 0
    assert called == cli.ALL_SOURCES_ORDER
    assert "openchargemap" in capsys.readouterr().out
