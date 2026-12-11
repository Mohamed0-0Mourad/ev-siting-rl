"""Offline tests for normalized spatial tensor fusion."""

from __future__ import annotations

import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import yaml
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, box

from core.cli import process_main
from core.config import load_config
from core.entities import VectorLayer
from core.geo import GridSpec
from sources.fusion import ARRAY_NAMES, run_fusion
from utils.crs import UTM36N_EPSG
from utils.io import RawGeoStore, TensorStore

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "env_config.yaml"


def _config_file(tmp_path: Path) -> Path:
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["study_area"]["slug"] = "synthetic-fusion"
    raw["paths"]["raw_dir"] = str(tmp_path / "data" / "raw")
    raw["paths"]["processed_dir"] = str(tmp_path / "data" / "processed")
    path = tmp_path / "env_config.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def _write_worldpop(config_path: Path) -> None:
    config = load_config(config_path)
    grid = GridSpec.from_config(config)
    min_x, _, _, max_y = grid.utm_bounds
    resolution = 100.0
    width = math.ceil(grid.cols * grid.dx / resolution)
    height = math.ceil(grid.rows * grid.dy / resolution)
    raster_path = (
        config.paths.raw_dir
        / config.study_area.slug
        / "worldpop"
        / "population_counts_100m.tif"
    )
    raster_path.parent.mkdir(parents=True, exist_ok=True)
    values = np.full((height, width), 10.0, dtype=np.float32)
    values[0, 0] = -9999.0
    values[0, 1] = -2.0
    with rasterio.open(
        raster_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs=f"EPSG:{UTM36N_EPSG}",
        transform=from_origin(min_x, max_y, resolution, resolution),
        nodata=-9999.0,
    ) as dataset:
        dataset.write(values, 1)


def _write_layer(
    store: RawGeoStore,
    layer_name: str,
    rows: list[dict[str, object]],
    geometries: list[object],
) -> None:
    gdf = gpd.GeoDataFrame(
        rows,
        geometry=geometries,
        crs=f"EPSG:{UTM36N_EPSG}",
    )
    store.write_vector_layer(VectorLayer(gdf=gdf, layer_name=layer_name))


def _store(config_path: Path) -> tuple[RawGeoStore, GridSpec]:
    config = load_config(config_path)
    return (
        RawGeoStore(config.paths.raw_dir, config.study_area.slug),
        GridSpec.from_config(config),
    )


def test_fusion_exports_fourteen_finite_float32_layers(tmp_path: Path) -> None:
    config_path = _config_file(tmp_path)
    _write_worldpop(config_path)
    raw_store, grid = _store(config_path)
    x, y = grid.cell_center_utm(2, 3)
    _write_layer(
        raw_store,
        "overture_places",
        [
            {
                "basic_category": "retail",
                "l0_category": "shopping",
                "primary_category": "shopping_mall",
                "confidence": None,
            },
            {
                "basic_category": "shopping",
                "l0_category": "shopping",
                "primary_category": "shopping_mall",
                "confidence": 1.0,
            },
        ],
        [Point(x, y), Point(*grid.cell_center_utm(2, 4))],
    )
    building_x, building_y = grid.cell_center_utm(4, 5)
    _write_layer(
        raw_store,
        "augmented_buildings",
        [{"building_subtype": "retail"}],
        [box(
            building_x - 0.48 * grid.dx,
            building_y - 0.48 * grid.dy,
            building_x + 0.48 * grid.dx,
            building_y + 0.48 * grid.dy,
        )],
    )

    config = load_config(config_path)
    result = run_fusion(config, force=True)
    tensor_store = TensorStore(result.output_dir)
    assert set(tensor_store.list_layers()) == set(ARRAY_NAMES)
    assert len(ARRAY_NAMES) == 14
    for name in ARRAY_NAMES:
        array = tensor_store.load_layer(name)
        assert array.shape == (25, 25)
        assert array.dtype == np.float32
        assert np.isfinite(array).all()

    metadata = tensor_store.load_metadata()
    assert metadata["config_hash"] == result.config_hash
    assert metadata["array_statistics"]["pop_norm"]["shape"] == [25, 25]
    assert metadata["array_statistics"]["pop_norm"]["dtype"] == "float32"
    assert metadata["source_fallbacks"]["buildings"] == "augmented_buildings"
    assert metadata["fusion_parameters"]["base_cost_t1"] == 20_000.0
    assert metadata["fusion_parameters"]["base_cost_t2"] == 80_000.0
    assert metadata["fusion_parameters"]["beta_grid_t1"] == pytest.approx(6.0)
    assert metadata["fusion_parameters"]["beta_grid_t2"] == pytest.approx(24.0)
    assert config.capex.total_budget == 2_000_000.0
    poi = tensor_store.load_layer("poi_attractiveness")
    assert poi[2, 3] == pytest.approx(0.75)
    assert poi[2, 4] == pytest.approx(1.0)
    assert result.buildable_cell_count < 625


def test_unclassified_and_null_road_classes_use_spec_weights(tmp_path: Path) -> None:
    config_path = _config_file(tmp_path)
    _write_worldpop(config_path)
    raw_store, grid = _store(config_path)

    def line_in_cell(row: int, col: int) -> LineString:
        x, y = grid.cell_center_utm(row, col)
        return LineString([(x - 30.0, y), (x + 30.0, y)])

    road_rows = [
        {"road_class": "primary", "subtype": "road"},
        {"road_class": "unclassified", "subtype": "road"},
        {"road_class": None, "subtype": "road"},
    ]
    road_geometries = [
        line_in_cell(17, 4),
        line_in_cell(17, 5),
        line_in_cell(17, 6),
    ]
    x, y = grid.cell_center_utm(17, 3)
    for _ in range(1107):
        road_rows.append({"road_class": "tertiary", "subtype": "road"})
        road_geometries.append(LineString([(x, y), (x + 0.001, y)]))
    _write_layer(raw_store, "overture_segments", road_rows, road_geometries)
    result = run_fusion(load_config(config_path), force=True)
    roads = TensorStore(result.output_dir).load_layer("road_corridor_density")
    assert roads[17, 5] == pytest.approx(0.25 / 0.7, abs=1e-6)
    assert roads[17, 6] == pytest.approx(0.20 / 0.7, abs=1e-6)
    assert roads[17, 3] > 0.0
    metadata = TensorStore(result.output_dir).load_metadata()
    assert metadata["warning_counts"]["unknown_road_classes"] == 1


def test_missing_optional_layers_fall_back_without_nonfinite_values(tmp_path: Path) -> None:
    config_path = _config_file(tmp_path)
    _write_worldpop(config_path)
    result = run_fusion(load_config(config_path), force=True)
    store = TensorStore(result.output_dir)
    metadata = store.load_metadata()

    assert metadata["source_fallbacks"]["buildings"] == "zero_building_prior"
    assert metadata["source_fallbacks"]["infrastructure"] == "default_half_max_distance"
    assert metadata["source_fallbacks"]["overture_water"] == "zero_blocked_area"
    assert metadata["source_fallbacks"]["openchargemap_stations"] == "zero_station_count"
    assert np.all(store.load_layer("building_coverage_ratio") == 0.0)
    assert np.allclose(store.load_layer("substation_proximity"), 0.5)
    assert np.all(store.load_layer("existing_stations") == 0.0)
    for name in ARRAY_NAMES:
        assert np.isfinite(store.load_layer(name)).all()


def test_existing_station_capture_and_feasibility_are_tier_aware(tmp_path: Path) -> None:
    config_path = _config_file(tmp_path)
    _write_worldpop(config_path)
    raw_store, grid = _store(config_path)
    x, y = grid.cell_center_utm(12, 12)
    _write_layer(
        raw_store,
        "openchargemap_stations",
        [
            {"charger_tier": 1, "num_points": 2},
            {"charger_tier": 2, "num_points": 1},
        ],
        [Point(x, y), Point(x, y)],
    )
    result = run_fusion(load_config(config_path), force=True)
    store = TensorStore(result.output_dir)

    demand = store.load_layer("initial_demand_raw")
    occupied = store.load_layer("existing_stations")
    tier1 = store.load_layer("existing_tier1_count")
    tier2 = store.load_layer("existing_tier2_count")
    feasibility = store.load_layer("feasibility_mask")
    assert tier1[12, 12] == 2.0
    assert tier2[12, 12] == 1.0
    assert occupied[12, 12] == 1.0
    assert feasibility[12, 12] == 0.0
    assert demand[12, 12] < demand[12, 2]
    pop_norm = store.load_layer("pop_norm")
    base_at_station = 100.0 * 0.45 * pop_norm[12, 12]
    expected_survival = (1.0 - 0.35) ** 2 * (1.0 - 0.65)
    assert demand[12, 12] / base_at_station == pytest.approx(expected_survival)


def test_ev_process_cli_writes_manifest_end_to_end(tmp_path: Path, capsys) -> None:
    config_path = _config_file(tmp_path)
    _write_worldpop(config_path)
    assert process_main(["--config", str(config_path)]) == 0

    config = load_config(config_path)
    manifest_path = config.paths.processed_dir / config.study_area.slug / "manifest.json"
    assert manifest_path.is_file()
    output = capsys.readouterr().out
    assert "[ev-process] Output:" in output
    assert "Buildable cells:" in output
