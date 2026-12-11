"""Fuse normalized spatial source layers into deterministic grid tensors."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from shapely import union_all
from shapely.geometry import Polygon, box

from core.config import EnvConfig
from core.geo import GridSpec
from utils.crs import UTM36N_EPSG
from utils.io import RawGeoStore, TensorStore

logger = logging.getLogger(__name__)

PIPELINE_VERSION = "tensor-fusion-v1"
ARRAY_NAMES = (
    "pop_norm",
    "poi_attractiveness",
    "road_corridor_density",
    "building_coverage_ratio",
    "substation_proximity",
    "feasibility_mask",
    "coord_x",
    "coord_y",
    "initial_demand_raw",
    "capex_tier1",
    "capex_tier2",
    "existing_tier1_count",
    "existing_tier2_count",
    "existing_stations",
)


@dataclass(frozen=True)
class FusionResult:
    """Summary of a completed tensor-fusion run."""

    output_dir: Path
    array_stats: dict[str, dict[str, float | list[int] | str]]
    buildable_cell_count: int
    source_fallbacks: dict[str, str]
    config_hash: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _config_hash(config: EnvConfig) -> str:
    serialized = json.dumps(
        config.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _vector_layer_names(gpkg_path: Path) -> set[str]:
    if not gpkg_path.is_file():
        return set()
    with sqlite3.connect(f"file:{gpkg_path}?mode=ro", uri=True) as connection:
        return {
            row[0]
            for row in connection.execute(
                "SELECT table_name FROM gpkg_contents WHERE data_type = 'features'"
            )
        }


def _empty_gdf() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"geometry": gpd.GeoSeries([], crs=f"EPSG:{UTM36N_EPSG}")},
        geometry="geometry",
        crs=f"EPSG:{UTM36N_EPSG}",
    )


def _read_layer(
    store: RawGeoStore, layer_names: set[str], layer_name: str
) -> gpd.GeoDataFrame:
    if layer_name not in layer_names:
        return _empty_gdf()
    gdf = store.read_vector_layer(layer_name).gdf
    if gdf.crs is None or gdf.crs.to_epsg() != UTM36N_EPSG:
        raise ValueError(f"{layer_name} must use EPSG:{UTM36N_EPSG}")
    return gdf


def _valid_geometries(gdf: gpd.GeoDataFrame) -> list[Any]:
    if gdf.empty:
        return []
    return [
        geometry
        for geometry in gdf.geometry
        if geometry is not None and not geometry.is_empty and geometry.is_valid
    ]


def _grid_cells(grid: GridSpec) -> tuple[gpd.GeoDataFrame, np.ndarray]:
    min_x, _, _, max_y = grid.utm_bounds
    polygons: list[Polygon] = []
    for row in range(grid.rows):
        top = max_y - row * grid.dy
        bottom = top - grid.dy
        for col in range(grid.cols):
            left = min_x + col * grid.dx
            right = left + grid.dx
            polygons.append(box(left, bottom, right, top))
    cells = gpd.GeoDataFrame(
        {"cell": np.arange(grid.num_cells, dtype=np.int32)},
        geometry=polygons,
        crs=f"EPSG:{grid.crs_epsg}",
    )
    return cells, grid.cell_centers_utm()


def _point_cell(grid: GridSpec, x: float, y: float) -> tuple[int, int] | None:
    min_x, min_y, max_x, max_y = grid.utm_bounds
    if not (min_x <= x <= max_x and min_y <= y <= max_y):
        return None
    return grid.to_cell(x, y)


def _normalize_minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    minimum = float(np.min(values)) if values.size else 0.0
    maximum = float(np.max(values)) if values.size else 0.0
    if maximum - minimum <= 1e-8:
        return np.zeros_like(values, dtype=np.float64)
    return np.clip((values - minimum) / (maximum - minimum), 0.0, 1.0)


def _population_counts(path: Path, grid: GridSpec) -> np.ndarray:
    counts = np.zeros(grid.shape, dtype=np.float64)
    with rasterio.open(path) as dataset:
        epsg = dataset.crs.to_epsg() if dataset.crs is not None else None
        if epsg != UTM36N_EPSG:
            raise ValueError(f"WorldPop raster must use EPSG:{UTM36N_EPSG}, got {epsg}")
        values = dataset.read(1, masked=True)
        data = np.asarray(values.filled(0), dtype=np.float64)
        valid = (~np.ma.getmaskarray(values)) & np.isfinite(data) & (data > 0.0)
        rows, cols = np.nonzero(valid)
        if rows.size == 0:
            return counts
        xs, ys = rasterio.transform.xy(dataset.transform, rows, cols, offset="center")
        for x, y, population in zip(xs, ys, data[rows, cols], strict=True):
            cell = _point_cell(grid, float(x), float(y))
            if cell is not None:
                counts[cell] += float(population)
    return counts


def _normalized_population(counts: np.ndarray) -> np.ndarray:
    logged = np.log1p(np.maximum(counts, 0.0))
    maximum = float(np.max(logged)) if logged.size else 0.0
    if maximum <= 1e-8:
        return np.zeros_like(logged, dtype=np.float64)
    return np.clip(logged / maximum, 0.0, 1.0)


def _poi_attractiveness(
    places: gpd.GeoDataFrame, grid: GridSpec, fusion: Any
) -> tuple[np.ndarray, int]:
    totals = np.zeros(grid.shape, dtype=np.float64)
    if places.empty:
        return totals, 0
    unknown_categories = 0
    weights = fusion.poi_category_weights
    for _, row in places.iterrows():
        geometry = row.geometry
        if geometry is None or geometry.is_empty or not geometry.is_valid:
            continue
        point = geometry if geometry.geom_type == "Point" else geometry.representative_point()
        cell = _point_cell(grid, point.x, point.y)
        if cell is None:
            continue
        category = row.get("l0_category")
        if category is None or (isinstance(category, float) and math.isnan(category)):
            category = row.get("basic_category")
        category_key = str(category).strip().lower() if category is not None else ""
        if isinstance(category, float) and not math.isfinite(category):
            category_key = ""
        if category_key not in weights:
            unknown_categories += 1
        category_weight = weights.get(category_key, fusion.poi_default_weight)
        confidence = row.get("confidence")
        if confidence is None or (
            isinstance(confidence, (float, np.floating)) and not math.isfinite(confidence)
        ):
            confidence = fusion.poi_default_confidence
        try:
            confidence_value = float(confidence)
        except (TypeError, ValueError):
            confidence_value = fusion.poi_default_confidence
        if not math.isfinite(confidence_value):
            confidence_value = fusion.poi_default_confidence
        totals[cell] += category_weight * float(np.clip(confidence_value, 0.0, 1.0))
    return _normalize_minmax(totals), unknown_categories


def _road_corridor_density(
    segments: gpd.GeoDataFrame, cells: gpd.GeoDataFrame, grid: GridSpec, fusion: Any
) -> tuple[np.ndarray, int]:
    totals = np.zeros(grid.num_cells, dtype=np.float64)
    if segments.empty:
        return totals.reshape(grid.shape), 0
    geometries = _valid_geometries(segments)
    if not geometries:
        return totals.reshape(grid.shape), 0
    valid_segments = segments.loc[
        segments.geometry.notna() & ~segments.geometry.is_empty & segments.geometry.is_valid
    ]
    cell_spatial_index = cells.sindex
    road_weights = fusion.road_class_weights
    unknown_class_count = 0
    for _, row in valid_segments.iterrows():
        road_class = row.get("road_class")
        road_class_key = str(road_class).strip().lower() if road_class is not None else ""
        if isinstance(road_class, float) and not math.isfinite(road_class):
            road_class_key = ""
        if road_class is None or road_class_key in {"", "unknown"} or road_class_key not in road_weights:
            unknown_class_count += 1
        subtype = row.get("subtype")
        subtype_key = str(subtype).strip().lower() if subtype is not None else ""
        if subtype_key in {"rail", "pedestrian", "footway", "path", "cycleway", "steps"}:
            weight = 0.0
        elif road_class_key not in road_weights:
            weight = fusion.road_default_weight
        else:
            weight = road_weights[road_class_key]
        if weight == 0.0:
            continue
        geometry = row.geometry
        candidate_indices = cell_spatial_index.query(geometry, predicate="intersects")
        for flat_index in candidate_indices:
            cell = cells.geometry.iloc[int(flat_index)]
            length = geometry.intersection(cell).length
            if length > 0.0:
                totals[int(flat_index)] += weight * length
    return _normalize_minmax(totals).reshape(grid.shape), unknown_class_count


def _area_coverage(
    gdfs: list[gpd.GeoDataFrame], cells: gpd.GeoDataFrame, grid: GridSpec
) -> np.ndarray:
    geometries = [
        geometry
        for gdf in gdfs
        for geometry in _valid_geometries(gdf)
        if geometry.geom_type in {"Polygon", "MultiPolygon"}
    ]
    coverage = np.zeros(grid.num_cells, dtype=np.float64)
    if not geometries:
        return coverage.reshape(grid.shape)
    geometry_gdf = gpd.GeoDataFrame(
        geometry=gpd.GeoSeries(geometries, crs=f"EPSG:{grid.crs_epsg}"),
        crs=f"EPSG:{grid.crs_epsg}",
    )
    spatial_index = geometry_gdf.sindex
    for flat_index, cell in enumerate(cells.geometry):
        candidate_indices = spatial_index.query(cell, predicate="intersects")
        intersections = [
            geometry_gdf.geometry.iloc[int(index)].intersection(cell)
            for index in candidate_indices
        ]
        if intersections:
            covered_area = union_all(intersections).area
            coverage[flat_index] = np.clip(covered_area / cell.area, 0.0, 1.0)
    return coverage.reshape(grid.shape)


def _substation_distances(
    infrastructure: gpd.GeoDataFrame, centers: np.ndarray, max_distance: float
) -> tuple[np.ndarray, str]:
    if infrastructure.empty:
        logger.warning(
            "overture_infrastructure is missing or empty; using %.1f m",
            max_distance / 2.0,
        )
        return np.full(len(centers), max_distance / 2.0), "default_half_max_distance"
    class_column = (
        "infrastructure_class"
        if "infrastructure_class" in infrastructure.columns
        else "class"
    )
    classes = infrastructure[class_column].astype("string").str.lower()
    selected = infrastructure.loc[classes.isin(["substation", "transformer"])]
    selection = "substation_or_transformer"
    if selected.empty:
        if "subtype" in infrastructure.columns:
            selected = infrastructure.loc[
                infrastructure["subtype"].astype("string").str.lower() == "power"
            ]
        selection = "all_power_features"
    feature_centers = [
        geometry.centroid
        for geometry in _valid_geometries(selected)
        if not geometry.centroid.is_empty
    ]
    if not feature_centers:
        logger.warning(
            "No usable power infrastructure features; using %.1f m",
            max_distance / 2.0,
        )
        return np.full(len(centers), max_distance / 2.0), "default_half_max_distance"
    infra_xy = np.asarray([(point.x, point.y) for point in feature_centers])
    distances = np.linalg.norm(centers[:, np.newaxis, :] - infra_xy[np.newaxis, :, :], axis=2)
    return np.min(distances, axis=1), selection


def _station_counts(
    stations: gpd.GeoDataFrame,
    places: gpd.GeoDataFrame,
    grid: GridSpec,
) -> tuple[np.ndarray, np.ndarray]:
    tier1 = np.zeros(grid.shape, dtype=np.float32)
    tier2 = np.zeros(grid.shape, dtype=np.float32)
    if not stations.empty:
        for _, row in stations.iterrows():
            geometry = row.geometry
            if geometry is None or geometry.is_empty or not geometry.is_valid:
                continue
            point = geometry if geometry.geom_type == "Point" else geometry.representative_point()
            cell = _point_cell(grid, point.x, point.y)
            if cell is None:
                continue
            try:
                charger_tier = int(row.get("charger_tier", 1))
            except (TypeError, ValueError):
                charger_tier = 1
            if charger_tier not in (1, 2):
                charger_tier = 1
            try:
                number = max(1, int(row.get("num_points", 1)))
            except (TypeError, ValueError):
                number = 1
            (tier1 if charger_tier == 1 else tier2)[cell] += number
    if not places.empty:
        for _, row in places.iterrows():
            basic = row.get("basic_category")
            primary = row.get("primary_category")
            categories = " ".join(
                str(value).lower()
                for value in (basic, primary)
                if value is not None and not (isinstance(value, float) and math.isnan(value))
            )
            if "charging_station" not in categories:
                continue
            geometry = row.geometry
            if geometry is None or geometry.is_empty or not geometry.is_valid:
                continue
            point = geometry if geometry.geom_type == "Point" else geometry.representative_point()
            cell = _point_cell(grid, point.x, point.y)
            if cell is not None:
                tier1[cell] += 1.0
    return tier1, tier2


def _initial_demand(
    base_demand: np.ndarray,
    tier1: np.ndarray,
    tier2: np.ndarray,
    grid: GridSpec,
    fusion: Any,
) -> np.ndarray:
    distance_matrix = grid.pairwise_distance_matrix()
    log_survival = np.zeros(grid.num_cells, dtype=np.float64)
    for counts, eta, decay in (
        (tier1.ravel(), fusion.eta_t1, fusion.lambda_t1_m),
        (tier2.ravel(), fusion.eta_t2, fusion.lambda_t2_m),
    ):
        occupied = np.flatnonzero(counts)
        for station_index in occupied:
            capture = eta * np.exp(-distance_matrix[:, station_index] / decay)
            log_survival += counts[station_index] * np.log1p(-capture)
    remaining = np.exp(log_survival).reshape(grid.shape)
    return base_demand * remaining


def _effective_costs(config: EnvConfig) -> dict[str, float]:
    fusion = config.fusion
    base_t1 = fusion.base_cost_t1
    if base_t1 is None:
        tier = config.tiers.tier_1_ac
        base_t1 = tier.hardware_capex + tier.site_prep_capex
    base_t2 = fusion.base_cost_t2
    if base_t2 is None:
        tier = config.tiers.tier_2_dc
        base_t2 = tier.hardware_capex + tier.site_prep_capex
    trenching_rate = config.capex.trenching_cost_per_m
    beta_t1 = (
        fusion.beta_grid_t1
        if fusion.beta_grid_t1 is not None
        else trenching_rate or fusion.beta_grid_fallback_rate * base_t1
    )
    beta_t2 = (
        fusion.beta_grid_t2
        if fusion.beta_grid_t2 is not None
        else trenching_rate or fusion.beta_grid_fallback_rate * base_t2
    )
    return {
        "base_cost_t1": float(base_t1),
        "base_cost_t2": float(base_t2),
        "beta_grid_t1": float(beta_t1),
        "beta_grid_t2": float(beta_t2),
    }


def _array_statistics(arrays: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "min": float(np.min(array)),
            "max": float(np.max(array)),
            "mean": float(np.mean(array)),
        }
        for name, array in arrays.items()
    }


def _cached_result(
    store: TensorStore,
    config_hash: str,
    input_hashes: dict[str, str | None],
    output_dir: Path,
) -> FusionResult | None:
    entries = store.list_layers()
    if not set(ARRAY_NAMES).issubset(entries):
        return None
    metadata = store.load_metadata()
    array_stats = metadata.get("array_statistics")
    if (
        metadata.get("pipeline_version") != PIPELINE_VERSION
        or metadata.get("config_hash") != config_hash
        or metadata.get("input_hashes") != input_hashes
        or not isinstance(array_stats, dict)
        or not set(ARRAY_NAMES).issubset(array_stats)
    ):
        return None
    try:
        for name in ARRAY_NAMES:
            array = store.load_layer(name)
            if (
                array.shape != (25, 25)
                or array.dtype != np.float32
                or not np.isfinite(array).all()
            ):
                return None
    except (OSError, KeyError, ValueError):
        return None
    return FusionResult(
        output_dir=output_dir,
        array_stats=array_stats,
        buildable_cell_count=int(metadata["buildable_cell_count"]),
        source_fallbacks=metadata["source_fallbacks"],
        config_hash=config_hash,
    )


def run_fusion(config: EnvConfig, *, force: bool = False) -> FusionResult:
    """Fuse the raw inputs for the configured study area into 14 grid tensors."""
    slug = config.study_area.slug
    raw_store = RawGeoStore(config.paths.raw_dir, slug)
    worldpop_path = raw_store.root_dir / "worldpop" / "population_counts_100m.tif"
    if not worldpop_path.is_file():
        raise FileNotFoundError(f"WorldPop raster does not exist: {worldpop_path}")

    gpkg_path = raw_store.gpkg_path
    input_hashes = {
        "worldpop": _sha256_file(worldpop_path),
        "environment_gpkg": _sha256_file(gpkg_path) if gpkg_path.is_file() else None,
    }
    grid = GridSpec.from_config(config)
    if grid.shape != (25, 25):
        raise ValueError(f"Tensor fusion requires a 25 x 25 GridSpec, got {grid.shape}")
    output_dir = Path(config.paths.processed_dir) / slug
    tensor_store = TensorStore(output_dir)
    config_hash = _config_hash(config)
    if not force:
        cached = _cached_result(tensor_store, config_hash, input_hashes, output_dir)
        if cached is not None:
            logger.info("Using cached fused tensors at %s", output_dir)
            return cached

    cells, centers = _grid_cells(grid)
    layer_names = _vector_layer_names(gpkg_path)
    available_layers = {
        name: _read_layer(raw_store, layer_names, name)
        for name in (
            "overture_places",
            "overture_segments",
            "overture_infrastructure",
            "overture_water",
            "overture_exclusions",
            "openchargemap_stations",
            "augmented_buildings",
            "overture_buildings",
            "google_open_buildings",
        )
    }
    source_fallbacks: dict[str, str] = {}
    warning_counts: dict[str, int] = {}
    fusion = config.fusion

    population = _population_counts(worldpop_path, grid)
    pop_norm = _normalized_population(population)
    places = available_layers["overture_places"]
    poi_attractiveness, unknown_poi_count = _poi_attractiveness(places, grid, fusion)
    warning_counts["unclassified_poi_categories"] = unknown_poi_count
    if unknown_poi_count:
        logger.warning("Used the default POI weight for %d unclassified POIs", unknown_poi_count)

    road_density, unknown_road_count = _road_corridor_density(
        available_layers["overture_segments"], cells, grid, fusion
    )
    if (
        "overture_segments" not in layer_names
        or available_layers["overture_segments"].empty
    ):
        source_fallbacks["overture_segments"] = "zero_road_density"
    warning_counts["unknown_road_classes"] = unknown_road_count
    if unknown_road_count:
        logger.warning(
            "Used the default road weight for %d unknown road classes", unknown_road_count
        )

    selected_buildings = _empty_gdf()
    building_layer_used = "zero_building_prior"
    for layer_name in (
        "augmented_buildings",
        "overture_buildings",
        "google_open_buildings",
    ):
        candidate = available_layers[layer_name]
        if not candidate.empty and _valid_geometries(candidate):
            selected_buildings = candidate
            building_layer_used = layer_name
            break
    source_fallbacks["buildings"] = building_layer_used
    if building_layer_used == "zero_building_prior":
        logger.warning("No building layer is available; using a zero-building prior")
    elif building_layer_used != "augmented_buildings":
        logger.warning("Using %s as the building-footprint fallback", building_layer_used)
    building_coverage = _area_coverage([selected_buildings], cells, grid)

    infrastructure = available_layers["overture_infrastructure"]
    substation_distance, infrastructure_selection = _substation_distances(
        infrastructure, centers, fusion.max_substation_dist_m
    )
    source_fallbacks["infrastructure"] = infrastructure_selection
    substation_proximity = 1.0 - np.minimum(
        substation_distance, fusion.max_substation_dist_m
    ) / fusion.max_substation_dist_m
    substation_proximity = substation_proximity.reshape(grid.shape)

    blocked_ratio = _area_coverage(
        [
            available_layers["overture_water"],
            available_layers["overture_exclusions"],
        ],
        cells,
        grid,
    )
    for layer_name in ("overture_water", "overture_exclusions"):
        if layer_name not in layer_names or available_layers[layer_name].empty:
            source_fallbacks[layer_name] = "zero_blocked_area"

    tier1_counts, tier2_counts = _station_counts(
        available_layers["openchargemap_stations"], places, grid
    )
    existing_stations = ((tier1_counts + tier2_counts) > 0).astype(np.float32)
    if "openchargemap_stations" not in layer_names or (
        available_layers["openchargemap_stations"].empty
    ):
        source_fallbacks["openchargemap_stations"] = "zero_station_count"
    if "overture_places" not in layer_names or places.empty:
        source_fallbacks["overture_places"] = "zero_poi_and_station_count"

    feasibility_mask = (
        (blocked_ratio < fusion.max_exclusion_ratio)
        & (building_coverage <= fusion.max_building_ratio)
        & (existing_stations == 0.0)
    ).astype(np.float32)

    coord_x = np.broadcast_to(
        2.0 * np.arange(grid.cols, dtype=np.float64) / (grid.cols - 1) - 1.0,
        grid.shape,
    ).copy()
    coord_y = np.broadcast_to(
        (2.0 * np.arange(grid.rows, dtype=np.float64) / (grid.rows - 1) - 1.0)[:, None],
        grid.shape,
    ).copy()

    base_demand = fusion.demand_scale_factor * (
        fusion.w_pop * pop_norm
        + fusion.w_poi * poi_attractiveness
        + fusion.w_road * road_density
    )
    initial_demand = _initial_demand(base_demand, tier1_counts, tier2_counts, grid, fusion)
    effective_costs = _effective_costs(config)
    capex_tier1 = effective_costs["base_cost_t1"] * (
        1.0 + fusion.alpha_site * building_coverage
    ) + effective_costs["beta_grid_t1"] * substation_distance.reshape(grid.shape)
    capex_tier2 = effective_costs["base_cost_t2"] * (
        1.0 + fusion.alpha_site * building_coverage
    ) + effective_costs["beta_grid_t2"] * substation_distance.reshape(grid.shape)

    arrays_64: dict[str, np.ndarray] = {
        "pop_norm": pop_norm,
        "poi_attractiveness": poi_attractiveness,
        "road_corridor_density": road_density,
        "building_coverage_ratio": building_coverage,
        "substation_proximity": substation_proximity,
        "feasibility_mask": feasibility_mask,
        "coord_x": coord_x,
        "coord_y": coord_y,
        "initial_demand_raw": initial_demand,
        "capex_tier1": capex_tier1,
        "capex_tier2": capex_tier2,
        "existing_tier1_count": tier1_counts,
        "existing_tier2_count": tier2_counts,
        "existing_stations": existing_stations,
    }
    arrays: dict[str, np.ndarray] = {}
    for name in ARRAY_NAMES:
        array = np.asarray(arrays_64[name], dtype=np.float32)
        if array.shape != grid.shape:
            raise ValueError(f"Fused tensor {name!r} has shape {array.shape}, expected {grid.shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"Fused tensor {name!r} contains non-finite values")
        arrays[name] = array

    array_stats = _array_statistics(arrays)
    buildable_cell_count = int(np.count_nonzero(feasibility_mask))
    for name, array in arrays.items():
        tensor_store.save_layer(name, array, crs_epsg=grid.crs_epsg)
    tensor_store.save_metadata(
        {
            "pipeline_version": PIPELINE_VERSION,
            "array_statistics": array_stats,
            "buildable_cell_count": buildable_cell_count,
            "source_fallbacks": source_fallbacks,
            "config_hash": config_hash,
            "input_hashes": input_hashes,
            "warning_counts": warning_counts,
            "fusion_parameters": {
                **effective_costs,
                "demand_scale_factor": fusion.demand_scale_factor,
                "max_substation_dist_m": fusion.max_substation_dist_m,
                "alpha_site": fusion.alpha_site,
                "eta_t1": fusion.eta_t1,
                "lambda_t1_m": fusion.lambda_t1_m,
                "eta_t2": fusion.eta_t2,
                "lambda_t2_m": fusion.lambda_t2_m,
            },
            "grid": {
                "shape": list(grid.shape),
                "crs_epsg": grid.crs_epsg,
                "cell_width_m": grid.dx,
                "cell_height_m": grid.dy,
                "cell_area_m2": grid.dx * grid.dy,
            },
        }
    )
    return FusionResult(
        output_dir=output_dir,
        array_stats=array_stats,
        buildable_cell_count=buildable_cell_count,
        source_fallbacks=source_fallbacks,
        config_hash=config_hash,
    )
