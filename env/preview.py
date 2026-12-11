"""Export synchronized GeoPackage, Folium, and Matplotlib rollout previews."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import folium
import geopandas as gpd
import matplotlib
import numpy as np
from branca.colormap import linear
from pyproj import Transformer
from shapely.geometry import Point, box

from core.geo import GridSpec
from env.baselines import RolloutResult

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def _grid_geodataframe(result: RolloutResult, grid: GridSpec) -> gpd.GeoDataFrame:
    rows = np.repeat(np.arange(grid.rows), grid.cols)
    cols = np.tile(np.arange(grid.cols), grid.rows)
    values = {
        "row": rows.astype(np.int16),
        "col": cols.astype(np.int16),
        "initial_demand": result.initial_demand.ravel(),
        "residual_demand": result.residual_demand.ravel(),
        "captured_demand": result.captured_demand.ravel(),
        "capex_tier1": result.capex_tier1.ravel(),
        "capex_tier2": result.capex_tier2.ravel(),
        "existing_t1": result.existing_tier1.ravel(),
        "existing_t2": result.existing_tier2.ravel(),
        "placed_t1": result.placed_tier1.ravel(),
        "placed_t2": result.placed_tier2.ravel(),
        "feasibility_mask": result.feasibility_mask.ravel(),
    }
    min_x, _, _, max_y = grid.utm_bounds
    polygons = []
    for row, col in zip(rows, cols, strict=True):
        left = min_x + col * grid.dx
        top = max_y - row * grid.dy
        polygons.append(box(left, top - grid.dy, left + grid.dx, top))
    return gpd.GeoDataFrame(
        values,
        geometry=polygons,
        crs=f"EPSG:{grid.crs_epsg}",
    )


def _station_geodataframe(result: RolloutResult, grid: GridSpec) -> gpd.GeoDataFrame:
    columns = [
        "step",
        "tier",
        "tier_label",
        "row",
        "col",
        "capex",
        "marginal_demand",
        "step_reward",
        "cumulative_demand",
    ]
    records: list[dict[str, Any]] = []
    points: list[Point] = []
    for item in result.trajectory:
        row, col = int(item["row"]), int(item["col"])
        x, y = grid.cell_center_utm(row, col)
        records.append(
            {
                "step": int(item["step"]),
                "tier": int(item["tier"]),
                "tier_label": str(item["tier_label"]),
                "row": row,
                "col": col,
                "capex": float(item["capex"]),
                "marginal_demand": float(item["marginal_demand"]),
                "step_reward": float(item["reward"]),
                "cumulative_demand": float(item["total_captured_demand"]),
            }
        )
        points.append(Point(x, y))
    frame = gpd.GeoDataFrame(
        records,
        columns=columns,
        geometry=points,
        crs=f"EPSG:{grid.crs_epsg}",
    )
    return frame


def _write_geopackage(
    result: RolloutResult, grid: GridSpec, output_path: Path
) -> None:
    stations = _station_geodataframe(result, grid)
    cells = _grid_geodataframe(result, grid)
    if output_path.exists():
        output_path.unlink()
    stations.to_file(output_path, layer="placed_stations", driver="GPKG")
    cells.to_file(output_path, layer="grid_cells", driver="GPKG", mode="a")


def _polygon_features(grid: GridSpec, values: np.ndarray) -> dict[str, Any]:
    transformer = Transformer.from_crs(grid.crs_epsg, 4326, always_xy=True)
    min_x, _, _, max_y = grid.utm_bounds
    features = []
    for row in range(grid.rows):
        top = max_y - row * grid.dy
        for col in range(grid.cols):
            left = min_x + col * grid.dx
            utm_ring = [
                (left, top),
                (left + grid.dx, top),
                (left + grid.dx, top - grid.dy),
                (left, top - grid.dy),
                (left, top),
            ]
            ring = [transformer.transform(x, y) for x, y in utm_ring]
            features.append(
                {
                    "type": "Feature",
                    "properties": {"value": float(values[row, col]), "row": row, "col": col},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[list(point) for point in ring]],
                    },
                }
            )
    return {"type": "FeatureCollection", "features": features}


def _add_choropleth(
    map_view: folium.Map,
    title: str,
    values: np.ndarray,
    grid: GridSpec,
) -> None:
    maximum = max(float(np.max(values)), 1e-8)
    colors = linear.YlOrRd_09.scale(0.0, maximum)
    layer = folium.FeatureGroup(name=title, show=title == "Initial Demand")
    features = _polygon_features(grid, values)
    folium.GeoJson(
        features,
        name=title,
        style_function=lambda feature: {
            "fillColor": colors(feature["properties"]["value"]),
            "color": "#666666",
            "weight": 0.25,
            "fillOpacity": 0.6,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["row", "col", "value"],
            aliases=["Row", "Column", title],
            localize=True,
        ),
    ).add_to(layer)
    layer.add_to(map_view)
    colors.caption = title
    colors.add_to(map_view)


def _raw_layer_names(path: Path) -> set[str]:
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as connection:
        return {
            str(row[0])
            for row in connection.execute(
                "SELECT table_name FROM gpkg_contents WHERE data_type = 'features'"
            )
        }


def _add_existing_features(map_view: folium.Map, raw_gpkg_path: Path | None) -> None:
    if raw_gpkg_path is None or not raw_gpkg_path.is_file():
        return
    layer_names = _raw_layer_names(raw_gpkg_path)
    if "openchargemap_stations" in layer_names:
        stations = gpd.read_file(raw_gpkg_path, layer="openchargemap_stations").to_crs(4326)
        for geometry in stations.geometry:
            if geometry is None or geometry.is_empty:
                continue
            point = geometry if geometry.geom_type == "Point" else geometry.centroid
            folium.CircleMarker(
                location=(point.y, point.x),
                radius=4,
                color="#666666",
                fill=True,
                fill_opacity=0.8,
                tooltip="Existing charger",
            ).add_to(map_view)
    if "overture_places" in layer_names:
        places = gpd.read_file(raw_gpkg_path, layer="overture_places")
        category_columns = [
            column for column in ("basic_category", "primary_category") if column in places
        ]
        if category_columns:
            is_charger = np.zeros(len(places), dtype=bool)
            for column in category_columns:
                is_charger |= places[column].astype("string").str.contains(
                    "charging_station|ev_charging", case=False, na=False, regex=True
                ).to_numpy()
            places = places.loc[is_charger].to_crs(4326)
            for geometry in places.geometry:
                if geometry is None or geometry.is_empty:
                    continue
                point = geometry if geometry.geom_type == "Point" else geometry.centroid
                folium.CircleMarker(
                    location=(point.y, point.x),
                    radius=4,
                    color="#666666",
                    fill=True,
                    fill_opacity=0.8,
                    tooltip="Existing charger",
                ).add_to(map_view)
    if "overture_infrastructure" in layer_names:
        infrastructure = gpd.read_file(
            raw_gpkg_path, layer="overture_infrastructure"
        )
        class_column = (
            "infrastructure_class"
            if "infrastructure_class" in infrastructure
            else "class"
        )
        if class_column in infrastructure:
            classes = infrastructure[class_column].astype("string").str.lower()
            selected = infrastructure.loc[classes.isin(["substation", "transformer"])]
        else:
            selected = infrastructure.iloc[0:0]
        if selected.empty and "subtype" in infrastructure:
            selected = infrastructure.loc[
                infrastructure["subtype"].astype("string").str.lower() == "power"
            ]
        selected = selected.to_crs(4326)
        for geometry in selected.geometry:
            if geometry is None or geometry.is_empty:
                continue
            point = geometry if geometry.geom_type == "Point" else geometry.centroid
            folium.CircleMarker(
                location=(point.y, point.x),
                radius=5,
                color="#222222",
                fill=True,
                fill_color="#222222",
                fill_opacity=0.9,
                tooltip="Power substation",
            ).add_to(map_view)


def _write_html(
    result: RolloutResult,
    grid: GridSpec,
    raw_gpkg_path: Path | None,
    output_path: Path,
) -> None:
    center = grid.cell_center_wgs84(grid.rows // 2, grid.cols // 2)
    map_view = folium.Map(location=(center[1], center[0]), zoom_start=11, control_scale=True)
    _add_choropleth(map_view, "Initial Demand", result.initial_demand, grid)
    _add_choropleth(map_view, "Residual Demand", result.residual_demand, grid)
    for item in result.trajectory:
        lon, lat = grid.cell_center_wgs84(int(item["row"]), int(item["col"]))
        tier = int(item["tier"])
        color = "blue" if tier == 1 else "red"
        folium.Marker(
            location=(lat, lon),
            tooltip=f"Step {item['step']}: Tier {tier}",
            popup=(
                f"Step {item['step']} | Tier {tier} | CAPEX {item['capex']:.2f} | "
                f"Captured {item['total_captured_demand']:.4f}"
            ),
            icon=folium.DivIcon(
                html=(
                    f'<div style="background:{color};color:white;border-radius:50%;'
                    f'width:24px;height:24px;text-align:center;line-height:24px;'
                    f'font-weight:bold">{item["step"]}</div>'
                )
            ),
        ).add_to(map_view)
    _add_existing_features(map_view, raw_gpkg_path)
    folium.LayerControl(collapsed=False).add_to(map_view)
    map_view.save(output_path)


def _write_png(result: RolloutResult, output_path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    demand_images = (
        (axes[0, 0], result.initial_demand, "Initial Demand"),
        (axes[0, 1], result.residual_demand, "Residual Unserved Demand"),
    )
    for axis, values, title in demand_images:
        image = axis.imshow(values, origin="upper", cmap="YlOrRd")
        axis.set_title(title)
        axis.set_xlabel("Column")
        axis.set_ylabel("Row")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    sites_axis = axes[1, 0]
    sites_axis.set_title("Placed Tier 1 / Tier 2 Sites")
    sites_axis.set_xlim(-0.5, result.initial_demand.shape[1] - 0.5)
    sites_axis.set_ylim(result.initial_demand.shape[0] - 0.5, -0.5)
    sites_axis.set_xlabel("Column")
    sites_axis.set_ylabel("Row")
    sites_axis.grid(alpha=0.2)
    for tier, color, label in ((1, "blue", "Tier 1"), (2, "red", "Tier 2")):
        items = [item for item in result.trajectory if int(item["tier"]) == tier]
        sites_axis.scatter(
            [int(item["col"]) for item in items],
            [int(item["row"]) for item in items],
            c=color,
            label=label,
            s=45,
        )
        for item in items:
            sites_axis.annotate(
                str(item["step"]),
                (int(item["col"]), int(item["row"])),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=7,
            )
    sites_axis.legend(loc="best")

    curve_axis = axes[1, 1]
    cumulative_cost = [0.0]
    cumulative_capture = [0.0]
    spent = 0.0
    captured = 0.0
    for item in result.trajectory:
        spent += float(item["capex"])
        captured = float(item["total_captured_demand"])
        cumulative_cost.append(spent)
        cumulative_capture.append(captured)
    curve_axis.plot(cumulative_cost, cumulative_capture, marker="o")
    curve_axis.set_title("Cumulative Captured Demand vs. Budget Spent")
    curve_axis.set_xlabel("Budget spent")
    curve_axis.set_ylabel("Cumulative captured demand")
    curve_axis.grid(alpha=0.3)

    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def export_rollout_preview(
    result: RolloutResult,
    grid: GridSpec,
    raw_gpkg_path: Path | None,
    output_dir: Path,
) -> dict[str, Path]:
    """Write all three inspection formats and return their output paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "gpkg": output_dir / "preview.gpkg",
        "html": output_dir / "preview.html",
        "png": output_dir / "preview.png",
    }
    _write_geopackage(result, grid, paths["gpkg"])
    _write_html(result, grid, raw_gpkg_path, paths["html"])
    _write_png(result, paths["png"])
    return paths
