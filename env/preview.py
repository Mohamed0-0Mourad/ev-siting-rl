"""Export synchronized GeoPackage, Folium, and Matplotlib rollout previews."""

from __future__ import annotations

import csv
import html
import sqlite3
from pathlib import Path
from typing import Any

import folium
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import numpy as np
from branca.colormap import linear
from branca.element import MacroElement
from jinja2 import Template
from matplotlib import pyplot as plt
from matplotlib.patches import Ellipse
from pyproj import Transformer
from shapely.geometry import Point, box

from core.geo import GridSpec
from env.baselines import RolloutResult

SUMMARY_COLUMNS = (
    "policy",
    "seed",
    "steps",
    "total_stations",
    "tier1_count",
    "tier2_count",
    "tier2_share_pct",
    "initial_budget",
    "budget_spent",
    "remaining_budget",
    "budget_utilization_pct",
    "avg_capex_per_station",
    "initial_total_demand",
    "served_demand",
    "residual_demand",
    "demand_coverage_pct",
    "demand_per_100k_spent",
    "total_overlap_penalty",
    "mean_overlap_penalty",
    "total_reward",
)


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
        "overlap_penalty",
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
                "overlap_penalty": float(item["overlap_penalty"]),
                "step_reward": float(item["reward"]),
                "cumulative_demand": float(item["total_captured_demand"]),
            }
        )
        points.append(Point(x, y))
    return gpd.GeoDataFrame(
        records,
        columns=columns,
        geometry=points,
        crs=f"EPSG:{grid.crs_epsg}",
    )


def _existing_station_geodataframe(
    result: RolloutResult, grid: GridSpec
) -> gpd.GeoDataFrame:
    rows, cols = np.nonzero((result.existing_tier1 > 0) | (result.existing_tier2 > 0))
    records = [
        {
            "row": int(row),
            "col": int(col),
            "existing_t1": float(result.existing_tier1[row, col]),
            "existing_t2": float(result.existing_tier2[row, col]),
            "total_existing": float(
                result.existing_tier1[row, col] + result.existing_tier2[row, col]
            ),
        }
        for row, col in zip(rows, cols, strict=True)
    ]
    points = [Point(*grid.cell_center_utm(int(row), int(col))) for row, col in zip(rows, cols, strict=True)]
    return gpd.GeoDataFrame(
        records,
        columns=["row", "col", "existing_t1", "existing_t2", "total_existing"],
        geometry=points,
        crs=f"EPSG:{grid.crs_epsg}",
    )


def _write_geopackage(result: RolloutResult, grid: GridSpec, output_path: Path) -> None:
    stations = _station_geodataframe(result, grid)
    existing = _existing_station_geodataframe(result, grid)
    cells = _grid_geodataframe(result, grid)
    if output_path.exists():
        output_path.unlink()
    stations.to_file(output_path, layer="placed_stations", driver="GPKG")
    existing.to_file(output_path, layer="existing_stations", driver="GPKG", mode="a")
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
    colors: Any,
) -> None:
    layer = folium.FeatureGroup(name=title, show=title == "Initial Demand")
    folium.GeoJson(
        _polygon_features(grid, values),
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


def _raw_layer_names(path: Path) -> set[str]:
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as connection:
        return {
            str(row[0])
            for row in connection.execute(
                "SELECT table_name FROM gpkg_contents WHERE data_type = 'features'"
            )
        }


def _add_power_substations(map_view: folium.Map, raw_gpkg_path: Path | None) -> None:
    if raw_gpkg_path is None or not raw_gpkg_path.is_file():
        return
    layer_names = _raw_layer_names(raw_gpkg_path)
    if "overture_infrastructure" not in layer_names:
        return
    infrastructure = gpd.read_file(raw_gpkg_path, layer="overture_infrastructure")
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
    group = folium.FeatureGroup(name="Power Substations", show=True)
    for _, row in selected.to_crs(4326).iterrows():
        geometry = row.geometry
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
        ).add_to(group)
    group.add_to(map_view)


def _add_existing_stations(
    map_view: folium.Map, result: RolloutResult, grid: GridSpec
) -> None:
    group = folium.FeatureGroup(name="Existing Stations", show=True)
    for row, col in zip(
        *np.nonzero((result.existing_tier1 > 0) | (result.existing_tier2 > 0)),
        strict=True,
    ):
        lon, lat = grid.cell_center_wgs84(int(row), int(col))
        for tier, count, color in (
            (1, float(result.existing_tier1[row, col]), "#64748b"),
            (2, float(result.existing_tier2[row, col]), "#d97706"),
        ):
            if count <= 0:
                continue
            folium.CircleMarker(
                location=(lat, lon),
                radius=6,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.9,
                tooltip=f"Existing Tier {tier}: {count:g}",
                popup=f"Existing T{tier} chargers: {count:g} (cell {row}, {col})",
            ).add_to(group)
    group.add_to(map_view)


def _add_placed_stations(
    map_view: folium.Map, result: RolloutResult, grid: GridSpec
) -> None:
    group = folium.FeatureGroup(name="Placed Stations", show=True)
    for item in result.trajectory:
        lon, lat = grid.cell_center_wgs84(int(item["row"]), int(item["col"]))
        tier = int(item["tier"])
        color = "blue" if tier == 1 else "red"
        popup = (
            f"Step {item['step']} | Tier {tier} | CAPEX {item['capex']:.2f} | "
            f"Marginal demand {item['marginal_demand']:.4f} | "
            f"Overlap penalty {item['overlap_penalty']:.6f}"
        )
        folium.Marker(
            location=(lat, lon),
            tooltip=f"Step {item['step']}: Tier {tier}",
            popup=popup,
            icon=folium.DivIcon(
                html=(
                    f'<div style="background:{color};color:white;border-radius:50%;'
                    f'width:24px;height:24px;text-align:center;line-height:24px;'
                    f'font-weight:bold">{item["step"]}</div>'
                )
            ),
        ).add_to(group)
    group.add_to(map_view)


def _add_catchments(map_view: folium.Map, result: RolloutResult, grid: GridSpec) -> None:
    group = folium.FeatureGroup(name="Catchment Radii", show=False)
    for row, col in zip(
        *np.nonzero((result.existing_tier1 > 0) | (result.existing_tier2 > 0)),
        strict=True,
    ):
        lon, lat = grid.cell_center_wgs84(int(row), int(col))
        for tier, count, radius, color in (
            (1, result.existing_tier1[row, col], result.lambda_t1_m, "slategray"),
            (2, result.existing_tier2[row, col], result.lambda_t2_m, "darkorange"),
        ):
            if count > 0:
                folium.Circle(
                    location=(lat, lon),
                    radius=radius,
                    color=color,
                    fill=False,
                    dash_array="5, 6",
                    opacity=0.45,
                    tooltip=f"Existing T{tier} catchment",
                ).add_to(group)
    for item in result.trajectory:
        tier = int(item["tier"])
        lon, lat = grid.cell_center_wgs84(int(item["row"]), int(item["col"]))
        folium.Circle(
            location=(lat, lon),
            radius=result.lambda_t1_m if tier == 1 else result.lambda_t2_m,
            color="blue" if tier == 1 else "red",
            fill=False,
            dash_array="5, 6",
            opacity=0.45,
            tooltip=f"Placed T{tier} catchment, step {item['step']}",
        ).add_to(group)
    group.add_to(map_view)


def _dashboard_html(result: RolloutResult) -> str:
    initial_total = float(np.sum(result.initial_demand, dtype=np.float64))
    residual_total = float(np.sum(result.residual_demand, dtype=np.float64))
    overlap_values = [float(item["overlap_penalty"]) for item in result.trajectory]
    total_overlap = sum(overlap_values)
    total_stations = result.stations_tier1 + result.stations_tier2
    demand_per_100k = (
        result.total_captured_demand / (result.total_capex / 100_000.0)
        if result.total_capex > 0
        else 0.0
    )
    cards = (
        ("Stations (Total / T1 / T2)", f"{total_stations} / {result.stations_tier1} / {result.stations_tier2}"),
        ("Served Demand & Coverage", f"{result.total_captured_demand:.2f} / {result.coverage_percent:.2f}%"),
        ("Budget Spent / Remaining", f"{result.total_capex:,.0f} / {result.remaining_budget:,.0f}"),
        ("Demand / 100k Spent", f"{demand_per_100k:.3f}"),
        ("Total Overlap Penalty", f"{total_overlap:.6f}"),
        ("Total Reward", f"{result.total_reward:.4f}"),
    )
    card_html = "".join(
        f'<div class="ev-kpi"><div class="ev-kpi-label">{html.escape(label)}</div>'
        f'<div class="ev-kpi-value">{html.escape(value)}</div></div>'
        for label, value in cards
    )
    rows = "".join(
        "<tr>"
        f"<td>{int(item['step'])}</td>"
        f"<td>({int(item['row'])},{int(item['col'])})</td>"
        f"<td>T{int(item['tier'])}</td>"
        f"<td>{float(item['capex']):,.0f}</td>"
        f"<td>{float(item['marginal_demand']):.3f}</td>"
        f"<td>{float(item['overlap_penalty']):.5f}</td>"
        "</tr>"
        for item in result.trajectory
    )
    return f"""
    <div class="ev-dashboard">
      <div class="ev-dashboard-header">{html.escape(result.policy_name)} &middot; Seed {result.seed}</div>
      <div class="ev-kpi-grid">{card_html}</div>
      <details class="ev-steps">
        <summary>Step-by-step placements ({len(result.trajectory)})</summary>
        <div class="ev-table-wrap">
          <table><thead><tr><th>Step</th><th>Cell (r,c)</th><th>Tier</th>
          <th>CAPEX</th><th>&Delta;Demand</th><th>Overlap</th></tr></thead>
          <tbody>{rows}</tbody></table>
        </div>
      </details>
      <span class="ev-sr-only">Initial demand {initial_total:.4f}; residual demand {residual_total:.4f}</span>
    </div>
    """


def _add_dashboard(map_view: folium.Map, result: RolloutResult) -> None:
    dashboard = MacroElement()
    dashboard._template = Template(
        """
        {% macro html(this, kwargs) %}
        <style>
          .ev-dashboard { position: fixed; z-index: 9998; left: 12px; bottom: 24px;
            width: min(390px, calc(100vw - 32px)); max-height: 42vh; overflow: auto;
            box-sizing: border-box; padding: 12px; border: 1px solid #cbd5e1;
            border-radius: 10px; background: rgba(255,255,255,.96);
            box-shadow: 0 2px 12px rgba(15,23,42,.22);
            color: #0f172a; font: 12px/1.35 Arial, sans-serif; }
          .ev-dashboard-header { font-size: 15px; font-weight: 700; margin-bottom: 9px; }
          .ev-kpi-grid { display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 6px; }
          .ev-kpi { border-radius: 6px; background: #f1f5f9; padding: 7px; min-width: 0; }
          .ev-kpi-label { color: #475569; font-size: 10px; }
          .ev-kpi-value { font-weight: 700; margin-top: 3px; overflow-wrap: anywhere; }
          .ev-steps { margin-top: 8px; }
          .ev-steps summary { cursor: pointer; font-weight: 700; }
          .ev-table-wrap { max-height: 150px; overflow: auto; margin-top: 5px; }
          .ev-table-wrap table { width: 100%; border-collapse: collapse; font-size: 10px; }
          .ev-table-wrap th, .ev-table-wrap td { padding: 3px 4px; border-bottom: 1px solid #e2e8f0; text-align: right; }
          .ev-table-wrap th:nth-child(2), .ev-table-wrap td:nth-child(2) { text-align: left; }
          .ev-sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0,0,0,0); }
          @media (max-height: 600px) { .ev-dashboard { max-height: 32vh; } }
        </style>
        <div>{{ this.content | safe }}</div>
        {% endmacro %}
        """
    )
    dashboard.content = _dashboard_html(result)
    map_view.get_root().add_child(dashboard)


def _write_html(
    result: RolloutResult,
    grid: GridSpec,
    raw_gpkg_path: Path | None,
    output_path: Path,
) -> None:
    center = grid.cell_center_wgs84(grid.rows // 2, grid.cols // 2)
    map_view = folium.Map(location=(center[1], center[0]), zoom_start=11, control_scale=True)
    demand_vmax = max(float(result.initial_demand.max()), 1e-8)
    colors = linear.YlOrRd_09.scale(0.0, demand_vmax).to_step(
        index=np.linspace(0.0, demand_vmax, 9).tolist()
    )
    _add_choropleth(map_view, "Initial Demand", result.initial_demand, grid, colors)
    _add_choropleth(map_view, "Residual Demand", result.residual_demand, grid, colors)
    colors.caption = "Demand (shared scale)"
    colors.add_to(map_view)
    _add_existing_stations(map_view, result, grid)
    _add_placed_stations(map_view, result, grid)
    _add_catchments(map_view, result, grid)
    _add_power_substations(map_view, raw_gpkg_path)
    _add_dashboard(map_view, result)
    folium.LayerControl(collapsed=False).add_to(map_view)
    map_view.save(output_path)


def _add_site_catchment(
    axis: Any,
    row: int,
    col: int,
    radius_m: float,
    grid: GridSpec,
    color: str,
) -> None:
    axis.add_patch(
        Ellipse(
            (col, row),
            width=2.0 * radius_m / grid.dx,
            height=2.0 * radius_m / grid.dy,
            fill=False,
            edgecolor=color,
            linewidth=0.7,
            linestyle="--",
            alpha=0.3,
            zorder=1,
        )
    )


def _write_png(result: RolloutResult, grid: GridSpec, output_path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    demand_vmax = max(float(result.initial_demand.max()), 1e-8)
    demand_images = (
        (axes[0, 0], result.initial_demand, "Initial Demand"),
        (axes[0, 1], result.residual_demand, "Residual Unserved Demand"),
    )
    for axis, values, title in demand_images:
        image = axis.imshow(
            values,
            origin="upper",
            cmap="YlOrRd",
            vmin=0.0,
            vmax=demand_vmax,
        )
        axis.set_title(title)
        axis.set_xlabel("Column")
        axis.set_ylabel("Row")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    sites_axis = axes[1, 0]
    sites_axis.set_title("Existing vs. Placed Sites")
    sites_axis.set_xlim(-0.5, result.initial_demand.shape[1] - 0.5)
    sites_axis.set_ylim(result.initial_demand.shape[0] - 0.5, -0.5)
    sites_axis.set_xlabel("Column")
    sites_axis.set_ylabel("Row")
    sites_axis.grid(alpha=0.2, zorder=0)

    for row, col in zip(*np.nonzero(result.existing_tier1 > 0), strict=True):
        _add_site_catchment(sites_axis, int(row), int(col), result.lambda_t1_m, grid, "#64748b")
    for row, col in zip(*np.nonzero(result.existing_tier2 > 0), strict=True):
        _add_site_catchment(sites_axis, int(row), int(col), result.lambda_t2_m, grid, "#d97706")
    for item in result.trajectory:
        tier = int(item["tier"])
        _add_site_catchment(
            sites_axis,
            int(item["row"]),
            int(item["col"]),
            result.lambda_t1_m if tier == 1 else result.lambda_t2_m,
            grid,
            "blue" if tier == 1 else "red",
        )

    existing_t1_rows, existing_t1_cols = np.nonzero(result.existing_tier1 > 0)
    existing_t2_rows, existing_t2_cols = np.nonzero(result.existing_tier2 > 0)
    sites_axis.scatter(
        existing_t1_cols,
        existing_t1_rows,
        marker="s",
        facecolors="none",
        edgecolors="#64748b",
        label="Existing T1",
        s=65,
        zorder=3,
    )
    sites_axis.scatter(
        existing_t2_cols,
        existing_t2_rows,
        marker="D",
        facecolors="none",
        edgecolors="#d97706",
        label="Existing T2",
        s=65,
        zorder=3,
    )
    for tier, color, label in ((1, "blue", "Tier 1"), (2, "red", "Tier 2")):
        items = [item for item in result.trajectory if int(item["tier"]) == tier]
        sites_axis.scatter(
            [int(item["col"]) for item in items],
            [int(item["row"]) for item in items],
            c=color,
            label=label,
            s=45,
            zorder=4,
        )
        for item in items:
            sites_axis.annotate(
                str(item["step"]),
                (int(item["col"]), int(item["row"])),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=7,
                zorder=5,
            )
    sites_axis.legend(loc="best", fontsize=8)

    curve_axis = axes[1, 1]
    cumulative_cost = [0.0]
    cumulative_capture = [0.0]
    spent = 0.0
    for item in result.trajectory:
        spent += float(item["capex"])
        cumulative_cost.append(spent)
        cumulative_capture.append(float(item["total_captured_demand"]))
    curve_axis.plot(cumulative_cost, cumulative_capture, marker="o")
    curve_axis.set_title("Cumulative Captured Demand vs. Budget Spent")
    curve_axis.set_xlabel("Budget spent")
    curve_axis.set_ylabel("Cumulative captured demand")
    curve_axis.grid(alpha=0.3)

    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def results_summary_row(result: RolloutResult) -> dict[str, Any]:
    """Build the stable CSV row for one policy rollout."""
    return compute_rollout_kpis(result)


def compute_rollout_kpis(
    result: RolloutResult,
    seed: int | None = None,
) -> dict[str, Any]:
    """Compute the unified cross-policy rollout KPI mapping."""
    initial_total = float(np.sum(result.initial_demand, dtype=np.float64))
    residual_total = float(np.sum(result.residual_demand, dtype=np.float64))
    total_stations = result.stations_tier1 + result.stations_tier2
    overlap = [float(item["overlap_penalty"]) for item in result.trajectory]
    return {
        "policy": result.policy_name,
        "seed": result.seed if seed is None else int(seed),
        "steps": len(result.trajectory),
        "total_stations": total_stations,
        "tier1_count": result.stations_tier1,
        "tier2_count": result.stations_tier2,
        "tier2_share_pct": 100.0 * result.stations_tier2 / total_stations if total_stations else 0.0,
        "initial_budget": result.initial_budget,
        "budget_spent": result.total_capex,
        "remaining_budget": result.remaining_budget,
        "budget_utilization_pct": 100.0 * result.total_capex / result.initial_budget if result.initial_budget else 0.0,
        "avg_capex_per_station": result.total_capex / total_stations if total_stations else 0.0,
        "initial_total_demand": initial_total,
        "served_demand": result.total_captured_demand,
        "residual_demand": residual_total,
        "demand_coverage_pct": result.coverage_percent,
        "demand_per_100k_spent": result.total_captured_demand / (result.total_capex / 100_000.0) if result.total_capex else 0.0,
        "total_overlap_penalty": sum(overlap),
        "mean_overlap_penalty": float(np.mean(overlap)) if overlap else 0.0,
        "total_reward": result.total_reward,
    }


def write_results_summary_csv(
    results: list[RolloutResult],
    path: Path,
    robustness_by_policy: dict[str, dict[str, float]] | None = None,
) -> Path:
    """Write all policy comparison rows as the only cross-policy summary format."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    robustness_columns = (
        tuple(
            f"warm_{metric}_{stat}"
            for metric in (
                "reward",
                "coverage_pct",
                "captured_demand",
                "overlap",
                "budget_remaining",
                "steps",
            )
            for stat in ("mean", "std")
        )
        if robustness_by_policy is not None
        else ()
    )
    fieldnames = (*SUMMARY_COLUMNS, *robustness_columns)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            row = results_summary_row(result)
            if robustness_by_policy is not None:
                row.update(
                    {
                        f"warm_{name}": value
                        for name, value in robustness_by_policy.get(
                            result.policy_name, {}
                        ).items()
                    }
                )
            writer.writerow(row)
    return output_path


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
    _write_png(result, grid, paths["png"])
    return paths
