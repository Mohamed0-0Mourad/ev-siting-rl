"""Self-contained satellite rollout HTML explorer exporter for ev-siting-rl."""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.config import EnvConfig, load_config
from core.geo import GridSpec
from env.baselines import (
    EfficiencyGreedyPolicy,
    GreedyDQNPolicy,
    RandomValidPolicy,
    RewardGreedyPolicy,
)
from env.ev_env import EVSitingEnv
from env.explorer_template import render_showcase_html
from models.dqn_agent import VanillaDQNAgent
from sources.fusion import (
    _effective_costs,
    _grid_cells,
    _point_cell,
    _population_counts,
    _read_layer,
    _substation_distances,
    _vector_layer_names,
)
from utils.crs import UTM36N_EPSG, WGS84_EPSG, transform_point
from utils.io import RawGeoStore
from utils.seed import set_global_seed


def _array_to_nested_list(arr: np.ndarray, decimals: int = 4) -> list[list[float | None]]:
    """Convert a 2D array to JSON-serializable nested lists, mapping NaN/Inf to None."""
    rows, cols = arr.shape
    out: list[list[float | None]] = []
    for r in range(rows):
        row_list: list[float | None] = []
        for c in range(cols):
            val = float(arr[r, c])
            if not math.isfinite(val):
                row_list.append(None)
            else:
                row_list.append(round(val, decimals))
        out.append(row_list)
    return out


def _channel_meta(
    key: str,
    label: str,
    group: str,
    unit: str,
    transform_type: str,
    recovery_mode: str,
    raw_arr: np.ndarray,
    norm_arr: np.ndarray,
    clipped: bool = False,
    clip_cap: float | None = None,
) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "group": group,
        "unit": unit,
        "transform_type": transform_type,
        "recovery_mode": recovery_mode,
        "clipped": clipped,
        "clip_cap": clip_cap,
        "raw_min": float(np.nanmin(raw_arr)),
        "raw_max": float(np.nanmax(raw_arr)),
        "norm_min": float(np.nanmin(norm_arr)),
        "norm_max": float(np.nanmax(norm_arr)),
    }


def _compute_policy_scores(
    policy: Any,
    env: EVSitingEnv,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (25, 25) action-score surfaces for Tier 1 and Tier 2."""
    rows, cols = env.grid.shape
    num_cells = env.num_cells
    masks = env.action_masks()
    scores = np.full(env.num_actions, np.nan, dtype=np.float32)

    if isinstance(policy, GreedyDQNPolicy):
        obs = env._observation()
        policy.agent.online_net.eval()
        with torch.no_grad():
            obs_t = torch.from_numpy(obs).unsqueeze(0).to(policy.agent.device)
            q_vals = policy.agent.online_net(obs_t).squeeze(0).cpu().numpy()
        scores[masks] = q_vals[masks]
    elif isinstance(policy, RewardGreedyPolicy):
        valid = np.flatnonzero(masks)
        if valid.size > 0:
            marginal, capex, overlap = env.evaluate_actions_metrics(valid)
            reward = (
                env.w_demand * (marginal / env.demand_norm_scale)
                - env.w_capex * (capex / env.initial_budget)
                - env.w_overlap * overlap
            )
            scores[valid] = reward.astype(np.float32)
    elif isinstance(policy, EfficiencyGreedyPolicy):
        valid = np.flatnonzero(masks)
        if valid.size > 0:
            marginal, capex, _ = env.evaluate_actions_metrics(valid)
            scores[valid] = (marginal / np.maximum(capex, 1e-8)).astype(np.float32)
    elif isinstance(policy, RandomValidPolicy):
        valid = np.flatnonzero(masks)
        if valid.size > 0:
            scores[valid] = np.float32(1.0 / valid.size)

    t1 = scores[:num_cells].reshape(rows, cols)
    t2 = scores[num_cells:].reshape(rows, cols)
    return t1, t2


def _build_grid_geometry(grid: GridSpec) -> dict[str, Any]:
    """Compute WGS84 and UTM 36N cell polygons and centers for all 25x25 cells."""
    min_x, _, _, max_y = grid.utm_bounds
    dx, dy = grid.dx, grid.dy
    cells: list[dict[str, Any]] = []
    for r in range(grid.rows):
        for c in range(grid.cols):
            x0 = min_x + c * dx
            x1 = x0 + dx
            y1 = max_y - r * dy
            y0 = y1 - dy
            cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
            lon_c, lat_c = transform_point(cx, cy, src_epsg=UTM36N_EPSG, dst_epsg=WGS84_EPSG)
            corners_utm = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            corners_wgs = [
                list(reversed(transform_point(px, py, src_epsg=UTM36N_EPSG, dst_epsg=WGS84_EPSG)))
                for px, py in corners_utm
            ]
            cells.append(
                {
                    "r": r,
                    "c": c,
                    "utm_x": round(cx, 2),
                    "utm_y": round(cy, 2),
                    "lat": round(lat_c, 6),
                    "lon": round(lon_c, 6),
                    "poly": [[round(p[0], 6), round(p[1], 6)] for p in corners_wgs],
                }
            )
    w_lon, s_lat = transform_point(min_x, max_y - grid.rows * dy, UTM36N_EPSG, WGS84_EPSG)
    e_lon, n_lat = transform_point(min_x + grid.cols * dx, max_y, UTM36N_EPSG, WGS84_EPSG)
    return {
        "rows": grid.rows,
        "cols": grid.cols,
        "dx_m": round(dx, 2),
        "dy_m": round(dy, 2),
        "bounds_wgs84": [[round(s_lat, 6), round(w_lon, 6)], [round(n_lat, 6), round(e_lon, 6)]],
        "cells": cells,
    }


def _record_policy_rollout(
    config: EnvConfig,
    policy: Any,
    seed: int,
) -> dict[str, Any]:
    """Run deterministic k=0 rollout and capture full t=0..T state & grids."""
    env = EVSitingEnv(config)
    env.reset(seed=seed)
    initial_demand = env.initial_demand_raw.copy()
    initial_total = float(np.sum(initial_demand, dtype=np.float64))
    assert np.isclose(initial_total, float(np.sum(env.layers["initial_demand_raw"])), rtol=1e-5)

    steps: list[dict[str, Any]] = []
    cum_reward = 0.0
    cum_overlap = 0.0

    def _snapshot(
        t: int,
        action_info: dict[str, Any] | None,
        step_reward: float,
        marginal_demand: float,
        capex: float,
        marginal_overlap: float,
    ) -> dict[str, Any]:
        residual = env.current_demand.copy()
        served = initial_demand - residual
        assert np.allclose(served + residual, initial_demand, rtol=1e-4, atol=1e-4), (
            f"Demand conservation violated at t={t}"
        )
        t1_scores, t2_scores = _compute_policy_scores(policy, env)
        total_served = float(np.sum(served, dtype=np.float64))
        coverage_pct = (total_served / initial_total * 100.0) if initial_total > 0 else 0.0
        masks = env.action_masks()
        cell_feasible = (
            masks[: env.num_cells] | masks[env.num_cells :]
        ).reshape(env.grid.shape).astype(np.float32)

        return {
            "t": t,
            "action": action_info,
            "capex": round(capex, 2),
            "remaining_budget": round(float(env.remaining_budget), 2),
            "marginal_demand": round(marginal_demand, 4),
            "cumulative_served_demand": round(total_served, 4),
            "residual_demand_total": round(float(np.sum(residual, dtype=np.float64)), 4),
            "coverage_pct": round(coverage_pct, 2),
            "marginal_overlap": round(marginal_overlap, 4),
            "cumulative_overlap": round(cum_overlap, 4),
            "step_reward": round(step_reward, 4),
            "cumulative_reward": round(cum_reward, 4),
            "grids": {
                "residual_demand": {
                    "raw": _array_to_nested_list(residual),
                    "norm": _array_to_nested_list(
                        np.clip(residual / env.demand_norm_scale, 0.0, 1.0)
                    ),
                },
                "served_demand": {
                    "raw": _array_to_nested_list(served),
                    "norm": _array_to_nested_list(
                        np.clip(served / env.demand_norm_scale, 0.0, 1.0)
                    ),
                },
                "tier1_count": {
                    "raw": _array_to_nested_list(env.tier1_count, 0),
                    "norm": _array_to_nested_list(
                        np.clip(env.tier1_count / env.max_chargers_per_cell, 0.0, 1.0)
                    ),
                },
                "tier2_count": {
                    "raw": _array_to_nested_list(env.tier2_count, 0),
                    "norm": _array_to_nested_list(
                        np.clip(env.tier2_count / env.max_chargers_per_cell, 0.0, 1.0)
                    ),
                },
                "feasibility_mask": {
                    "raw": _array_to_nested_list(cell_feasible, 0),
                    "norm": _array_to_nested_list(cell_feasible, 0),
                },
                "policy_scores_t1": {
                    "raw": _array_to_nested_list(t1_scores),
                    "norm": _array_to_nested_list(t1_scores),
                },
                "policy_scores_t2": {
                    "raw": _array_to_nested_list(t2_scores),
                    "norm": _array_to_nested_list(t2_scores),
                },
            },
        }

    steps.append(_snapshot(0, None, 0.0, 0.0, 0.0, 0.0))

    terminated = False
    t = 0
    while not terminated and np.any(env.action_masks()):
        action = int(policy.select_action(env))
        _, reward, terminated, _, info = env.step(action)
        t += 1
        cum_reward += float(reward)
        cum_overlap += float(info["overlap_penalty"])
        action_info = {
            "row": int(info["row"]),
            "col": int(info["col"]),
            "tier": int(info["tier"]),
            "tier_label": str(info["tier_label"]),
        }
        steps.append(
            _snapshot(
                t,
                action_info,
                float(reward),
                float(info["marginal_demand"]),
                float(info["capex"]),
                float(info["overlap_penalty"]),
            )
        )

    return {
        "policy": policy.name,
        "total_steps": len(steps) - 1,
        "steps": steps,
    }


def _parse_csv_scalar(value: str) -> int | float | str | None:
    text = value.strip()
    if text == "":
        return None
    try:
        if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
            return int(text)
    except ValueError:
        pass
    try:
        num = float(text)
        return num if math.isfinite(num) else None
    except ValueError:
        return text


def _read_csv_records(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = list(reader.fieldnames or ())
        rows = [
            {col: _parse_csv_scalar(raw.get(col, "")) for col in columns}
            for raw in reader
        ]
    return columns, rows


def _resolve_artifacts_dir(
    config: EnvConfig,
    output_path: Path,
    artifacts_dir: Path | str | None,
) -> Path:
    if artifacts_dir is not None:
        return Path(artifacts_dir).resolve()
    out_dir = output_path.resolve().parent
    markers = ("results_summary.csv", "stats_comparison.csv", "dfcn_dqn")
    if any((out_dir / marker).exists() for marker in markers):
        return out_dir
    if not config.paths.processed_dir.is_absolute():
        slug_dir = (Path("outputs") / config.study_area.slug).resolve()
        if (slug_dir / "results_summary.csv").is_file() or (slug_dir / "dfcn_dqn").is_dir():
            return slug_dir
    return out_dir


def _rel_href(target: Path, base_dir: Path) -> str:
    return Path(os.path.relpath(target.resolve(), base_dir.resolve())).as_posix()


def _fallback_benchmark(
    rollouts: dict[str, dict[str, Any]],
    config: EnvConfig,
    env: EVSitingEnv,
) -> tuple[list[str], list[dict[str, Any]]]:
    columns = [
        "policy", "seed", "steps", "total_stations", "tier1_count", "tier2_count",
        "tier2_share_pct", "initial_budget", "budget_spent", "remaining_budget",
        "budget_utilization_pct", "avg_capex_per_station", "initial_total_demand",
        "served_demand", "residual_demand", "demand_coverage_pct",
        "demand_per_100k_spent", "total_overlap_penalty", "mean_overlap_penalty",
        "total_reward",
    ]
    init_demand = float(np.sum(env.initial_demand_raw, dtype=np.float64))
    rows: list[dict[str, Any]] = []
    for policy_name, rollout in rollouts.items():
        steps = rollout["steps"]
        last = steps[-1]
        placed = [s["action"] for s in steps[1:] if s.get("action")]
        t1 = sum(1 for a in placed if a["tier"] == 1)
        t2 = sum(1 for a in placed if a["tier"] == 2)
        total_st = t1 + t2
        spent = float(env.initial_budget) - float(last["remaining_budget"])
        served = float(last["cumulative_served_demand"])
        overlap = float(last["cumulative_overlap"])
        rows.append(
            {
                "policy": policy_name,
                "seed": int(config.seed),
                "steps": len(placed),
                "total_stations": total_st,
                "tier1_count": t1,
                "tier2_count": t2,
                "tier2_share_pct": (100.0 * t2 / total_st) if total_st else 0.0,
                "initial_budget": float(env.initial_budget),
                "budget_spent": spent,
                "remaining_budget": float(last["remaining_budget"]),
                "budget_utilization_pct": (100.0 * spent / env.initial_budget) if env.initial_budget else 0.0,
                "avg_capex_per_station": (spent / total_st) if total_st else 0.0,
                "initial_total_demand": init_demand,
                "served_demand": served,
                "residual_demand": float(last["residual_demand_total"]),
                "demand_coverage_pct": float(last["coverage_pct"]),
                "demand_per_100k_spent": (served / (spent / 100_000.0)) if spent > 0 else 0.0,
                "total_overlap_penalty": overlap,
                "mean_overlap_penalty": (overlap / len(placed)) if placed else 0.0,
                "total_reward": float(last["cumulative_reward"]),
            }
        )
    return columns, rows


def _collect_training_data(
    art_dir: Path,
    out_dir: Path,
) -> dict[str, Any] | None:
    training_dir = art_dir / "training"
    if not training_dir.is_dir():
        return None
    curve_png = training_dir / "dfcn_dqn_curve.png"
    csv_candidates = sorted(training_dir.glob("dfcn_dqn_seed*.csv"))
    csv_path = csv_candidates[0] if csv_candidates else None
    if not curve_png.is_file() and csv_path is None:
        return None

    train_rows: list[list[Any]] = []
    eval_rows: list[dict[str, Any]] = []
    if csv_path is not None and csv_path.is_file():
        _, records = _read_csv_records(csv_path)
        for rec in records:
            phase = str(rec.get("phase", "")).strip()
            if phase == "train":
                train_rows.append(
                    [
                        int(rec.get("episode") or 0),
                        round(float(rec.get("epsilon") or 0.0), 4),
                        int(rec.get("warm_k") or 0),
                        round(float(rec.get("episode_reward") or 0.0), 4),
                        int(rec.get("episode_steps") or 0),
                        round(float(rec.get("coverage_pct") or 0.0), 3),
                        round(float(rec.get("loss") or 0.0), 5),
                        int(rec.get("gradient_steps") or 0),
                    ]
                )
            elif phase == "eval":
                eval_rows.append(
                    {
                        "episode": int(rec.get("episode") or 0),
                        "episode_reward": round(float(rec.get("episode_reward") or 0.0), 4),
                        "episode_steps": int(rec.get("episode_steps") or 0),
                        "coverage_pct": round(float(rec.get("coverage_pct") or 0.0), 3),
                        "warm_reward_mean": round(float(rec.get("warm_reward_mean") or 0.0), 4),
                        "warm_reward_std": round(float(rec.get("warm_reward_std") or 0.0), 4),
                        "warm_coverage_pct_mean": round(float(rec.get("warm_coverage_pct_mean") or 0.0), 3),
                        "warm_coverage_pct_std": round(float(rec.get("warm_coverage_pct_std") or 0.0), 3),
                        "gradient_steps": int(rec.get("gradient_steps") or 0),
                    }
                )
    return {
        "curve_png": _rel_href(curve_png, out_dir) if curve_png.is_file() else None,
        "csv_path": _rel_href(csv_path, out_dir) if csv_path is not None else None,
        "train_rows": train_rows,
        "eval_rows": eval_rows,
    }


def _collect_previews_and_downloads(
    art_dir: Path,
    out_dir: Path,
    policies: tuple[str, ...],
) -> tuple[dict[str, dict[str, str | None]], list[dict[str, Any]]]:
    previews: dict[str, dict[str, str | None]] = {}
    downloads: list[dict[str, Any]] = []

    def _add_dl(label: str, path: Path, category: str) -> str | None:
        if not path.is_file():
            return None
        href = _rel_href(path, out_dir)
        downloads.append(
            {
                "label": label,
                "path": href,
                "category": category,
                "size_bytes": path.stat().st_size,
            }
        )
        return href

    for name, label in (
        ("results_summary.csv", "Cross-Policy Summary (32 cols)"),
        ("stats_comparison.csv", "Paired Statistical Tests (12 cols)"),
        ("results_per_layout.csv", "Per-Layout Warm-Start Results (144 rows)"),
        ("run_info.json", "Docker Run Metadata (run_info.json)"),
    ):
        _add_dl(label, art_dir / name, "Evaluation Tables & Metadata")

    training_dir = art_dir / "training"
    if training_dir.is_dir():
        _add_dl("Training Diagnostic Curve (PNG)", training_dir / "dfcn_dqn_curve.png", "Training Diagnostics")
        for csv_file in sorted(training_dir.glob("dfcn_dqn_seed*.csv")):
            _add_dl(f"Training Log ({csv_file.name})", csv_file, "Training Diagnostics")

    for policy in policies:
        p_dir = art_dir / policy
        png_href = _add_dl(f"{policy} — Diagnostic Sheet (PNG)", p_dir / "preview.png", "Policy Maps & GeoPackages")
        html_href = _add_dl(f"{policy} — Interactive Folium Map (HTML)", p_dir / "preview.html", "Policy Maps & GeoPackages")
        gpkg_href = _add_dl(f"{policy} — GIS Layers (GeoPackage)", p_dir / "preview.gpkg", "Policy Maps & GeoPackages")
        if png_href or html_href or gpkg_href:
            previews[policy] = {"png": png_href, "html": html_href, "gpkg": gpkg_href}

    return previews, downloads


def _collect_raw_physical_layers(
    config: EnvConfig,
    env: EVSitingEnv,
    grid: GridSpec,
) -> dict[str, tuple[np.ndarray, str, str]]:
    """Load true scale-ful physical units from data/raw when available, with safe fallbacks."""
    slug = config.study_area.slug
    allow_raw = (not config.paths.processed_dir.is_absolute()) or (
        config.paths.raw_dir.is_absolute()
    )

    raw_root: Path | None = None
    if allow_raw:
        candidate = Path(config.paths.raw_dir)
        if not candidate.is_dir() and not candidate.is_absolute():
            repo_raw = Path(__file__).resolve().parent.parent / candidate
            if repo_raw.is_dir():
                candidate = repo_raw
        if (candidate / slug).is_dir():
            raw_root = candidate

    pop_raw: np.ndarray | None = None
    poi_raw: np.ndarray | None = None
    road_raw: np.ndarray | None = None
    sub_dist_raw: np.ndarray | None = None
    substations_wgs84: list[list[float]] = []

    if raw_root is not None:
        raw_store = RawGeoStore(raw_root, slug)
        wp_path = raw_store.root_dir / "worldpop" / "population_counts_100m.tif"
        if wp_path.is_file():
            try:
                pop_raw = _population_counts(wp_path, grid)
            except (OSError, ValueError):
                pop_raw = None

        gpkg_path = raw_store.gpkg_path
        if gpkg_path.is_file():
            try:
                layer_names = _vector_layer_names(gpkg_path)
                if "overture_places" in layer_names:
                    places = _read_layer(raw_store, layer_names, "overture_places")
                    counts = np.zeros(grid.shape, dtype=np.float64)
                    for geom in places.geometry:
                        if geom is None or geom.is_empty or not geom.is_valid:
                            continue
                        pt = geom if geom.geom_type == "Point" else geom.representative_point()
                        cell = _point_cell(grid, pt.x, pt.y)
                        if cell is not None:
                            counts[cell] += 1.0
                    poi_raw = counts

                if "overture_segments" in layer_names:
                    cells, _ = _grid_cells(grid)
                    segs = _read_layer(raw_store, layer_names, "overture_segments")
                    road_m = np.zeros(grid.num_cells, dtype=np.float64)
                    sindex = cells.sindex
                    for geom in segs.geometry:
                        if geom is None or geom.is_empty or not geom.is_valid:
                            continue
                        for idx in sindex.query(geom, predicate="intersects"):
                            length = geom.intersection(cells.geometry.iloc[int(idx)]).length
                            if length > 0.0:
                                road_m[int(idx)] += length
                    road_raw = road_m.reshape(grid.shape)

                if "overture_infrastructure" in layer_names:
                    infra = _read_layer(raw_store, layer_names, "overture_infrastructure")
                    centers = grid.cell_centers_utm()
                    dists, _ = _substation_distances(
                        infra, centers, config.fusion.max_substation_dist_m
                    )
                    sub_dist_raw = dists.reshape(grid.shape)
                    # Extract substation/transformer WGS84 coordinates for map pins
                    class_col = (
                        "infrastructure_class"
                        if "infrastructure_class" in infra.columns
                        else "class"
                    )
                    if class_col in infra.columns:
                        classes = infra[class_col].astype("string").str.lower()
                        selected = infra.loc[classes.isin(["substation", "transformer"])]
                    else:
                        selected = infra.iloc[0:0]
                    if selected.empty and "subtype" in infra.columns:
                        selected = infra.loc[
                            infra["subtype"].astype("string").str.lower() == "power"
                        ]
                    sub_pts: list[list[float]] = []
                    for geom in selected.geometry:
                        if geom is None or geom.is_empty:
                            continue
                        pt = geom if geom.geom_type == "Point" else geom.centroid
                        lon, lat = transform_point(
                            pt.x, pt.y, src_epsg=UTM36N_EPSG, dst_epsg=WGS84_EPSG
                        )
                        sub_pts.append([round(lat, 6), round(lon, 6)])
                    substations_wgs84 = sub_pts
            except (OSError, ValueError):
                pass

    if sub_dist_raw is None:
        costs = _effective_costs(config)
        beta_t1 = costs["beta_grid_t1"]
        if beta_t1 > 1e-8:
            base_part = costs["base_cost_t1"] * (
                1.0 + config.fusion.alpha_site * env.layers["building_coverage_ratio"]
            )
            sub_dist_raw = np.maximum(
                (env.layers["capex_tier1"] - base_part) / beta_t1, 0.0
            )
        else:
            sub_dist_raw = (
                1.0 - env.layers["substation_proximity"]
            ) * config.fusion.max_substation_dist_m

    return {
        "pop_norm": (
            (pop_raw, "Population (Residents)", "residents")
            if pop_raw is not None
            else (env.layers["pop_norm"], "Population Density", "index [0-1]")
        ),
        "poi_attractiveness": (
            (poi_raw, "POI Count", "POIs")
            if poi_raw is not None
            else (env.layers["poi_attractiveness"], "POI Attractiveness", "index [0-1]")
        ),
        "road_corridor_density": (
            (road_raw, "Road Network Length", "m")
            if road_raw is not None
            else (env.layers["road_corridor_density"], "Road Corridor Density", "index [0-1]")
        ),
        "building_coverage_ratio": (
            env.layers["building_coverage_ratio"] * 100.0,
            "Building Footprint Coverage",
            "% area",
        ),
        "substation_proximity": (
            sub_dist_raw,
            "Distance to Power Substation",
            "m",
        ),
        "_substations_wgs84": substations_wgs84,
    }


def export_presentation_explorer(
    config_path: Path | str = Path("configs/env_config.yaml"),
    output_path: Path | str = Path("presentation_explorer.html"),
    device: str = "cpu",
    *,
    artifacts_dir: Path | str | None = None,
    run_info: dict[str, Any] | None = None,
) -> Path:
    """Export the self-contained satellite rollout & benchmark showcase HTML."""
    config = load_config(config_path)
    set_global_seed(config.seed)
    env = EVSitingEnv(config)
    grid = env.grid

    agent = VanillaDQNAgent(
        obs_shape=(12, grid.rows, grid.cols),
        action_dim=env.num_actions,
        device=device,
    )
    repo_weights = Path(__file__).resolve().parent.parent / "weights"
    ckpt = Path("weights") / "dfcn_dqn_best.pt"
    if not ckpt.is_file():
        ckpt = Path("weights") / "dfcn_dqn_final.pt"
    if not ckpt.is_file() and (repo_weights / "dfcn_dqn_best.pt").is_file():
        ckpt = repo_weights / "dfcn_dqn_best.pt"
    if not ckpt.is_file() and (repo_weights / "dfcn_dqn_final.pt").is_file():
        ckpt = repo_weights / "dfcn_dqn_final.pt"
    if ckpt.is_file():
        agent.load(ckpt, device=device)

    policies = (
        GreedyDQNPolicy(agent),
        RewardGreedyPolicy(),
        EfficiencyGreedyPolicy(),
        RandomValidPolicy(seed=config.seed),
    )

    centers = grid.cell_centers_utm().reshape(grid.rows, grid.cols, 2)
    utm_x = centers[:, :, 0]
    utm_y = centers[:, :, 1]
    phys = _collect_raw_physical_layers(config, env, grid)

    static_specs = [
        ("initial_demand_raw", "Initial Demand", "demand units", "identity", "raw_source",
         env.layers["initial_demand_raw"],
         np.clip(env.layers["initial_demand_raw"] / env.demand_norm_scale, 0.0, 1.0)),
        ("pop_norm", phys["pop_norm"][1], phys["pop_norm"][2], "minmax", "raw_source",
         phys["pop_norm"][0], env.layers["pop_norm"]),
        ("poi_attractiveness", phys["poi_attractiveness"][1], phys["poi_attractiveness"][2], "minmax", "raw_source",
         phys["poi_attractiveness"][0], env.layers["poi_attractiveness"]),
        ("road_corridor_density", phys["road_corridor_density"][1], phys["road_corridor_density"][2], "minmax", "raw_source",
         phys["road_corridor_density"][0], env.layers["road_corridor_density"]),
        ("building_coverage_ratio", phys["building_coverage_ratio"][1], phys["building_coverage_ratio"][2], "identity", "raw_source",
         phys["building_coverage_ratio"][0], env.layers["building_coverage_ratio"]),
        ("substation_proximity", phys["substation_proximity"][1], phys["substation_proximity"][2], "minmax", "raw_source",
         phys["substation_proximity"][0], env.layers["substation_proximity"]),
        ("capex_tier1", "Tier 1 (AC) CapEx", "EGP", "identity", "raw_source",
         env.layers["capex_tier1"],
         env.layers["capex_tier1"] / max(float(env.layers["capex_tier1"].max()), 1.0)),
        ("capex_tier2", "Tier 2 (DC) CapEx", "EGP", "identity", "raw_source",
         env.layers["capex_tier2"],
         env.layers["capex_tier2"] / max(float(env.layers["capex_tier2"].max()), 1.0)),
        ("coord_x", "UTM Easting (X)", "m", "minmax_signed", "inverse_transform",
         utm_x, env.layers["coord_x"]),
        ("coord_y", "UTM Northing (Y)", "m", "minmax_signed", "inverse_transform",
         utm_y, env.layers["coord_y"]),
        ("feasibility_mask", "Feasibility Mask", "bool", "identity", "identity",
         env.layers["feasibility_mask"], env.layers["feasibility_mask"]),
        ("existing_tier1_count", "Existing T1 (AC) Count", "stations", "identity", "identity",
         env.layers["existing_tier1_count"],
         np.clip(env.layers["existing_tier1_count"] / env.max_chargers_per_cell, 0.0, 1.0)),
        ("existing_tier2_count", "Existing T2 (DC) Count", "stations", "identity", "identity",
         env.layers["existing_tier2_count"],
         np.clip(env.layers["existing_tier2_count"] / env.max_chargers_per_cell, 0.0, 1.0)),
    ]

    static_layers: dict[str, Any] = {}
    channels_meta: list[dict[str, Any]] = []
    for key, label, unit, tf_type, rec_mode, raw_arr, norm_arr in static_specs:
        static_layers[key] = {
            "raw": _array_to_nested_list(raw_arr),
            "norm": _array_to_nested_list(norm_arr),
        }
        channels_meta.append(
            _channel_meta(key, label, "static", unit, tf_type, rec_mode, raw_arr, norm_arr)
        )

    dynamic_specs = [
        ("residual_demand", "Residual Demand", "demand units"),
        ("served_demand", "Cumulative Served Demand", "demand units"),
        ("tier1_count", "Total T1 (AC) Count", "stations"),
        ("tier2_count", "Total T2 (DC) Count", "stations"),
        ("feasibility_mask", "Updated Feasibility Mask", "bool"),
        ("policy_scores_t1", "Policy Score (Tier 1 AC)", "score"),
        ("policy_scores_t2", "Policy Score (Tier 2 DC)", "score"),
    ]
    for key, label, unit in dynamic_specs:
        channels_meta.append(
            {
                "key": key,
                "label": label,
                "group": "dynamic",
                "unit": unit,
                "transform_type": "dynamic",
                "recovery_mode": "raw_source",
                "clipped": False,
                "clip_cap": None,
                "raw_min": 0.0,
                "raw_max": 1.0,
                "norm_min": 0.0,
                "norm_max": 1.0,
            }
        )

    rollouts = {p.name: _record_policy_rollout(config, p, config.seed) for p in policies}

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    art_dir = _resolve_artifacts_dir(config, out, artifacts_dir)
    out_dir = out.resolve().parent

    summary_csv = art_dir / "results_summary.csv"
    if summary_csv.is_file():
        bench_cols, bench_rows = _read_csv_records(summary_csv)
        bench_source = "csv"
    else:
        bench_cols, bench_rows = _fallback_benchmark(rollouts, config, env)
        bench_source = "rollout_fallback"

    stats_csv = art_dir / "stats_comparison.csv"
    per_layout_csv = art_dir / "results_per_layout.csv"
    if stats_csv.is_file():
        stats_cols, stats_rows = _read_csv_records(stats_csv)
        _, per_layout_rows = (
            _read_csv_records(per_layout_csv) if per_layout_csv.is_file() else ([], [])
        )
        statistics_payload: dict[str, Any] = {
            "present": True,
            "columns": stats_cols,
            "rows": stats_rows,
            "per_layout": per_layout_rows,
        }
    else:
        statistics_payload = {
            "present": False,
            "columns": [],
            "rows": [],
            "per_layout": [],
        }

    resolved_run_info = run_info
    if resolved_run_info is None and (art_dir / "run_info.json").is_file():
        try:
            resolved_run_info = json.loads((art_dir / "run_info.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            resolved_run_info = None

    previews, downloads = _collect_previews_and_downloads(
        art_dir, out_dir, tuple(p.name for p in policies)
    )
    training_payload = _collect_training_data(art_dir, out_dir)

    t1_cfg = config.tiers.tier_1_ac
    t2_cfg = config.tiers.tier_2_dc
    payload = {
        "study_area": {
            "slug": config.study_area.slug,
            "crs_epsg": UTM36N_EPSG,
            "bbox": list(config.study_area.bbox),
            "rows": int(grid.rows),
            "cols": int(grid.cols),
            "num_cells": int(grid.num_cells),
            "max_chargers_per_cell": int(config.max_chargers_per_cell),
            "max_steps": int(config.max_steps),
            "initial_budget": float(env.initial_budget),
            "initial_total_demand": float(np.sum(env.initial_demand_raw, dtype=np.float64)),
            "demand_norm_scale": float(env.demand_norm_scale),
            "reward_weights": {
                "demand_coverage": float(config.w_demand),
                "capex_penalty": float(config.w_capex),
                "overlap_penalty": float(config.w_overlap),
            },
            "tiers": {
                "tier_1": {
                    "name": t1_cfg.name,
                    "power_kw": float(t1_cfg.power_kw),
                    "catchment_radius_m": float(t1_cfg.catchment_radius_m),
                    "hardware_capex": float(t1_cfg.hardware_capex),
                    "site_prep_capex": float(t1_cfg.site_prep_capex),
                    "grid_upgrade_capex": float(t1_cfg.grid_upgrade_capex),
                    "eta": float(config.fusion.eta_t1),
                    "lambda_m": float(config.fusion.lambda_t1_m),
                },
                "tier_2": {
                    "name": t2_cfg.name,
                    "power_kw": float(t2_cfg.power_kw),
                    "catchment_radius_m": float(t2_cfg.catchment_radius_m),
                    "hardware_capex": float(t2_cfg.hardware_capex),
                    "site_prep_capex": float(t2_cfg.site_prep_capex),
                    "grid_upgrade_capex": float(t2_cfg.grid_upgrade_capex),
                    "eta": float(config.fusion.eta_t2),
                    "lambda_m": float(config.fusion.lambda_t2_m),
                },
            },
            "lambda_t1_m": float(config.fusion.lambda_t1_m),
            "lambda_t2_m": float(config.fusion.lambda_t2_m),
            "checkpoint_used": ckpt.name if ckpt.is_file() else "untrained",
            "buildable_cells": int(np.sum(env.feasibility_mask)),
            "existing_t1_total": int(np.sum(env.layers["existing_tier1_count"])),
            "existing_t2_total": int(np.sum(env.layers["existing_tier2_count"])),
        },
        "run_info": resolved_run_info,
        "grid": _build_grid_geometry(grid),
        "substations": phys.get("_substations_wgs84", []),
        "channels": channels_meta,
        "static_layers": static_layers,
        "rollouts": rollouts,
        "benchmark": {
            "source": bench_source,
            "std_convention": "population (ddof=0, N=36)",
            "columns": bench_cols,
            "rows": bench_rows,
        },
        "statistics": statistics_payload,
        "previews": previews,
        "downloads": downloads,
        "training": training_payload,
    }

    html = _render_html(payload)
    out.write_text(html, encoding="utf-8")
    return out


def _render_html(payload: dict[str, Any]) -> str:
    return render_showcase_html(payload)
