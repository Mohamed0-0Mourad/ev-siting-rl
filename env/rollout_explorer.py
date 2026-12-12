"""Self-contained satellite rollout HTML explorer exporter for ev-siting-rl."""

from __future__ import annotations

import json
import math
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
from models.dqn_agent import VanillaDQNAgent
from utils.crs import UTM36N_EPSG, WGS84_EPSG, transform_point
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


def export_presentation_explorer(
    config_path: Path | str = Path("configs/env_config.yaml"),
    output_path: Path | str = Path("presentation_explorer.html"),
    device: str = "cpu",
) -> Path:
    """Export the self-contained satellite rollout HTML explorer."""
    config = load_config(config_path)
    set_global_seed(config.seed)
    env = EVSitingEnv(config)
    grid = env.grid

    agent = VanillaDQNAgent(
        obs_shape=(12, grid.rows, grid.cols),
        action_dim=env.num_actions,
        device=device,
    )
    ckpt = Path("weights") / "dfcn_dqn_best.pt"
    if not ckpt.is_file():
        ckpt = Path("weights") / "dfcn_dqn_final.pt"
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

    static_specs = [
        ("initial_demand_raw", "Initial Demand", "demand units", "identity", "raw_source",
         env.layers["initial_demand_raw"],
         np.clip(env.layers["initial_demand_raw"] / env.demand_norm_scale, 0.0, 1.0)),
        ("pop_norm", "Population Density", "index [0-1]", "minmax", "raw_source",
         env.layers["pop_norm"], env.layers["pop_norm"]),
        ("poi_attractiveness", "POI Attractiveness", "index [0-1]", "minmax", "raw_source",
         env.layers["poi_attractiveness"], env.layers["poi_attractiveness"]),
        ("road_corridor_density", "Road Corridor Density", "index [0-1]", "minmax", "raw_source",
         env.layers["road_corridor_density"], env.layers["road_corridor_density"]),
        ("building_coverage_ratio", "Building Coverage Ratio", "ratio [0-1]", "identity", "raw_source",
         env.layers["building_coverage_ratio"], env.layers["building_coverage_ratio"]),
        ("substation_proximity", "Substation Proximity", "index [0-1]", "minmax", "raw_source",
         env.layers["substation_proximity"], env.layers["substation_proximity"]),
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

    payload = {
        "study_area": {
            "slug": config.study_area.slug,
            "crs_epsg": UTM36N_EPSG,
            "initial_budget": float(env.initial_budget),
            "initial_total_demand": float(np.sum(env.initial_demand_raw, dtype=np.float64)),
            "lambda_t1_m": float(config.fusion.lambda_t1_m),
            "lambda_t2_m": float(config.fusion.lambda_t2_m),
        },
        "grid": _build_grid_geometry(grid),
        "channels": channels_meta,
        "static_layers": static_layers,
        "rollouts": rollouts,
    }

    html = _render_html(payload)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def _render_html(payload: dict[str, Any]) -> str:
    data_json = json.dumps(payload, separators=(",", ":"))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>West Cairo EV Siting — Rollout Explorer</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
:root{{--bg:#0f172a;--panel:#1e293b;--border:#334155;--text:#f8fafc;--muted:#94a3b8;--accent:#38bdf8;--t1:#22c55e;--t2:#f97316;}}
*{{box-sizing:border-box;margin:0;padding:0;font-family:system-ui,-apple-system,sans-serif;}}
body{{background:var(--bg);color:var(--text);display:flex;height:100vh;overflow:hidden;}}
#sidebar{{width:350px;background:var(--panel);border-right:1px solid var(--border);display:flex;flex-direction:column;overflow-y:auto;padding:12px;gap:10px;}}
#main{{flex:1;display:flex;flex-direction:column;position:relative;}}
#maps{{flex:1;display:flex;gap:2px;background:var(--border);}}
.map-pane{{flex:1;position:relative;background:#0b1120;}}
.map-div{{width:100%;height:100%;}}
#timeline{{background:var(--panel);border-top:1px solid var(--border);padding:10px 16px;display:flex;flex-direction:column;gap:8px;}}
.card{{background:#0f172a;border:1px solid var(--border);border-radius:8px;padding:10px;}}
.card h3{{font-size:12px;text-transform:uppercase;color:var(--muted);margin-bottom:6px;letter-spacing:.04em;}}
.tabs{{display:flex;gap:4px;flex-wrap:wrap;}}
.tab{{padding:5px 8px;border-radius:6px;border:1px solid var(--border);background:#1e293b;color:var(--text);cursor:pointer;font-size:12px;}}
.tab.active{{background:var(--accent);color:#0f172a;font-weight:600;border-color:var(--accent);}}
.row{{display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:12px;margin:4px 0;}}
select,input[type=range]{{background:#1e293b;color:var(--text);border:1px solid var(--border);border-radius:4px;padding:3px 6px;font-size:12px;}}
.kpis{{display:grid;grid-template-columns:1fr 1fr;gap:6px;}}
.kpi{{background:#1e293b;padding:6px 8px;border-radius:6px;}}
.kpi .val{{font-size:14px;font-weight:700;color:var(--accent);}}
.kpi .lbl{{font-size:10px;color:var(--muted);}}
#tooltip{{position:fixed;pointer-events:none;background:rgba(15,23,42,.95);border:1px solid var(--accent);border-radius:6px;padding:8px 10px;font-size:11px;z-index:9999;display:none;max-width:280px;line-height:1.4;}}
.colorbar{{height:10px;border-radius:4px;background:linear-gradient(90deg,#313695,#4575b4,#abd9e9,#fee090,#f46d43,#a50026);margin:4px 0;}}
svg.spark{{width:100%;height:48px;background:#1e293b;border-radius:4px;}}
</style>
</head>
<body>
<div id="sidebar">
  <div class="card">
    <h3>Policy &amp; Comparison</h3>
    <div class="tabs" id="policy-tabs"></div>
    <div class="row" style="margin-top:8px;">
      <label><input type="checkbox" id="compare-toggle"/> Side-by-Side Compare</label>
      <select id="compare-select" disabled></select>
    </div>
  </div>
  <div class="card">
    <h3>Layer &amp; Value Scale</h3>
    <div class="row">
      <span>Channel</span>
      <select id="layer-select"></select>
    </div>
    <div class="row">
      <span>Scale</span>
      <select id="scale-select">
        <option value="raw">Physical (De-normalized)</option>
        <option value="norm">Normalized [0, 1]</option>
      </select>
    </div>
    <div class="row">
      <label><input type="checkbox" id="stretch-toggle" checked/> 2%–98% Percentile Stretch</label>
    </div>
    <div class="row">
      <span>Opacity</span>
      <input type="range" id="opacity-slider" min="0" max="1" step="0.05" value="0.65"/>
    </div>
    <div class="colorbar"></div>
    <div class="row"><span id="cb-min">0</span><span id="cb-unit"></span><span id="cb-max">1</span></div>
  </div>
  <div class="card">
    <h3>Step KPIs (t = <span id="kpi-t">0</span>)</h3>
    <div class="kpis" id="kpi-grid"></div>
  </div>
  <div class="card">
    <h3>Reward &amp; Coverage Trajectory</h3>
    <svg class="spark" id="spark-reward"></svg>
    <svg class="spark" id="spark-cov" style="margin-top:4px;"></svg>
  </div>
</div>
<div id="main">
  <div id="maps">
    <div class="map-pane"><div id="map-left" class="map-div"></div></div>
    <div class="map-pane" id="pane-right" style="display:none;"><div id="map-right" class="map-div"></div></div>
  </div>
  <div id="timeline">
    <div class="row">
      <button class="tab" id="play-btn">Play</button>
      <select id="speed-select"><option value="1000">0.5x</option><option value="500" selected>1x</option><option value="250">2x</option></select>
      <input type="range" id="t-slider" min="0" max="0" value="0" style="flex:1;"/>
      <span id="t-label">t = 0 / 0</span>
    </div>
  </div>
</div>
<div id="tooltip"></div>
<script>
const DATA = {data_json};
const POLICIES = Object.keys(DATA.rollouts);
let state = {{
  policy: POLICIES[0],
  compare: false,
  comparePolicy: POLICIES[1] || POLICIES[0],
  layer: "residual_demand",
  scale: "raw",
  stretch: true,
  opacity: 0.65,
  t: 0,
  playing: false,
  timer: null
}};

function viridisColor(v) {{
  const stops = [[49,54,149],[69,117,180],[171,217,233],[254,224,144],[244,109,67],[165,0,38]];
  const x = Math.max(0, Math.min(1, v)) * (stops.length - 1);
  const i = Math.floor(x), f = x - i;
  const a = stops[i], b = stops[Math.min(i + 1, stops.length - 1)];
  return `rgb(${{Math.round(a[0]+(b[0]-a[0])*f)}},${{Math.round(a[1]+(b[1]-a[1])*f)}},${{Math.round(a[2]+(b[2]-a[2])*f)}})`;
}}

function initMap(divId) {{
  const map = L.map(divId, {{preferCanvas:true}}).fitBounds(DATA.grid.bounds_wgs84);
  const tiles = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}", {{
    attribution:"Esri WorldImagery", maxZoom:18
  }});
  tiles.on("tileerror", () => {{ document.getElementById(divId).style.background = "#0b1120"; }});
  tiles.addTo(map);
  const gridLayer = L.layerGroup().addTo(map);
  const markerLayer = L.layerGroup().addTo(map);
  return {{map, gridLayer, markerLayer}};
}}

const leftMap = initMap("map-left");
const rightMap = initMap("map-right");
leftMap.map.on("moveend", () => {{ if (state.compare) rightMap.map.setView(leftMap.map.getCenter(), leftMap.map.getZoom(), {{animate:false}}); }});

function getGridValues(policyName, t, layerKey, scale) {{
  const meta = DATA.channels.find(c => c.key === layerKey);
  if (meta.group === "static") return DATA.static_layers[layerKey][scale];
  const step = DATA.rollouts[policyName].steps[Math.min(t, DATA.rollouts[policyName].steps.length - 1)];
  return step.grids[layerKey][scale];
}}

function renderPane(pane, policyName) {{
  pane.gridLayer.clearLayers();
  pane.markerLayer.clearLayers();
  const vals = getGridValues(policyName, state.t, state.layer, state.scale);
  const flat = vals.flat().filter(v => v !== null && !Number.isNaN(v)).sort((a,b) => a-b);
  let vmin = flat.length ? flat[0] : 0, vmax = flat.length ? flat[flat.length-1] : 1;
  if (state.stretch && flat.length > 10) {{
    vmin = flat[Math.floor(flat.length * 0.02)];
    vmax = flat[Math.floor(flat.length * 0.98)];
  }}
  if (vmax <= vmin) vmax = vmin + 1e-6;
  document.getElementById("cb-min").textContent = vmin.toFixed(2);
  document.getElementById("cb-max").textContent = vmax.toFixed(2);
  const meta = DATA.channels.find(c => c.key === state.layer);
  document.getElementById("cb-unit").textContent = state.scale === "raw" ? meta.unit : "norm [0,1]";

  DATA.grid.cells.forEach(cell => {{
    const v = vals[cell.r][cell.c];
    const color = v === null ? "rgba(0,0,0,0)" : viridisColor((v - vmin) / (vmax - vmin));
    const poly = L.polygon(cell.poly, {{
      color: "rgba(255,255,255,0.08)", weight: 0.5,
      fillColor: color, fillOpacity: v === null ? 0 : state.opacity
    }});
    poly.on("mousemove", (e) => showTooltip(e, cell, policyName));
    poly.on("mouseout", () => {{ document.getElementById("tooltip").style.display = "none"; }});
    poly.addTo(pane.gridLayer);
  }});

  const rollout = DATA.rollouts[policyName];
  const maxT = Math.min(state.t, rollout.steps.length - 1);
  for (let i = 1; i <= maxT; i++) {{
    const act = rollout.steps[i].action;
    if (!act) continue;
    const cell = DATA.grid.cells[act.row * DATA.grid.cols + act.col];
    const col = act.tier === 1 ? "#22c55e" : "#f97316";
    const rad = act.tier === 1 ? DATA.study_area.lambda_t1_m : DATA.study_area.lambda_t2_m;
    L.circle([cell.lat, cell.lon], {{radius: rad, color: col, weight: 1, fillOpacity: 0.05}}).addTo(pane.markerLayer);
    L.circleMarker([cell.lat, cell.lon], {{radius: 5, color: "#fff", weight: 1.5, fillColor: col, fillOpacity: 1}}).addTo(pane.markerLayer);
  }}
}}

function showTooltip(e, cell, policyName) {{
  const tip = document.getElementById("tooltip");
  const rawV = getGridValues(policyName, state.t, state.layer, "raw")[cell.r][cell.c];
  const normV = getGridValues(policyName, state.t, state.layer, "norm")[cell.r][cell.c];
  const meta = DATA.channels.find(c => c.key === state.layer);
  const step = DATA.rollouts[policyName].steps[Math.min(state.t, DATA.rollouts[policyName].steps.length - 1)];
  const q1 = step.grids.policy_scores_t1.raw[cell.r][cell.c];
  const q2 = step.grids.policy_scores_t2.raw[cell.r][cell.c];
  tip.innerHTML = `<b>Cell (${{cell.r}}, ${{cell.c}})</b><br/>WGS84: ${{cell.lat}}, ${{cell.lon}}<br/>UTM 36N: ${{cell.utm_x}}m, ${{cell.utm_y}}m<br/>Physical: <b>${{rawV ?? "N/A"}}</b> ${{meta.unit}}<br/>Normalized: <b>${{normV ?? "N/A"}}</b><br/>T1 Score: ${{q1 ?? "invalid"}} | T2 Score: ${{q2 ?? "invalid"}}`;
  tip.style.left = (e.originalEvent.clientX + 12) + "px";
  tip.style.top = (e.originalEvent.clientY + 12) + "px";
  tip.style.display = "block";
}}

function renderSpark(svgId, values, color) {{
  const svg = document.getElementById(svgId);
  const w = 300, h = 48;
  const min = Math.min(...values), max = Math.max(...values, min + 1e-6);
  const pts = values.map((v, i) => `${{(i / Math.max(values.length - 1, 1)) * w}},${{h - ((v - min) / (max - min)) * (h - 6) - 3}}`).join(" ");
  svg.innerHTML = `<polyline fill="none" stroke="${{color}}" stroke-width="2" points="${{pts}}"/>`;
}}

function renderAll() {{
  const rollout = DATA.rollouts[state.policy];
  const maxT = rollout.total_steps;
  const slider = document.getElementById("t-slider");
  slider.max = maxT;
  if (state.t > maxT) state.t = maxT;
  slider.value = state.t;
  document.getElementById("t-label").textContent = `t = ${{state.t}} / ${{maxT}}`;
  document.getElementById("kpi-t").textContent = state.t;

  const s = rollout.steps[state.t];
  document.getElementById("kpi-grid").innerHTML = `
    <div class="kpi"><div class="val">${{s.coverage_pct}}%</div><div class="lbl">Coverage</div></div>
    <div class="kpi"><div class="val">${{s.cumulative_reward.toFixed(2)}}</div><div class="lbl">Cum. Reward</div></div>
    <div class="kpi"><div class="val">${{(s.remaining_budget/1000).toFixed(1)}}k</div><div class="lbl">Rem. Budget</div></div>
    <div class="kpi"><div class="val">${{s.cumulative_overlap.toFixed(2)}}</div><div class="lbl">Cum. Overlap</div></div>
  `;
  renderSpark("spark-reward", rollout.steps.map(x => x.cumulative_reward), "#38bdf8");
  renderSpark("spark-cov", rollout.steps.map(x => x.coverage_pct), "#22c55e");
  renderPane(leftMap, state.policy);
  if (state.compare) renderPane(rightMap, state.comparePolicy);
}}

function setupUI() {{
  const tabs = document.getElementById("policy-tabs");
  const cmpSel = document.getElementById("compare-select");
  POLICIES.forEach(p => {{
    const b = document.createElement("button");
    b.className = "tab" + (p === state.policy ? " active" : "");
    b.textContent = p;
    b.onclick = () => {{ state.policy = p; document.querySelectorAll("#policy-tabs .tab").forEach(x => x.classList.remove("active")); b.classList.add("active"); renderAll(); }};
    tabs.appendChild(b);
    const opt = document.createElement("option");
    opt.value = p; opt.textContent = p;
    cmpSel.appendChild(opt);
  }});
  cmpSel.value = state.comparePolicy;
  cmpSel.onchange = () => {{ state.comparePolicy = cmpSel.value; renderAll(); }};
  document.getElementById("compare-toggle").onchange = (e) => {{
    state.compare = e.target.checked;
    cmpSel.disabled = !state.compare;
    document.getElementById("pane-right").style.display = state.compare ? "block" : "none";
    setTimeout(() => {{ leftMap.map.invalidateSize(); rightMap.map.invalidateSize(); renderAll(); }}, 50);
  }};

  const lSel = document.getElementById("layer-select");
  DATA.channels.forEach(c => {{
    const opt = document.createElement("option");
    opt.value = c.key; opt.textContent = `[${{c.group}}] ${{c.label}}`;
    lSel.appendChild(opt);
  }});
  lSel.value = state.layer;
  lSel.onchange = () => {{ state.layer = lSel.value; renderAll(); }};
  document.getElementById("scale-select").onchange = (e) => {{ state.scale = e.target.value; renderAll(); }};
  document.getElementById("stretch-toggle").onchange = (e) => {{ state.stretch = e.target.checked; renderAll(); }};
  document.getElementById("opacity-slider").oninput = (e) => {{ state.opacity = parseFloat(e.target.value); renderAll(); }};
  document.getElementById("t-slider").oninput = (e) => {{ state.t = parseInt(e.target.value, 10); renderAll(); }};
  document.getElementById("play-btn").onclick = () => {{
    state.playing = !state.playing;
    document.getElementById("play-btn").textContent = state.playing ? "Pause" : "Play";
    if (state.playing) {{
      const ms = parseInt(document.getElementById("speed-select").value, 10);
      state.timer = setInterval(() => {{
        const maxT = DATA.rollouts[state.policy].total_steps;
        state.t = state.t >= maxT ? 0 : state.t + 1;
        renderAll();
      }}, ms);
    }} else {{
      clearInterval(state.timer);
    }}
  }};
}}

setupUI();
renderAll();
</script>
</body>
</html>"""
