"""Offline tests for the EV siting MDP, baseline policies, and previews."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point
from gymnasium.utils.env_checker import check_env

from core.config import load_config
from env.baselines import (
    EfficiencyGreedyPolicy,
    RandomValidPolicy,
    RewardGreedyPolicy,
    run_episode,
)
from env.ev_env import ARRAY_NAMES, EVSitingEnv
from env.preview import (
    SUMMARY_COLUMNS,
    export_rollout_preview,
    write_results_summary_csv,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "env_config.yaml"


def _synthetic_layers(*, hotspot: bool = False) -> dict[str, np.ndarray]:
    layers = {
        name: np.zeros((25, 25), dtype=np.float32) for name in ARRAY_NAMES
    }
    layers["feasibility_mask"].fill(1.0)
    layers["capex_tier1"].fill(20_000.0)
    layers["capex_tier2"].fill(40_000.0)
    layers["initial_demand_raw"].fill(0.0 if hotspot else 1.0)
    if hotspot:
        layers["initial_demand_raw"][12, 12] = 100.0
    layers["coord_x"][:] = np.broadcast_to(
        np.linspace(-1.0, 1.0, 25, dtype=np.float32), (25, 25)
    )
    layers["coord_y"][:] = np.broadcast_to(
        np.linspace(-1.0, 1.0, 25, dtype=np.float32)[:, None], (25, 25)
    )
    return layers


def _env(*, hotspot: bool = False, max_steps: int = 5) -> EVSitingEnv:
    config = load_config(CONFIG_PATH).model_copy(update={"max_steps": max_steps})
    return EVSitingEnv(config, layers=_synthetic_layers(hotspot=hotspot))


def test_env_checker_observation_and_masks() -> None:
    env = _env()
    observation, info = env.reset(seed=17)
    assert observation.shape == (12, 25, 25)
    assert observation.dtype == np.float32
    assert observation.min() >= -1.0
    assert observation.max() <= 1.0
    assert env.observation_space.contains(observation)
    assert info["action_mask"].shape == (1250,)
    assert info["action_mask"].dtype == np.bool_
    check_env(env.unwrapped, skip_render_check=True)


def test_masked_action_raises_and_valid_step_reduces_demand() -> None:
    layers = _synthetic_layers()
    layers["feasibility_mask"][0, 0] = 0.0
    layers["capex_tier1"][0, 1] = 3_000_000.0
    env = EVSitingEnv(load_config(CONFIG_PATH), layers=layers)
    observation, _ = env.reset(seed=0)
    assert not env.action_masks()[0]
    assert not env.action_masks()[1]
    with pytest.raises(ValueError, match="invalid"):
        env.step(0)

    action = 12 * 25 + 12
    before = env.current_demand.copy()
    expected_marginal, capex, overlap = env.evaluate_action_metrics(action)
    next_observation, reward, terminated, truncated, info = env.step(action)
    kernel = env.capture_kernels[0][:, action].reshape(25, 25)
    assert np.allclose(env.current_demand, before * (1.0 - kernel))
    assert info["marginal_demand"] == pytest.approx(expected_marginal)
    assert info["capex"] == pytest.approx(capex)
    assert info["overlap_penalty"] == pytest.approx(overlap)
    assert not terminated
    assert not truncated
    assert next_observation.shape == (12, 25, 25)
    assert reward == pytest.approx(
        env.config.w_demand * expected_marginal / env.demand_norm_scale
        - env.config.w_capex * capex / env.initial_budget
    )


def test_budget_override_and_episode_overlap_metric() -> None:
    env = EVSitingEnv(
        load_config(CONFIG_PATH),
        layers=_synthetic_layers(hotspot=True),
        initial_budget=20_000.0,
    )
    observation, _ = env.reset(seed=1)
    assert env.initial_budget == 20_000.0
    assert np.all(observation[11] == 1.0)

    first_action = 12 * 25 + 12
    env.step(first_action)
    candidate_action = 12 * 25 + 13
    _, _, overlap = env.evaluate_action_metrics(candidate_action)
    kernel = env.capture_kernels[0][:, candidate_action]
    served = env.initial_demand_raw.ravel() - env.current_demand.ravel()
    expected = float(served @ kernel / env.demand_norm_scale)
    assert overlap == pytest.approx(expected)
    assert overlap > 0.0


def test_episode_rollouts_are_deterministic_for_seed() -> None:
    policy = RandomValidPolicy(seed=123)
    first = run_episode(_env(), policy, seed=123)
    second = run_episode(_env(), policy, seed=123)
    assert [step["action"] for step in first.trajectory] == [
        step["action"] for step in second.trajectory
    ]
    assert first.total_reward == pytest.approx(second.total_reward)
    assert np.array_equal(first.residual_demand, second.residual_demand)


@pytest.mark.parametrize(
    "policy",
    [RewardGreedyPolicy(), EfficiencyGreedyPolicy()],
    ids=["reward-greedy", "efficiency-greedy"],
)
def test_greedy_policies_outperform_random_on_hotspot(policy: object) -> None:
    greedy = run_episode(_env(hotspot=True, max_steps=5), policy, seed=23)
    random_result = run_episode(
        _env(hotspot=True, max_steps=5), RandomValidPolicy(seed=23), seed=23
    )
    assert greedy.total_captured_demand > random_result.total_captured_demand


def test_export_rollout_preview_writes_three_formats(tmp_path: Path) -> None:
    layers = _synthetic_layers(hotspot=True)
    layers["existing_tier1_count"][0, 0] = 2.0
    layers["existing_tier2_count"][1, 1] = 1.0
    config = load_config(CONFIG_PATH).model_copy(update={"max_steps": 3})
    env = EVSitingEnv(config, layers=layers)
    result = run_episode(env, RewardGreedyPolicy(), seed=2)
    paths = export_rollout_preview(result, env.grid, None, tmp_path)
    assert set(paths) == {"gpkg", "html", "png"}
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths.values())
    summary_path = write_results_summary_csv(
        [result], tmp_path / "results_summary.csv"
    )
    assert summary_path.is_file()
    assert not (tmp_path / "results_summary.json").exists()
    with summary_path.open(encoding="utf-8", newline="") as stream:
        import csv

        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames or ()) == SUMMARY_COLUMNS
        summary_row = next(reader)
    assert summary_row["policy"] == "reward_greedy"
    assert summary_row["seed"] == "2"
    gpkg_layers = set(gpd.list_layers(paths["gpkg"])["name"])
    assert gpkg_layers == {"placed_stations", "existing_stations", "grid_cells"}
    stations = gpd.read_file(paths["gpkg"], layer="placed_stations")
    existing = gpd.read_file(paths["gpkg"], layer="existing_stations")
    cells = gpd.read_file(paths["gpkg"], layer="grid_cells")
    assert stations.crs.to_epsg() == 32636
    assert existing.crs.to_epsg() == 32636
    assert cells.crs.to_epsg() == 32636
    assert {"step", "tier", "tier_label", "marginal_demand"} <= set(stations.columns)
    assert {
        "row",
        "col",
        "existing_t1",
        "existing_t2",
        "total_existing",
    } <= set(existing.columns)
    assert len(existing) == 2
    assert existing.loc[existing["row"] == 0, "existing_t1"].iloc[0] == 2.0
    assert {"initial_demand", "residual_demand", "placed_t1", "placed_t2"} <= set(
        cells.columns
    )
    html = paths["html"].read_text(encoding="utf-8")
    assert "Initial Demand" in html
    assert "Residual Demand" in html
    assert "ev-dashboard" in html
    assert "Stations (Total / T1 / T2)" in html
    assert "Served Demand &amp; Coverage" in html
    assert "Budget Spent / Remaining" in html
    assert "Step-by-step placements" in html
    assert "Catchment Radii" in html
    assert "Overlap penalty" in html


def test_html_preview_includes_existing_stations_and_substations(
    tmp_path: Path,
) -> None:
    layers = _synthetic_layers(hotspot=True)
    layers["existing_tier1_count"][0, 0] = 2.0
    layers["existing_tier2_count"][0, 1] = 1.0
    env = EVSitingEnv(
        load_config(CONFIG_PATH).model_copy(update={"max_steps": 1}),
        layers=layers,
    )
    result = run_episode(env, RewardGreedyPolicy(), seed=2)
    raw_gpkg = tmp_path / "environment.gpkg"
    x, y = env.grid.cell_center_utm(0, 0)
    gpd.GeoDataFrame(
        {"charger_tier": [1]},
        geometry=[Point(x, y)],
        crs="EPSG:32636",
    ).to_file(raw_gpkg, layer="openchargemap_stations", driver="GPKG")
    gpd.GeoDataFrame(
        {"basic_category": ["ev_charging_station"]},
        geometry=[Point(x, y)],
        crs="EPSG:32636",
    ).to_file(raw_gpkg, layer="overture_places", driver="GPKG", mode="a")
    gpd.GeoDataFrame(
        {"class": ["substation"], "subtype": ["power"]},
        geometry=[Point(x, y)],
        crs="EPSG:32636",
    ).to_file(raw_gpkg, layer="overture_infrastructure", driver="GPKG", mode="a")

    paths = export_rollout_preview(result, env.grid, raw_gpkg, tmp_path / "preview")
    html = paths["html"].read_text(encoding="utf-8")
    assert "Existing Stations" in html
    assert "Existing Tier 1: 2" in html
    assert "Existing Tier 2: 1" in html
    assert "Power substation" in html
