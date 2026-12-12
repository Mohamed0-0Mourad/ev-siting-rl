"""Core setup verification tests for config, UTM 36N grid, tensor I/O, seeding, and stubs."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from core.config import load_config
from core.geo import BoundingBox, GridSpec
from env.ev_env import ARRAY_NAMES, EVSitingEnv
from models.base import BaseSitingAgent
from sources.base import DataSource
from utils.crs import UTM36N_EPSG, WGS84_EPSG, transform_point
from utils.io import TensorStore
from utils.seed import set_global_seed

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "env_config.yaml"


def test_load_env_config() -> None:
    cfg = load_config(CONFIG_PATH)
    assert cfg.study_area.bbox == (30.9125, 29.9491, 31.0233, 30.0490)
    assert cfg.study_area.target_crs_epsg == UTM36N_EPSG
    assert cfg.grid.rows == 25
    assert cfg.grid.cols == 25
    assert cfg.tiers.tier_1_ac.power_kw == pytest.approx(22.0)
    assert cfg.tiers.tier_2_dc.power_kw == pytest.approx(150.0)
    assert cfg.capex.total_budget > 0.0
    assert cfg.initial_budget == cfg.capex.total_budget
    assert cfg.max_chargers_per_cell == 4
    assert cfg.max_steps == 50
    assert cfg.w_demand == cfg.reward_weights.demand_coverage
    assert cfg.training.epsilon_start == 1.0
    assert cfg.training.epsilon_end == 0.05
    assert cfg.training.epsilon_decay_episodes == 550
    assert len(cfg.training.validation_seeds) == 6
    assert cfg.training.plot_eval_stride == 50
    assert cfg.training.plot_eval_ema_span == 4


def test_utm36n_grid_625_cells_and_transforms() -> None:
    cfg = load_config(CONFIG_PATH)
    grid = GridSpec.from_config(cfg)

    assert grid.shape == (25, 25)
    assert grid.num_cells == 625
    assert grid.crs_epsg == UTM36N_EPSG
    assert grid.dx > 0.0
    assert grid.dy > 0.0
    assert grid.bbox.area_km2 > 50.0

    # Round-trip center of cell (12, 12) UTM -> WGS84 -> UTM -> cell
    cx_utm, cy_utm = grid.cell_center_utm(12, 12)
    lon, lat = grid.cell_center_wgs84(12, 12)
    rt_x, rt_y = transform_point(lon, lat, src_epsg=WGS84_EPSG, dst_epsg=UTM36N_EPSG)
    assert rt_x == pytest.approx(cx_utm, abs=1e-4)
    assert rt_y == pytest.approx(cy_utm, abs=1e-4)
    assert grid.to_cell(rt_x, rt_y) == (12, 12)

    # Pairwise distance matrix checks
    dist = grid.pairwise_distance_matrix()
    assert dist.shape == (625, 625)
    assert np.allclose(np.diag(dist), 0.0)
    assert np.allclose(dist, dist.T)


def test_tensor_store_roundtrip(tmp_path: Path) -> None:
    store = TensorStore(tmp_path)
    arr = np.arange(625, dtype=np.float32).reshape(25, 25)
    entry = store.save_layer("demand_proxy", arr)

    assert entry.shape == (25, 25)
    assert entry.dtype == "float32"
    assert entry.crs_epsg == UTM36N_EPSG
    assert "demand_proxy" in store.list_layers()

    loaded = store.load_layer("demand_proxy", verify_checksum=True)
    assert np.array_equal(arr, loaded)


def test_deterministic_seeding() -> None:
    set_global_seed(12345)
    py_a = [random.random() for _ in range(5)]
    np_a = np.random.rand(5)
    th_a = torch.rand(5)

    set_global_seed(12345)
    py_b = [random.random() for _ in range(5)]
    np_b = np.random.rand(5)
    th_b = torch.rand(5)

    assert py_a == py_b
    assert np.array_equal(np_a, np_b)
    assert torch.equal(th_a, th_b)


def test_abstract_interfaces_and_env_skeleton() -> None:
    for method in ("ingest", "acquire", "validate_raw", "normalize", "persist_raw", "write_manifest"):
        assert hasattr(DataSource, method)
    assert hasattr(BaseSitingAgent, "select_action")

    cfg = load_config(CONFIG_PATH)
    layers = {
        name: np.zeros((25, 25), dtype=np.float32)
        for name in ARRAY_NAMES
    }
    layers["feasibility_mask"].fill(1.0)
    layers["capex_tier1"].fill(20_000.0)
    layers["capex_tier2"].fill(80_000.0)
    layers["initial_demand_raw"].fill(1.0)
    env = EVSitingEnv(cfg, layers=layers)
    assert env.action_space.n == 1250
    obs, info = env.reset(seed=cfg.seed)
    assert obs.shape == (12, 25, 25)
    assert obs.dtype == np.float32
    assert info["action_mask"].shape == (1250,)
    assert info["action_mask"].dtype == np.bool_
    assert BoundingBox.from_config(cfg).slug == "west-cairo-10km"
