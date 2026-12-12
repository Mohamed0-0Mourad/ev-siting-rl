"""Tests for the self-contained satellite rollout HTML explorer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from core.config import load_config
from env.ev_env import ARRAY_NAMES
from env.rollout_explorer import export_presentation_explorer
from utils.io import TensorStore


def test_export_presentation_explorer(tmp_path: Path) -> None:
    base_cfg = load_config(Path("configs/env_config.yaml"))
    processed_root = tmp_path / "processed"
    store = TensorStore(processed_root / base_cfg.study_area.slug)
    rng = np.random.default_rng(0)

    for name in ARRAY_NAMES:
        if name in ("coord_x", "coord_y"):
            arr = np.linspace(-1.0, 1.0, 625, dtype=np.float32).reshape(25, 25)
        elif name == "feasibility_mask":
            arr = np.ones((25, 25), dtype=np.float32)
        elif name in ("existing_tier1_count", "existing_tier2_count", "existing_stations"):
            arr = np.zeros((25, 25), dtype=np.float32)
        elif name in ("capex_tier1", "capex_tier2"):
            arr = np.full((25, 25), 25_000.0 if name == "capex_tier1" else 100_000.0, dtype=np.float32)
        elif name == "initial_demand_raw":
            arr = rng.uniform(1.0, 50.0, size=(25, 25)).astype(np.float32)
        else:
            arr = rng.uniform(0.0, 1.0, size=(25, 25)).astype(np.float32)
        store.save_layer(name, arr)

    raw_cfg = yaml.safe_load(Path("configs/env_config.yaml").read_text(encoding="utf-8"))
    raw_cfg["paths"]["processed_dir"] = str(processed_root)
    cfg_path = tmp_path / "env_config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw_cfg), encoding="utf-8")

    out_html = tmp_path / "presentation_explorer.html"
    result = export_presentation_explorer(
        config_path=cfg_path,
        output_path=out_html,
        device="cpu",
    )
    assert result == out_html
    assert out_html.is_file()
    content = out_html.read_text(encoding="utf-8")
    for token in (
        "dfcn_dqn",
        "reward_greedy",
        "efficiency_greedy",
        "random",
        "initial_demand_raw",
        "Esri",
    ):
        assert token in content
