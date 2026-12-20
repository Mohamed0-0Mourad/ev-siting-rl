"""Tests for the self-contained satellite rollout HTML explorer."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import yaml

from core.config import load_config
from env.ev_env import ARRAY_NAMES
from env.rollout_explorer import export_presentation_explorer
from utils.io import TensorStore


def _extract_payload(html_text: str) -> dict:
    match = re.search(r"const DATA = (\{.*?\});\n", html_text)
    assert match is not None
    return json.loads(match.group(1).replace("<\\/", "</"))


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
        "Offline Canvas",
    ):
        assert token in content

    payload = _extract_payload(content)
    assert payload["benchmark"]["source"] == "rollout_fallback"
    assert len(payload["benchmark"]["rows"]) == 4
    assert payload["statistics"]["present"] is False
    assert payload["training"] is None
    assert payload["run_info"] is None


def test_export_presentation_explorer_with_real_outputs_and_missing_training(tmp_path: Path) -> None:
    real_out = Path("outputs/west-cairo-10km")
    if not (real_out / "results_summary.csv").is_file():
        return

    out_dir = tmp_path / "mounted_out"
    out_dir.mkdir(parents=True)
    for name in ("results_summary.csv", "stats_comparison.csv", "results_per_layout.csv"):
        (out_dir / name).write_text((real_out / name).read_text(encoding="utf-8"), encoding="utf-8")
    for policy in ("dfcn_dqn", "efficiency_greedy", "reward_greedy", "random"):
        p_dir = out_dir / policy
        p_dir.mkdir()
        (p_dir / "preview.png").write_bytes((real_out / policy / "preview.png").read_bytes())

    out_html = export_presentation_explorer(
        config_path=Path("configs/env_config.yaml"),
        output_path=out_dir / "presentation_explorer.html",
        device="cpu",
    )
    payload = _extract_payload(out_html.read_text(encoding="utf-8"))
    assert payload["benchmark"]["source"] == "csv"
    assert len(payload["benchmark"]["columns"]) == 32
    assert len(payload["statistics"]["columns"]) == 12
    assert len(payload["statistics"]["per_layout"]) == 144
    assert payload["training"] is None
    assert payload["run_info"] is None
    assert payload["previews"]["dfcn_dqn"]["png"] == "dfcn_dqn/preview.png"
