"""Tests for the self-contained satellite rollout HTML explorer."""

from __future__ import annotations

from pathlib import Path

from env.rollout_explorer import export_presentation_explorer


def test_export_presentation_explorer(tmp_path: Path) -> None:
    out_html = tmp_path / "presentation_explorer.html"
    result = export_presentation_explorer(
        config_path=Path("configs/env_config.yaml"),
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
