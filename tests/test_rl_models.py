"""Offline tests for warm starts, DFCN-DQN, and RL entrypoints."""

from __future__ import annotations

import csv
import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from core.config import load_config
from env.ev_env import ARRAY_NAMES, EVSitingEnv
from env.baselines import RandomValidPolicy
from env.validation import (
    build_warm_start_validation_batch,
    evaluate_warm_start_batch,
    summarize_validation_rollouts,
)
from env.statistics import compare_per_layout_results
from env.training_plots import plot_training_diagnostics
from models.dqn_agent import MaskedReplayBuffer, VanillaDQNAgent
from models.networks import DilatedFCNQNetwork
from train import epsilon_for_episode

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "env_config.yaml"


def _synthetic_layers(*, hotspot: bool = True) -> dict[str, np.ndarray]:
    layers = {
        name: np.zeros((25, 25), dtype=np.float32)
        for name in ARRAY_NAMES
    }
    layers["feasibility_mask"].fill(1.0)
    layers["capex_tier1"].fill(20_000.0)
    layers["capex_tier2"].fill(40_000.0)
    layers["initial_demand_raw"].fill(0.0)
    if hotspot:
        layers["initial_demand_raw"][12, 12] = 100.0
    else:
        layers["initial_demand_raw"].fill(1.0)
    layers["coord_x"][:] = np.linspace(-1.0, 1.0, 25, dtype=np.float32)
    layers["coord_y"][:] = np.linspace(-1.0, 1.0, 25, dtype=np.float32)[:, None]
    return layers


def test_warm_start_range_places_valid_stations_without_episode_accounting() -> None:
    env = EVSitingEnv(
        load_config(CONFIG_PATH),
        layers=_synthetic_layers(hotspot=True),
    )
    initial_demand = env.initial_demand_raw.copy()
    initial_budget = env.initial_budget
    observation, info = env.reset(
        seed=123,
        options={"warm_start_range": (1, 5)},
    )
    warm_count = int(
        np.sum(env.placed_tier1_count + env.placed_tier2_count)
    )
    assert 1 <= warm_count <= 5
    assert env.step_count == 0
    assert env.total_reward == 0.0
    assert np.sum(env.initial_demand_raw - env.current_demand) > 0.0
    assert env.remaining_budget < initial_budget
    assert np.sum(env.initial_demand_raw - env.current_demand) <= np.sum(initial_demand)
    assert observation.shape == (12, 25, 25)
    assert info["action_mask"].shape == (1250,)


def test_dilated_fcn_output_and_masked_greedy() -> None:
    network = DilatedFCNQNetwork()
    observation = torch.zeros(2, 12, 25, 25, dtype=torch.float32)
    q_values = network(observation)
    assert q_values.shape == (2, 1250)
    mask = torch.zeros(2, 1250, dtype=torch.bool)
    mask[0, 17] = True
    mask[1, 1000] = True
    masked = network.masked_q_values(observation, mask)
    assert torch.isneginf(masked).sum().item() == 0
    assert (masked[~mask] == -1e9).all()
    assert network.select_greedy_action(observation[0], mask[0]) == 17
    assert network.select_greedy_action(observation[1], mask[1]) == 1000


def test_masked_replay_buffer_and_all_false_target() -> None:
    agent = VanillaDQNAgent(
        obs_shape=(12, 25, 25),
        action_dim=1250,
        batch_size=2,
    )
    buffer = agent.replay
    obs = np.zeros((12, 25, 25), dtype=np.float32)
    mask = np.zeros(1250, dtype=np.bool_)
    buffer.add(obs, 10, 1.25, obs, False, mask)
    buffer.add(obs, 11, -0.5, obs, True, mask)
    assert len(buffer) == 2

    next_obs = torch.zeros(2, 12, 25, 25, dtype=torch.float32)
    next_mask = torch.zeros(2, 1250, dtype=torch.bool)
    rewards = torch.tensor([1.0, 2.0], dtype=torch.float32)
    dones = torch.tensor([0.0, 1.0], dtype=torch.float32)
    targets = agent.compute_targets(next_obs, next_mask, rewards, dones)
    assert torch.isfinite(targets).all()
    assert torch.all(targets == rewards)


@pytest.mark.parametrize("warm_start", [None, (1, 5)])
def test_canonical_vs_warm_reset(warm_start: tuple[int, int] | None) -> None:
    env = EVSitingEnv(
        load_config(CONFIG_PATH),
        layers=_synthetic_layers(hotspot=False),
    )
    options = None if warm_start is None else {"warm_start_range": warm_start}
    env.reset(seed=7, options=options)
    warm_count = int(
        np.sum(env.placed_tier1_count + env.placed_tier2_count)
    )
    if warm_start is None:
        assert warm_count == 0
        assert env.remaining_budget == env.initial_budget
        assert env.step_count == 0
    else:
        assert 1 <= warm_count <= 5


def test_epsilon_decay_is_episode_indexed_and_clamped() -> None:
    schedule = {
        "epsilon_start": 1.0,
        "epsilon_end": 0.05,
        "epsilon_decay_episodes": 550,
    }
    assert epsilon_for_episode(0, **schedule) == pytest.approx(1.0)
    assert epsilon_for_episode(275, **schedule) == pytest.approx(0.525)
    assert epsilon_for_episode(550, **schedule) == pytest.approx(0.05)
    assert epsilon_for_episode(800, **schedule) == pytest.approx(0.05)

    env = EVSitingEnv(
        load_config(CONFIG_PATH),
        layers=_synthetic_layers(hotspot=False),
    )
    env.reset(seed=7)
    active_epsilon = epsilon_for_episode(0, **schedule)
    for action in (0, 1, 2):
        env.step(action)
        assert active_epsilon == 1.0
    assert epsilon_for_episode(1, **schedule) < active_epsilon


def test_training_warm_starts_preserve_existing_stations_and_exclude_zero() -> None:
    layers = _synthetic_layers(hotspot=False)
    layers["existing_tier1_count"][0, 0] = 2.0
    layers["existing_tier2_count"][0, 1] = 1.0
    env = EVSitingEnv(load_config(CONFIG_PATH), layers=layers)
    for seed in range(10):
        env.reset(seed=seed, options={"warm_start_range": (1, 6)})
        assert 1 <= len(env.warm_start_actions) <= 6
        assert len(env.warm_start_actions) > 0
        assert env.step_count == 0
        assert env.tier1_count[0, 0] >= 2.0
        assert env.tier2_count[0, 1] >= 1.0
        assert env.tier1_count[0, 0] == 2.0 + env.placed_tier1_count[0, 0]
        assert env.tier2_count[0, 1] == 1.0 + env.placed_tier2_count[0, 1]


def test_fixed_warm_validation_batch_is_deterministic_and_rng_isolated() -> None:
    config = load_config(CONFIG_PATH).model_copy(update={"max_steps": 2})
    layers = _synthetic_layers(hotspot=False)
    training_rng = np.random.default_rng(2025)
    state_before = copy.deepcopy(training_rng.bit_generator.state)
    first = build_warm_start_validation_batch(
        config, (101, 202), layers=layers
    )
    assert training_rng.bit_generator.state == state_before
    second = build_warm_start_validation_batch(
        config, (101, 202), layers=layers
    )
    assert first == second
    assert len(first) == 12
    assert {start.k for start in first} == set(range(1, 7))
    assert all(len(start.actions) == start.k for start in first)

    env = EVSitingEnv(config, layers=layers)
    rollouts_a = evaluate_warm_start_batch(env, RandomValidPolicy(9), first)
    rollouts_b = evaluate_warm_start_batch(env, RandomValidPolicy(9), first)
    assert [r.total_reward for r in rollouts_a] == pytest.approx(
        [r.total_reward for r in rollouts_b]
    )
    assert summarize_validation_rollouts(rollouts_a) == summarize_validation_rollouts(
        rollouts_b
    )


def test_paired_statistics_use_matched_layouts_and_write_adjusted_results(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "per_layout.csv"
    output_path = tmp_path / "stats.csv"
    fields = (
        "policy",
        "warm_k",
        "layout_seed",
        "total_reward",
    )
    with input_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for policy, offset in (
            ("dfcn_dqn", 2.0),
            ("random", 0.0),
            ("reward_greedy", 0.5),
            ("efficiency_greedy", 1.0),
        ):
            for seed in range(10, 16):
                writer.writerow(
                    {
                        "policy": policy,
                        "warm_k": seed % 3 + 1,
                        "layout_seed": seed,
                        "total_reward": seed * 0.1 + offset,
                    }
                )
    rows = compare_per_layout_results(
        input_path,
        output_path,
        seed=7,
        bootstrap_resamples=10_000,
    )
    assert output_path.is_file()
    assert [row["baseline"] for row in rows] == [
        "random",
        "reward_greedy",
        "efficiency_greedy",
    ]
    assert all(row["n_pairs"] == 6 for row in rows)
    assert all(row["mean_reward_difference"] > 0.0 for row in rows)
    assert all(0.0 <= row["holm_t_p_value"] <= 1.0 for row in rows)
    assert all(row["bootstrap_ci_95_low"] <= row["bootstrap_ci_95_high"] for row in rows)


def test_training_plot_supports_multiple_seed_csvs(tmp_path: Path) -> None:
    csv_paths = []
    for seed, shift in ((1, 0.0), (2, 1.0)):
        path = tmp_path / f"seed{seed}.csv"
        csv_paths.append(path)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=(
                    "episode",
                    "phase",
                    "episode_reward",
                    "warm_k",
                    "coverage_pct",
                ),
            )
            writer.writeheader()
            for episode in range(1, 7):
                writer.writerow(
                    {
                        "episode": episode,
                        "phase": "train",
                        "episode_reward": episode + shift,
                        "warm_k": (episode - 1) % 6 + 1,
                        "coverage_pct": 0.0,
                    }
                )
            for episode in (3, 6):
                writer.writerow(
                    {
                        "episode": episode,
                        "phase": "eval",
                        "episode_reward": episode + shift,
                        "warm_k": 0,
                        "coverage_pct": 10.0 * episode,
                    }
                )
    output = plot_training_diagnostics(
        csv_paths,
        tmp_path / "multi_seed.png",
        epsilon_decay_episodes=5,
        eval_stride=3,
        eval_ema_span=4,
    )
    assert output.is_file()
    assert output.stat().st_size > 0


def test_train_and_evaluate_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import yaml

    config_path = tmp_path / "env_config.yaml"
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["study_area"]["slug"] = "rl-smoke"
    raw["max_steps"] = 2
    raw["paths"]["raw_dir"] = str(tmp_path / "data" / "raw")
    raw["paths"]["processed_dir"] = str(tmp_path / "data" / "processed")
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    config = load_config(config_path)
    from utils.io import TensorStore

    store = TensorStore(tmp_path / "data" / "processed" / "rl-smoke")
    for name, array in _synthetic_layers(hotspot=False).items():
        store.save_layer(name, array)

    monkeypatch.chdir(tmp_path)
    from train import train_main
    from evaluate import evaluate_main

    result = train_main(
        config_path=config_path,
        episodes=4,
        seed=42,
        warm_start_min=1,
        warm_start_max=2,
        utd=1,
        eval_every=2,
        device="cpu",
    )
    assert result["final_path"].is_file()
    assert result["csv_path"].is_file()
    assert result["curve_path"].is_file()
    progress = capsys.readouterr().out
    assert "[ep 1/4]" in progress
    assert "[ep 2/4]" in progress
    assert "[ep 4/4]" in progress
    with result["csv_path"].open(encoding="utf-8", newline="") as stream:
        training_rows = list(csv.DictReader(stream))
    assert sum(row["phase"] == "train" for row in training_rows) == 4
    assert training_rows[0]["epsilon_start"] == "1.0"
    assert training_rows[0]["epsilon_end"] == "0.05"
    assert training_rows[0]["epsilon_decay_episodes"] == "550"
    validation_rows = [row for row in training_rows if row["phase"] == "eval"]
    assert len(validation_rows) == 2
    assert validation_rows[0]["warm_reward_mean"]

    eval_result = evaluate_main(
        config_path=config_path,
        seed=42,
        device="cpu",
    )
    summary_path = eval_result["summary_path"]
    assert summary_path.is_file()
    assert eval_result["per_layout_path"].is_file()
    assert eval_result["stats_path"].is_file()
    assert not summary_path.with_suffix(".json").exists()
    with summary_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["policy"] for row in rows} == {
        "dfcn_dqn",
        "random",
        "reward_greedy",
        "efficiency_greedy",
    }
    with eval_result["per_layout_path"].open(encoding="utf-8", newline="") as stream:
        per_layout_rows = list(csv.DictReader(stream))
    assert len(per_layout_rows) == 4 * 6 * len(config.training.validation_seeds)
    assert {row["warm_k"] for row in per_layout_rows} == set("123456")
    assert all(
        {"layout_seed", "overlap_penalty", "total_reward"}.issubset(row)
        for row in per_layout_rows
    )
    assert len(eval_result["statistical_rows"]) == 3
    assert all(row["n_pairs"] == 6 * len(config.training.validation_seeds)
               for row in eval_result["statistical_rows"])
    assert {
        "total_reward",
        "warm_reward_mean",
        "warm_reward_std",
        "warm_coverage_pct_mean",
        "warm_budget_remaining_mean",
    }.issubset(rows[0])
    dqn_row = next(row for row in rows if row["policy"] == "dfcn_dqn")
    assert float(dqn_row["total_reward"]) == pytest.approx(
        eval_result["results"][0].total_reward
    )
    dqn_dir = tmp_path / "outputs" / "rl-smoke" / "dfcn_dqn"
    assert (dqn_dir / "preview.gpkg").is_file()
    assert (dqn_dir / "preview.html").is_file()
    assert (dqn_dir / "preview.png").is_file()
