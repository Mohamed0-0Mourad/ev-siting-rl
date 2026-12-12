"""Training entrypoint for the vanilla action-masked DFCN-DQN."""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from core.config import load_config
from env.baselines import GreedyDQNPolicy, run_episode
from env.ev_env import EVSitingEnv
from models.dqn_agent import VanillaDQNAgent
from utils.seed import set_global_seed


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def canonical_evaluation(
    config: object,
    agent: VanillaDQNAgent,
    seed: int,
) -> object:
    env = EVSitingEnv(config)
    return run_episode(
        env,
        GreedyDQNPolicy(agent),
        seed=seed,
    )


def _write_training_csv(
    path: Path,
    rows: list[dict[str, float | int]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "episode",
        "phase",
        "epsilon",
        "warm_k",
        "episode_reward",
        "episode_steps",
        "captured_demand",
        "coverage_pct",
        "loss",
        "gradient_steps",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_progress_curve(path: Path, rows: list[dict[str, float | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    train_rows = [row for row in rows if row["phase"] == "train"]
    eval_rows = [row for row in rows if row["phase"] == "eval"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    axes[0].plot(
        [int(row["episode"]) for row in train_rows],
        [float(row["episode_reward"]) for row in train_rows],
        color="#2563eb",
        label="Training",
    )
    if eval_rows:
        axes[0].plot(
            [int(row["episode"]) for row in eval_rows],
            [float(row["episode_reward"]) for row in eval_rows],
            color="#dc2626",
            marker="o",
            label="Canonical eval",
        )
    axes[0].set_title("Episode Reward")
    axes[0].set_xlabel("Episode")
    axes[0].legend(loc="best")
    axes[0].grid(alpha=0.3)
    axes[1].plot(
        [int(row["episode"]) for row in train_rows],
        [float(row["coverage_pct"]) for row in train_rows],
        color="#059669",
        label="Training coverage",
    )
    if eval_rows:
        axes[1].plot(
            [int(row["episode"]) for row in eval_rows],
            [float(row["coverage_pct"]) for row in eval_rows],
            color="#dc2626",
            marker="o",
            label="Canonical eval",
        )
    axes[1].set_title("Demand Coverage")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("%")
    axes[1].legend(loc="best")
    axes[1].grid(alpha=0.3)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def train_main(
    *,
    config_path: Path | str = Path("configs/env_config.yaml"),
    episodes: int = 800,
    seed: int = 42,
    warm_start_min: int = 1,
    warm_start_max: int = 6,
    utd: int = 2,
    eval_every: int = 25,
    device: str = "auto",
) -> dict[str, object]:
    config = load_config(config_path)
    set_global_seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = EVSitingEnv(config)
    agent = VanillaDQNAgent(
        obs_shape=(12, env.grid.rows, env.grid.cols),
        action_dim=env.num_actions,
        device=str(resolve_device(device)),
        capacity=25_000,
        gamma=0.99,
        lr=3e-4,
        batch_size=64,
    )
    training_rows: list[dict[str, float | int]] = []
    weights_dir = Path("weights")
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_path = weights_dir / "dfcn_dqn_best.pt"
    final_path = weights_dir / "dfcn_dqn_final.pt"
    output_dir = Path("outputs") / config.study_area.slug / "training"
    csv_path = output_dir / f"dfcn_dqn_seed{seed}.csv"
    curve_path = output_dir / "dfcn_dqn_curve.png"
    expected_steps = episodes * env.max_steps
    epsilon_decay_steps = int(expected_steps * 0.80)
    global_training_steps = 0
    best_reward = -float("inf")

    for episode in range(1, episodes + 1):
        obs, _ = env.reset(
            seed=seed + episode,
            options={"warm_start_range": (warm_start_min, warm_start_max)},
        )
        warm_k = int(
            np.sum(env.placed_tier1_count + env.placed_tier2_count, dtype=np.float64)
        )
        episode_loss = 0.0
        update_count = 0
        terminated = False
        while not terminated:
            mask = env.action_masks()
            epsilon_progress = min(global_training_steps / max(epsilon_decay_steps, 1), 1.0)
            epsilon = 1.0 + (0.05 - 1.0) * epsilon_progress
            action = agent.select_action(obs, mask, epsilon=epsilon, rng=rng)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            next_mask = env.action_masks()
            agent.replay.add(
                obs,
                action,
                reward,
                next_obs,
                bool(terminated or truncated),
                next_mask,
            )
            obs = next_obs
            global_training_steps += 1
            if global_training_steps >= 500:
                for _ in range(max(utd, 0)):
                    loss = agent.update(rng=rng)
                    if loss > 0.0:
                        episode_loss += loss
                        update_count += 1

        total_captured = float(
            np.sum(env.initial_demand_raw - env.current_demand, dtype=np.float64)
        )
        initial_total = float(np.sum(env.initial_demand_raw, dtype=np.float64))
        coverage = 100.0 * total_captured / initial_total if initial_total > 0.0 else 0.0
        training_rows.append(
            {
                "episode": episode,
                "phase": "train",
                "epsilon": epsilon,
                "warm_k": warm_k,
                "episode_reward": env.total_reward,
                "episode_steps": env.step_count,
                "captured_demand": total_captured,
                "coverage_pct": coverage,
                "loss": episode_loss / update_count if update_count else 0.0,
                "gradient_steps": agent.gradient_steps,
            }
        )

        if episode % eval_every == 0 or episode == episodes:
            canonical = canonical_evaluation(config, agent, seed)
            training_rows.append(
                {
                    "episode": episode,
                    "phase": "eval",
                    "epsilon": 0.0,
                    "warm_k": 0,
                    "episode_reward": canonical.total_reward,
                    "episode_steps": len(canonical.trajectory),
                    "captured_demand": canonical.total_captured_demand,
                    "coverage_pct": canonical.coverage_percent,
                    "loss": 0.0,
                    "gradient_steps": agent.gradient_steps,
                }
            )
            if canonical.total_reward > best_reward:
                best_reward = canonical.total_reward
                agent.save(best_path)

    agent.save(final_path)
    _write_training_csv(csv_path, training_rows)
    _write_progress_curve(curve_path, training_rows)
    return {
        "best_path": best_path,
        "final_path": final_path,
        "csv_path": csv_path,
        "curve_path": curve_path,
        "gradient_steps": agent.gradient_steps,
        "best_reward": best_reward,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ev-train",
        description="Train the vanilla action-masked DFCN-DQN.",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/env_config.yaml"))
    parser.add_argument("--episodes", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warm-start-min", type=int, default=1)
    parser.add_argument("--warm-start-max", type=int, default=6)
    parser.add_argument("--utd", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        train_main(
            config_path=args.config,
            episodes=args.episodes,
            seed=args.seed,
            warm_start_min=args.warm_start_min,
            warm_start_max=args.warm_start_max,
            utd=args.utd,
            eval_every=args.eval_every,
            device=args.device,
        )
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
