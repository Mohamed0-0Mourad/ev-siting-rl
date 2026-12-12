"""Canonical evaluation entrypoint for DFCN-DQN and baseline policies."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from core.config import load_config
from core.geo import GridSpec
from env.baselines import (
    EfficiencyGreedyPolicy,
    GreedyDQNPolicy,
    RandomValidPolicy,
    RewardGreedyPolicy,
    run_episode,
)
from env.ev_env import EVSitingEnv
from env.preview import (
    export_rollout_preview,
    results_summary_row,
    write_results_summary_csv,
)
from env.validation import (
    build_warm_start_validation_batch,
    evaluate_warm_start_batch,
    summarize_validation_rollouts,
    write_per_layout_results_csv,
)
from models.dqn_agent import VanillaDQNAgent
from env.statistics import compare_per_layout_results, print_statistics_table
from utils.seed import set_global_seed


def evaluate_main(
    *,
    config_path: Path | str = Path("configs/env_config.yaml"),
    seed: int | None = None,
    device: str = "cpu",
) -> dict[str, object]:
    config = load_config(config_path)
    effective_seed = config.seed if seed is None else seed
    set_global_seed(effective_seed)
    env = EVSitingEnv(config)
    agent = VanillaDQNAgent(
        obs_shape=(12, env.grid.rows, env.grid.cols),
        action_dim=env.num_actions,
        device=device,
    )
    checkpoint = Path("weights") / "dfcn_dqn_best.pt"
    if not checkpoint.is_file():
        checkpoint = Path("weights") / "dfcn_dqn_final.pt"
    if checkpoint.is_file():
        agent.load(checkpoint, device=device)

    policies = (
        GreedyDQNPolicy(agent),
        RandomValidPolicy(seed=effective_seed),
        RewardGreedyPolicy(),
        EfficiencyGreedyPolicy(),
    )
    validation_starts = build_warm_start_validation_batch(
        config,
        config.training.validation_seeds,
    )
    validation_env = EVSitingEnv(config)
    grid = GridSpec.from_config(config)
    raw_gpkg_path = (
        Path(config.paths.raw_dir)
        / config.study_area.slug
        / "environment.gpkg"
    )
    results = []
    robustness_by_policy = {}
    per_layout_by_policy = {}
    for policy in policies:
        rollout_env = EVSitingEnv(config)
        result = run_episode(
            rollout_env,
            policy,
            seed=effective_seed,
            seed_global_rng=False,
        )
        results.append(result)
        warm_rollouts = evaluate_warm_start_batch(
            validation_env,
            policy,
            validation_starts,
        )
        robustness_by_policy[policy.name] = summarize_validation_rollouts(warm_rollouts)
        per_layout_by_policy[policy.name] = (validation_starts, warm_rollouts)
        if policy.name == "dfcn_dqn":
            export_rollout_preview(
                result,
                grid,
                raw_gpkg_path,
                Path("outputs") / config.study_area.slug / "dfcn_dqn",
            )

    summary_path = write_results_summary_csv(
        results,
        Path("outputs") / config.study_area.slug / "results_summary.csv",
        robustness_by_policy=robustness_by_policy,
    )
    per_layout_path = write_per_layout_results_csv(
        Path("outputs") / config.study_area.slug / "results_per_layout.csv",
        per_layout_by_policy,
    )
    stats_path = Path("outputs") / config.study_area.slug / "stats_comparison.csv"
    statistical_rows = compare_per_layout_results(per_layout_path, stats_path, seed=effective_seed)
    rows = [results_summary_row(result) for result in results]
    columns = (
        ("Policy", "policy", 18),
        ("Steps", "steps", 5),
        ("Stations T1/T2", "stations", 14),
        ("Budget Spent", "budget_spent", 13),
        ("Remaining", "remaining_budget", 13),
        ("Coverage %", "demand_coverage_pct", 10),
        ("Overlap", "total_overlap_penalty", 12),
        ("Reward", "total_reward", 10),
        ("Warm Reward Mean +/- SD", "warm_reward", 24),
        ("Warm Coverage Mean +/- SD", "warm_coverage", 27),
    )
    print(" | ".join(label.ljust(width) for label, _, width in columns))
    print("-+-".join("-" * width for _, _, width in columns))
    for row in rows:
        values = {
            "policy": row["policy"],
            "steps": str(row["steps"]),
            "stations": f"{row['tier1_count']}/{row['tier2_count']}",
            "budget_spent": f"{row['budget_spent']:,.0f}",
            "remaining_budget": f"{row['remaining_budget']:,.0f}",
            "demand_coverage_pct": f"{row['demand_coverage_pct']:.2f}",
            "total_overlap_penalty": f"{row['total_overlap_penalty']:.4f}",
            "total_reward": f"{row['total_reward']:.3f}",
            "warm_reward": (
                f"{robustness_by_policy[row['policy']]['reward_mean']:.2f} +/- "
                f"{robustness_by_policy[row['policy']]['reward_std']:.2f}"
            ),
            "warm_coverage": (
                f"{robustness_by_policy[row['policy']]['coverage_pct_mean']:.2f} +/- "
                f"{robustness_by_policy[row['policy']]['coverage_pct_std']:.2f}"
            ),
        }
        print(
            " | ".join(
                values[key].ljust(width)
                for _, key, width in columns
            )
        )
    print(f"Cross-policy CSV: {summary_path}")
    print(f"Per-layout CSV: {per_layout_path}")
    print_statistics_table(statistical_rows)
    print(f"Statistical comparison CSV: {stats_path}")
    return {
        "results": results,
        "summary_path": summary_path,
        "checkpoint": checkpoint if checkpoint.is_file() else None,
        "robustness_by_policy": robustness_by_policy,
        "per_layout_path": per_layout_path,
        "stats_path": stats_path,
        "statistical_rows": statistical_rows,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ev-eval",
        description="Evaluate canonical DFCN-DQN and baseline policies.",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/env_config.yaml"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        evaluate_main(
            config_path=args.config,
            seed=args.seed,
            device=args.device,
        )
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
