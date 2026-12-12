"""Reproducible warm-start validation starts and rollout summaries."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core.config import EnvConfig
from env.baselines import BasePolicy, RolloutResult, run_episode
from env.ev_env import EVSitingEnv


@dataclass(frozen=True)
class WarmStartValidationStart:
    """A fixed warm-start layout encoded as actions from the OCM base state."""

    k: int
    seed: int
    actions: tuple[int, ...]


VALIDATION_METRICS = (
    "reward",
    "coverage_pct",
    "captured_demand",
    "overlap",
    "budget_remaining",
    "steps",
)

PER_LAYOUT_COLUMNS = (
    "policy",
    "warm_k",
    "layout_seed",
    "steps",
    "tier1_count",
    "tier2_count",
    "budget_remaining",
    "coverage_pct",
    "captured_demand",
    "overlap_penalty",
    "total_reward",
)


def build_warm_start_validation_batch(
    config: EnvConfig,
    seeds: tuple[int, ...] | list[int],
    *,
    layers: dict[str, np.ndarray] | None = None,
) -> tuple[WarmStartValidationStart, ...]:
    """Generate fixed k=1..6 starts once from the configured base tensor layout."""
    if not seeds:
        raise ValueError("At least one validation seed is required")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Validation seeds must be unique")
    env = EVSitingEnv(config, layers=layers)
    starts = []
    for k in range(1, 7):
        for seed in seeds:
            env.reset(seed=seed, options={"warm_start_range": (k, k)})
            actions = tuple(env.warm_start_actions)
            if len(actions) != k:
                raise ValueError(
                    f"Could not generate requested warm-start layout k={k}, seed={seed}"
                )
            starts.append(
                WarmStartValidationStart(k=k, seed=int(seed), actions=actions)
            )
    return tuple(starts)


def evaluate_warm_start_batch(
    env: EVSitingEnv,
    policy: BasePolicy,
    starts: tuple[WarmStartValidationStart, ...],
) -> tuple[RolloutResult, ...]:
    """Evaluate every fixed initial layout without touching global RNG streams."""
    return tuple(
        run_episode(
            env,
            policy,
            seed=start.seed,
            reset_options={"warm_start_actions": start.actions},
            seed_global_rng=False,
        )
        for start in starts
    )


def summarize_validation_rollouts(
    rollouts: tuple[RolloutResult, ...] | list[RolloutResult],
) -> dict[str, float]:
    """Return population mean and standard deviation for validation KPIs."""
    if not rollouts:
        raise ValueError("Cannot summarize an empty validation batch")
    values: dict[str, list[float]] = {metric: [] for metric in VALIDATION_METRICS}
    for result in rollouts:
        values["reward"].append(float(result.total_reward))
        values["coverage_pct"].append(float(result.coverage_percent))
        values["captured_demand"].append(float(result.total_captured_demand))
        values["overlap"].append(
            float(sum(float(item["overlap_penalty"]) for item in result.trajectory))
        )
        values["budget_remaining"].append(float(result.remaining_budget))
        values["steps"].append(float(len(result.trajectory)))
    summary = {}
    for metric, samples in values.items():
        summary[f"{metric}_mean"] = float(np.mean(samples))
        summary[f"{metric}_std"] = float(np.std(samples))
    return summary


def attach_validation_summary(
    row: dict[str, Any],
    summary: dict[str, float],
    prefix: str = "warm",
) -> dict[str, Any]:
    """Add named warm-validation statistics to an existing CSV row."""
    row.update({f"{prefix}_{name}": value for name, value in summary.items()})
    return row


def write_per_layout_results_csv(
    path: Path,
    results_by_policy: dict[
        str, tuple[tuple[WarmStartValidationStart, ...], tuple[RolloutResult, ...]]
    ],
) -> Path:
    """Persist each policy's KPI results for every fixed validation layout."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=PER_LAYOUT_COLUMNS)
        writer.writeheader()
        for policy, (starts, rollouts) in results_by_policy.items():
            if len(starts) != len(rollouts):
                raise ValueError(f"{policy} has mismatched validation starts and rollouts")
            for start, result in zip(starts, rollouts, strict=True):
                writer.writerow(
                    {
                        "policy": policy,
                        "warm_k": start.k,
                        "layout_seed": start.seed,
                        "steps": len(result.trajectory),
                        "tier1_count": result.stations_tier1,
                        "tier2_count": result.stations_tier2,
                        "budget_remaining": result.remaining_budget,
                        "coverage_pct": result.coverage_percent,
                        "captured_demand": result.total_captured_demand,
                        "overlap_penalty": sum(
                            float(item["overlap_penalty"])
                            for item in result.trajectory
                        ),
                        "total_reward": result.total_reward,
                    }
                )
    return output_path
