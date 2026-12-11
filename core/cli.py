"""Command-line entry point (``ev-fetch``) for the data ingestion pipeline."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from core.config import load_config
from core.geo import BoundingBox, GridSpec
from sources import registry
from sources.augmented_buildings import AugmentedBuildingsSource
from sources.base import DataSource, SourceRun
from sources.fusion import run_fusion
from sources.google_open_buildings import GoogleOBSource
from sources.openchargemap import OpenChargeMapSource
from sources.overture import OvertureSource

ALL_SOURCES_ORDER: list[str] = [
    "worldpop",
    "overture",
    "google_open_buildings",
    "augmented_buildings",
    "openchargemap",
]
SOURCE_CLASSES = registry.SOURCE_CLASSES


def build_parser() -> argparse.ArgumentParser:
    """Build the ``ev-fetch`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="ev-fetch",
        description="Fetch and normalize geospatial data layers into data/raw/<slug>/.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/env_config.yaml"),
        help="Path to environment YAML configuration (default: configs/env_config.yaml).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="all",
        help=f"Source name to fetch or 'all' (order: {', '.join(ALL_SOURCES_ORDER)}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download raw artifacts even if cached.",
    )
    return parser


def _resolve_source(name: str) -> DataSource:
    if name not in SOURCE_CLASSES:
        available = ", ".join(sorted(SOURCE_CLASSES)) or "none registered"
        raise ValueError(
            f"Source {name!r} is not registered/implemented yet (available: {available})."
        )
    return registry.get(SOURCE_CLASSES[name])


def run_fetch(
    config_path: Path | str = Path("configs/env_config.yaml"),
    source: str = "all",
    force: bool = False,
) -> list[SourceRun]:
    """Execute ``ingest()`` for one or all configured sources."""
    config = load_config(config_path)
    bbox = BoundingBox.from_config(config)
    names = list(ALL_SOURCES_ORDER) if source == "all" else [source]

    runs: list[SourceRun] = []
    for name in names:
        src = _resolve_source(name)
        src.fetch_policy = config.fetch_policy
        if isinstance(src, OpenChargeMapSource):
            src.max_results = config.openchargemap.max_results
            src.raw_root = config.paths.raw_dir
        elif isinstance(src, (OvertureSource, GoogleOBSource, AugmentedBuildingsSource)):
            src.raw_root = config.paths.raw_dir
        runs.append(src.ingest(bbox, force=force))
    return runs


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``ev-fetch``."""
    args = build_parser().parse_args(argv)
    try:
        runs = run_fetch(config_path=args.config, source=args.source, force=args.force)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    for run in runs:
        print(f"[ev-fetch] {run.source_name}: {run.raw_path} (sha256={run.raw_sha256[:12]}...)")
    return 0


def process_main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``ev-process``."""
    parser = argparse.ArgumentParser(
        prog="ev-process",
        description="Fuse normalized geospatial inputs into grid tensors.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/env_config.yaml"),
        help="Path to environment YAML configuration (default: configs/env_config.yaml).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild tensors even when matching processed outputs are cached.",
    )
    args = parser.parse_args(argv)
    try:
        result = run_fusion(load_config(args.config), force=args.force)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(f"[ev-process] Output: {result.output_dir}")
    print(f"{'Tensor':<28} {'Min':>12} {'Max':>12} {'Mean':>12}")
    print("-" * 66)
    for name, stats in result.array_stats.items():
        print(
            f"{name:<28} {float(stats['min']):>12.4f} "
            f"{float(stats['max']):>12.4f} {float(stats['mean']):>12.4f}"
        )
    shape = result.array_stats["pop_norm"]["shape"]
    total_cells = int(shape[0]) * int(shape[1])
    print(f"Buildable cells: {result.buildable_cell_count}/{total_cells}")
    return 0


def preview_main(argv: Sequence[str] | None = None) -> int:
    """Run baseline policy rollouts and export comparable inspection previews."""
    from env.baselines import (
        EfficiencyGreedyPolicy,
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
    from utils.seed import set_global_seed

    parser = argparse.ArgumentParser(
        prog="ev-preview",
        description="Run baseline EV siting policies and export rollout previews.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/env_config.yaml"),
        help="Path to environment YAML configuration.",
    )
    parser.add_argument(
        "--policy",
        choices=("random", "reward_greedy", "efficiency_greedy", "all"),
        default="all",
        help="Baseline policy to run (default: all).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Episode seed (defaults to the configured seed).",
    )
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        seed = config.seed if args.seed is None else args.seed
        set_global_seed(seed)
        policies = {
            "random": RandomValidPolicy(seed=seed),
            "reward_greedy": RewardGreedyPolicy(),
            "efficiency_greedy": EfficiencyGreedyPolicy(),
        }
        selected = list(policies) if args.policy == "all" else [args.policy]
        grid = GridSpec.from_config(config)
        raw_gpkg_path = (
            Path(config.paths.raw_dir)
            / config.study_area.slug
            / "environment.gpkg"
        )
        results = []
        for policy_name in selected:
            env = EVSitingEnv(config)
            result = run_episode(env, policies[policy_name], seed=seed)
            output_dir = Path("outputs") / config.study_area.slug / policy_name
            export_rollout_preview(result, grid, raw_gpkg_path, output_dir)
            results.append(result)
        summary_path = write_results_summary_csv(
            results, Path("outputs") / config.study_area.slug / "results_summary.csv"
        )
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    rows = [results_summary_row(result) for result in results]
    columns = (
        ("Policy", "policy", 18),
        ("Steps", "steps", 5),
        ("Stations T1/T2", "stations", 14),
        ("Budget Spent", "budget_spent", 13),
        ("Remaining", "remaining_budget", 13),
        ("Coverage %", "demand_coverage_pct", 10),
        ("Demand/100k", "demand_per_100k_spent", 12),
        ("Overlap", "total_overlap_penalty", 12),
        ("Reward", "total_reward", 10),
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
            "demand_per_100k_spent": f"{row['demand_per_100k_spent']:.3f}",
            "total_overlap_penalty": f"{row['total_overlap_penalty']:.4f}",
            "total_reward": f"{row['total_reward']:.3f}",
        }
        print(
            " | ".join(
                values[key].ljust(width)
                for _, key, width in columns
            )
        )
    print(f"Cross-policy CSV: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
