"""Paired statistical comparisons for matched warm-start validation layouts."""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy import stats

from core.config import load_config

BASELINE_POLICIES = ("random", "reward_greedy", "efficiency_greedy")
PAIR_COLUMNS = ("warm_k", "layout_seed")
REWARD_COLUMN = "total_reward"
STAT_COLUMNS = (
    "baseline",
    "n_pairs",
    "mean_reward_difference",
    "paired_t_statistic",
    "paired_t_p_value",
    "wilcoxon_statistic",
    "wilcoxon_p_value",
    "bootstrap_ci_95_low",
    "bootstrap_ci_95_high",
    "cohens_d_z",
    "holm_t_p_value",
    "holm_wilcoxon_p_value",
)


def _holm_adjust(p_values: list[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values in their original order."""
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=np.float64)
    running_max = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * p_values[int(index)])
        running_max = max(running_max, candidate)
        adjusted[int(index)] = running_max
    return adjusted.tolist()


def _paired_statistics(
    differences: np.ndarray,
    *,
    rng: np.random.Generator,
    bootstrap_resamples: int,
) -> dict[str, float | int]:
    if differences.size < 2:
        raise ValueError("Paired statistical tests require at least two matched layouts")
    mean_difference = float(np.mean(differences))
    sample_sd = float(np.std(differences, ddof=1))
    if np.all(differences == differences[0]):
        t_statistic, t_p_value = (0.0, 1.0) if differences[0] == 0 else (
            float(np.copysign(np.inf, differences[0])),
            0.0,
        )
    else:
        t_statistic = mean_difference / (sample_sd / np.sqrt(differences.size))
        t_p_value = float(2.0 * stats.t.sf(abs(t_statistic), df=differences.size - 1))
    if np.all(differences == 0.0):
        wilcoxon_statistic, wilcoxon_p_value = 0.0, 1.0
    else:
        wilcoxon_result = stats.wilcoxon(
            differences,
            zero_method="wilcox",
            alternative="two-sided",
            method="auto",
        )
        wilcoxon_statistic = float(wilcoxon_result.statistic)
        wilcoxon_p_value = float(wilcoxon_result.pvalue)
    bootstrap_means = np.empty(bootstrap_resamples, dtype=np.float64)
    chunk_size = max(1, min(bootstrap_resamples, 2048))
    for start in range(0, bootstrap_resamples, chunk_size):
        stop = min(start + chunk_size, bootstrap_resamples)
        indices = rng.integers(0, differences.size, size=(stop - start, differences.size))
        bootstrap_means[start:stop] = differences[indices].mean(axis=1)
    ci_low, ci_high = np.quantile(bootstrap_means, (0.025, 0.975))
    return {
        "n_pairs": int(differences.size),
        "mean_reward_difference": mean_difference,
        "paired_t_statistic": t_statistic,
        "paired_t_p_value": t_p_value,
        "wilcoxon_statistic": wilcoxon_statistic,
        "wilcoxon_p_value": wilcoxon_p_value,
        "bootstrap_ci_95_low": float(ci_low),
        "bootstrap_ci_95_high": float(ci_high),
        "cohens_d_z": (
            mean_difference / sample_sd
            if sample_sd > 0
            else float(np.copysign(np.inf, mean_difference))
            if mean_difference != 0.0
            else 0.0
        ),
    }


def compare_per_layout_results(
    input_path: Path,
    output_path: Path,
    *,
    seed: int = 42,
    bootstrap_resamples: int = 10_000,
) -> list[dict[str, float | int | str]]:
    """Compare DFCN-DQN with baselines on shared ``(warm_k, layout_seed)`` pairs."""
    if bootstrap_resamples <= 0:
        raise ValueError("bootstrap_resamples must be positive")
    grouped: dict[str, dict[tuple[int, int], float]] = {}
    with Path(input_path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"policy", *PAIR_COLUMNS, REWARD_COLUMN}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Per-layout CSV missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            policy = row["policy"]
            key = (int(row["warm_k"]), int(row["layout_seed"]))
            if key in grouped.setdefault(policy, {}):
                raise ValueError(f"Duplicate validation layout for {policy}: {key}")
            grouped[policy][key] = float(row[REWARD_COLUMN])

    if "dfcn_dqn" not in grouped:
        raise ValueError("Per-layout CSV does not contain dfcn_dqn results")
    rng = np.random.default_rng(seed)
    raw: list[dict[str, float | int | str]] = []
    for baseline in BASELINE_POLICIES:
        if baseline not in grouped:
            raise ValueError(f"Per-layout CSV does not contain {baseline} results")
        matched = sorted(grouped["dfcn_dqn"].keys() & grouped[baseline].keys())
        differences = np.asarray(
            [grouped["dfcn_dqn"][key] - grouped[baseline][key] for key in matched],
            dtype=np.float64,
        )
        raw.append(
            {
                "baseline": baseline,
                **_paired_statistics(
                    differences,
                    rng=rng,
                    bootstrap_resamples=bootstrap_resamples,
                ),
            }
        )

    t_adjusted = _holm_adjust([float(row["paired_t_p_value"]) for row in raw])
    wilcoxon_adjusted = _holm_adjust([float(row["wilcoxon_p_value"]) for row in raw])
    for row, t_p, w_p in zip(raw, t_adjusted, wilcoxon_adjusted, strict=True):
        row["holm_t_p_value"] = t_p
        row["holm_wilcoxon_p_value"] = w_p

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=STAT_COLUMNS)
        writer.writeheader()
        writer.writerows(raw)
    return raw


def print_statistics_table(rows: list[dict[str, float | int | str]]) -> None:
    print(
        "Baseline          N   Mean ΔReward   Paired t p   Wilcoxon p   "
        "95% Bootstrap CI   d_z   Holm p(t/W)"
    )
    for row in rows:
        print(
            f"{row['baseline']:<17} {row['n_pairs']:>2} "
            f"{row['mean_reward_difference']:>13.4f} "
            f"{row['paired_t_p_value']:>12.4g} "
            f"{row['wilcoxon_p_value']:>12.4g} "
            f"[{row['bootstrap_ci_95_low']:.4f}, {row['bootstrap_ci_95_high']:.4f}] "
            f"{row['cohens_d_z']:>6.3f} "
            f"{row['holm_t_p_value']:.4g}/{row['holm_wilcoxon_p_value']:.4g}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ev-stats",
        description="Run paired statistical comparisons on warm-start rollouts.",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/env_config.yaml"))
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        base_dir = Path("outputs") / config.study_area.slug
        input_path = args.input or base_dir / "results_per_layout.csv"
        output_path = args.output or base_dir / "stats_comparison.csv"
        rows = compare_per_layout_results(input_path, output_path, seed=args.seed)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print_statistics_table(rows)
    print(f"Statistical comparison CSV: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
