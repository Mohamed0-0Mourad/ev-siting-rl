"""Smoothed diagnostics for one or more episodic training CSVs."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _ema(values: np.ndarray, span: int) -> np.ndarray:
    output = np.full(values.shape, np.nan, dtype=np.float64)
    alpha = 2.0 / (span + 1.0)
    previous = np.nan
    for index, value in enumerate(values):
        if np.isfinite(value):
            previous = value if not np.isfinite(previous) else alpha * value + (1.0 - alpha) * previous
            output[index] = previous
    return output


def _rolling_quantiles(
    values: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lower = np.full(values.shape, np.nan, dtype=np.float64)
    median = np.full(values.shape, np.nan, dtype=np.float64)
    upper = np.full(values.shape, np.nan, dtype=np.float64)
    half = window // 2
    for index in range(values.size):
        sample = values[max(0, index - half) : min(values.size, index + half + 1)]
        sample = sample[np.isfinite(sample)]
        if sample.size:
            lower[index], median[index], upper[index] = np.quantile(
                sample, (0.25, 0.5, 0.75)
            )
    return lower, median, upper


def _mean_std(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(matrix)
    count = valid.sum(axis=0)
    totals = np.where(valid, matrix, 0.0).sum(axis=0)
    mean = np.divide(
        totals,
        count,
        out=np.full(totals.shape, np.nan, dtype=np.float64),
        where=count > 0,
    )
    squared_errors = np.where(valid, (matrix - mean[None, :]) ** 2, 0.0).sum(axis=0)
    std = np.sqrt(
        np.divide(
            squared_errors,
            count,
            out=np.full(totals.shape, np.nan, dtype=np.float64),
            where=count > 0,
        )
    )
    return mean, std


def _rows_to_series(rows: list[dict[str, str]], phase: str, column: str) -> dict[int, float]:
    return {
        int(row["episode"]): float(row[column])
        for row in rows
        if row["phase"] == phase and row.get(column, "") not in ("", "None")
    }


def plot_training_diagnostics(
    csv_paths: Sequence[Path],
    output_path: Path,
    *,
    epsilon_decay_episodes: int,
    eval_stride: int = 50,
    eval_ema_span: int = 4,
    reward_ema_span: int = 30,
    rolling_window: int = 35,
) -> Path:
    """Plot raw/smoothed reward, warm-k-centered reward, and sampled evaluation."""
    if not csv_paths:
        raise ValueError("At least one training CSV is required")
    if min(eval_stride, eval_ema_span, reward_ema_span, rolling_window) <= 0:
        raise ValueError("Plot strides, spans, and windows must be positive")
    datasets = [_read_rows(Path(path)) for path in csv_paths]
    train_data = [
        {
            int(row["episode"]): row
            for row in rows
            if row["phase"] == "train"
        }
        for rows in datasets
    ]
    episodes = np.asarray(
        sorted({episode for dataset in train_data for episode in dataset}),
        dtype=np.int64,
    )
    if episodes.size == 0:
        raise ValueError("Training CSVs contain no training episodes")
    episode_index = {int(episode): index for index, episode in enumerate(episodes)}
    rewards = np.full((len(datasets), episodes.size), np.nan, dtype=np.float64)
    warm_ks = np.full((len(datasets), episodes.size), np.nan, dtype=np.float64)
    for seed_index, dataset in enumerate(train_data):
        for episode, row in dataset.items():
            idx = episode_index[episode]
            rewards[seed_index, idx] = float(row["episode_reward"])
            warm_ks[seed_index, idx] = int(row["warm_k"])

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    ax_reward, ax_centered, ax_eval = axes
    for seed_index, values in enumerate(rewards):
        ax_reward.plot(
            episodes,
            values,
            color="#64748b",
            alpha=0.2,
            linewidth=0.8,
            label="Raw episode reward" if seed_index == 0 else None,
        )
    ema_matrix = np.vstack([_ema(values, reward_ema_span) for values in rewards])
    ema_mean, ema_std = _mean_std(ema_matrix)
    ax_reward.plot(
        episodes,
        ema_mean,
        color="#1d4ed8",
        linewidth=2,
        label=f"EMA ({reward_ema_span})",
    )
    if len(datasets) > 1:
        ax_reward.fill_between(
            episodes,
            ema_mean - ema_std,
            ema_mean + ema_std,
            color="#1d4ed8",
            alpha=0.16,
            label="Across-seed ±1 SD",
        )
    q25 = np.full(rewards.shape, np.nan)
    medians = np.full(rewards.shape, np.nan)
    q75 = np.full(rewards.shape, np.nan)
    for seed_index, values in enumerate(rewards):
        q25[seed_index], medians[seed_index], q75[seed_index] = _rolling_quantiles(
            values, rolling_window
        )
    band_low, _ = _mean_std(q25)
    band_mid, _ = _mean_std(medians)
    band_high, _ = _mean_std(q75)
    ax_reward.fill_between(
        episodes,
        band_low,
        band_high,
        color="#93c5fd",
        alpha=0.3,
        label=f"Rolling IQR ({rolling_window})",
    )
    ax_reward.plot(
        episodes, band_mid, color="#2563eb", linewidth=1.2, linestyle="--", label="Rolling median"
    )
    ax_reward.axvline(
        epsilon_decay_episodes,
        color="#b91c1c",
        linestyle=":",
        linewidth=1.2,
        label=f"Epsilon floor ({epsilon_decay_episodes})",
    )
    ax_reward.set_title("Training Reward")
    ax_reward.set_xlabel("Episode")
    ax_reward.set_ylabel("Reward")
    ax_reward.legend(loc="best", fontsize="small")
    ax_reward.grid(alpha=0.25)

    colors = plt.get_cmap("viridis")(np.linspace(0.05, 0.95, 6))
    for k, color in zip(range(1, 7), colors, strict=True):
        centered = np.full(rewards.shape, np.nan)
        for seed_index in range(len(datasets)):
            mask = warm_ks[seed_index] == k
            if np.any(mask):
                centered[seed_index, mask] = (
                    rewards[seed_index, mask]
                    - np.nanmedian(rewards[seed_index, mask])
                )
                ax_centered.scatter(
                    episodes[mask],
                    centered[seed_index, mask],
                    color=color,
                    alpha=0.12,
                    s=9,
                )
        centered_ema = np.vstack(
            [_ema(values, reward_ema_span) for values in centered]
        )
        mean, std = _mean_std(centered_ema)
        if np.any(np.isfinite(mean)):
            ax_centered.plot(episodes, mean, color=color, linewidth=1.5, label=f"k={k}")
            if len(datasets) > 1:
                ax_centered.fill_between(
                    episodes, mean - std, mean + std, color=color, alpha=0.10
                )
    ax_centered.axhline(0.0, color="#64748b", linewidth=0.8)
    ax_centered.axvline(
        epsilon_decay_episodes, color="#b91c1c", linestyle=":", linewidth=1.2
    )
    ax_centered.set_title("Reward Centered Within Warm-k")
    ax_centered.set_xlabel("Episode")
    ax_centered.set_ylabel("Reward − same-k median")
    ax_centered.legend(loc="best", fontsize="small", ncol=2)
    ax_centered.grid(alpha=0.25)

    eval_maps = [
        (
            _rows_to_series(rows, "eval", "episode_reward"),
            _rows_to_series(rows, "eval", "coverage_pct"),
        )
        for rows in datasets
    ]
    all_eval_episodes = sorted(
        {
            episode
            for rewards_by_episode, coverage_by_episode in eval_maps
            for episode in rewards_by_episode.keys() & coverage_by_episode.keys()
            if episode % eval_stride == 0
        }
    )
    final_eval = max(
        (
            episode
            for rewards_by_episode, coverage_by_episode in eval_maps
            for episode in rewards_by_episode.keys() & coverage_by_episode.keys()
        ),
        default=None,
    )
    if final_eval is not None and final_eval not in all_eval_episodes:
        all_eval_episodes.append(final_eval)
        all_eval_episodes.sort()
    if all_eval_episodes:
        eval_reward = np.full((len(datasets), len(all_eval_episodes)), np.nan)
        eval_coverage = np.full_like(eval_reward, np.nan)
        for seed_index, (reward_values, coverage_values) in enumerate(eval_maps):
            eval_reward[seed_index] = [
                reward_values.get(episode, np.nan) for episode in all_eval_episodes
            ]
            eval_coverage[seed_index] = [
                coverage_values.get(episode, np.nan) for episode in all_eval_episodes
            ]
        reward_smooth = np.vstack(
            [_ema(values, eval_ema_span) for values in eval_reward]
        )
        coverage_smooth = np.vstack(
            [_ema(values, eval_ema_span) for values in eval_coverage]
        )
        reward_mean, reward_std = _mean_std(reward_smooth)
        coverage_mean, coverage_std = _mean_std(coverage_smooth)
        eval_x = np.asarray(all_eval_episodes)
        ax_eval.plot(
            eval_x, reward_mean, color="#dc2626", marker="o", label="Eval reward EMA"
        )
        ax_eval.fill_between(
            eval_x,
            reward_mean - reward_std,
            reward_mean + reward_std,
            color="#dc2626",
            alpha=0.15,
            label="Reward ±1 SD",
        )
        coverage_ax = ax_eval.twinx()
        coverage_ax.plot(
            eval_x,
            coverage_mean,
            color="#059669",
            marker="s",
            label="Eval coverage EMA",
        )
        coverage_ax.fill_between(
            eval_x,
            coverage_mean - coverage_std,
            coverage_mean + coverage_std,
            color="#059669",
            alpha=0.12,
        )
        coverage_ax.set_ylabel("Coverage (%)", color="#047857")
        lines, labels = ax_eval.get_legend_handles_labels()
        cov_lines, cov_labels = coverage_ax.get_legend_handles_labels()
        ax_eval.legend(lines + cov_lines, labels + cov_labels, loc="best", fontsize="small")
    ax_eval.set_title(f"Canonical Evaluation (stride {eval_stride}, EMA {eval_ema_span})")
    ax_eval.set_xlabel("Episode")
    ax_eval.set_ylabel("Reward")
    ax_eval.grid(alpha=0.25)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path
