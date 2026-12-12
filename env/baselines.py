"""Non-RL baseline policies and reproducible rollout recording."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from env.ev_env import EVSitingEnv
from utils.seed import set_global_seed


@runtime_checkable
class BasePolicy(Protocol):
    """Minimal interface shared by baseline and learned policies."""

    def select_action(self, env: EVSitingEnv) -> int:
        """Choose an action from the environment's currently valid actions."""


class RandomValidPolicy:
    """Uniformly sample a valid action using an owned NumPy generator."""

    name = "random"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(self.seed if seed is None else seed)

    def select_action(self, env: EVSitingEnv) -> int:
        valid_actions = np.flatnonzero(env.action_masks())
        if valid_actions.size == 0:
            raise RuntimeError("No valid actions remain")
        return int(self._rng.choice(valid_actions))


class RewardGreedyPolicy:
    """Select the valid action with the highest immediate environment reward."""

    name = "reward_greedy"

    def select_action(self, env: EVSitingEnv) -> int:
        valid_actions = np.flatnonzero(env.action_masks())
        if valid_actions.size == 0:
            raise RuntimeError("No valid actions remain")
        marginal, capex, overlap = env.evaluate_actions_metrics(valid_actions)
        reward = (
            env.w_demand * (marginal / env.demand_norm_scale)
            - env.w_capex * (capex / env.initial_budget)
            - env.w_overlap * overlap
        )
        return int(valid_actions[int(np.argmax(reward))])


class EfficiencyGreedyPolicy:
    """Select the valid action with the highest marginal demand per CAPEX."""

    name = "efficiency_greedy"

    def select_action(self, env: EVSitingEnv) -> int:
        valid_actions = np.flatnonzero(env.action_masks())
        if valid_actions.size == 0:
            raise RuntimeError("No valid actions remain")
        marginal, capex, _ = env.evaluate_actions_metrics(valid_actions)
        efficiency = marginal / np.maximum(capex, 1e-8)
        return int(valid_actions[int(np.argmax(efficiency))])


class GreedyDQNPolicy:
    """Canonical greedy rollout adapter for a DQN agent."""

    name = "dfcn_dqn"

    def __init__(self, agent: object) -> None:
        self.agent = agent

    def select_action(self, env: EVSitingEnv) -> int:
        return int(
            self.agent.select_action(
                env._observation(),
                env.action_masks(),
                epsilon=0.0,
            )
        )


@dataclass(frozen=True)
class RolloutResult:
    """Recorded policy trajectory and grid arrays needed for analysis/export."""

    policy_name: str
    seed: int
    trajectory: tuple[dict[str, Any], ...]
    initial_demand: np.ndarray
    residual_demand: np.ndarray
    captured_demand: np.ndarray
    capex_tier1: np.ndarray
    capex_tier2: np.ndarray
    existing_tier1: np.ndarray
    existing_tier2: np.ndarray
    placed_tier1: np.ndarray
    placed_tier2: np.ndarray
    feasibility_mask: np.ndarray
    total_capex: float
    total_captured_demand: float
    coverage_percent: float
    total_reward: float
    initial_budget: float
    remaining_budget: float
    stations_tier1: int
    stations_tier2: int
    lambda_t1_m: float
    lambda_t2_m: float


def _policy_name(policy: BasePolicy) -> str:
    return str(getattr(policy, "name", policy.__class__.__name__.lower()))


def run_episode(
    env: EVSitingEnv,
    policy: BasePolicy,
    seed: int | None = None,
    reset_options: dict[str, Any] | None = None,
    seed_global_rng: bool = True,
) -> RolloutResult:
    """Run one policy episode and return its complete step and grid results."""
    effective_seed = seed
    if effective_seed is None:
        effective_seed = policy.seed if isinstance(policy, RandomValidPolicy) else env.config.seed
    if seed_global_rng:
        set_global_seed(effective_seed)
    if isinstance(policy, RandomValidPolicy):
        policy.reset(effective_seed)

    observation, _ = env.reset(seed=effective_seed, options=reset_options)
    trajectory: list[dict[str, Any]] = []
    terminated = False
    while not terminated and np.any(env.action_masks()):
        action = policy.select_action(env)
        observation, reward, terminated, _, info = env.step(action)
        trajectory.append(
            {
                "step": env.step_count,
                "action": action,
                "observation": observation.copy(),
                "reward": reward,
                **info,
            }
        )

    captured = env.initial_demand_raw - env.current_demand
    initial_total = float(np.sum(env.initial_demand_raw, dtype=np.float64))
    captured_total = float(np.sum(captured, dtype=np.float64))
    total_capex = env.initial_budget - env.remaining_budget
    return RolloutResult(
        policy_name=_policy_name(policy),
        seed=effective_seed,
        trajectory=tuple(trajectory),
        initial_demand=env.initial_demand_raw.copy(),
        residual_demand=env.current_demand.copy(),
        captured_demand=captured.copy(),
        capex_tier1=env.capex_tier1.copy(),
        capex_tier2=env.capex_tier2.copy(),
        existing_tier1=env.layers["existing_tier1_count"].copy(),
        existing_tier2=env.layers["existing_tier2_count"].copy(),
        placed_tier1=env.placed_tier1_count.copy(),
        placed_tier2=env.placed_tier2_count.copy(),
        feasibility_mask=env.feasibility_mask.astype(np.float32),
        total_capex=float(total_capex),
        total_captured_demand=captured_total,
        coverage_percent=100.0 * captured_total / initial_total if initial_total > 0 else 0.0,
        total_reward=float(env.total_reward),
        initial_budget=env.initial_budget,
        remaining_budget=env.remaining_budget,
        stations_tier1=int(np.sum(env.placed_tier1_count)),
        stations_tier2=int(np.sum(env.placed_tier2_count)),
        lambda_t1_m=env.config.fusion.lambda_t1_m,
        lambda_t2_m=env.config.fusion.lambda_t2_m,
    )
