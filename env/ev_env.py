"""Fast in-memory Gymnasium environment for dual-tier EV charger siting."""

from __future__ import annotations

import operator
import math
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from core.config import EnvConfig
from core.geo import GridSpec
from utils.io import TensorStore

ARRAY_NAMES = (
    "pop_norm",
    "poi_attractiveness",
    "road_corridor_density",
    "building_coverage_ratio",
    "substation_proximity",
    "feasibility_mask",
    "coord_x",
    "coord_y",
    "initial_demand_raw",
    "capex_tier1",
    "capex_tier2",
    "existing_tier1_count",
    "existing_tier2_count",
    "existing_stations",
)


class EVSitingEnv(gym.Env[np.ndarray, int]):
    """Constructive, budget-constrained dual-tier charger siting environment."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        config: EnvConfig,
        layers: dict[str, np.ndarray] | None = None,
        initial_budget: float | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.grid = GridSpec.from_config(config)
        if initial_budget is None:
            initial_budget = config.capex.total_budget
        if not math.isfinite(initial_budget) or initial_budget <= 0.0:
            raise ValueError("initial_budget must be a finite positive number")
        self.initial_budget = float(initial_budget)
        self.max_chargers_per_cell = config.max_chargers_per_cell
        self.max_steps = config.max_steps

        processed_dir = Path(config.paths.processed_dir) / config.study_area.slug
        if layers is None:
            store = TensorStore(processed_dir)
            layers = {name: store.load_layer(name) for name in ARRAY_NAMES}
        missing_layers = set(ARRAY_NAMES) - layers.keys()
        if missing_layers:
            raise ValueError(f"Missing processed tensors: {', '.join(sorted(missing_layers))}")
        self.layers: dict[str, np.ndarray] = {}
        for name in ARRAY_NAMES:
            array = np.asarray(layers[name])
            if array.shape != self.grid.shape:
                raise ValueError(
                    f"Tensor {name!r} has shape {array.shape}, expected {self.grid.shape}"
                )
            if array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError(f"Tensor {name!r} must be finite float32")
            self.layers[name] = array
        for name in ARRAY_NAMES[:6]:
            if np.any(self.layers[name] < 0.0) or np.any(self.layers[name] > 1.0):
                raise ValueError(f"Observation tensor {name!r} must be in [0, 1]")
        for name in ARRAY_NAMES[6:8]:
            if np.any(self.layers[name] < -1.0) or np.any(self.layers[name] > 1.0):
                raise ValueError(f"Coordinate tensor {name!r} must be in [-1, 1]")
        for name in (
            "initial_demand_raw",
            "capex_tier1",
            "capex_tier2",
            "existing_tier1_count",
            "existing_tier2_count",
        ):
            if np.any(self.layers[name] < 0.0):
                raise ValueError(f"Tensor {name!r} must be non-negative")

        self.num_cells = self.grid.num_cells
        self.num_actions = 2 * self.num_cells
        self.action_space = spaces.Discrete(self.num_actions)
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(12, *self.grid.shape),
            dtype=np.float32,
        )

        self._static_channels = np.stack(
            [self.layers[name] for name in ARRAY_NAMES[:8]], axis=0
        ).astype(np.float32, copy=False)
        self.initial_demand_raw = self.layers["initial_demand_raw"].copy()
        self.capex_tier1 = self.layers["capex_tier1"]
        self.capex_tier2 = self.layers["capex_tier2"]
        self.feasibility_mask = self.layers["feasibility_mask"] > 0.5
        self._initial_tier1_count = self.layers["existing_tier1_count"].copy()
        self._initial_tier2_count = self.layers["existing_tier2_count"].copy()
        self.demand_norm_scale = max(float(self.initial_demand_raw.max()), 1e-8)

        distances = self.grid.pairwise_distance_matrix()
        fusion = config.fusion
        self.capture_kernels = (
            fusion.eta_t1 * np.exp(-distances / fusion.lambda_t1_m),
            fusion.eta_t2 * np.exp(-distances / fusion.lambda_t2_m),
        )
        self._kernel_by_action = self.capture_kernels
        self._capex_by_tier = (self.capex_tier1.ravel(), self.capex_tier2.ravel())
        self.w_demand = config.w_demand
        self.w_capex = config.w_capex
        self.w_overlap = config.w_overlap
        self._reset_state()

    def _reset_state(self) -> None:
        self.current_demand = self.initial_demand_raw.copy()
        self.tier1_count = self._initial_tier1_count.copy()
        self.tier2_count = self._initial_tier2_count.copy()
        self.placed_tier1_count = np.zeros(self.grid.shape, dtype=np.float32)
        self.placed_tier2_count = np.zeros(self.grid.shape, dtype=np.float32)
        self.remaining_budget = self.initial_budget
        self.step_count = 0
        self.total_reward = 0.0
        self.warm_start_actions: list[int] = []

    def _observation(self) -> np.ndarray:
        dynamic = np.stack(
            [
                np.clip(self.current_demand / self.demand_norm_scale, 0.0, 1.0),
                np.clip(self.tier1_count / self.max_chargers_per_cell, 0.0, 1.0),
                np.clip(self.tier2_count / self.max_chargers_per_cell, 0.0, 1.0),
                np.full(
                    self.grid.shape,
                    self.remaining_budget / self.initial_budget,
                    dtype=np.float32,
                ),
            ],
            axis=0,
        ).astype(np.float32, copy=False)
        return np.concatenate((self._static_channels, dynamic), axis=0).astype(
            np.float32, copy=False
        )

    def action_masks(self) -> np.ndarray:
        """Return the validity mask for all tier-cell actions."""
        available_cells = (
            self.feasibility_mask
            & (self.tier1_count + self.tier2_count < self.max_chargers_per_cell)
        ).ravel()
        tier1_valid = available_cells & (self._capex_by_tier[0] <= self.remaining_budget)
        tier2_valid = available_cells & (self._capex_by_tier[1] <= self.remaining_budget)
        return np.concatenate((tier1_valid, tier2_valid)).astype(bool, copy=False)

    def _decode_action(self, action: int) -> tuple[int, int, int, int]:
        try:
            action_index = operator.index(action)
        except TypeError as exc:
            raise ValueError(f"Action must be an integer, got {action!r}") from exc
        if not 0 <= action_index < self.num_actions:
            raise ValueError(f"Action {action_index} is outside [0, {self.num_actions})")
        tier_idx, cell_idx = divmod(action_index, self.num_cells)
        row, col = divmod(cell_idx, self.grid.cols)
        return action_index, tier_idx, row, col

    def evaluate_action_metrics(self, action: int) -> tuple[float, float, float]:
        """Return marginal demand, CAPEX, and episode overlap without mutation."""
        self._decode_action(action)
        metrics = self.evaluate_actions_metrics(np.array([action], dtype=np.intp))
        return tuple(float(values[0]) for values in metrics)

    def evaluate_actions_metrics(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized, non-mutating metrics for a sequence of tier-cell actions."""
        action_indices = np.asarray(actions, dtype=np.intp).reshape(-1)
        if np.any(action_indices < 0) or np.any(action_indices >= self.num_actions):
            raise ValueError("Actions contain an index outside the discrete action space")
        tiers = action_indices // self.num_cells
        cells = action_indices % self.num_cells
        marginal = np.empty(action_indices.size, dtype=np.float64)
        overlap = np.empty(action_indices.size, dtype=np.float64)
        capex = np.empty(action_indices.size, dtype=np.float64)
        previous_served = self.initial_demand_raw - self.current_demand
        current_flat = self.current_demand.ravel()
        served_flat = previous_served.ravel()
        for tier_idx in (0, 1):
            selected = np.flatnonzero(tiers == tier_idx)
            if selected.size == 0:
                continue
            kernels = self._kernel_by_action[tier_idx][:, cells[selected]].T
            marginal[selected] = kernels @ current_flat
            overlap[selected] = (kernels @ served_flat) / self.demand_norm_scale
            capex[selected] = self._capex_by_tier[tier_idx][cells[selected]]
        return marginal, capex, overlap

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._reset_state()
        if options is not None and "warm_start_range" in options and "warm_start_actions" in options:
            raise ValueError("Specify only one of warm_start_range or warm_start_actions")
        if options is not None and "warm_start_range" in options:
            warm_start_range = options["warm_start_range"]
            if not isinstance(warm_start_range, (tuple, list)) or len(warm_start_range) != 2:
                raise ValueError(
                    'options["warm_start_range"] must be a (k_min, k_max) pair'
                )
            k_min, k_max = int(warm_start_range[0]), int(warm_start_range[1])
            if k_min < 0 or k_max < k_min:
                raise ValueError("warm_start_range must satisfy 0 <= k_min <= k_max")
            k = int(self.np_random.integers(k_min, k_max + 1))
            for _ in range(k):
                valid_actions = np.flatnonzero(self.action_masks())
                if valid_actions.size == 0:
                    break
                action = int(self.np_random.choice(valid_actions))
                self._apply_placement(action, account_episode=False)
                self.warm_start_actions.append(action)
        elif options is not None and "warm_start_actions" in options:
            actions = options["warm_start_actions"]
            if not isinstance(actions, (tuple, list)) or not actions:
                raise ValueError('options["warm_start_actions"] must be a non-empty sequence')
            for action in actions:
                action_index = operator.index(action)
                self._apply_placement(action_index, account_episode=False)
                self.warm_start_actions.append(action_index)
        return self._observation(), {"action_mask": self.action_masks()}

    def _apply_placement(
        self,
        action: int,
        *,
        account_episode: bool,
    ) -> tuple[float, float, float, dict[str, Any]]:
        """Apply exact transition physics once and optionally account episode totals."""
        action_index, tier_idx, row, col = self._decode_action(action)
        if not self.action_masks()[action_index]:
            raise ValueError(f"Action {action_index} is invalid in the current state")

        marginal_demand, capex, overlap_penalty = self.evaluate_action_metrics(action_index)
        cell_idx = action_index % self.num_cells
        kernel = self._kernel_by_action[tier_idx][:, cell_idx].reshape(self.grid.shape)
        self.remaining_budget -= capex
        self.current_demand *= 1.0 - kernel
        target_count = self.tier1_count if tier_idx == 0 else self.tier2_count
        placed_count = self.placed_tier1_count if tier_idx == 0 else self.placed_tier2_count
        target_count[row, col] += 1.0
        placed_count[row, col] += 1.0

        reward = (
            self.w_demand * (marginal_demand / self.demand_norm_scale)
            - self.w_capex * (capex / self.initial_budget)
            - self.w_overlap * overlap_penalty
        )
        total_captured_demand = float(
            np.sum(self.initial_demand_raw - self.current_demand, dtype=np.float64)
        )
        if account_episode:
            self.step_count += 1
            self.total_reward += reward

        tier = tier_idx + 1
        info = {
            "row": row,
            "col": col,
            "tier": tier,
            "tier_label": (
                self.config.tiers.tier_1_ac.name
                if tier_idx == 0
                else self.config.tiers.tier_2_dc.name
            ),
            "capex": capex,
            "marginal_demand": marginal_demand,
            "overlap_penalty": overlap_penalty,
            "remaining_budget": self.remaining_budget,
            "total_captured_demand": total_captured_demand,
        }
        return reward, marginal_demand, capex, info

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action_index, tier_idx, row, col = self._decode_action(action)
        masks = self.action_masks()
        if not masks[action_index]:
            raise ValueError(f"Action {action_index} is invalid in the current state")
        reward, _, _, info = self._apply_placement(
            action_index, account_episode=True
        )
        terminated = bool(
            self.step_count >= self.max_steps or not np.any(self.action_masks())
        )
        return self._observation(), float(reward), terminated, False, info

    def render(self) -> str:
        """Return a compact textual state summary."""
        return (
            f"step={self.step_count}, remaining_budget={self.remaining_budget:.2f}, "
            f"captured_demand={float(np.sum(self.initial_demand_raw - self.current_demand)):.4f}"
        )
