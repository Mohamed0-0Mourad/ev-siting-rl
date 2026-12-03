"""Gymnasium environment skeleton for Dual-Tier EV Charging Station Siting & Sizing."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from core.config import EnvConfig
from core.geo import GridSpec


class EVSitingEnv(gym.Env):
    """Constructive, budget-constrained Dual-Tier EV Siting & Sizing MDP skeleton.

    Action space encodes ``2 * num_cells`` discrete decisions:
      - ``0 .. num_cells - 1``: Tier 1 (Level 2 AC) at cell ``action``
      - ``num_cells .. 2 * num_cells - 1``: Tier 2 (DC Fast) at cell ``action - num_cells``
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        config: EnvConfig,
        layers: dict[str, np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.grid = GridSpec.from_config(config)
        self.layers = layers or {}

        self.num_tiers = 2
        self.num_actions = self.num_tiers * self.grid.num_cells
        self.action_space = spaces.Discrete(self.num_actions)

        rows, cols = self.grid.shape
        self.observation_space = spaces.Dict(
            {
                "grid": spaces.Box(
                    low=0.0,
                    high=np.inf,
                    shape=(4, rows, cols),
                    dtype=np.float32,
                ),
                "remaining_budget_ratio": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(1,),
                    dtype=np.float32,
                ),
            }
        )
        self._remaining_budget = float(config.capex.total_budget)

    def action_masks(self) -> np.ndarray:
        """Return boolean feasibility mask of shape ``(2 * grid.num_cells,)``."""
        return np.ones(self.num_actions, dtype=bool)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        self._remaining_budget = float(self.config.capex.total_budget)
        rows, cols = self.grid.shape
        obs = {
            "grid": np.zeros((4, rows, cols), dtype=np.float32),
            "remaining_budget_ratio": np.array([1.0], dtype=np.float32),
        }
        info: dict[str, Any] = {"action_mask": self.action_masks()}
        return obs, info

    def step(
        self, action: int
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        raise NotImplementedError("MDP transition dynamics will be implemented in the next phase.")
