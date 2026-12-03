"""Abstract base class for EV siting & sizing agents (RL and baselines)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class BaseSitingAgent(ABC):
    """Common interface for non-RL heuristics and Deep RL siting agents."""

    @abstractmethod
    def select_action(
        self,
        observation: dict[str, np.ndarray],
        action_mask: np.ndarray,
        deterministic: bool = False,
    ) -> int:
        """Select a valid discrete action given the current observation and mask."""

    @abstractmethod
    def save(self, path: Path | str) -> None:
        """Persist agent weights or configuration to disk."""

    @classmethod
    @abstractmethod
    def load(cls, path: Path | str) -> BaseSitingAgent:
        """Restore a previously saved agent from disk."""
