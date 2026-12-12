"""Replay buffer and vanilla action-masked DQN agent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from models.networks import DilatedFCNQNetwork


class MaskedReplayBuffer:
    """Fixed-capacity NumPy replay buffer for masked DQN transitions."""

    def __init__(
        self,
        capacity: int = 25_000,
        obs_shape: tuple[int, int, int] = (12, 25, 25),
        action_dim: int = 1250,
    ) -> None:
        self.capacity = int(capacity)
        self.obs_shape = obs_shape
        self.action_dim = action_dim
        self.observations = np.empty((capacity, *obs_shape), dtype=np.float32)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.next_observations = np.empty((capacity, *obs_shape), dtype=np.float32)
        self.dones = np.empty(capacity, dtype=np.float32)
        self.next_masks = np.empty((capacity, action_dim), dtype=np.bool_)
        self.position = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        next_mask: np.ndarray,
    ) -> None:
        index = self.position
        self.observations[index] = obs
        self.actions[index] = action
        self.rewards[index] = reward
        self.next_observations[index] = next_obs
        self.dones[index] = float(done)
        self.next_masks[index] = next_mask
        self.position = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        next_mask: np.ndarray,
    ) -> None:
        self.add(obs, action, reward, next_obs, done, next_mask)

    def __len__(self) -> int:
        return self.size

    def sample(
        self, batch_size: int, rng: np.random.Generator | None = None
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
    ]:
        sampler = rng if rng is not None else np.random.default_rng()
        indices = sampler.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.observations[indices].copy()),
            torch.from_numpy(self.actions[indices].copy()),
            torch.from_numpy(self.rewards[indices].copy()),
            torch.from_numpy(self.next_observations[indices].copy()),
            torch.from_numpy(self.dones[indices].copy()),
            torch.from_numpy(self.next_masks[indices].copy()),
        )


class VanillaDQNAgent:
    """Vanilla action-masked DQN with a hard-synchronized target network."""

    def __init__(
        self,
        obs_shape: tuple[int, int, int] = (12, 25, 25),
        action_dim: int = 1250,
        device: str = "cpu",
        capacity: int = 25_000,
        gamma: float = 0.99,
        lr: float = 3e-4,
        batch_size: int = 64,
    ) -> None:
        self.device = torch.device(device)
        self.obs_shape = obs_shape
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.gradient_steps = 0
        self.replay = MaskedReplayBuffer(
            capacity=capacity,
            obs_shape=obs_shape,
            action_dim=action_dim,
        )
        self.online_net = DilatedFCNQNetwork(
            in_channels=obs_shape[0],
            grid_size=obs_shape[1],
            num_tiers=2,
        ).to(self.device)
        self.target_net = DilatedFCNQNetwork(
            in_channels=obs_shape[0],
            grid_size=obs_shape[1],
            num_tiers=2,
        ).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.AdamW(
            self.online_net.parameters(),
            lr=lr,
            weight_decay=1e-4,
        )
        self.loss_fn = nn.SmoothL1Loss()

    def select_action(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        epsilon: float,
        rng: np.random.Generator | None = None,
    ) -> int:
        valid_actions = np.flatnonzero(np.asarray(mask, dtype=np.bool_))
        if valid_actions.size == 0:
            raise ValueError("Cannot select an action from an all-False mask")
        sampler = rng if rng is not None else np.random.default_rng()
        if float(epsilon) > 0.0 and float(sampler.random()) < float(epsilon):
            return int(sampler.choice(valid_actions))
        observation = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        action_mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        self.online_net.eval()
        with torch.no_grad():
            return self.online_net.select_greedy_action(observation, action_mask)

    def compute_targets(
        self,
        next_obs: Tensor,
        next_mask: Tensor,
        rewards: Tensor,
        dones: Tensor,
    ) -> Tensor:
        next_obs = next_obs.to(self.device)
        next_mask = next_mask.to(self.device).bool()
        rewards = rewards.to(self.device).float()
        dones = dones.to(self.device).float()
        valid_next = next_mask.any(dim=1)
        masked_next_q = torch.where(
            next_mask,
            self.target_net(next_obs),
            torch.full(
                (next_obs.shape[0], self.action_dim),
                -1e9,
                dtype=torch.float32,
                device=self.device,
            ),
        )
        max_next_q = torch.where(
            valid_next,
            masked_next_q.max(dim=1).values,
            torch.zeros_like(rewards),
        )
        return rewards + self.gamma * (1.0 - dones) * max_next_q

    def update(self, rng: np.random.Generator | None = None) -> Tensor:
        if len(self.replay) < self.batch_size:
            return torch.zeros((), dtype=torch.float32, device=self.device)
        obs, actions, rewards, next_obs, dones, next_mask = self.replay.sample(
            self.batch_size, rng=rng
        )
        obs = obs.to(self.device)
        actions = actions.to(self.device).long().unsqueeze(1)
        rewards = rewards.to(self.device)
        next_obs = next_obs.to(self.device)
        dones = dones.to(self.device)
        next_mask = next_mask.to(self.device)

        targets = self.compute_targets(next_obs, next_mask, rewards, dones)
        targets = targets.detach()
        selected = self.online_net(obs).gather(1, actions).squeeze(1)
        loss = self.loss_fn(selected, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        self.gradient_steps += 1
        if self.gradient_steps % 500 == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())
        return loss.detach()

    def save(self, path: Path | str) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "online_state_dict": self.online_net.state_dict(),
                "target_state_dict": self.target_net.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "gradient_steps": self.gradient_steps,
                "obs_shape": self.obs_shape,
                "action_dim": self.action_dim,
                "gamma": self.gamma,
                "batch_size": self.batch_size,
            },
            output,
        )

    def load(self, path: Path | str, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.online_net = self.online_net.to(self.device)
        self.target_net = self.target_net.to(self.device)
        checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
        self.online_net.load_state_dict(checkpoint["online_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.gradient_steps = int(checkpoint.get("gradient_steps", 0))
