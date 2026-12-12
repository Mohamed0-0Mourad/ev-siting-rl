"""Spatial dilated fully convolutional Q-network."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class DilatedResidualBlock(nn.Module):
    """Dilated residual spatial block with group normalization."""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                padding_mode="replicate",
            ),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                padding_mode="replicate",
            ),
            nn.GroupNorm(8, channels),
        )
        self.activation = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(x + self.block(x))


class DilatedFCNQNetwork(nn.Module):
    """Vanilla DFCN-DQN with a 2-tier spatial action map."""

    def __init__(
        self,
        in_channels: int = 12,
        grid_size: int = 25,
        num_tiers: int = 2,
        hidden_channels: int = 64,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.num_tiers = num_tiers
        self.action_dim = num_tiers * grid_size * grid_size

        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels,
                32,
                kernel_size=3,
                padding=1,
                padding_mode="replicate",
            ),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, hidden_channels, kernel_size=1),
        )
        self.residual_blocks = nn.Sequential(
            DilatedResidualBlock(hidden_channels, dilation=1),
            DilatedResidualBlock(hidden_channels, dilation=2),
            DilatedResidualBlock(hidden_channels, dilation=4),
        )
        self.head = nn.Sequential(
            nn.Conv2d(hidden_channels, 32, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(32, num_tiers, kernel_size=1),
        )

    def forward(self, obs: Tensor) -> Tensor:
        features = self.residual_blocks(self.stem(obs))
        action_map = self.head(features)
        return action_map.reshape(-1, self.action_dim)

    def masked_q_values(self, obs: Tensor, mask: Tensor) -> Tensor:
        q_values = self.forward(obs)
        if mask.dtype != torch.bool:
            mask = mask.bool()
        return q_values.masked_fill(~mask, -1e9)

    def select_greedy_action(self, obs: Tensor, mask: Tensor) -> int:
        if obs.ndim == 3:
            obs = obs.unsqueeze(0)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        masked_q = self.masked_q_values(obs, mask)
        valid = mask[0].bool()
        if not bool(valid.any()):
            raise ValueError("Cannot select an action from an all-False mask")
        return int(masked_q.argmax(dim=1).item())
