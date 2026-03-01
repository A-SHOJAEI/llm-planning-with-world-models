"""Actor-Critic networks for DreamerV3.

The actor learns a policy from imagined trajectories.
The critic estimates value of imagined states using
lambda-returns with EMA slow-target updates.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .rssm import symlog


class Actor(nn.Module):
    """Actor network that maps model state to action distribution.

    Uses tanh-squashed Normal distribution for continuous actions
    bounded to [-1, 1].
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 400,
        num_layers: int = 4,
        dist: str = "trunc_normal",
        min_std: float = 0.1,
        max_std: float = 1.0,
        entropy_scale: float = 3e-4,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.dist_type = dist
        self.min_std = min_std
        self.max_std = max_std
        self.entropy_scale = entropy_scale

        layers = []
        for i in range(num_layers):
            d_in = state_dim if i == 0 else hidden_dim
            layers.extend([
                nn.Linear(d_in, hidden_dim),
                nn.SiLU(inplace=True),
                nn.LayerNorm(hidden_dim),
            ])

        self.net = nn.Sequential(*layers)
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.std_head = nn.Linear(hidden_dim, action_dim)

    def forward(self, state: torch.Tensor) -> torch.distributions.Distribution:
        """Map state to action distribution.

        Args:
            state: (B, state_dim) model state features.

        Returns:
            Action distribution that supports rsample().
        """
        h = self.net(state)
        mean = self.mean_head(h)
        std = self.std_head(h)

        # Bound std
        std = self.min_std + (self.max_std - self.min_std) * torch.sigmoid(std)

        if self.dist_type == "trunc_normal":
            # Tanh-squashed Normal: mean is squashed to [-1, 1]
            dist = torch.distributions.Normal(torch.tanh(mean), std)
            dist = torch.distributions.Independent(dist, 1)
        else:
            dist = torch.distributions.Normal(mean, std)
            dist = torch.distributions.Independent(dist, 1)

        return dist


class Critic(nn.Module):
    """Value critic with EMA slow-target updates."""

    def __init__(
        self,
        state_dim: int,
        hidden_dim: int = 400,
        num_layers: int = 4,
        slow_target_rate: float = 0.02,
    ):
        super().__init__()
        self.slow_target_rate = slow_target_rate

        layers = []
        for i in range(num_layers):
            d_in = state_dim if i == 0 else hidden_dim
            layers.extend([
                nn.Linear(d_in, hidden_dim),
                nn.SiLU(inplace=True),
                nn.LayerNorm(hidden_dim),
            ])
        layers.append(nn.Linear(hidden_dim, 1))

        self.net = nn.Sequential(*layers)

        # Slow target network (EMA)
        self.target_net = nn.Sequential(*[
            self._copy_layer(layer) for layer in layers
        ])
        self._update_target(rate=1.0)

        # Freeze target
        for p in self.target_net.parameters():
            p.requires_grad = False

    def _copy_layer(self, layer):
        """Deep copy a single layer."""
        import copy
        return copy.deepcopy(layer)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Predict value of state.

        Args:
            state: (..., state_dim)

        Returns:
            value: (...,) predicted values in symlog space.
        """
        return self.net(state).squeeze(-1)

    def target(self, state: torch.Tensor) -> torch.Tensor:
        """Predict value using slow target network."""
        return self.target_net(state).squeeze(-1)

    def _update_target(self, rate: Optional[float] = None):
        """EMA update of target network."""
        if rate is None:
            rate = self.slow_target_rate
        for p, tp in zip(self.net.parameters(), self.target_net.parameters()):
            tp.data.lerp_(p.data, rate)

    def loss(
        self,
        state: torch.Tensor,
        returns: torch.Tensor,
    ) -> torch.Tensor:
        """MSE loss against lambda-returns in symlog space.

        Args:
            state: (B, T, state_dim)
            returns: (B, T) target returns.

        Returns:
            Scalar loss.
        """
        pred = self.forward(state)
        target = symlog(returns)
        return F.mse_loss(pred, target)


def compute_lambda_returns(
    rewards: torch.Tensor,
    values: torch.Tensor,
    continues: torch.Tensor,
    discount: float = 0.997,
    lambda_: float = 0.95,
) -> torch.Tensor:
    """Compute TD(lambda) returns for imagined trajectories.

    Args:
        rewards:   (B, T) predicted rewards.
        values:    (B, T) predicted values (from target critic).
        continues: (B, T) predicted continue probabilities.
        discount:  Discount factor.
        lambda_:   Lambda for TD(lambda).

    Returns:
        returns: (B, T) lambda-returns.
    """
    B, T = rewards.shape
    returns = torch.zeros_like(rewards)

    last = values[:, -1]
    for t in reversed(range(T)):
        inp = rewards[:, t] + discount * continues[:, t] * (
            (1 - lambda_) * values[:, t] + lambda_ * last
        )
        returns[:, t] = inp
        last = inp

    return returns
