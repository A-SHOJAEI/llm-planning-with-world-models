"""Value head for scoring predicted trajectories.

A small MLP trained to predict trajectory returns from RSSM latent features.
Used by the planning loop to score candidate action sequences.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional


class TrajectoryValueHead(nn.Module):
    """Scores predicted trajectories by estimating expected returns.

    Takes a sequence of RSSM features from the world model simulator
    and predicts the total discounted return.
    """

    def __init__(
        self,
        state_dim: int = 1088,  # deter_dim + stoch_dim * stoch_classes
        hidden_dim: int = 256,
        num_layers: int = 3,
    ):
        super().__init__()

        # Per-step feature processor
        layers = []
        in_dim = state_dim
        for _ in range(num_layers - 1):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.SiLU(),
                nn.LayerNorm(hidden_dim),
            ])
            in_dim = hidden_dim

        self.step_encoder = nn.Sequential(*layers)

        # Temporal aggregation with attention
        self.temporal_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            batch_first=True,
        )
        self.temporal_norm = nn.LayerNorm(hidden_dim)

        # Value output
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        trajectory_features: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Score a batch of trajectories.

        Args:
            trajectory_features: (N, H, state_dim) RSSM features per step.
            mask: (N, H) optional mask for variable-length trajectories.

        Returns:
            values: (N,) predicted returns for each trajectory.
        """
        N, H, _ = trajectory_features.shape

        # Encode each step
        step_embeds = self.step_encoder(trajectory_features)  # (N, H, hidden)

        # Temporal attention for context-aware aggregation
        attn_out, _ = self.temporal_attn(step_embeds, step_embeds, step_embeds)
        step_embeds = self.temporal_norm(step_embeds + attn_out)

        # Mean pool over time steps
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).float()
            pooled = (step_embeds * mask_expanded).sum(1) / mask_expanded.sum(1).clamp(min=1)
        else:
            pooled = step_embeds.mean(dim=1)  # (N, hidden)

        # Predict value
        return self.value_head(pooled).squeeze(-1)  # (N,)

    def loss(
        self,
        trajectory_features: torch.Tensor,
        target_returns: torch.Tensor,
    ) -> torch.Tensor:
        """Compute training loss.

        Args:
            trajectory_features: (N, H, state_dim)
            target_returns: (N,) actual returns.

        Returns:
            Scalar MSE loss.
        """
        from dreamer_core.models.rssm import symlog
        predicted = self.forward(trajectory_features)
        return nn.functional.mse_loss(symlog(predicted), symlog(target_returns))
