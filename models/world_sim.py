"""World model simulator for LLM planning.

Wraps Project 1's trained RSSM as a lightweight simulator that the
planning loop can use to predict outcomes of proposed action sequences.

API:
    sim = WorldModelSimulator.from_checkpoint("dreamer_best.pt")
    results = sim.simulate(current_obs, action_sequences)
    # results.predicted_rewards: (N, H)
    # results.predicted_frames: (N, H, C, H, W) -- optional decoded frames
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SimulationResult:
    """Result of simulating action sequences through the world model."""
    predicted_rewards: torch.Tensor      # (N, H) rewards per step
    predicted_continues: torch.Tensor    # (N, H) continuation probs
    total_returns: torch.Tensor          # (N,) discounted cumulative rewards
    predicted_frames: Optional[torch.Tensor] = None  # (N, H, C, H, W) decoded images
    latent_states: Optional[dict] = None  # Raw RSSM states for value head


class WorldModelSimulator(nn.Module):
    """Wraps DreamerV3's RSSM for action sequence simulation.

    The simulator:
    1. Encodes the current observation into RSSM state
    2. Rolls forward N candidate action sequences in parallel
    3. Predicts rewards and continuation probabilities
    4. Optionally decodes predicted states to images for LLM visual feedback
    """

    def __init__(
        self,
        action_dim: int = 7,
        image_size: int = 64,
        in_channels: int = 3,
        embed_dim: int = 1024,
        deter_dim: int = 512,
        stoch_dim: int = 32,
        stoch_classes: int = 32,
        hidden_dim: int = 512,
        cnn_depth: int = 48,
        discount: float = 0.997,
    ):
        super().__init__()
        self.discount = discount
        self.action_dim = action_dim

        # Import and create world model components
        from dreamer_core.models.rssm import RSSM
        from dreamer_core.models.encoder_decoder import ConvEncoder, ConvDecoder, MLPHead

        state_dim = deter_dim + stoch_dim * stoch_classes

        self.encoder = ConvEncoder(
            in_channels=in_channels,
            depth=cnn_depth,
            embed_dim=embed_dim,
        )
        self.rssm = RSSM(
            action_dim=action_dim,
            embed_dim=embed_dim,
            deter_dim=deter_dim,
            stoch_dim=stoch_dim,
            stoch_classes=stoch_classes,
            hidden_dim=hidden_dim,
        )
        self.decoder = ConvDecoder(
            state_dim=state_dim,
            out_channels=in_channels,
            depth=cnn_depth,
            image_size=image_size,
        )
        self.reward_head = MLPHead(
            input_dim=state_dim,
            output_dim=1,
            hidden_dim=hidden_dim,
            num_layers=4,
            dist="symlog",
        )
        self.continue_head = MLPHead(
            input_dim=state_dim,
            output_dim=1,
            hidden_dim=hidden_dim,
            num_layers=4,
            dist="binary",
        )

        self._current_state: Optional[Dict[str, torch.Tensor]] = None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        device: str = "cpu",
        **kwargs,
    ) -> "WorldModelSimulator":
        """Load world model from a DreamerV3 checkpoint.

        Args:
            checkpoint_path: Path to DreamerV3 checkpoint (.pt file).
            device: Device to load onto.
            **kwargs: Override default config values.
        """
        from dreamer_core.models.agent import DreamerV3

        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

        # Create simulator and load matching weights
        sim = cls(**kwargs).to(device)

        # Map DreamerV3 state dict keys to simulator keys
        sim_dict = sim.state_dict()
        matched = {}
        for key in sim_dict:
            if key in state_dict:
                matched[key] = state_dict[key]
            else:
                logger.warning(f"Missing key in checkpoint: {key}")

        sim.load_state_dict(matched, strict=False)
        sim.eval()
        logger.info(f"Loaded world model from {checkpoint_path}")
        return sim

    @torch.no_grad()
    def encode_observation(
        self,
        obs: torch.Tensor,
        prev_action: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Encode current observation into RSSM state.

        Args:
            obs: (1, C, H, W) current observation in [0, 1].
            prev_action: (1, action_dim) previous action. Zeros if None.

        Returns:
            RSSM posterior state dict.
        """
        device = obs.device

        if self._current_state is None:
            self._current_state = self.rssm.initial_state(1, device)

        if prev_action is None:
            prev_action = torch.zeros(1, self.action_dim, device=device)

        embed = self.encoder(obs)
        prior = self.rssm.prior_step(self._current_state, prev_action)
        post = self.rssm.posterior_step(prior, embed)
        self._current_state = post

        return post

    @torch.no_grad()
    def simulate(
        self,
        start_state: Dict[str, torch.Tensor],
        action_sequences: torch.Tensor,
        decode_frames: bool = False,
    ) -> SimulationResult:
        """Simulate multiple action sequences from a starting state.

        Args:
            start_state: RSSM state dict with (1, ...) tensors.
            action_sequences: (N, H, action_dim) — N candidate sequences, H steps each.
            decode_frames: Whether to decode predicted states to images.

        Returns:
            SimulationResult with predictions for each candidate.
        """
        N, H, A = action_sequences.shape
        device = action_sequences.device

        # Expand starting state to N candidates
        state = {k: v.expand(N, *v.shape[1:]).contiguous() for k, v in start_state.items()}

        all_rewards = []
        all_continues = []
        all_frames = [] if decode_frames else None
        all_features = []

        for t in range(H):
            action = action_sequences[:, t]  # (N, A)

            # Step world model forward
            state = self.rssm.prior_step(state, action)

            # Get features
            features = self.rssm.get_features(state)  # (N, state_dim)
            all_features.append(features)

            # Predict rewards and continues
            reward = self.reward_head.predict(features)  # (N,)
            cont = torch.sigmoid(self.continue_head(features).squeeze(-1))  # (N,)

            all_rewards.append(reward)
            all_continues.append(cont)

            # Optionally decode frames
            if decode_frames:
                frame = self.decoder(features)  # (N, C, H, W)
                all_frames.append(frame)

        # Stack predictions
        rewards = torch.stack(all_rewards, dim=1)  # (N, H)
        continues = torch.stack(all_continues, dim=1)  # (N, H)

        # Compute discounted returns
        returns = torch.zeros(N, device=device)
        discount_factor = 1.0
        for t in range(H):
            returns += discount_factor * rewards[:, t]
            discount_factor *= self.discount * continues[:, t].mean().item()

        result = SimulationResult(
            predicted_rewards=rewards,
            predicted_continues=continues,
            total_returns=returns,
        )

        if decode_frames:
            result.predicted_frames = torch.stack(all_frames, dim=1)  # (N, H, C, H, W)

        # Store features for value head
        result.latent_states = torch.stack(all_features, dim=1)  # (N, H, state_dim)

        return result

    def reset(self):
        """Reset internal state for new episode."""
        self._current_state = None
