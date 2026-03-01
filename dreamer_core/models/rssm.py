"""Recurrent State-Space Model (RSSM) for DreamerV3.

The RSSM is the core world model component. It maintains a latent state
composed of:
  - Deterministic state h (deter_dim): output of a GRU
  - Stochastic state z (stoch_dim * stoch_classes): categorical distribution

Key operations:
  - prior:     h_t, action -> h_{t+1}, z_{t+1}_prior   (imagination)
  - posterior:  h_{t+1}, obs_embed -> z_{t+1}_post      (observation update)
  - observe:   full sequence processing with teacher forcing
  - imagine:   multi-step rollout using only the prior (no observations)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Symmetric logarithm transform: sign(x) * ln(|x| + 1)."""
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: torch.Tensor) -> torch.Tensor:
    """Inverse of symlog."""
    return torch.sign(x) * (torch.exp(x.abs()) - 1)


class NormedGRUCell(nn.Module):
    """GRU cell with LayerNorm for training stability (DreamerV3 style).

    Applies LayerNorm to the candidate hidden state computation,
    following the DreamerV3 approach of normalizing recurrent units.
    """

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.linear_iz = nn.Linear(input_dim, hidden_dim)
        self.linear_hz = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.linear_ir = nn.Linear(input_dim, hidden_dim)
        self.linear_hr = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.linear_in = nn.Linear(input_dim, hidden_dim)
        self.linear_hn = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        z = torch.sigmoid(self.linear_iz(x) + self.linear_hz(h))
        r = torch.sigmoid(self.linear_ir(x) + self.linear_hr(h))
        n = torch.tanh(self.norm(self.linear_in(x) + r * self.linear_hn(h)))
        h_new = (1 - z) * h + z * n
        return h_new


class RSSM(nn.Module):
    """Recurrent State-Space Model with categorical stochastic states.

    State = (h, z) where:
        h: deterministic recurrent state [deter_dim]
        z: stochastic state as one-hot categoricals [stoch_dim * stoch_classes]
    """

    def __init__(
        self,
        action_dim: int,
        embed_dim: int = 1024,
        deter_dim: int = 512,
        stoch_dim: int = 32,
        stoch_classes: int = 32,
        hidden_dim: int = 512,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim
        self.stoch_classes = stoch_classes
        self.stoch_size = stoch_dim * stoch_classes
        self.hidden_dim = hidden_dim

        # Pre-GRU MLP: projects (z, action) -> input for GRU
        self.pre_gru = nn.Sequential(
            nn.Linear(self.stoch_size + action_dim, hidden_dim),
            nn.SiLU(),
        )

        # Recurrent core
        self.gru = NormedGRUCell(hidden_dim, deter_dim)

        # Prior: h -> z_prior logits
        self.prior_mlp = nn.Sequential(
            nn.Linear(deter_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, stoch_dim * stoch_classes),
        )

        # Posterior: (h, embed) -> z_post logits
        self.posterior_mlp = nn.Sequential(
            nn.Linear(deter_dim + embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, stoch_dim * stoch_classes),
        )

    def initial_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        """Return zero-initialized state."""
        return {
            "deter": torch.zeros(batch_size, self.deter_dim, device=device),
            "stoch": torch.zeros(batch_size, self.stoch_size, device=device),
            "logits": torch.zeros(batch_size, self.stoch_dim, self.stoch_classes, device=device),
        }

    def _get_stoch(self, logits: torch.Tensor) -> torch.Tensor:
        """Sample stochastic state from categorical logits using straight-through.

        Args:
            logits: (B, stoch_dim, stoch_classes)

        Returns:
            stoch: (B, stoch_dim * stoch_classes) one-hot flattened
        """
        dist = torch.distributions.OneHotCategoricalStraightThrough(logits=logits)
        sample = dist.rsample()  # (B, stoch_dim, stoch_classes)
        return sample.reshape(-1, self.stoch_size)

    def prior_step(
        self, prev_state: Dict[str, torch.Tensor], action: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """One-step prior prediction (for imagination).

        Args:
            prev_state: Previous state dict with 'deter' and 'stoch'.
            action: (B, action_dim) action taken.

        Returns:
            New state dict with prior-predicted stochastic state.
        """
        # Project (stoch, action) -> GRU input
        x = self.pre_gru(torch.cat([prev_state["stoch"], action], dim=-1))

        # Update deterministic state
        deter = self.gru(x, prev_state["deter"])

        # Predict prior stochastic state
        logits = self.prior_mlp(deter).reshape(-1, self.stoch_dim, self.stoch_classes)
        stoch = self._get_stoch(logits)

        return {"deter": deter, "stoch": stoch, "logits": logits}

    def posterior_step(
        self, prior_state: Dict[str, torch.Tensor], obs_embed: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Compute posterior given prior state and observation embedding.

        Args:
            prior_state: State after prior_step (has 'deter').
            obs_embed: (B, embed_dim) observation embedding.

        Returns:
            Updated state with posterior stochastic state.
        """
        x = torch.cat([prior_state["deter"], obs_embed], dim=-1)
        logits = self.posterior_mlp(x).reshape(-1, self.stoch_dim, self.stoch_classes)
        stoch = self._get_stoch(logits)

        return {
            "deter": prior_state["deter"],
            "stoch": stoch,
            "logits": logits,
        }

    def observe(
        self,
        obs_embeds: torch.Tensor,
        actions: torch.Tensor,
        state: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Process a sequence of observations with teacher forcing.

        Args:
            obs_embeds: (B, T, embed_dim)
            actions:    (B, T, action_dim)
            state:      Initial state dict.

        Returns:
            posts:  Dict of posterior states, each (B, T, ...)
            priors: Dict of prior states, each (B, T, ...)
        """
        B, T, _ = obs_embeds.shape

        post_deters, post_stochs, post_logits = [], [], []
        prior_deters, prior_stochs, prior_logits = [], [], []

        for t in range(T):
            # Prior step
            prior = self.prior_step(state, actions[:, t])
            prior_deters.append(prior["deter"])
            prior_stochs.append(prior["stoch"])
            prior_logits.append(prior["logits"])

            # Posterior step
            post = self.posterior_step(prior, obs_embeds[:, t])
            post_deters.append(post["deter"])
            post_stochs.append(post["stoch"])
            post_logits.append(post["logits"])

            # Use posterior for next step (teacher forcing)
            state = post

        posts = {
            "deter": torch.stack(post_deters, dim=1),
            "stoch": torch.stack(post_stochs, dim=1),
            "logits": torch.stack(post_logits, dim=1),
        }
        priors = {
            "deter": torch.stack(prior_deters, dim=1),
            "stoch": torch.stack(prior_stochs, dim=1),
            "logits": torch.stack(prior_logits, dim=1),
        }

        return posts, priors

    def imagine(
        self,
        state: Dict[str, torch.Tensor],
        policy: nn.Module,
        horizon: int,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """Roll out in imagination using the prior and a policy.

        Args:
            state: Starting state (from posterior).
            policy: Module that maps model_state -> action distribution.
            horizon: Number of imagination steps.

        Returns:
            states: Dict of imagined states, each (B, horizon, ...)
            actions: (B, horizon, action_dim) sampled actions.
        """
        deters, stochs, logits_list = [], [], []
        action_list = []

        for _ in range(horizon):
            model_state = self.get_features(state)
            action = policy(model_state).rsample()
            action_list.append(action)

            state = self.prior_step(state, action)
            deters.append(state["deter"])
            stochs.append(state["stoch"])
            logits_list.append(state["logits"])

        states = {
            "deter": torch.stack(deters, dim=1),
            "stoch": torch.stack(stochs, dim=1),
            "logits": torch.stack(logits_list, dim=1),
        }
        actions = torch.stack(action_list, dim=1)

        return states, actions

    def get_features(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Concatenate deterministic and stochastic state for downstream use."""
        return torch.cat([state["deter"], state["stoch"]], dim=-1)

    def kl_loss(
        self,
        post_logits: torch.Tensor,
        prior_logits: torch.Tensor,
        free_nats: float = 1.0,
    ) -> torch.Tensor:
        """Compute KL divergence between posterior and prior categoricals.

        Uses free nats and the DreamerV3 KL balancing approach:
        0.8 * KL(sg(post) || prior) + 0.2 * KL(post || sg(prior))
        """
        post_dist = torch.distributions.OneHotCategorical(logits=post_logits)
        prior_dist = torch.distributions.OneHotCategorical(logits=prior_logits)

        # Forward KL: train prior to match posterior
        kl_fwd = torch.distributions.kl_divergence(
            torch.distributions.OneHotCategorical(logits=post_logits.detach()),
            prior_dist,
        )

        # Reverse KL: train posterior
        kl_rev = torch.distributions.kl_divergence(
            post_dist,
            torch.distributions.OneHotCategorical(logits=prior_logits.detach()),
        )

        # Sum over categorical dimensions, mean over batch
        kl_fwd = kl_fwd.sum(-1)  # (B, T)
        kl_rev = kl_rev.sum(-1)

        # Apply free nats
        kl_fwd = torch.clamp(kl_fwd, min=free_nats)
        kl_rev = torch.clamp(kl_rev, min=free_nats)

        # KL balancing: 80% forward, 20% reverse
        kl = 0.8 * kl_fwd + 0.2 * kl_rev
        return kl.mean()
