"""DreamerV3 Agent — ties together RSSM, encoder, decoder, actor, and critic.

Handles:
  - World model training (reconstruction + dynamics + reward prediction)
  - Actor-critic training from imagined trajectories
  - Action selection for environment interaction
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple

from .rssm import RSSM
from .encoder_decoder import ConvEncoder, ConvDecoder, MLPHead
from .actor_critic import Actor, Critic, compute_lambda_returns


class DreamerV3(nn.Module):
    """Full DreamerV3 agent.

    Components:
        - encoder: Image -> embedding
        - rssm: World model (dynamics in latent space)
        - decoder: Latent state -> reconstructed image
        - reward_head: Latent state -> predicted reward
        - continue_head: Latent state -> continue probability
        - actor: Policy network
        - critic: Value network
    """

    def __init__(
        self,
        action_dim: int,
        image_size: int = 64,
        in_channels: int = 3,
        embed_dim: int = 1024,
        deter_dim: int = 512,
        stoch_dim: int = 32,
        stoch_classes: int = 32,
        hidden_dim: int = 512,
        cnn_depth: int = 48,
        actor_layers: int = 4,
        actor_dim: int = 400,
        critic_layers: int = 4,
        critic_dim: int = 400,
        actor_entropy: float = 3e-4,
        imagine_horizon: int = 15,
        discount: float = 0.997,
        lambda_: float = 0.95,
        kl_free: float = 1.0,
        kl_weight: float = 0.5,
        symlog_obs: bool = True,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.imagine_horizon = imagine_horizon
        self.discount = discount
        self.lambda_ = lambda_
        self.kl_free = kl_free
        self.kl_weight = kl_weight

        state_dim = deter_dim + stoch_dim * stoch_classes

        # World model components
        self.encoder = ConvEncoder(
            in_channels=in_channels,
            depth=cnn_depth,
            embed_dim=embed_dim,
            symlog_obs=symlog_obs,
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

        # Actor-critic
        self.actor = Actor(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=actor_dim,
            num_layers=actor_layers,
            entropy_scale=actor_entropy,
        )
        self.critic = Critic(
            state_dim=state_dim,
            hidden_dim=critic_dim,
            num_layers=critic_layers,
        )

        # Track state for online interaction
        self._state: Optional[Dict[str, torch.Tensor]] = None

    def world_model_parameters(self):
        """Parameters for world model training."""
        return list(self.encoder.parameters()) + \
               list(self.rssm.parameters()) + \
               list(self.decoder.parameters()) + \
               list(self.reward_head.parameters()) + \
               list(self.continue_head.parameters())

    def actor_parameters(self):
        return list(self.actor.parameters())

    def critic_parameters(self):
        return list(self.critic.parameters())

    def world_model_loss(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute world model training loss.

        Args:
            obs:     (B, T, C, H, W) images in [0, 1]
            actions: (B, T, action_dim)
            rewards: (B, T)
            dones:   (B, T)

        Returns:
            total_loss: Scalar loss for backprop.
            metrics: Dict of loss components.
        """
        B, T = obs.shape[:2]
        device = obs.device

        # Encode observations
        obs_flat = obs.reshape(B * T, *obs.shape[2:])
        embeds = self.encoder(obs_flat).reshape(B, T, -1)

        # Run RSSM
        init_state = self.rssm.initial_state(B, device)
        posts, priors = self.rssm.observe(embeds, actions, init_state)

        # Get features for prediction heads
        features = self.rssm.get_features(posts)  # (B, T, state_dim)
        feat_flat = features.reshape(B * T, -1)

        # Reconstruction loss
        recon = self.decoder(feat_flat).reshape(B, T, *obs.shape[2:])
        recon_loss = ((recon - obs) ** 2).mean()

        # Reward prediction loss
        reward_loss = self.reward_head.loss(feat_flat, rewards.reshape(B * T))

        # Continue prediction loss
        continue_target = 1.0 - dones
        cont_pred = self.continue_head(feat_flat).squeeze(-1)
        continue_loss = nn.functional.binary_cross_entropy_with_logits(
            cont_pred, continue_target.reshape(B * T)
        )

        # KL divergence
        kl_loss = self.rssm.kl_loss(
            posts["logits"], priors["logits"], free_nats=self.kl_free
        )

        # Total loss
        total_loss = recon_loss + reward_loss + continue_loss + self.kl_weight * kl_loss

        metrics = {
            "wm_loss": total_loss.item(),
            "recon_loss": recon_loss.item(),
            "reward_loss": reward_loss.item(),
            "continue_loss": continue_loss.item(),
            "kl_loss": kl_loss.item(),
        }

        return total_loss, metrics

    def actor_critic_loss(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        """Train actor and critic from imagined trajectories.

        Uses DreamerV3's straight-through gradient estimator: the actor loss
        is the negative of normalized returns from imagination, where gradients
        flow through rsample() in the imagined trajectory back to actor params.

        Args:
            obs:     (B, T, C, H, W) starting observations.
            actions: (B, T, action_dim) starting actions.

        Returns:
            actor_loss, critic_loss, metrics
        """
        B, T = obs.shape[:2]
        device = obs.device

        with torch.no_grad():
            # Get posterior state from a real observation
            obs_flat = obs.reshape(B * T, *obs.shape[2:])
            embeds = self.encoder(obs_flat).reshape(B, T, -1)
            init_state = self.rssm.initial_state(B, device)
            posts, _ = self.rssm.observe(embeds, actions, init_state)

        # Use the last posterior state as starting point for imagination
        start_state = {k: v[:, -1].detach() for k, v in posts.items()}

        # Imagine forward — gradients flow through actor via rsample()
        imag_states, imag_actions = self.rssm.imagine(
            start_state, self.actor, self.imagine_horizon
        )

        # Get features for imagined states
        imag_features = self.rssm.get_features(imag_states)  # (B, H, state_dim)
        feat_flat = imag_features.reshape(-1, imag_features.shape[-1])

        # Predict rewards and continues — gradients flow through to actor
        imag_rewards = self.reward_head.predict(feat_flat).reshape(B, self.imagine_horizon)
        imag_continues = torch.sigmoid(
            self.continue_head(feat_flat).squeeze(-1)
        ).reshape(B, self.imagine_horizon)

        # Compute value targets using slow critic (no gradient)
        with torch.no_grad():
            values = self.critic.target(feat_flat).reshape(B, self.imagine_horizon)
            from .rssm import symexp
            values = symexp(values)

        # Lambda returns — has gradients w.r.t. actor through imag_rewards
        returns = compute_lambda_returns(
            imag_rewards, values, imag_continues,
            discount=self.discount, lambda_=self.lambda_,
        )

        # Discount weights for each imagination step
        weights = torch.cumprod(
            self.discount * imag_continues, dim=1
        ) / self.discount

        # Actor loss: straight-through gradient from imagination
        # Normalize returns for stable training (stop-gradient on statistics)
        with torch.no_grad():
            offset = torch.quantile(returns, 0.05)
            scale = torch.clamp(
                torch.quantile(returns, 0.95) - offset, min=1.0
            )
        normed_returns = (returns - offset) / scale

        actor_loss = -(normed_returns * weights).mean()

        # Entropy bonus
        imag_feat_flat = imag_features.reshape(-1, imag_features.shape[-1])
        dist = self.actor(imag_feat_flat)
        entropy = dist.entropy().mean()
        actor_loss = actor_loss - self.actor.entropy_scale * entropy

        # Critic loss (detach everything — critic doesn't affect imagination)
        critic_loss = self.critic.loss(imag_features.detach(), returns.detach())

        # Update slow target
        self.critic._update_target()

        metrics = {
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item(),
            "imag_reward_mean": imag_rewards.mean().item(),
            "imag_return_mean": returns.mean().item(),
            "entropy": entropy.item(),
        }

        return actor_loss, critic_loss, metrics

    @torch.no_grad()
    def policy(
        self,
        obs: torch.Tensor,
        prev_action: torch.Tensor,
        training: bool = True,
    ) -> torch.Tensor:
        """Select action for environment interaction.

        Args:
            obs: (1, C, H, W) current observation.
            prev_action: (1, action_dim) previous action.
            training: Whether to sample or use mean.

        Returns:
            action: (action_dim,) selected action.
        """
        if self._state is None:
            self._state = self.rssm.initial_state(1, obs.device)

        embed = self.encoder(obs)
        prior = self.rssm.prior_step(self._state, prev_action)
        post = self.rssm.posterior_step(prior, embed)
        self._state = post

        features = self.rssm.get_features(post)
        dist = self.actor(features)

        if training:
            action = dist.sample()
        else:
            action = dist.mean

        return action.squeeze(0).clamp(-1, 1)

    def reset_state(self):
        """Reset internal state for new episode."""
        self._state = None
