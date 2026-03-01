"""Default configuration for DreamerV3 robotic manipulation.

12M parameter variant optimized for NVIDIA GB10 (128GB unified memory).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class DreamerConfig:
    """Full configuration for DreamerV3 training and evaluation."""

    # --- environment ---------------------------------------------------------
    env_name: str = "walker-walk"
    env_suite: str = "dmcontrol"       # "robosuite" | "dmcontrol" | "gymnasium"
    action_repeat: int = 2
    image_size: int = 64
    channels: int = 3
    max_episode_length: int = 500

    # --- RSSM world model (12M config) ---------------------------------------
    deter_dim: int = 512               # GRU hidden state dimension
    stoch_dim: int = 32                # number of categorical distributions
    stoch_classes: int = 32            # classes per categorical distribution
    hidden_dim: int = 512              # MLP hidden dimension
    embed_dim: int = 1024              # CNN encoder output dimension

    # --- encoder / decoder ---------------------------------------------------
    cnn_depth: int = 48                # base channel multiplier for CNN
    cnn_kernels: List[int] = field(default_factory=lambda: [4, 4, 4, 4])

    # --- actor / critic ------------------------------------------------------
    actor_layers: int = 4
    actor_dim: int = 400
    critic_layers: int = 4
    critic_dim: int = 400
    actor_dist: str = "trunc_normal"   # "trunc_normal" for continuous actions
    actor_entropy: float = 3e-4
    critic_slow_target: float = 0.02   # EMA rate for target critic

    # --- training ------------------------------------------------------------
    batch_size: int = 16
    batch_length: int = 64             # sequence length per batch
    learning_rate: float = 1e-4
    adam_eps: float = 1e-8
    grad_clip: float = 100.0
    weight_decay: float = 0.0

    total_env_steps: int = 1_000_000
    prefill_steps: int = 5000          # random exploration before training
    train_every: int = 2               # train every N env steps
    train_steps: int = 1               # gradient steps per train call

    # --- imagination ---------------------------------------------------------
    imagine_horizon: int = 15          # rollout length in imagination

    # --- replay buffer -------------------------------------------------------
    replay_capacity: int = 1_000_000
    replay_min_size: int = 1000

    # --- loss weights --------------------------------------------------------
    kl_free: float = 1.0               # free nats for KL
    kl_weight: float = 0.5
    reward_weight: float = 1.0
    continue_weight: float = 1.0
    discount: float = 0.997

    # --- symlog --------------------------------------------------------------
    symlog_obs: bool = True
    symlog_reward: bool = True

    # --- regularization ------------------------------------------------------
    mixed_precision: bool = True

    # --- paths ---------------------------------------------------------------
    seed: int = 42
    checkpoint_dir: str = "checkpoints/dreamer"
    log_dir: str = "runs"

    # --- evaluation ----------------------------------------------------------
    eval_episodes: int = 10
    eval_every: int = 10000            # evaluate every N env steps

    @property
    def stoch_size(self) -> int:
        """Total stochastic state dimensionality."""
        return self.stoch_dim * self.stoch_classes

    @property
    def model_state_dim(self) -> int:
        """Full model state: deterministic + stochastic."""
        return self.deter_dim + self.stoch_size
