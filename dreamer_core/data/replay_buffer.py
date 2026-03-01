"""Replay buffer for DreamerV3.

Stores episodes of (observation, action, reward, done) tuples
and supports sampling fixed-length subsequences for training.
"""

from __future__ import annotations

import numpy as np
import torch
from typing import Dict


class ReplayBuffer:
    """Episode-based replay buffer with uniform subsequence sampling.

    Stores complete episodes and samples random subsequences of
    fixed length for training the world model.
    """

    def __init__(
        self,
        capacity: int = 1_000_000,
        obs_shape: tuple = (3, 64, 64),
        action_dim: int = 7,
    ):
        self.capacity = capacity
        self.obs_shape = obs_shape
        self.action_dim = action_dim

        # Pre-allocate arrays
        self.observations = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

        self.idx = 0
        self.full = False
        self.episode_starts = [0]  # track episode boundaries

    @property
    def size(self) -> int:
        return self.capacity if self.full else self.idx

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool,
    ):
        """Add a single transition."""
        self.observations[self.idx] = obs
        self.actions[self.idx] = action
        self.rewards[self.idx] = reward
        self.dones[self.idx] = float(done)

        self.idx = (self.idx + 1) % self.capacity
        if self.idx == 0:
            self.full = True

        if done:
            self.episode_starts.append(self.idx)

    def add_episode(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
    ):
        """Add a complete episode.

        Args:
            observations: (T, *obs_shape)
            actions:      (T, action_dim)
            rewards:      (T,)
            dones:        (T,)
        """
        T = len(observations)
        for t in range(T):
            self.add(observations[t], actions[t], rewards[t], dones[t])

    def _valid_start_indices(self, seq_len: int) -> np.ndarray:
        """Return indices where a sequence of seq_len fits within one episode."""
        size = self.size
        # Find episode boundaries (where done=True)
        done_flags = self.dones[:size]
        valid = np.ones(size, dtype=bool)

        for i in range(size):
            if i + seq_len > size:
                valid[i] = False
                continue
            # Check if any done flag is set before the last step of the sequence
            # (done at index i+k means the episode ends there; the next step
            # starts a new episode and should not be stitched together)
            segment_dones = done_flags[i:i + seq_len - 1]
            if np.any(segment_dones > 0.5):
                valid[i] = False

        return np.where(valid)[0]

    def sample(
        self,
        batch_size: int,
        seq_len: int,
    ) -> Dict[str, torch.Tensor]:
        """Sample random subsequences that stay within episode boundaries.

        Args:
            batch_size: Number of subsequences.
            seq_len: Length of each subsequence.

        Returns:
            Dict with 'obs', 'action', 'reward', 'done' tensors,
            each of shape (batch_size, seq_len, ...).
        """
        valid_starts = self._valid_start_indices(seq_len)
        if len(valid_starts) == 0:
            raise ValueError(
                f"No valid subsequences of length {seq_len} in buffer "
                f"(size={self.size}). Episodes may be shorter than seq_len."
            )

        # Sample from valid start positions only
        chosen = np.random.choice(valid_starts, size=batch_size, replace=True)

        obs = np.stack([
            self.observations[s:s + seq_len] for s in chosen
        ])
        actions = np.stack([
            self.actions[s:s + seq_len] for s in chosen
        ])
        rewards = np.stack([
            self.rewards[s:s + seq_len] for s in chosen
        ])
        dones = np.stack([
            self.dones[s:s + seq_len] for s in chosen
        ])

        return {
            "obs": torch.from_numpy(obs),         # (B, T, C, H, W)
            "action": torch.from_numpy(actions),   # (B, T, action_dim)
            "reward": torch.from_numpy(rewards),   # (B, T)
            "done": torch.from_numpy(dones),       # (B, T)
        }
