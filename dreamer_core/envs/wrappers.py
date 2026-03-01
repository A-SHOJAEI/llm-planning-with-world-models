"""Environment wrappers for DreamerV3.

Provides a unified interface for different environment backends
(robosuite, dm_control, gymnasium).
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from typing import Dict, Tuple


class ImageEnvWrapper:
    """Wraps any environment to provide consistent image observations.

    Provides:
        - Resized RGB observations (image_size x image_size)
        - Normalized to [0, 1]
        - Action repeat
        - Consistent (obs, reward, done, info) interface
    """

    def __init__(
        self,
        env_name: str = "Lift",
        env_suite: str = "robosuite",
        image_size: int = 64,
        action_repeat: int = 2,
        seed: int = 42,
    ):
        self.image_size = image_size
        self.action_repeat = action_repeat
        self.env_suite = env_suite

        if env_suite == "robosuite":
            self._env = self._make_robosuite(env_name, image_size, seed)
        elif env_suite == "dmcontrol":
            self._env = self._make_dmcontrol(env_name, image_size, seed)
        elif env_suite == "gymnasium":
            self._env = self._make_gymnasium(env_name, seed)
        else:
            raise ValueError(f"Unknown env suite: {env_suite}")

    def _make_robosuite(self, env_name: str, image_size: int, seed: int):
        try:
            import robosuite as suite

            env = suite.make(
                env_name,
                robots="Panda",
                has_renderer=False,
                has_offscreen_renderer=True,
                use_camera_obs=True,
                camera_names="agentview",
                camera_heights=image_size,
                camera_widths=image_size,
                reward_shaping=True,
                control_freq=20,
            )
            self._action_dim = env.action_spec[0].shape[0]
            return env
        except ImportError:
            raise ImportError(
                "robosuite not installed. Install with: pip install robosuite"
            )

    def _make_dmcontrol(self, env_name: str, image_size: int, seed: int):
        try:
            from dm_control import suite as dm_suite
            domain, task = env_name.split("-", 1)
            env = dm_suite.load(domain, task, task_kwargs={"random": seed})
            self._action_dim = env.action_spec().shape[0]
            return env
        except ImportError:
            raise ImportError(
                "dm_control not installed. Install with: pip install dm-control"
            )

    def _make_gymnasium(self, env_name: str, seed: int):
        env = gym.make(env_name, render_mode="rgb_array")
        env.reset(seed=seed)
        if isinstance(env.action_space, gym.spaces.Discrete):
            self._action_dim = env.action_space.n
        else:
            self._action_dim = env.action_space.shape[0]
        return env

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def observation_shape(self) -> Tuple[int, ...]:
        return (3, self.image_size, self.image_size)

    def reset(self) -> np.ndarray:
        """Reset environment and return initial observation.

        Returns:
            obs: (C, H, W) float32 array in [0, 1]
        """
        if self.env_suite == "robosuite":
            obs_dict = self._env.reset()
            obs = obs_dict["agentview_image"]
            obs = obs[::-1]  # robosuite images are flipped
        elif self.env_suite == "dmcontrol":
            timestep = self._env.reset()
            obs = self._render_dmcontrol()
        else:
            obs, _ = self._env.reset()
            if obs.ndim == 1:
                obs = self._env.render()

        return self._process_obs(obs)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """Take an action with action repeat.

        Returns:
            obs: (C, H, W) float32 in [0, 1]
            reward: accumulated reward over action repeat
            done: whether episode is over
            info: additional info
        """
        total_reward = 0.0
        done = False

        for _ in range(self.action_repeat):
            if done:
                break

            if self.env_suite == "robosuite":
                obs_dict, reward, done, info = self._env.step(action)
                obs = obs_dict["agentview_image"][::-1]
            elif self.env_suite == "dmcontrol":
                timestep = self._env.step(action)
                obs = self._render_dmcontrol()
                reward = timestep.reward or 0.0
                done = timestep.last()
                info = {}
            else:
                obs, reward, terminated, truncated, info = self._env.step(action)
                done = terminated or truncated
                if obs.ndim == 1:
                    obs = self._env.render()

            total_reward += reward

        return self._process_obs(obs), total_reward, done, info

    def _render_dmcontrol(self) -> np.ndarray:
        return self._env.physics.render(
            height=self.image_size,
            width=self.image_size,
            camera_id=0,
        )

    def _process_obs(self, obs: np.ndarray) -> np.ndarray:
        """Convert observation to (C, H, W) float32 in [0, 1]."""
        import cv2

        if obs.dtype == np.uint8:
            obs = obs.astype(np.float32) / 255.0
        elif obs.max() > 1.0:
            obs = obs / 255.0

        # Resize if needed
        if obs.shape[0] != self.image_size or obs.shape[1] != self.image_size:
            if obs.ndim == 3 and obs.shape[-1] == 3:
                obs = cv2.resize(obs, (self.image_size, self.image_size))

        # HWC -> CHW
        if obs.ndim == 3 and obs.shape[-1] in [1, 3]:
            obs = obs.transpose(2, 0, 1)

        return obs.astype(np.float32)

    def close(self):
        if hasattr(self._env, "close"):
            self._env.close()
