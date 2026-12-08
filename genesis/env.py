"""Gymnasium environment interface for Project Genesis (Phase 2)."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from genesis.config import WorldConfig
from genesis.sensors import CreatureSensors
from genesis.world import GenesisWorld


class GenesisEnv(gym.Env):
    """Gymnasium-compatible 2D physics survival & foraging environment."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        config: WorldConfig | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config or WorldConfig()
        self.render_mode = render_mode
        self.metadata["render_fps"] = self.config.fps

        self.world = GenesisWorld(self.config)
        self.sensors = CreatureSensors(self.world.physics)

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.sensors.observation_dim,),
            dtype=np.float32,
        )
        self._renderer = None

    def _get_obs(self) -> np.ndarray:
        return self.sensors.observe(self.world.energy)

    def _get_info(self) -> dict[str, Any]:
        pos = self.world.physics.creature_body.position
        return {
            "episode_index": self.world.episode,
            "step_count": self.world.step_count,
            "energy": self.world.energy,
            "food_collected": self.world.food_collected,
            "is_grounded": self.world.physics.is_grounded,
            "position": (float(pos.x), float(pos.y)),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.config.seed = seed
            self.world.physics._rng.seed(seed)
            self.world.episode = 1
            self.world.reset(increment_episode=False)
        else:
            self.world.reset(increment_episode=self.world.step_count > 0)
        self.world.start()
        return self._get_obs(), self._get_info()

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action_int = int(action)
        result = self.world.step(action_int)

        reward = -0.005 + float(result.food_collected_step) * 1.0
        terminated = self.world.energy <= 0.0
        truncated = (not terminated) and (
            self.world.step_count >= self.config.max_steps_per_episode
        )
        if terminated:
            reward -= 1.0

        obs = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self.render()

        return obs, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from genesis.renderer import WorldRenderer

            self._renderer = WorldRenderer(self.world, sensors=self.sensors)
        self._renderer.handle_events()
        self._renderer.render()
        if self.render_mode == "human":
            self._renderer.tick()
            return None
        if self.render_mode == "rgb_array":
            import pygame

            arr = pygame.surfarray.array3d(self._renderer.screen)
            return np.transpose(arr, (1, 0, 2))
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
