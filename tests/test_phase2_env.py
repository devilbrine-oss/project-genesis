"""Tests for Project Genesis Phase 2: Creature sensors and Gymnasium environment."""

import numpy as np
from gymnasium.utils.env_checker import check_env

from genesis.config import WorldConfig
from genesis.env import GenesisEnv


def test_gymnasium_env_checker() -> None:
    env = GenesisEnv(WorldConfig(seed=42))
    check_env(env, skip_render_check=True)
    env.close()


def test_observation_shape_and_bounds() -> None:
    cfg = WorldConfig(seed=42, ray_count=8)
    env = GenesisEnv(cfg)
    obs, info = env.reset(seed=42)

    assert obs.shape == (18,)
    assert obs.dtype == np.float32
    assert np.all(obs >= -1.0) and np.all(obs <= 1.0)
    assert info["episode_index"] == 1
    assert info["step_count"] == 0
    env.close()


def test_food_sensor_respects_range() -> None:
    cfg = WorldConfig(seed=42, initial_food_count=0, sensor_range=150.0)
    env = GenesisEnv(cfg)
    env.reset(seed=42)

    cx, cy = env.world.physics.creature_body.position
    # Spawn food outside sensor range -> not detected
    env.world.physics.spawn_food(x=cx + 300.0, y=cy)
    obs_far = env._get_obs()
    assert obs_far[6] == 0.0
    assert obs_far[9] == 1.0

    # Spawn food inside sensor range -> detected with positive dx
    env.world.physics.spawn_food(x=cx + 75.0, y=cy)
    obs_near = env._get_obs()
    assert obs_near[6] == 1.0
    assert obs_near[7] > 0.0
    assert obs_near[9] < 1.0
    env.close()


def test_raycast_detects_nearby_ground() -> None:
    cfg = WorldConfig(seed=42, initial_food_count=0, sensor_range=200.0, ray_count=8)
    env = GenesisEnv(cfg)
    env.reset(seed=42)

    for _ in range(25):
        env.step(0)

    rays = env.sensors.cast_rays()
    # Ray index 2 is 90 degrees (straight down in screen coords), should hit ground close by
    assert rays[2].hit
    assert rays[2].normalized_distance < 0.3
    env.close()


def test_env_termination_on_starvation() -> None:
    cfg = WorldConfig(
        seed=42,
        initial_food_count=0,
        initial_energy=0.2,
        energy_drain_per_step=0.1,
    )
    env = GenesisEnv(cfg)
    env.reset(seed=42)

    _, _, terminated1, truncated1, _ = env.step(0)
    assert not terminated1 and not truncated1

    _, reward2, terminated2, truncated2, _ = env.step(0)
    assert terminated2 and not truncated2
    assert reward2 < 0.0
    env.close()
