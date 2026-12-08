"""Tests for Project Genesis Phase 1: 2D physics, collisions, energy, and reset."""

from genesis.config import WorldConfig
from genesis.world import ACTION_IDLE, ACTION_JUMP, ACTION_LEFT, ACTION_RIGHT, GenesisWorld


def test_gravity_and_ground_contact() -> None:
    cfg = WorldConfig(seed=42, initial_food_count=0)
    world = GenesisWorld(cfg)
    # Place creature in mid-air above ground
    world.physics.creature_body.position = (150.0, 200.0)
    assert not world.physics.is_grounded

    for _ in range(90):
        world.step(ACTION_IDLE)

    assert world.physics.is_grounded
    assert world.physics.creature_body.position.y > 200.0


def test_movement_and_wall_bounds() -> None:
    cfg = WorldConfig(seed=42, initial_food_count=0)
    world = GenesisWorld(cfg)

    for _ in range(30):
        world.step(ACTION_IDLE)
    start_x = world.physics.creature_body.position.x

    for _ in range(40):
        world.step(ACTION_RIGHT)
    moved_right_x = world.physics.creature_body.position.x
    assert moved_right_x > start_x

    # Drive hard left into the left wall; creature must stay inside world bounds
    for _ in range(180):
        world.step(ACTION_LEFT)
    final_x = world.physics.creature_body.position.x
    assert final_x >= cfg.wall_thickness + cfg.creature_radius - 2.0


def test_jump_only_when_grounded() -> None:
    cfg = WorldConfig(seed=42, initial_food_count=0)
    world = GenesisWorld(cfg)

    for _ in range(30):
        world.step(ACTION_IDLE)
    assert world.physics.is_grounded

    res = world.step(ACTION_JUMP)
    assert res.velocity[1] < 0.0

    # Immediately trying to jump again in mid-air should fail
    assert not world.physics.apply_jump()


def test_food_collection_restores_energy() -> None:
    cfg = WorldConfig(
        seed=42,
        initial_food_count=0,
        initial_energy=50.0,
        max_energy=100.0,
        food_energy_gain=25.0,
        energy_drain_per_step=0.1,
        respawn_food=False,
    )
    world = GenesisWorld(cfg)

    for _ in range(15):
        world.step(ACTION_IDLE)

    cx, cy = world.physics.creature_body.position
    world.physics.spawn_food(x=cx + 22.0, y=cy)
    energy_before = world.energy

    for _ in range(30):
        world.step(ACTION_RIGHT)
        if world.food_collected > 0:
            break

    assert world.food_collected == 1
    assert world.energy > energy_before


def test_energy_depletion_and_episode_reset() -> None:
    cfg = WorldConfig(
        seed=42,
        initial_food_count=0,
        initial_energy=1.0,
        energy_drain_per_step=0.5,
    )
    world = GenesisWorld(cfg)

    world.step(ACTION_IDLE)
    assert world.alive
    world.step(ACTION_IDLE)
    assert not world.alive
    assert world.energy == 0.0

    world.reset(increment_episode=True)
    assert world.episode == 2
    assert world.step_count == 0
    assert world.energy == cfg.initial_energy
    assert world.alive
