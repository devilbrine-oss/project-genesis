"""Simulation world state, energy/survival system, and episode lifecycle."""

from __future__ import annotations

from dataclasses import dataclass

from genesis.config import WorldConfig
from genesis.physics import PhysicsWorld

ACTION_IDLE = 0
ACTION_LEFT = 1
ACTION_RIGHT = 2
ACTION_JUMP = 3

ACTION_NAMES = {
    ACTION_IDLE: "IDLE",
    ACTION_LEFT: "LEFT",
    ACTION_RIGHT: "RIGHT",
    ACTION_JUMP: "JUMP",
}


@dataclass(frozen=True)
class StepResult:
    """Outcome of a single simulation step."""

    episode: int
    step_count: int
    energy: float
    food_collected_step: int
    total_food_collected: int
    alive: bool
    is_grounded: bool
    position: tuple[float, float]
    velocity: tuple[float, float]


class GenesisWorld:
    """Manages the 2D physics world, energy system, and episode controls."""

    def __init__(self, config: WorldConfig | None = None) -> None:
        self.config = config or WorldConfig()
        self.physics = PhysicsWorld(self.config)
        self.episode = 1
        self.step_count = 0
        self.energy = self.config.initial_energy
        self.food_collected = 0
        self.alive = True
        self.paused = False
        self.running = True
        self.last_action = ACTION_IDLE

    def reset(self, increment_episode: bool = True) -> None:
        """Reset the simulation for a new episode."""
        self.physics.reset()
        if increment_episode:
            self.episode += 1
        self.step_count = 0
        self.energy = self.config.initial_energy
        self.food_collected = 0
        self.alive = True
        self.last_action = ACTION_IDLE

    def start(self) -> None:
        """Resume or start the simulation."""
        self.paused = False
        self.running = True

    def pause(self) -> None:
        """Pause the simulation."""
        self.paused = True

    def toggle_pause(self) -> bool:
        """Toggle pause state and return the new paused value."""
        self.paused = not self.paused
        return self.paused

    def stop(self) -> None:
        """Signal the simulation loop to stop."""
        self.running = False

    def step(self, action: int = ACTION_IDLE) -> StepResult:
        """Advance the world by one fixed timestep with the given action."""
        if not self.running or self.paused or not self.alive:
            pos = self.physics.creature_body.position
            vel = self.physics.creature_body.velocity
            return StepResult(
                episode=self.episode,
                step_count=self.step_count,
                energy=self.energy,
                food_collected_step=0,
                total_food_collected=self.food_collected,
                alive=self.alive,
                is_grounded=self.physics.is_grounded,
                position=(float(pos.x), float(pos.y)),
                velocity=(float(vel.x), float(vel.y)),
            )

        self.last_action = action
        if action == ACTION_LEFT:
            self.physics.apply_move(-1.0)
        elif action == ACTION_RIGHT:
            self.physics.apply_move(1.0)
        elif action == ACTION_JUMP:
            self.physics.apply_jump()

        dt = 1.0 / self.config.fps
        collected = self.physics.step(dt)
        self.step_count += 1

        if collected > 0:
            self.food_collected += collected
            self.energy = min(
                self.config.max_energy,
                self.energy + collected * self.config.food_energy_gain,
            )

        self.energy = max(0.0, self.energy - self.config.energy_drain_per_step)

        if self.energy <= 0.0 or self.step_count >= self.config.max_steps_per_episode:
            self.alive = False

        pos = self.physics.creature_body.position
        vel = self.physics.creature_body.velocity
        return StepResult(
            episode=self.episode,
            step_count=self.step_count,
            energy=self.energy,
            food_collected_step=collected,
            total_food_collected=self.food_collected,
            alive=self.alive,
            is_grounded=self.physics.is_grounded,
            position=(float(pos.x), float(pos.y)),
            velocity=(float(vel.x), float(vel.y)),
        )
