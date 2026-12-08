"""Configuration for the Project Genesis 2D physics world."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ObstacleSpec:
    """Axis-aligned rectangular obstacle in screen/world coordinates."""

    x: float
    y: float
    width: float
    height: float


@dataclass
class WorldConfig:
    """Configuration parameters for the 2D physics simulation."""

    # Display & world bounds (pixels, origin at top-left, y increases downward)
    width: int = 960
    height: int = 540
    ground_height: float = 48.0
    wall_thickness: float = 24.0

    # Physics
    gravity: float = 900.0
    fps: int = 60
    physics_substeps: int = 2

    # Creature
    creature_radius: float = 16.0
    creature_mass: float = 1.0
    creature_friction: float = 0.7
    creature_elasticity: float = 0.1
    move_force: float = 900.0
    max_horizontal_speed: float = 260.0
    jump_impulse: float = 420.0

    # Energy & survival
    initial_energy: float = 100.0
    max_energy: float = 100.0
    energy_drain_per_step: float = 0.06
    food_energy_gain: float = 25.0
    max_steps_per_episode: int = 3600

    # Food
    food_radius: float = 9.0
    initial_food_count: int = 6
    respawn_food: bool = True

    # Creature sensors (Phase 2)
    sensor_range: float = 280.0
    ray_count: int = 8
    max_vertical_speed: float = 650.0

    # Obstacles (placed above ground)
    obstacles: list[ObstacleSpec] = field(
        default_factory=lambda: [
            ObstacleSpec(x=260.0, y=432.0, width=70.0, height=60.0),
            ObstacleSpec(x=480.0, y=392.0, width=90.0, height=100.0),
            ObstacleSpec(x=700.0, y=442.0, width=80.0, height=50.0),
        ]
    )

    # Random seed for reproducible food placement (None = random)
    seed: int | None = None
