"""2D Pymunk physics world for Project Genesis."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

import pymunk

from genesis.config import ObstacleSpec, WorldConfig

COLLISION_CREATURE = 1
COLLISION_GROUND = 2
COLLISION_WALL = 3
COLLISION_OBSTACLE = 4
COLLISION_FOOD = 5

CAT_CREATURE = 1 << 0
CAT_SOLID = 1 << 1
CAT_FOOD = 1 << 2


@dataclass
class FoodItem:
    """Represents a collectible food object in the physics space."""

    body: pymunk.Body
    shape: pymunk.Circle
    x: float
    y: float
    radius: float


class PhysicsWorld:
    """Manages the Pymunk 2D space, bodies, collisions, and physics stepping."""

    def __init__(self, config: WorldConfig) -> None:
        self.config = config
        self._rng = random.Random(config.seed)
        self.space: pymunk.Space
        self.creature_body: pymunk.Body
        self.creature_shape: pymunk.Circle
        self.foods: list[FoodItem] = []
        self._ground_contacts: int = 0
        self._supporting_obstacles: set[pymunk.Shape] = set()
        self._collected_food_shapes: list[pymunk.Shape] = []
        self._on_food_collected: Callable[[], None] | None = None
        self.reset()

    @property
    def is_grounded(self) -> bool:
        """True when the creature is resting on the ground or top of an obstacle."""
        return self._ground_contacts > 0 or len(self._supporting_obstacles) > 0

    @property
    def ground_top_y(self) -> float:
        """Y coordinate of the top surface of the ground."""
        return self.config.height - self.config.ground_height

    def set_food_callback(self, callback: Callable[[], None] | None) -> None:
        """Register a callback invoked each time the creature collects food."""
        self._on_food_collected = callback

    def reset(self) -> None:
        """Rebuild the physics space and reset all entities to initial state."""
        self.space = pymunk.Space()
        self.space.gravity = (0.0, self.config.gravity)
        self.space.damping = 0.99

        self.foods = []
        self._ground_contacts = 0
        self._supporting_obstacles.clear()
        self._collected_food_shapes.clear()

        self._build_boundaries()
        self._build_obstacles()
        self._build_creature()
        self._spawn_initial_food()
        self._register_collision_handlers()

    def _build_boundaries(self) -> None:
        w = self.config.width
        h = self.config.height
        t = self.config.wall_thickness
        g_h = self.config.ground_height

        # Ground
        ground_body = pymunk.Body(body_type=pymunk.Body.STATIC)
        ground_body.position = (w / 2.0, h - g_h / 2.0)
        ground_shape = pymunk.Poly.create_box(ground_body, (w, g_h))
        ground_shape.friction = 0.9
        ground_shape.elasticity = 0.1
        ground_shape.collision_type = COLLISION_GROUND
        ground_shape.filter = pymunk.ShapeFilter(categories=CAT_SOLID)
        self.space.add(ground_body, ground_shape)

        # Left wall, right wall, ceiling
        wall_specs = [
            ((t / 2.0, h / 2.0), (t, h)),
            ((w - t / 2.0, h / 2.0), (t, h)),
            ((w / 2.0, t / 2.0), (w, t)),
        ]
        for pos, size in wall_specs:
            body = pymunk.Body(body_type=pymunk.Body.STATIC)
            body.position = pos
            shape = pymunk.Poly.create_box(body, size)
            shape.friction = 0.5
            shape.elasticity = 0.2
            shape.collision_type = COLLISION_WALL
            shape.filter = pymunk.ShapeFilter(categories=CAT_SOLID)
            self.space.add(body, shape)

    def _build_obstacles(self) -> None:
        for obs in self.config.obstacles:
            body = pymunk.Body(body_type=pymunk.Body.STATIC)
            body.position = (obs.x + obs.width / 2.0, obs.y + obs.height / 2.0)
            shape = pymunk.Poly.create_box(body, (obs.width, obs.height))
            shape.friction = 0.85
            shape.elasticity = 0.1
            shape.collision_type = COLLISION_OBSTACLE
            shape.filter = pymunk.ShapeFilter(categories=CAT_SOLID)
            self.space.add(body, shape)

    def _build_creature(self) -> None:
        r = self.config.creature_radius
        mass = self.config.creature_mass
        moment = pymunk.moment_for_circle(mass, 0.0, r)
        self.creature_body = pymunk.Body(mass, moment)
        start_x = self.config.wall_thickness + r + 60.0
        start_y = self.ground_top_y - r - 2.0
        self.creature_body.position = (start_x, start_y)

        self.creature_shape = pymunk.Circle(self.creature_body, r)
        self.creature_shape.friction = self.config.creature_friction
        self.creature_shape.elasticity = self.config.creature_elasticity
        self.creature_shape.collision_type = COLLISION_CREATURE
        self.creature_shape.filter = pymunk.ShapeFilter(categories=CAT_CREATURE)
        self.space.add(self.creature_body, self.creature_shape)

    def _is_position_clear_of_obstacles(self, x: float, y: float, margin: float) -> bool:
        for obs in self.config.obstacles:
            if (
                obs.x - margin <= x <= obs.x + obs.width + margin
                and obs.y - margin <= y <= obs.y + obs.height + margin
            ):
                return False
        cx, cy = self.creature_body.position
        min_creature_dist = self.config.creature_radius + margin + 30.0
        if ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5 < min_creature_dist:
            return False
        return True

    def _sample_food_position(self) -> tuple[float, float]:
        t = self.config.wall_thickness
        r = self.config.food_radius
        min_x = t + r + 16.0
        max_x = self.config.width - t - r - 16.0
        min_y = t + r + 60.0
        max_y = self.ground_top_y - r - 10.0

        for _ in range(100):
            x = self._rng.uniform(min_x, max_x)
            y = self._rng.uniform(min_y, max_y)
            if self._is_position_clear_of_obstacles(x, y, r + 6.0):
                return x, y

        return (self.config.width / 2.0, self.ground_top_y - r - 12.0)

    def spawn_food(self, x: float | None = None, y: float | None = None) -> FoodItem:
        """Spawn a single food item at the given coordinates or a valid random spot."""
        if x is None or y is None:
            x, y = self._sample_food_position()
        body = pymunk.Body(body_type=pymunk.Body.STATIC)
        body.position = (x, y)
        shape = pymunk.Circle(body, self.config.food_radius)
        shape.sensor = True
        shape.collision_type = COLLISION_FOOD
        shape.filter = pymunk.ShapeFilter(categories=CAT_FOOD)
        self.space.add(body, shape)
        item = FoodItem(body=body, shape=shape, x=x, y=y, radius=self.config.food_radius)
        self.foods.append(item)
        return item

    def _spawn_initial_food(self) -> None:
        for _ in range(self.config.initial_food_count):
            self.spawn_food()

    def _register_collision_handlers(self) -> None:
        def on_ground_begin(arbiter: pymunk.Arbiter, space: pymunk.Space, data: object) -> None:
            self._ground_contacts += 1

        def on_ground_separate(arbiter: pymunk.Arbiter, space: pymunk.Space, data: object) -> None:
            self._ground_contacts = max(0, self._ground_contacts - 1)

        def on_obstacle_begin(arbiter: pymunk.Arbiter, space: pymunk.Space, data: object) -> None:
            # Normal points from creature (A) to obstacle (B); > 0.5 means creature is above.
            if arbiter.normal.y > 0.5:
                self._supporting_obstacles.add(arbiter.shapes[1])

        def on_obstacle_separate(arbiter: pymunk.Arbiter, space: pymunk.Space, data: object) -> None:
            self._supporting_obstacles.discard(arbiter.shapes[1])

        def on_food_begin(arbiter: pymunk.Arbiter, space: pymunk.Space, data: object) -> None:
            food_shape = arbiter.shapes[1]
            if food_shape not in self._collected_food_shapes:
                self._collected_food_shapes.append(food_shape)

        self.space.on_collision(
            COLLISION_CREATURE,
            COLLISION_GROUND,
            begin=on_ground_begin,
            separate=on_ground_separate,
        )
        self.space.on_collision(
            COLLISION_CREATURE,
            COLLISION_OBSTACLE,
            begin=on_obstacle_begin,
            separate=on_obstacle_separate,
        )
        self.space.on_collision(
            COLLISION_CREATURE,
            COLLISION_FOOD,
            begin=on_food_begin,
        )

    def apply_move(self, direction: float) -> None:
        """Apply horizontal movement force (-1.0 left, +1.0 right) with speed cap."""
        vx, vy = self.creature_body.velocity
        if abs(vx) < self.config.max_horizontal_speed or (vx * direction < 0):
            self.creature_body.apply_force_at_local_point(
                (direction * self.config.move_force, 0.0), (0.0, 0.0)
            )

    def apply_jump(self) -> bool:
        """Apply an upward jump impulse if the creature is grounded."""
        if not self.is_grounded:
            return False
        vx, _ = self.creature_body.velocity
        self.creature_body.velocity = (vx, 0.0)
        self.creature_body.apply_impulse_at_local_point(
            (0.0, -self.config.jump_impulse), (0.0, 0.0)
        )
        return True

    def step(self, dt: float) -> int:
        """Advance physics by dt seconds and return number of food items collected."""
        substeps = max(1, self.config.physics_substeps)
        sub_dt = dt / substeps
        for _ in range(substeps):
            self.space.step(sub_dt)

        collected_count = 0
        if self._collected_food_shapes:
            collected_set = set(self._collected_food_shapes)
            self._collected_food_shapes.clear()
            remaining: list[FoodItem] = []
            for item in self.foods:
                if item.shape in collected_set:
                    self.space.remove(item.shape, item.body)
                    collected_count += 1
                else:
                    remaining.append(item)
            self.foods = remaining

            if collected_count > 0:
                if self._on_food_collected is not None:
                    for _ in range(collected_count):
                        self._on_food_collected()
                if self.config.respawn_food:
                    for _ in range(collected_count):
                        self.spawn_food()

        return collected_count

    def get_obstacles(self) -> list[ObstacleSpec]:
        """Return configured static obstacles."""
        return self.config.obstacles
