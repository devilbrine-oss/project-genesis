"""Local creature sensors and normalized observation builder (Phase 2)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pymunk

from genesis.physics import CAT_SOLID, PhysicsWorld


@dataclass(frozen=True)
class RayReading:
    """Single directional raycast result for observation and optional rendering."""

    start: tuple[float, float]
    end: tuple[float, float]
    hit_point: tuple[float, float]
    normalized_distance: float
    hit: bool


class CreatureSensors:
    """Computes local, normalized observations without exposing a global map."""

    def __init__(self, physics: PhysicsWorld) -> None:
        self.physics = physics
        self.config = physics.config
        self._ray_filter = pymunk.ShapeFilter(mask=CAT_SOLID)

    @property
    def observation_dim(self) -> int:
        """Total length of the 1D observation vector."""
        # pos(2) + vel(2) + grounded(1) + energy(1) + food(4) + rays(ray_count)
        return 10 + self.config.ray_count

    def cast_rays(self) -> list[RayReading]:
        """Cast evenly spaced local rays to detect nearby walls, ground, and obstacles."""
        cx, cy = self.physics.creature_body.position
        r_range = self.config.sensor_range
        n_rays = self.config.ray_count
        readings: list[RayReading] = []

        for i in range(n_rays):
            angle = (2.0 * math.pi * i) / n_rays
            end_x = cx + math.cos(angle) * r_range
            end_y = cy + math.sin(angle) * r_range
            info = self.physics.space.segment_query_first(
                (cx, cy), (end_x, end_y), 1.0, self._ray_filter
            )
            if info is not None and info.shape is not None:
                norm_dist = float(max(0.0, min(1.0, info.alpha)))
                hit_pt = (float(info.point.x), float(info.point.y))
                readings.append(
                    RayReading(
                        start=(float(cx), float(cy)),
                        end=(end_x, end_y),
                        hit_point=hit_pt,
                        normalized_distance=norm_dist,
                        hit=True,
                    )
                )
            else:
                readings.append(
                    RayReading(
                        start=(float(cx), float(cy)),
                        end=(end_x, end_y),
                        hit_point=(end_x, end_y),
                        normalized_distance=1.0,
                        hit=False,
                    )
                )
        return readings

    def nearest_food_reading(self) -> tuple[float, float, float, float, tuple[float, float] | None]:
        """Return (detected, norm_dx, norm_dy, norm_dist, target_pos) for nearest food in range."""
        cx, cy = self.physics.creature_body.position
        r_range = self.config.sensor_range
        best_dist = r_range + 1.0
        best_dx = 0.0
        best_dy = 0.0
        best_pos: tuple[float, float] | None = None

        for food in self.physics.foods:
            dx = food.x - cx
            dy = food.y - cy
            dist = math.hypot(dx, dy)
            if dist <= r_range and dist < best_dist:
                best_dist = dist
                best_dx = dx / r_range
                best_dy = dy / r_range
                best_pos = (food.x, food.y)

        if best_pos is None:
            return 0.0, 0.0, 0.0, 1.0, None

        return 1.0, float(best_dx), float(best_dy), float(best_dist / r_range), best_pos

    def observe(self, energy: float) -> np.ndarray:
        """Build the normalized float32 observation vector in [-1.0, 1.0]."""
        cfg = self.config
        cx, cy = self.physics.creature_body.position
        vx, vy = self.physics.creature_body.velocity

        norm_x = float(np.clip(cx / cfg.width, 0.0, 1.0))
        norm_y = float(np.clip(cy / cfg.height, 0.0, 1.0))
        norm_vx = float(np.clip(vx / cfg.max_horizontal_speed, -1.0, 1.0))
        norm_vy = float(np.clip(vy / cfg.max_vertical_speed, -1.0, 1.0))
        grounded = 1.0 if self.physics.is_grounded else 0.0
        norm_energy = float(np.clip(energy / max(1e-6, cfg.max_energy), 0.0, 1.0))

        food_det, food_dx, food_dy, food_dist, _ = self.nearest_food_reading()
        ray_dists = [r.normalized_distance for r in self.cast_rays()]

        obs = np.array(
            [
                norm_x,
                norm_y,
                norm_vx,
                norm_vy,
                grounded,
                norm_energy,
                food_det,
                food_dx,
                food_dy,
                food_dist,
                *ray_dists,
            ],
            dtype=np.float32,
        )
        return np.clip(obs, -1.0, 1.0)
