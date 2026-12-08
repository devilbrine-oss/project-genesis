"""Pygame visual interface for Project Genesis Phase 1."""

from __future__ import annotations

import pygame

from genesis.sensors import CreatureSensors
from genesis.world import ACTION_IDLE, ACTION_JUMP, ACTION_LEFT, ACTION_NAMES, ACTION_RIGHT, GenesisWorld

BG_COLOR = (18, 22, 30)
WALL_COLOR = (52, 60, 74)
GROUND_COLOR = (66, 78, 92)
OBSTACLE_COLOR = (95, 108, 128)
FOOD_COLOR = (92, 214, 126)
FOOD_GLOW_COLOR = (45, 110, 68)
TEXT_COLOR = (232, 236, 242)
MUTED_TEXT_COLOR = (160, 170, 186)
ENERGY_BG_COLOR = (45, 50, 62)
ENERGY_HIGH_COLOR = (86, 204, 128)
ENERGY_LOW_COLOR = (230, 92, 92)


class WorldRenderer:
    """Renders the 2D physics world and handles interactive simulation controls."""

    def __init__(
        self,
        world: GenesisWorld,
        sensors: CreatureSensors | None = None,
        mode_label: str = "MANUAL",
    ) -> None:
        self.world = world
        self.sensors = sensors
        self.mode_label = mode_label
        self.show_sensors = True
        self.reward_history: list[float] = []
        self.food_history: list[int] = []
        pygame.init()
        pygame.display.set_caption("Project Genesis — 2D Learning Simulation")
        self.screen = pygame.display.set_mode((world.config.width, world.config.height))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 16)
        self.small_font = pygame.font.SysFont("consolas", 13)

    def handle_events(self) -> int:
        """Process window/keyboard events and return manual test action."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.world.stop()
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    self.world.stop()
                elif event.key == pygame.K_SPACE:
                    self.world.toggle_pause()
                elif event.key == pygame.K_r:
                    self.world.reset(increment_episode=True)
                    self.world.start()
                elif event.key == pygame.K_v:
                    self.show_sensors = not self.show_sensors

        keys = pygame.key.get_pressed()
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            return ACTION_JUMP
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            return ACTION_LEFT
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            return ACTION_RIGHT
        return ACTION_IDLE

    def render(self) -> None:
        """Draw the current world state and HUD to the Pygame window."""
        cfg = self.world.config
        self.screen.fill(BG_COLOR)

        # Walls (left, right, ceiling)
        t = int(cfg.wall_thickness)
        pygame.draw.rect(self.screen, WALL_COLOR, (0, 0, t, cfg.height))
        pygame.draw.rect(self.screen, WALL_COLOR, (cfg.width - t, 0, t, cfg.height))
        pygame.draw.rect(self.screen, WALL_COLOR, (0, 0, cfg.width, t))

        # Ground
        g_y = int(self.world.physics.ground_top_y)
        pygame.draw.rect(self.screen, GROUND_COLOR, (0, g_y, cfg.width, int(cfg.ground_height)))

        # Obstacles
        for obs in self.world.physics.get_obstacles():
            pygame.draw.rect(
                self.screen,
                OBSTACLE_COLOR,
                (int(obs.x), int(obs.y), int(obs.width), int(obs.height)),
                border_radius=4,
            )

        # Food
        for food in self.world.physics.foods:
            fx, fy = int(food.x), int(food.y)
            pygame.draw.circle(self.screen, FOOD_GLOW_COLOR, (fx, fy), int(food.radius) + 4)
            pygame.draw.circle(self.screen, FOOD_COLOR, (fx, fy), int(food.radius))

        # Local sensor rays & food vector (Phase 2)
        if self.sensors is not None and self.show_sensors:
            self._render_sensors()

        # Creature
        cx, cy = self.world.physics.creature_body.position
        vx, _ = self.world.physics.creature_body.velocity
        r = int(cfg.creature_radius)
        energy_ratio = self.world.energy / max(1e-6, cfg.max_energy)
        creature_color = (
            int(230 - 130 * energy_ratio),
            int(110 + 110 * energy_ratio),
            int(110 + 130 * energy_ratio),
        )
        pygame.draw.circle(self.screen, creature_color, (int(cx), int(cy)), r)
        pygame.draw.circle(self.screen, TEXT_COLOR, (int(cx), int(cy)), r, 2)

        # Simple facing indicator dot
        eye_offset_x = 5 if vx >= 0 else -5
        pygame.draw.circle(self.screen, BG_COLOR, (int(cx) + eye_offset_x, int(cy) - 3), 3)

        self._render_hud(energy_ratio)
        if self.reward_history:
            self._render_performance_graph()
        pygame.display.flip()

    def update_history(self, rewards: list[float], foods: list[int]) -> None:
        """Update recent episode reward and food history for the live graph."""
        self.reward_history = rewards[-40:]
        self.food_history = foods[-40:]

    def _render_hud(self, energy_ratio: float) -> None:
        cfg = self.world.config
        status = "PAUSED" if self.world.paused else ("ENDED (Press R)" if not self.world.alive else "RUNNING")
        action_name = ACTION_NAMES.get(self.world.last_action, "IDLE")
        grounded_text = "YES" if self.world.physics.is_grounded else "NO"

        hud_line = (
            f"[{self.mode_label}]  Ep: {self.world.episode}  |  Step: {self.world.step_count}  |  "
            f"Food: {self.world.food_collected}  |  Grounded: {grounded_text}  |  "
            f"Action: {action_name}  |  Status: {status}"
        )
        text_surf = self.font.render(hud_line, True, TEXT_COLOR)
        self.screen.blit(text_surf, (int(cfg.wall_thickness) + 10, int(cfg.wall_thickness) + 8))

        # Energy bar
        bar_x = int(cfg.wall_thickness) + 10
        bar_y = int(cfg.wall_thickness) + 32
        bar_w = 180
        bar_h = 12
        pygame.draw.rect(self.screen, ENERGY_BG_COLOR, (bar_x, bar_y, bar_w, bar_h), border_radius=3)
        fill_w = max(0, int(bar_w * min(1.0, energy_ratio)))
        bar_color = ENERGY_HIGH_COLOR if energy_ratio > 0.3 else ENERGY_LOW_COLOR
        if fill_w > 0:
            pygame.draw.rect(self.screen, bar_color, (bar_x, bar_y, fill_w, bar_h), border_radius=3)

        energy_label = self.small_font.render(
            f"Energy: {self.world.energy:5.1f}/{cfg.max_energy:.0f}", True, TEXT_COLOR
        )
        self.screen.blit(energy_label, (bar_x + bar_w + 10, bar_y - 2))

        controls = "[SPACE] Pause/Resume   [V] Sensors   [Q/ESC] Stop & Save"
        if self.mode_label == "MANUAL":
            controls += "   [R] Reset   [A/D] Move   [W] Jump"
        ctrl_surf = self.small_font.render(controls, True, MUTED_TEXT_COLOR)
        self.screen.blit(ctrl_surf, (int(cfg.wall_thickness) + 10, cfg.height - int(cfg.ground_height) + 16))

    def _render_performance_graph(self) -> None:
        cfg = self.world.config
        graph_w = 220
        graph_h = 74
        gx = cfg.width - int(cfg.wall_thickness) - graph_w - 10
        gy = int(cfg.wall_thickness) + 34

        pygame.draw.rect(self.screen, (26, 32, 44), (gx, gy, graph_w, graph_h), border_radius=4)
        pygame.draw.rect(self.screen, (60, 72, 92), (gx, gy, graph_w, graph_h), 1, border_radius=4)

        latest_rew = self.reward_history[-1]
        latest_food = self.food_history[-1] if self.food_history else 0
        title = self.small_font.render(
            f"Last Ep: R={latest_rew:+.2f}  Food={latest_food}", True, TEXT_COLOR
        )
        self.screen.blit(title, (gx + 6, gy + 4))

        values = self.reward_history
        if len(values) < 2:
            return
        min_v = min(values)
        max_v = max(values)
        span = max(1e-3, max_v - min_v)
        plot_x = gx + 8
        plot_y = gy + 24
        plot_w = graph_w - 16
        plot_h = graph_h - 30

        points: list[tuple[int, int]] = []
        for idx, val in enumerate(values):
            px = plot_x + int((idx / (len(values) - 1)) * plot_w)
            py = plot_y + plot_h - int(((val - min_v) / span) * plot_h)
            points.append((px, py))

        pygame.draw.lines(self.screen, (92, 214, 126), False, points, 2)

    def _render_sensors(self) -> None:
        if self.sensors is None:
            return
        for ray in self.sensors.cast_rays():
            color = (220, 120, 90) if ray.hit else (70, 86, 110)
            pygame.draw.line(
                self.screen,
                color,
                (int(ray.start[0]), int(ray.start[1])),
                (int(ray.hit_point[0]), int(ray.hit_point[1])),
                1,
            )
            if ray.hit:
                pygame.draw.circle(
                    self.screen, (240, 150, 100), (int(ray.hit_point[0]), int(ray.hit_point[1])), 3
                )

        detected, _, _, _, target_pos = self.sensors.nearest_food_reading()
        if detected > 0.0 and target_pos is not None:
            cx, cy = self.world.physics.creature_body.position
            pygame.draw.line(
                self.screen,
                (110, 230, 150),
                (int(cx), int(cy)),
                (int(target_pos[0]), int(target_pos[1])),
                1,
            )

    def tick(self) -> None:
        """Cap frame rate to configured FPS."""
        self.clock.tick(self.world.config.fps)

    def close(self) -> None:
        """Cleanly shut down Pygame."""
        pygame.quit()
