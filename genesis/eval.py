"""Phase 5: Evaluation on standard and unfamiliar obstacle layouts."""

from __future__ import annotations

from dataclasses import dataclass, replace

from genesis.config import ObstacleSpec, WorldConfig


@dataclass(frozen=True)
class LayoutMetrics:
    """Aggregated evaluation metrics for one policy on one layout."""

    layout_name: str
    policy_name: str
    episodes: int
    mean_reward: float
    mean_survival_steps: float
    mean_food_collected: float


@dataclass(frozen=True)
class EvaluationReport:
    """Comparison of untrained vs trained policy across standard and unfamiliar layouts."""

    baseline_standard: LayoutMetrics
    trained_standard: LayoutMetrics
    trained_unfamiliar: list[LayoutMetrics]


def unfamiliar_layouts(base: WorldConfig | None = None) -> dict[str, WorldConfig]:
    """Return unfamiliar obstacle layouts unseen during default training."""
    cfg = base or WorldConfig()
    return {
        "high_platforms": replace(
            cfg,
            obstacles=[
                ObstacleSpec(x=200.0, y=400.0, width=110.0, height=92.0),
                ObstacleSpec(x=430.0, y=360.0, width=120.0, height=132.0),
                ObstacleSpec(x=680.0, y=410.0, width=100.0, height=82.0),
            ],
        ),
        "narrow_gaps": replace(
            cfg,
            obstacles=[
                ObstacleSpec(x=180.0, y=442.0, width=55.0, height=50.0),
                ObstacleSpec(x=340.0, y=422.0, width=55.0, height=70.0),
                ObstacleSpec(x=520.0, y=422.0, width=55.0, height=70.0),
                ObstacleSpec(x=710.0, y=442.0, width=55.0, height=50.0),
            ],
        ),
    }
