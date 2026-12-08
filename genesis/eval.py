"""Phase 5: Evaluation on standard and unfamiliar obstacle layouts."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from stable_baselines3 import PPO

from genesis.config import ObstacleSpec, WorldConfig
from genesis.env import GenesisEnv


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


def evaluate_policy(
    model: PPO | None,
    config: WorldConfig,
    *,
    layout_name: str,
    policy_name: str,
    episodes: int = 5,
    seed: int = 100,
) -> LayoutMetrics:
    """Evaluate a PPO model (or random baseline when model is None) over N episodes."""
    env = GenesisEnv(config)
    total_reward = 0.0
    total_steps = 0
    total_food = 0

    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            done = False
            while not done:
                if model is None:
                    action = int(env.action_space.sample())
                else:
                    action_arr, _ = model.predict(obs, deterministic=True)
                    action = int(action_arr)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                total_steps += 1
                done = terminated or truncated
            total_food += int(info.get("food_collected", 0))
    finally:
        env.close()

    n = max(1, episodes)
    return LayoutMetrics(
        layout_name=layout_name,
        policy_name=policy_name,
        episodes=episodes,
        mean_reward=total_reward / n,
        mean_survival_steps=total_steps / n,
        mean_food_collected=total_food / n,
    )


def run_evaluation(
    checkpoint_path: str | Path = "checkpoints/genesis_latest.zip",
    *,
    base_config: WorldConfig | None = None,
    episodes: int = 5,
    seed: int = 100,
) -> EvaluationReport:
    """Compare an untrained random policy against a saved checkpoint on standard and unfamiliar layouts."""
    cfg = base_config or WorldConfig(seed=seed)
    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    model = PPO.load(ckpt)
    baseline_standard = evaluate_policy(
        None,
        cfg,
        layout_name="standard",
        policy_name="untrained_random",
        episodes=episodes,
        seed=seed,
    )
    trained_standard = evaluate_policy(
        model,
        cfg,
        layout_name="standard",
        policy_name="trained_ppo",
        episodes=episodes,
        seed=seed,
    )

    unfamiliar_results: list[LayoutMetrics] = []
    for name, layout_cfg in unfamiliar_layouts(cfg).items():
        unfamiliar_results.append(
            evaluate_policy(
                model,
                layout_cfg,
                layout_name=name,
                policy_name="trained_ppo",
                episodes=episodes,
                seed=seed,
            )
        )

    return EvaluationReport(
        baseline_standard=baseline_standard,
        trained_standard=trained_standard,
        trained_unfamiliar=unfamiliar_results,
    )
