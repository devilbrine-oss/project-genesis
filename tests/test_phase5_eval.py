"""Tests for Project Genesis Phase 5: Evaluation and unfamiliar layout generalization."""

from pathlib import Path

from genesis.config import WorldConfig
from genesis.eval import run_evaluation, unfamiliar_layouts
from genesis.trainer import train_genesis


def test_unfamiliar_layouts_differ_from_standard() -> None:
    std = WorldConfig()
    layouts = unfamiliar_layouts(std)
    assert "high_platforms" in layouts
    assert "narrow_gaps" in layouts
    assert layouts["high_platforms"].obstacles != std.obstacles
    assert layouts["narrow_gaps"].obstacles != std.obstacles


def test_run_evaluation_produces_complete_report(tmp_path: Path) -> None:
    db_path = tmp_path / "eval.db"
    ckpt_dir = tmp_path / "ckpts"
    cfg = WorldConfig(
        seed=42,
        initial_energy=10.0,
        energy_drain_per_step=0.1,
        max_steps_per_episode=150,
    )

    summary = train_genesis(
        total_timesteps=256,
        config=cfg,
        db_path=db_path,
        checkpoint_dir=ckpt_dir,
        headless=True,
    )

    report = run_evaluation(
        summary["checkpoint_path"],
        base_config=cfg,
        episodes=2,
        seed=100,
    )
    assert report.baseline_standard.layout_name == "standard"
    assert report.baseline_standard.policy_name == "untrained_random"
    assert report.trained_standard.policy_name == "trained_ppo"
    assert len(report.trained_unfamiliar) == 2
    assert all(m.episodes == 2 for m in report.trained_unfamiliar)
