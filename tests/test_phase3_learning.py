"""Tests for Project Genesis Phase 3 & 4: RL training, SQLite logging, and resume."""

from pathlib import Path

from genesis.config import WorldConfig
from genesis.storage import EpisodeRecord, ExperimentStore
from genesis.trainer import train_genesis


def test_experiment_store_log_and_resume(tmp_path: Path) -> None:
    db_path = tmp_path / "test_genesis.db"
    store = ExperimentStore(db_path)
    cfg = WorldConfig(seed=42)

    exp_id, last_ep, last_ts = store.start_or_resume_experiment("PPO", cfg, resume=False)
    assert last_ep == 0
    assert last_ts == 0

    store.log_episode(
        exp_id,
        EpisodeRecord(
            episode=1,
            total_timesteps=250,
            reward=1.25,
            survival_steps=250,
            food_collected=2,
            successful_actions=5,
            failed_actions=1,
            final_energy=0.0,
            checkpoint_path="checkpoints/genesis_latest.zip",
        ),
    )

    resumed_id, resumed_ep, resumed_ts = store.start_or_resume_experiment("PPO", cfg, resume=True)
    assert resumed_id == exp_id
    assert resumed_ep == 1
    assert resumed_ts == 250

    recent = store.get_recent_episodes(exp_id, limit=10)
    assert len(recent) == 1
    assert recent[0].food_collected == 2


def test_ppo_training_and_resume_headless(tmp_path: Path) -> None:
    db_path = tmp_path / "train.db"
    ckpt_dir = tmp_path / "ckpts"
    cfg = WorldConfig(
        seed=42,
        initial_energy=6.0,
        energy_drain_per_step=0.1,
        max_steps_per_episode=120,
    )

    summary1 = train_genesis(
        total_timesteps=256,
        config=cfg,
        db_path=db_path,
        checkpoint_dir=ckpt_dir,
        resume=False,
        headless=True,
    )
    assert Path(summary1["checkpoint_path"]).exists()
    assert summary1["completed_episodes"] >= 1

    store = ExperimentStore(db_path)
    eps_after_first = store.get_recent_episodes(summary1["experiment_id"], limit=50)
    assert len(eps_after_first) == summary1["completed_episodes"]

    summary2 = train_genesis(
        total_timesteps=256,
        config=cfg,
        db_path=db_path,
        checkpoint_dir=ckpt_dir,
        resume=True,
        headless=True,
    )
    assert summary2["experiment_id"] == summary1["experiment_id"]
    assert summary2["completed_episodes"] > summary1["completed_episodes"]
