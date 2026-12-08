"""Autonomous reinforcement learning trainer for Project Genesis (Phase 3 & 4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from genesis.config import WorldConfig
from genesis.env import GenesisEnv
from genesis.storage import EpisodeRecord, ExperimentStore
from genesis.world import ACTION_JUMP


class GenesisTrainingCallback(BaseCallback):
    """Tracks episode metrics, logs to SQLite, saves checkpoints, and updates live UI."""

    def __init__(
        self,
        env: GenesisEnv,
        store: ExperimentStore,
        experiment_id: int,
        checkpoint_dir: Path,
        starting_episode: int = 0,
        starting_timesteps: int = 0,
        checkpoint_every_episodes: int = 5,
        render: bool = True,
    ) -> None:
        super().__init__()
        self.genesis_env = env
        self.store = store
        self.experiment_id = experiment_id
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.completed_episodes = starting_episode
        self.starting_timesteps = starting_timesteps
        self.checkpoint_every_episodes = checkpoint_every_episodes
        self.render_enabled = render

        self._ep_reward = 0.0
        self._ep_steps = 0
        self._ep_successful_actions = 0
        self._ep_failed_actions = 0
        self._was_grounded = True
        self._renderer = None

        recent = self.store.get_recent_episodes(self.experiment_id, limit=40)
        self._reward_history = [r.reward for r in recent]
        self._food_history = [r.food_collected for r in recent]

    def _on_training_start(self) -> None:
        if self.render_enabled:
            from genesis.renderer import WorldRenderer

            self._renderer = WorldRenderer(
                self.genesis_env.world,
                sensors=self.genesis_env.sensors,
                mode_label="RL TRAINING (PPO)",
            )
            self._renderer.update_history(self._reward_history, self._food_history)

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        actions = self.locals.get("actions")

        step_reward = float(rewards[0]) if rewards is not None else 0.0
        done = bool(dones[0]) if dones is not None else False
        info: dict[str, Any] = infos[0] if infos else {}
        action = int(actions[0]) if actions is not None else 0

        self._ep_reward += step_reward
        self._ep_steps += 1

        if step_reward > 0.1:
            self._ep_successful_actions += 1
        if action == ACTION_JUMP:
            if self._was_grounded:
                self._ep_successful_actions += 1
            else:
                self._ep_failed_actions += 1
        self._was_grounded = bool(info.get("is_grounded", True))

        if self._renderer is not None:
            self._renderer.handle_events()
            if not self.genesis_env.world.running:
                return False
            while self.genesis_env.world.paused and self.genesis_env.world.running:
                self._renderer.handle_events()
                self._renderer.render()
                self._renderer.tick()
            if not self.genesis_env.world.running:
                return False
            self._renderer.render()
            self._renderer.tick()

        if done:
            self.completed_episodes += 1
            total_ts = self.starting_timesteps + self.num_timesteps
            food_count = int(info.get("food_collected", 0))
            final_energy = float(info.get("energy", 0.0))

            ckpt_path: str | None = None
            if self.completed_episodes % self.checkpoint_every_episodes == 0:
                latest_path = self.checkpoint_dir / "genesis_latest.zip"
                self.model.save(latest_path)
                ckpt_path = str(latest_path)

            record = EpisodeRecord(
                episode=self.completed_episodes,
                total_timesteps=total_ts,
                reward=self._ep_reward,
                survival_steps=self._ep_steps,
                food_collected=food_count,
                successful_actions=self._ep_successful_actions,
                failed_actions=self._ep_failed_actions,
                final_energy=final_energy,
                checkpoint_path=ckpt_path,
            )
            self.store.log_episode(self.experiment_id, record)
            self._reward_history.append(self._ep_reward)
            self._food_history.append(food_count)
            if self._renderer is not None:
                self._renderer.update_history(self._reward_history, self._food_history)

            self._ep_reward = 0.0
            self._ep_steps = 0
            self._ep_successful_actions = 0
            self._ep_failed_actions = 0
            self._was_grounded = True

        return True

    def _on_training_end(self) -> None:
        latest_path = self.checkpoint_dir / "genesis_latest.zip"
        self.model.save(latest_path)
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def train_genesis(
    total_timesteps: int = 20_000,
    config: WorldConfig | None = None,
    db_path: str | Path = "data/genesis.db",
    checkpoint_dir: str | Path = "checkpoints",
    resume: bool = False,
    headless: bool = False,
    hyperparams: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train Genesis with a randomly initialized (or resumed) PPO policy."""
    cfg = config or WorldConfig()
    env = GenesisEnv(cfg)
    store = ExperimentStore(db_path)
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = ckpt_dir / "genesis_latest.zip"

    exp_id, last_ep, last_ts = store.start_or_resume_experiment(
        algorithm="PPO", config=cfg, resume=resume
    )

    if resume and latest_ckpt.exists():
        model = PPO.load(latest_ckpt, env=env)
    else:
        hp = hyperparams or {}
        # Randomly initialized neural network (no pretrained weights)
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=float(hp.get("learning_rate", 3e-4)),
            n_steps=int(hp.get("n_steps", 512)),
            batch_size=64,
            n_epochs=10,
            gamma=float(hp.get("gamma", 0.99)),
            ent_coef=float(hp.get("ent_coef", 0.0)),
            policy_kwargs={"net_arch": [64, 64]},
            seed=cfg.seed,
            verbose=0,
        )

    callback = GenesisTrainingCallback(
        env=env,
        store=store,
        experiment_id=exp_id,
        checkpoint_dir=ckpt_dir,
        starting_episode=last_ep,
        starting_timesteps=last_ts,
        render=not headless,
    )

    try:
        model.learn(total_timesteps=total_timesteps, callback=callback, reset_num_timesteps=not resume)
    finally:
        model.save(latest_ckpt)
        env.close()

    return {
        "experiment_id": exp_id,
        "completed_episodes": callback.completed_episodes,
        "total_timesteps": last_ts + model.num_timesteps,
        "checkpoint_path": str(latest_ckpt),
        "db_path": str(db_path),
    }
