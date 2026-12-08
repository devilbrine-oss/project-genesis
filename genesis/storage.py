"""SQLite persistence for Project Genesis experiments, episodes, and checkpoints."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from genesis.config import WorldConfig


@dataclass(frozen=True)
class EpisodeRecord:
    """Metrics recorded at the end of a single training episode."""

    episode: int
    total_timesteps: int
    reward: float
    survival_steps: int
    food_collected: int
    successful_actions: int
    failed_actions: int
    final_energy: float
    checkpoint_path: str | None = None


class ExperimentStore:
    """Stores experiment configuration, episode metrics, and checkpoint paths in SQLite."""

    def __init__(self, db_path: str | Path = "data/genesis.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    config_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id INTEGER NOT NULL,
                    episode INTEGER NOT NULL,
                    total_timesteps INTEGER NOT NULL,
                    reward REAL NOT NULL,
                    survival_steps INTEGER NOT NULL,
                    food_collected INTEGER NOT NULL,
                    successful_actions INTEGER NOT NULL,
                    failed_actions INTEGER NOT NULL,
                    final_energy REAL NOT NULL,
                    checkpoint_path TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (experiment_id) REFERENCES experiments(id)
                )
                """
            )

    def start_or_resume_experiment(
        self, algorithm: str, config: WorldConfig, resume: bool = False
    ) -> tuple[int, int, int]:
        """Return (experiment_id, last_episode, last_timesteps)."""
        with self._connect() as conn:
            if resume:
                row = conn.execute(
                    "SELECT id FROM experiments ORDER BY id DESC LIMIT 1"
                ).fetchone()
                if row is not None:
                    exp_id = int(row["id"])
                    ep_row = conn.execute(
                        """
                        SELECT COALESCE(MAX(episode), 0) AS max_ep,
                               COALESCE(MAX(total_timesteps), 0) AS max_ts
                        FROM episodes WHERE experiment_id = ?
                        """,
                        (exp_id,),
                    ).fetchone()
                    return exp_id, int(ep_row["max_ep"]), int(ep_row["max_ts"])

            now = datetime.now(timezone.utc).isoformat()
            config_json = json.dumps(asdict(config), indent=2)
            cur = conn.execute(
                "INSERT INTO experiments (created_at, algorithm, config_json) VALUES (?, ?, ?)",
                (now, algorithm, config_json),
            )
            return int(cur.lastrowid), 0, 0

    def log_episode(self, experiment_id: int, record: EpisodeRecord) -> None:
        """Persist one completed episode's statistics."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO episodes (
                    experiment_id, episode, total_timesteps, reward,
                    survival_steps, food_collected, successful_actions,
                    failed_actions, final_energy, checkpoint_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    experiment_id,
                    record.episode,
                    record.total_timesteps,
                    record.reward,
                    record.survival_steps,
                    record.food_collected,
                    record.successful_actions,
                    record.failed_actions,
                    record.final_energy,
                    record.checkpoint_path,
                    now,
                ),
            )

    def get_recent_episodes(self, experiment_id: int, limit: int = 50) -> list[EpisodeRecord]:
        """Fetch the most recent episodes in chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT episode, total_timesteps, reward, survival_steps,
                       food_collected, successful_actions, failed_actions,
                       final_energy, checkpoint_path
                FROM episodes
                WHERE experiment_id = ?
                ORDER BY episode DESC
                LIMIT ?
                """,
                (experiment_id, limit),
            ).fetchall()

        records = [
            EpisodeRecord(
                episode=int(r["episode"]),
                total_timesteps=int(r["total_timesteps"]),
                reward=float(r["reward"]),
                survival_steps=int(r["survival_steps"]),
                food_collected=int(r["food_collected"]),
                successful_actions=int(r["successful_actions"]),
                failed_actions=int(r["failed_actions"]),
                final_energy=float(r["final_energy"]),
                checkpoint_path=r["checkpoint_path"],
            )
            for r in rows
        ]
        records.reverse()
        return records
