"""SQLite persistence for Project Genesis experiments, episodes, and checkpoints."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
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


@dataclass(frozen=True)
class ProposalRecord:
    """Learning-system improvement proposal awaiting independent test & human approval."""

    id: int
    experiment_id: int
    parameter_name: str
    current_value: str
    proposed_value: str
    rationale: str
    status: str
    baseline_reward: float | None = None
    tested_reward: float | None = None
    approved_by_human: bool = False


class ExperimentStore:
    """Stores experiment configuration, episode metrics, and checkpoint paths in SQLite."""

    def __init__(self, db_path: str | Path = "data/genesis.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS proposals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    parameter_name TEXT NOT NULL,
                    current_value TEXT NOT NULL,
                    proposed_value TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    status TEXT NOT NULL,
                    baseline_reward REAL,
                    tested_reward REAL,
                    approved_by_human INTEGER NOT NULL DEFAULT 0,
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

    def create_proposal(
        self,
        experiment_id: int,
        parameter_name: str,
        current_value: str,
        proposed_value: str,
        rationale: str,
    ) -> ProposalRecord:
        """Store a new learning-system proposal in 'pending' state."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO proposals (
                    experiment_id, created_at, parameter_name,
                    current_value, proposed_value, rationale, status, approved_by_human
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending', 0)
                """,
                (experiment_id, now, parameter_name, current_value, proposed_value, rationale),
            )
            pid = int(cur.lastrowid)
        return self.get_proposal(pid)

    def get_proposal(self, proposal_id: int) -> ProposalRecord:
        """Fetch a single proposal by ID."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, experiment_id, parameter_name, current_value,
                       proposed_value, rationale, status, baseline_reward,
                       tested_reward, approved_by_human
                FROM proposals WHERE id = ?
                """,
                (proposal_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Proposal {proposal_id} not found")
        return ProposalRecord(
            id=int(row["id"]),
            experiment_id=int(row["experiment_id"]),
            parameter_name=str(row["parameter_name"]),
            current_value=str(row["current_value"]),
            proposed_value=str(row["proposed_value"]),
            rationale=str(row["rationale"]),
            status=str(row["status"]),
            baseline_reward=float(row["baseline_reward"]) if row["baseline_reward"] is not None else None,
            tested_reward=float(row["tested_reward"]) if row["tested_reward"] is not None else None,
            approved_by_human=bool(row["approved_by_human"]),
        )

    def list_proposals(self, experiment_id: int | None = None) -> list[ProposalRecord]:
        """List proposals, optionally filtered by experiment_id."""
        with self._connect() as conn:
            if experiment_id is not None:
                rows = conn.execute(
                    "SELECT id FROM proposals WHERE experiment_id = ? ORDER BY id DESC",
                    (experiment_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT id FROM proposals ORDER BY id DESC").fetchall()
        return [self.get_proposal(int(r["id"])) for r in rows]

    def record_proposal_test(
        self, proposal_id: int, baseline_reward: float, tested_reward: float
    ) -> ProposalRecord:
        """Record independent test results without approving the proposal."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE proposals
                SET status = 'tested', baseline_reward = ?, tested_reward = ?
                WHERE id = ?
                """,
                (baseline_reward, tested_reward, proposal_id),
            )
        return self.get_proposal(proposal_id)

    def set_proposal_decision(self, proposal_id: int, approved: bool) -> ProposalRecord:
        """Record explicit human supervisor approval or rejection."""
        status = "approved" if approved else "rejected"
        flag = 1 if approved else 0
        with self._connect() as conn:
            conn.execute(
                "UPDATE proposals SET status = ?, approved_by_human = ? WHERE id = ?",
                (status, flag, proposal_id),
            )
        return self.get_proposal(proposal_id)
