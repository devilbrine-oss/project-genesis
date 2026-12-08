"""Phase 6: Controlled self-improvement with isolated testing and human approval."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from genesis.config import WorldConfig
from genesis.eval import evaluate_policy
from genesis.storage import ExperimentStore, ProposalRecord
from genesis.trainer import train_genesis

# Strictly allowlisted RL hyperparameters; security, Docker, and supervisor rules are immutable.
DEFAULT_RL_HYPERPARAMS: dict[str, Any] = {
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "ent_coef": 0.0,
    "n_steps": 512,
}

ALLOWED_BOUNDS: dict[str, tuple[float, float]] = {
    "learning_rate": (1e-5, 3e-3),
    "gamma": (0.90, 0.999),
    "ent_coef": (0.0, 0.1),
    "n_steps": (128, 2048),
}


@dataclass(frozen=True)
class HyperparamProposal:
    parameter_name: str
    current_value: float
    proposed_value: float
    rationale: str


def _validate_proposal(parameter_name: str, proposed_value: float) -> float:
    if parameter_name not in ALLOWED_BOUNDS:
        raise PermissionError(
            f"Parameter '{parameter_name}' is outside the allowed RL tuning scope."
        )
    low, high = ALLOWED_BOUNDS[parameter_name]
    clamped = max(low, min(high, float(proposed_value)))
    if parameter_name == "n_steps":
        return float(int(round(clamped)))
    return clamped


def propose_improvement(
    store: ExperimentStore,
    experiment_id: int,
    current_hyperparams: dict[str, Any] | None = None,
) -> ProposalRecord:
    """Analyze recent episodes and propose one bounded RL hyperparameter change."""
    hp = dict(DEFAULT_RL_HYPERPARAMS)
    if current_hyperparams:
        hp.update(current_hyperparams)

    recent = store.get_recent_episodes(experiment_id, limit=20)
    if recent:
        mean_food = sum(r.food_collected for r in recent) / len(recent)
        mean_fail = sum(r.failed_actions for r in recent) / len(recent)
        mean_ok = sum(r.successful_actions for r in recent) / len(recent)
    else:
        mean_food = 0.0
        mean_fail = 0.0
        mean_ok = 0.0

    if mean_food < 0.5 and float(hp["ent_coef"]) < 0.02:
        param = "ent_coef"
        cur = float(hp[param])
        prop = _validate_proposal(param, max(0.01, cur + 0.01))
        rationale = (
            f"Recent mean food collected is {mean_food:.2f}; increasing exploration "
            f"entropy coefficient ({cur} -> {prop}) to encourage foraging discovery."
        )
    elif mean_fail > mean_ok and float(hp["learning_rate"]) > 1e-4:
        param = "learning_rate"
        cur = float(hp[param])
        prop = _validate_proposal(param, round(cur * 0.7, 6))
        rationale = (
            f"Failed actions ({mean_fail:.1f}) exceed successful actions ({mean_ok:.1f}); "
            f"reducing learning rate ({cur} -> {prop}) for steadier policy updates."
        )
    else:
        param = "gamma"
        cur = float(hp[param])
        prop = _validate_proposal(param, round(min(0.995, cur + 0.002), 4))
        rationale = (
            f"Adjusting discount factor ({cur} -> {prop}) to value longer survival horizons."
        )

    return store.create_proposal(
        experiment_id=experiment_id,
        parameter_name=param,
        current_value=json.dumps(cur),
        proposed_value=json.dumps(prop),
        rationale=rationale,
    )


def evaluate_proposal_in_sandbox(
    store: ExperimentStore,
    proposal_id: int,
    *,
    base_config: WorldConfig | None = None,
    timesteps: int = 512,
    eval_episodes: int = 2,
) -> ProposalRecord:
    """Test a proposal in an isolated temporary workspace without touching production state."""
    proposal = store.get_proposal(proposal_id)
    param = proposal.parameter_name
    proposed_val = _validate_proposal(param, float(json.loads(proposal.proposed_value)))
    current_val = _validate_proposal(param, float(json.loads(proposal.current_value)))

    cfg = base_config or WorldConfig(seed=42)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        base_summary = train_genesis(
            total_timesteps=timesteps,
            config=cfg,
            db_path=tmp / "base.db",
            checkpoint_dir=tmp / "base_ckpt",
            headless=True,
            hyperparams={param: current_val},
        )
        prop_summary = train_genesis(
            total_timesteps=timesteps,
            config=cfg,
            db_path=tmp / "prop.db",
            checkpoint_dir=tmp / "prop_ckpt",
            headless=True,
            hyperparams={param: proposed_val},
        )

        from stable_baselines3 import PPO

        base_model = PPO.load(base_summary["checkpoint_path"])
        prop_model = PPO.load(prop_summary["checkpoint_path"])

        base_metrics = evaluate_policy(
            base_model,
            cfg,
            layout_name="standard",
            policy_name="baseline_candidate",
            episodes=eval_episodes,
            seed=100,
        )
        prop_metrics = evaluate_policy(
            prop_model,
            cfg,
            layout_name="standard",
            policy_name="proposed_candidate",
            episodes=eval_episodes,
            seed=100,
        )

    return store.record_proposal_test(
        proposal_id=proposal_id,
        baseline_reward=base_metrics.mean_reward,
        tested_reward=prop_metrics.mean_reward,
    )


def apply_approved_proposal(
    store: ExperimentStore,
    proposal_id: int,
    current_hyperparams: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply a proposal ONLY after explicit human supervisor approval."""
    proposal = store.get_proposal(proposal_id)
    if not proposal.approved_by_human or proposal.status != "approved":
        raise PermissionError(
            f"Proposal {proposal_id} is '{proposal.status}' and has not been approved by a human."
        )
    hp = dict(DEFAULT_RL_HYPERPARAMS)
    if current_hyperparams:
        hp.update(current_hyperparams)

    val = _validate_proposal(proposal.parameter_name, float(json.loads(proposal.proposed_value)))
    hp[proposal.parameter_name] = int(val) if proposal.parameter_name == "n_steps" else val
    return hp
