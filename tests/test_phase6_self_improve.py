"""Tests for Project Genesis Phase 6: Controlled self-improvement and human approval."""

from pathlib import Path

import pytest

from genesis.config import WorldConfig
from genesis.self_improve import (
    _validate_proposal,
    apply_approved_proposal,
    evaluate_proposal_in_sandbox,
    propose_improvement,
)
from genesis.storage import EpisodeRecord, ExperimentStore


def test_disallowed_parameter_is_blocked() -> None:
    with pytest.raises(PermissionError):
        _validate_proposal("docker_privileged", 1.0)


def test_unapproved_proposal_cannot_be_applied(tmp_path: Path) -> None:
    store = ExperimentStore(tmp_path / "p6.db")
    cfg = WorldConfig(seed=42)
    exp_id, _, _ = store.start_or_resume_experiment("PPO", cfg, resume=False)
    store.log_episode(
        exp_id,
        EpisodeRecord(
            episode=1,
            total_timesteps=200,
            reward=-1.5,
            survival_steps=200,
            food_collected=0,
            successful_actions=1,
            failed_actions=5,
            final_energy=0.0,
        ),
    )

    proposal = propose_improvement(store, exp_id)
    assert proposal.status == "pending"
    assert not proposal.approved_by_human

    with pytest.raises(PermissionError):
        apply_approved_proposal(store, proposal.id)


def test_isolated_test_and_human_approval_flow(tmp_path: Path) -> None:
    store = ExperimentStore(tmp_path / "p6_flow.db")
    cfg = WorldConfig(
        seed=42,
        initial_energy=8.0,
        energy_drain_per_step=0.1,
        max_steps_per_episode=120,
    )
    exp_id, _, _ = store.start_or_resume_experiment("PPO", cfg, resume=False)
    proposal = propose_improvement(store, exp_id)

    tested = evaluate_proposal_in_sandbox(
        store,
        proposal.id,
        base_config=cfg,
        timesteps=128,
        eval_episodes=2,
    )
    assert tested.status == "tested"
    assert not tested.approved_by_human
    assert tested.baseline_reward is not None
    assert tested.tested_reward is not None

    with pytest.raises(PermissionError):
        apply_approved_proposal(store, tested.id)

    approved = store.set_proposal_decision(tested.id, approved=True)
    assert approved.status == "approved"
    assert approved.approved_by_human

    updated_hp = apply_approved_proposal(store, approved.id)
    assert float(updated_hp[approved.parameter_name]) == pytest.approx(
        float(approved.proposed_value)
    )
