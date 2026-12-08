"""Entry point for Project Genesis."""

from __future__ import annotations

import argparse

from genesis.config import WorldConfig
from genesis.world import GenesisWorld


def run_manual(seed: int | None = None) -> None:
    """Launch the interactive manual physics debug mode."""
    from genesis.renderer import WorldRenderer
    from genesis.sensors import CreatureSensors

    world = GenesisWorld(WorldConfig(seed=seed))
    sensors = CreatureSensors(world.physics)
    renderer = WorldRenderer(world, sensors=sensors, mode_label="MANUAL")
    try:
        while world.running:
            action = renderer.handle_events()
            result = world.step(action)
            if not result.alive and not world.paused:
                world.reset(increment_episode=True)
            renderer.render()
            renderer.tick()
    finally:
        renderer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Project Genesis — Autonomous RL Creature")
    parser.add_argument(
        "--timesteps",
        type=int,
        default=50_000,
        help="Total RL training timesteps (default: 50000)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from latest checkpoint and SQLite history",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run training without Pygame window",
    )
    parser.add_argument(
        "--manual",
        action="store_true",
        help="Run manual physics debug mode instead of RL training",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print saved Phase 4 experiment and episode statistics from SQLite",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run Phase 5 evaluation comparing untrained vs trained policy on standard & unfamiliar layouts",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=5,
        help="Number of episodes per layout during evaluation (default: 5)",
    )
    parser.add_argument(
        "--propose",
        action="store_true",
        help="Phase 6: Generate a bounded RL hyperparameter proposal (pending approval)",
    )
    parser.add_argument(
        "--test-proposal",
        type=int,
        default=None,
        help="Phase 6: Independently test proposal ID in an isolated sandbox",
    )
    parser.add_argument(
        "--approve-proposal",
        type=int,
        default=None,
        help="Phase 6: Human supervisor approval for proposal ID",
    )
    parser.add_argument(
        "--reject-proposal",
        type=int,
        default=None,
        help="Phase 6: Human supervisor rejection for proposal ID",
    )
    parser.add_argument(
        "--list-proposals",
        action="store_true",
        help="Phase 6: List all saved proposals and approval statuses",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--db-path", type=str, default="data/genesis.db", help="SQLite DB path")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Directory for policy checkpoints",
    )
    args = parser.parse_args()

    if args.stats:
        from genesis.storage import ExperimentStore

        store = ExperimentStore(args.db_path)
        exp_id, last_ep, last_ts = store.start_or_resume_experiment(
            algorithm="PPO", config=WorldConfig(seed=args.seed), resume=True
        )
        recent = store.get_recent_episodes(exp_id, limit=10)
        print(f"Experiment #{exp_id}: episodes={last_ep}, total_timesteps={last_ts}")
        for r in recent:
            print(
                f"  Ep {r.episode}: reward={r.reward:+.2f}, steps={r.survival_steps}, "
                f"food={r.food_collected}, ok={r.successful_actions}, fail={r.failed_actions}"
            )
        return

    if args.evaluate:
        from pathlib import Path
        from genesis.eval import run_evaluation

        ckpt = Path(args.checkpoint_dir) / "genesis_latest.zip"
        report = run_evaluation(
            ckpt,
            base_config=WorldConfig(seed=args.seed),
            episodes=args.eval_episodes,
            seed=args.seed if args.seed is not None else 100,
        )
        print("Phase 5 Evaluation Report:")
        for m in [report.baseline_standard, report.trained_standard, *report.trained_unfamiliar]:
            print(
                f"  [{m.policy_name:16s} | {m.layout_name:14s}] "
                f"mean_reward={m.mean_reward:+.2f}, "
                f"mean_steps={m.mean_survival_steps:.1f}, "
                f"mean_food={m.mean_food_collected:.2f}"
            )
        return

    if (
        args.propose
        or args.test_proposal is not None
        or args.approve_proposal is not None
        or args.reject_proposal is not None
        or args.list_proposals
    ):
        from genesis.self_improve import (
            apply_approved_proposal,
            evaluate_proposal_in_sandbox,
            propose_improvement,
        )
        from genesis.storage import ExperimentStore

        store = ExperimentStore(args.db_path)
        exp_id, _, _ = store.start_or_resume_experiment(
            algorithm="PPO", config=WorldConfig(seed=args.seed), resume=True
        )
        if args.propose:
            p = propose_improvement(store, exp_id)
            print(
                f"Proposed #{p.id} [{p.status}]: {p.parameter_name} "
                f"{p.current_value} -> {p.proposed_value} ({p.rationale})"
            )
        if args.test_proposal is not None:
            p = evaluate_proposal_in_sandbox(
                store,
                args.test_proposal,
                base_config=WorldConfig(seed=args.seed),
                timesteps=512,
                eval_episodes=2,
            )
            print(
                f"Tested #{p.id} [{p.status}]: baseline_reward={p.baseline_reward:+.2f}, "
                f"tested_reward={p.tested_reward:+.2f} (awaiting human approval)"
            )
        if args.approve_proposal is not None:
            p = store.set_proposal_decision(args.approve_proposal, approved=True)
            hp = apply_approved_proposal(store, p.id)
            print(f"Approved #{p.id}: updated hyperparams={hp}")
        if args.reject_proposal is not None:
            p = store.set_proposal_decision(args.reject_proposal, approved=False)
            print(f"Rejected #{p.id} [{p.status}]")
        if args.list_proposals:
            for p in store.list_proposals(exp_id):
                print(
                    f"  #{p.id} [{p.status}] {p.parameter_name}: "
                    f"{p.current_value} -> {p.proposed_value} "
                    f"(base={p.baseline_reward}, test={p.tested_reward}, human_ok={p.approved_by_human})"
                )
        return

    if args.manual:
        run_manual(seed=args.seed)
        return

    from genesis.trainer import train_genesis

    summary = train_genesis(
        total_timesteps=args.timesteps,
        config=WorldConfig(seed=args.seed),
        db_path=args.db_path,
        checkpoint_dir=args.checkpoint_dir,
        resume=args.resume,
        headless=args.headless,
    )
    print(
        f"Training complete: exp={summary['experiment_id']}, "
        f"episodes={summary['completed_episodes']}, "
        f"timesteps={summary['total_timesteps']}, "
        f"checkpoint={summary['checkpoint_path']}"
    )


if __name__ == "__main__":
    main()
