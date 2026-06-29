"""Run a trained DQN policy in a continuous IstioEnv control loop.

This script mirrors the environment configuration used during training while
loading a previously saved Stable-Baselines3 DQN model checkpoint. The policy
is executed episode-by-episode until the requested number of episodes is
reached (or indefinitely if unspecified).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from datetime import datetime, timezone
from typing import Optional

from stable_baselines3 import DQN

from scripts.istio_env import IstioEnv
from train_dqn import DEFAULT_N_ACTIONS, action_mapper, reward_fn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load a trained DQN policy and drive IstioEnv in a loop."
    )
    parser.add_argument(
        "--model-path",
        required=True,
        help="Path to the saved Stable-Baselines3 DQN checkpoint (e.g. models/dqn_istio.zip)",
    )
    parser.add_argument(
        "--n-actions",
        type=int,
        default=DEFAULT_N_ACTIONS,
        help=f"Number of discrete actions exposed by the policy (default: {DEFAULT_N_ACTIONS})",
    )
    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=30.0,
        help="Sleep after each action to let metrics settle (matches training default).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=50,
        help="Maximum number of env steps per episode.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optional limit on the number of episodes to run (default: run indefinitely).",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use deterministic action selection (greedy) instead of policy sampling.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not push DestinationRule updates; only gather observations.",
    )
    parser.add_argument(
        "--log-path",
        type=str,
        default=None,
        help="Optional explicit JSONL log path for the environment (default: logs/rl_env-<ts>.jsonl).",
    )
    parser.add_argument(
        "--summary-path",
        type=str,
        default=None,
        help="Optional JSON summary path for timing/overhead (default: logs/dqn_policy_summary-<ts>.json).",
    )
    return parser.parse_args()


def _resolve_log_path(explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return os.path.join("logs", f"rl_env-{ts}.jsonl")


def _ensure_parent(path: str) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)


def _write_summary(path: str, payload: dict) -> None:
    _ensure_parent(path)
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)


def main() -> None:
    args = parse_args()
    started_at = datetime.now(timezone.utc)
    started_perf = time.perf_counter()

    if args.n_actions != DEFAULT_N_ACTIONS:
        raise ValueError(
            f"--n-actions must equal {DEFAULT_N_ACTIONS} to align with the bundled action mapper."
        )

    log_path = _resolve_log_path(args.log_path)
    _ensure_parent(log_path)
    summary_path = args.summary_path
    if summary_path is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        summary_path = os.path.join("logs", f"dqn_policy_summary-{ts}.json")
    args.log_path = log_path
    args.summary_path = summary_path

    env = IstioEnv(
        n_actions=args.n_actions,
        settle_seconds=args.settle_seconds,
        max_steps=args.max_steps,
        reward_fn=reward_fn,
        action_mapper=action_mapper,
        dry_run=args.dry_run,
        log_path=log_path,
    )

    # Load policy with the environment attached so Stable-Baselines3 can
    # access its spaces and normalization properties.
    model = DQN.load(args.model_path, env=env, device="auto")

    stop_requested = False

    def _handle_sigint(signum, frame) -> None:  # type: ignore[override]
        nonlocal stop_requested
        stop_requested = True
        print("Received interrupt; will exit after current step.")

    signal.signal(signal.SIGINT, _handle_sigint)
    signal.signal(signal.SIGTERM, _handle_sigint)

    episode_idx = 0
    total_steps = 0
    total_reward = 0.0
    completed = False
    try:
        while not stop_requested:
            if args.max_episodes is not None and episode_idx >= args.max_episodes:
                completed = True
                break

            obs, info = env.reset()
            done = False
            truncated = False
            episode_reward = 0.0
            episode_steps = 0

            while not (done or truncated or stop_requested):
                action, _ = model.predict(obs, deterministic=args.deterministic)
                obs, reward, done, truncated, info = env.step(action)
                episode_reward += float(reward)
                total_reward += float(reward)
                episode_steps += 1
                total_steps += 1

            episode_idx += 1
            print(
                f"[episode {episode_idx}] steps={episode_steps} "
                f"reward={episode_reward:.3f} terminated={done} truncated={truncated}"
            )
    finally:
        env.close()
        finished_at = datetime.now(timezone.utc)
        summary = {
            "event": "dqn_policy_summary",
            "started_at": started_at.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "finished_at": finished_at.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "wall_time_seconds": time.perf_counter() - started_perf,
            "completed": completed,
            "stop_requested": stop_requested,
            "episodes": episode_idx,
            "steps": total_steps,
            "total_reward": total_reward,
            "model_path": args.model_path,
            "deterministic": args.deterministic,
            "settle_seconds": args.settle_seconds,
            "max_steps": args.max_steps,
            "max_episodes": args.max_episodes,
            "dry_run": args.dry_run,
            "env_log_path": log_path,
            "summary_path": summary_path,
            "args": vars(args),
        }
        _write_summary(summary_path, summary)


if __name__ == "__main__":
    main()
