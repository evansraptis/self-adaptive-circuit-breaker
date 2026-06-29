"""Train a DQN agent on the IstioEnv using Stable-Baselines3.

Usage (after installing requirements):
  python train_dqn.py --total-timesteps 200000 --n-actions 9

Customize the `action_mapper` and `reward_fn` below to match your use case.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Dict, Tuple
import os
from datetime import datetime, timezone

from scripts.get_current_state import get_current_state
from scripts.calculate_reward import calculate_reward


# ---------------------
# User-customizable bits
# ---------------------
# Clamp ranges for circuit breaker knobs (adjust to your cluster)
CLAMPS: Dict[str, Tuple[int, int]] = {
    "maxConnections": (10, 20000),
    "http1MaxPendingRequests": (10, 20000),
    "maxRequestsPerConnection": (1, 64),
}


# Discrete action definitions: each entry is a pair of (label, per-knob factor).
# Factors apply multiplicatively to the current setting before clamping back into
# the ranges above. Keeping the list small and mostly single-knob moves makes it
# easier for the agent to learn targeted adjustments.
ACTION_CONFIGS: Tuple[Tuple[str, Dict[str, float]], ...] = (
    ("no_op", {}),
    ("tighten_maxConnections", {"maxConnections": 0.85}),
    ("loosen_maxConnections", {"maxConnections": 1.15}),
    ("tighten_http1MaxPendingRequests", {"http1MaxPendingRequests": 0.85}),
    ("loosen_http1MaxPendingRequests", {"http1MaxPendingRequests": 1.15}),
    ("tighten_maxRequestsPerConnection", {"maxRequestsPerConnection": 0.9}),
    ("loosen_maxRequestsPerConnection", {"maxRequestsPerConnection": 1.1}),
    (
        "tighten_all",
        {
            "maxConnections": 0.85,
            "http1MaxPendingRequests": 0.85,
            "maxRequestsPerConnection": 0.9,
        },
    ),
    (
        "loosen_all",
        {
            "maxConnections": 1.15,
            "http1MaxPendingRequests": 1.15,
            "maxRequestsPerConnection": 1.1,
        },
    ),
)

DEFAULT_N_ACTIONS = len(ACTION_CONFIGS)


def _clamp(name: str, val: int) -> int:
    lo, hi = CLAMPS[name]
    return max(lo, min(int(val), hi))


def action_settings_from_state(a: int, state: Dict[str, Any]) -> Dict[str, Any]:
    """Map a discrete action index and explicit state to DestinationRule settings.

    Index 0 remains the dedicated no-op. Other actions scale one or more knobs
    using the factors declared in ACTION_CONFIGS. This keeps the space small yet
    expressive enough for the agent to learn protective tweaks.
    """
    a = int(a)
    if a < 0 or a >= DEFAULT_N_ACTIONS:
        raise ValueError(f"Action index {a} outside configured range")

    _label, factors = ACTION_CONFIGS[a]
    if not factors:
        return {}

    max_conns = _clamp("maxConnections", int(round(float(state.get("maxConnections", 10)))))
    http1_pending = _clamp("http1MaxPendingRequests", int(round(float(state.get("http1MaxPendingRequests", 10)))))
    max_per_conn = _clamp("maxRequestsPerConnection", int(round(float(state.get("maxRequestsPerConnection", 1)))))

    # Apply factors only to the knobs mentioned by the action.
    tcp_settings: Dict[str, int] = {}
    http_settings: Dict[str, int] = {}

    if "maxConnections" in factors:
        new_val = int(round(max_conns * factors["maxConnections"]))
        tcp_settings["maxConnections"] = _clamp("maxConnections", new_val)

    if "http1MaxPendingRequests" in factors:
        new_val = int(round(http1_pending * factors["http1MaxPendingRequests"]))
        http_settings["http1MaxPendingRequests"] = _clamp("http1MaxPendingRequests", new_val)

    if "maxRequestsPerConnection" in factors:
        new_val = int(round(max_per_conn * factors["maxRequestsPerConnection"]))
        http_settings["maxRequestsPerConnection"] = _clamp("maxRequestsPerConnection", new_val)

    settings: Dict[str, Any] = {}
    if tcp_settings or http_settings:
        settings["connectionPool"] = {}
        if tcp_settings:
            settings["connectionPool"]["tcp"] = tcp_settings
        if http_settings:
            settings["connectionPool"].setdefault("http", {}).update(http_settings)

    return settings


def action_mapper(a: int) -> Dict[str, Any]:
    """Map a discrete action index to concrete DestinationRule settings.

    This wrapper reads the current live state before delegating to
    action_settings_from_state(). Keeping the pure state-based helper separate
    lets heuristic baselines and tests reuse the exact same action definitions
    without issuing an extra Prometheus/kubectl read.
    """
    return action_settings_from_state(a, get_current_state())


def reward_fn(state: Dict[str, Any], action: int) -> float:
    """Compute reward using calculate_reward(state, action).

    Pass the freshly observed raw state and the discrete action index
    (where 0 is the dedicated no-op action) to the reward function.
    """
    try:
        r = calculate_reward(state, action)
        return float(r) if r is not None else 0.0
    except Exception:
        return 0.0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train DQN on IstioEnv")
    ap.add_argument("--total-timesteps", type=int, default=200_000)
    ap.add_argument(
        "--n-actions",
        type=int,
        default=DEFAULT_N_ACTIONS,
        help=f"Number of discrete actions; must equal {DEFAULT_N_ACTIONS} for the bundled mapper",
    )
    ap.add_argument("--settle-seconds", type=float, default=30.0)
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--save-path", type=str, default="models/dqn_istio")
    ap.add_argument("--tensorboard-log", type=str, default="runs/dqn_istio")
    ap.add_argument("--verbose", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true", help="Do not apply DR changes; simulate only")
    ap.add_argument("--log-path", type=str, default=None, help="Path to JSONL env log file (default: logs/rl_env-<ts>.jsonl)")
    ap.add_argument(
        "--summary-path",
        type=str,
        default=None,
        help="Path to write run timing/overhead summary JSON (default: logs/dqn_train_summary-<ts>.json)",
    )
    return ap.parse_args()


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _model_file(path: str) -> str:
    return path if path.endswith(".zip") else f"{path}.zip"


def _ensure_parent(path: str) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)


def _write_summary(path: str, payload: Dict[str, Any]) -> None:
    _ensure_parent(path)
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)


def main() -> None:
    from stable_baselines3 import DQN
    from stable_baselines3.common.monitor import Monitor

    from scripts.istio_env import IstioEnv

    args = parse_args()
    run_started_at = datetime.now(timezone.utc)
    run_started_perf = time.perf_counter()

    if args.n_actions != DEFAULT_N_ACTIONS:
        raise ValueError(
            f"--n-actions must equal {DEFAULT_N_ACTIONS} to match ACTION_CONFIGS; override the mapper if you need a different size"
        )

    # Resolve env log path
    if args.log_path is None:
        ts = _timestamp()
        args.log_path = os.path.join("logs", f"rl_env-{ts}.jsonl")
    if args.summary_path is None:
        ts = _timestamp()
        args.summary_path = os.path.join("logs", f"dqn_train_summary-{ts}.json")

    env = IstioEnv(
        n_actions=args.n_actions,
        settle_seconds=args.settle_seconds,
        max_steps=args.max_steps,
        reward_fn=reward_fn,
        action_mapper=action_mapper,
        dry_run=args.dry_run,
        log_path=args.log_path,
    )
    env = Monitor(env)

    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=50_000,
        learning_starts=1_000,
        batch_size=64,
        gamma=0.99,
        train_freq=(4, "step"),
        target_update_interval=1_000,
        exploration_fraction=0.1,
        exploration_final_eps=0.02,
        tensorboard_log=args.tensorboard_log,
        verbose=args.verbose,
    )

    # Ensure output dirs exist
    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    if args.tensorboard_log:
        os.makedirs(args.tensorboard_log, exist_ok=True)
    if args.log_path:
        os.makedirs(os.path.dirname(args.log_path), exist_ok=True)

    completed = False
    try:
        model.learn(total_timesteps=args.total_timesteps, log_interval=10)
        model.save(args.save_path)
        completed = True
    finally:
        env.close()
        run_finished_at = datetime.now(timezone.utc)
        wall_time_seconds = time.perf_counter() - run_started_perf
        summary = {
            "event": "train_dqn_summary",
            "started_at": run_started_at.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "finished_at": run_finished_at.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "wall_time_seconds": wall_time_seconds,
            "completed": completed,
            "total_timesteps_requested": args.total_timesteps,
            "settle_seconds": args.settle_seconds,
            "max_steps": args.max_steps,
            "n_actions": args.n_actions,
            "dry_run": args.dry_run,
            "save_path": args.save_path,
            "model_file": _model_file(args.save_path),
            "tensorboard_log": args.tensorboard_log,
            "env_log_path": args.log_path,
            "summary_path": args.summary_path,
            "args": vars(args),
        }
        _write_summary(args.summary_path, summary)


if __name__ == "__main__":
    main()
