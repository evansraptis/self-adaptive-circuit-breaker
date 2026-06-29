#!/usr/bin/env python3
"""Run a transparent heuristic controller for the Istio circuit-breaker knobs.

The controller intentionally uses the same discrete action definitions as the
DQN policy in train_dqn.py. This makes it a fair adaptive baseline: the rule can
choose when to tighten, loosen, or do nothing, but it cannot use stronger
actions than the learned controller.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.get_current_state import get_state_and_raw_metrics
from scripts.set_destinationrule_settings import set_destinationrule_settings
from train_dqn import ACTION_CONFIGS, action_settings_from_state, reward_fn


NO_OP_ACTION = 0
TIGHTEN_ALL_ACTION = 7
LOOSEN_ALL_ACTION = 8


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _ensure_parent(path: str) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _action_label(action: int) -> str:
    try:
        return ACTION_CONFIGS[int(action)][0]
    except Exception:
        return f"action_{action}"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run a heuristic adaptive circuit-breaker controller.")
    ap.add_argument("--settle-seconds", type=float, default=30.0)
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optional episode limit. Default is to run until interrupted.",
    )
    ap.add_argument("--dry-run", action="store_true", help="Do not apply DestinationRule changes.")
    ap.add_argument(
        "--log-path",
        type=str,
        default=None,
        help="JSONL output path (default: logs/heuristic_env-<ts>.jsonl).",
    )
    ap.add_argument(
        "--summary-path",
        type=str,
        default=None,
        help="JSON summary path (default: logs/heuristic_policy_summary-<ts>.json).",
    )
    ap.add_argument("--low-traffic-rps", type=float, default=1.0)
    ap.add_argument("--success-slack-threshold", type=float, default=0.0)
    ap.add_argument("--latency-slack-threshold", type=float, default=0.0)
    ap.add_argument("--overflow-threshold", type=float, default=0.02)
    ap.add_argument("--error-share-threshold", type=float, default=0.01)
    ap.add_argument("--cpu-high-threshold", type=float, default=0.8)
    return ap.parse_args()


def choose_action(state: Dict[str, Any], args: argparse.Namespace) -> Tuple[int, str]:
    """Return (action, reason) for the current state."""
    rps = _to_float(state.get("rps"))
    success_slack = _to_float(state.get("success_slack"), -1.0)
    latency_slack = _to_float(state.get("latency_slack"), -1.0)
    overflow_share = _to_float(state.get("overflow_share"))
    error_share = _to_float(state.get("error_share"))
    cpu_util = _to_float(state.get("cpu_utilization"))

    if rps < args.low_traffic_rps:
        return NO_OP_ACTION, "low_traffic"

    latency_pressure = latency_slack < args.latency_slack_threshold
    cpu_pressure = cpu_util >= args.cpu_high_threshold
    rejection_pressure = (
        success_slack < args.success_slack_threshold
        or overflow_share >= args.overflow_threshold
        or error_share >= args.error_share_threshold
    )

    if latency_pressure or cpu_pressure:
        return TIGHTEN_ALL_ACTION, "latency_or_cpu_pressure"
    if rejection_pressure:
        return LOOSEN_ALL_ACTION, "success_or_overflow_pressure"
    return NO_OP_ACTION, "healthy_or_ambiguous"


class JsonlLogger:
    def __init__(self, path: str) -> None:
        self.path = path
        _ensure_parent(path)
        self._fp = open(path, "a", buffering=1, encoding="utf-8")

    def write(self, payload: Dict[str, Any]) -> None:
        self._fp.write(json.dumps({"ts": _iso_now(), **payload}) + "\n")

    def close(self) -> None:
        self._fp.close()


def _write_summary(path: str, payload: Dict[str, Any]) -> None:
    _ensure_parent(path)
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)


def main() -> None:
    args = parse_args()
    if args.log_path is None:
        args.log_path = os.path.join("logs", f"heuristic_env-{_timestamp()}.jsonl")
    if args.summary_path is None:
        args.summary_path = os.path.join("logs", f"heuristic_policy_summary-{_timestamp()}.json")

    logger = JsonlLogger(args.log_path)
    stop_requested = False
    started_at = datetime.now(timezone.utc)
    started_perf = time.perf_counter()
    total_steps = 0
    total_reward = 0.0
    episode_idx = 0
    completed = False

    def _handle_signal(signum, frame) -> None:  # type: ignore[override]
        nonlocal stop_requested
        stop_requested = True
        print("Received interrupt; heuristic policy will exit after current step.")

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    logger.write(
        {
            "event": "init",
            "controller": "heuristic_slo_rule",
            "dry_run": args.dry_run,
            "settle_seconds": args.settle_seconds,
            "max_steps": args.max_steps,
            "max_episodes": args.max_episodes,
            "thresholds": {
                "low_traffic_rps": args.low_traffic_rps,
                "success_slack": args.success_slack_threshold,
                "latency_slack": args.latency_slack_threshold,
                "overflow_share": args.overflow_threshold,
                "error_share": args.error_share_threshold,
                "cpu_high": args.cpu_high_threshold,
            },
        }
    )

    try:
        while not stop_requested:
            if args.max_episodes is not None and episode_idx >= args.max_episodes:
                completed = True
                break

            reset_started = time.perf_counter()
            if args.settle_seconds > 0:
                time.sleep(args.settle_seconds)
            state_query_started = time.perf_counter()
            state, raw_metrics = get_state_and_raw_metrics()
            state_query_seconds = time.perf_counter() - state_query_started
            logger.write(
                {
                    "event": "reset",
                    "episode": episode_idx,
                    "t": 0,
                    "state": state,
                    "raw_metrics": raw_metrics,
                    "timing_seconds": {
                        "settle_requested": args.settle_seconds,
                        "state_query": state_query_seconds,
                        "total": time.perf_counter() - reset_started,
                    },
                }
            )

            episode_reward = 0.0
            episode_steps = 0
            done = False
            while not (done or stop_requested):
                step_started = time.perf_counter()
                action, reason = choose_action(state, args)
                settings = action_settings_from_state(action, state)
                action_started = time.perf_counter()
                warnings = []
                if settings:
                    _dr, warnings = set_destinationrule_settings(settings, dry_run=args.dry_run)
                action_apply_seconds = time.perf_counter() - action_started

                settle_started = time.perf_counter()
                if args.settle_seconds > 0:
                    time.sleep(args.settle_seconds)
                settle_seconds_actual = time.perf_counter() - settle_started

                state_query_started = time.perf_counter()
                next_state, next_raw_metrics = get_state_and_raw_metrics()
                state_query_seconds = time.perf_counter() - state_query_started
                reward_started = time.perf_counter()
                reward = float(reward_fn(next_state, action))
                reward_seconds = time.perf_counter() - reward_started

                episode_steps += 1
                total_steps += 1
                episode_reward += reward
                total_reward += reward
                done = episode_steps >= args.max_steps

                logger.write(
                    {
                        "event": "step",
                        "episode": episode_idx,
                        "t": episode_steps,
                        "requested_action": action,
                        "effective_action": action,
                        "action_label": _action_label(action),
                        "reason": reason,
                        "applied_settings": settings,
                        "warnings": warnings,
                        "prev_state": state,
                        "prev_raw_metrics": raw_metrics,
                        "state": next_state,
                        "raw_metrics": next_raw_metrics,
                        "reward": reward,
                        "terminated": done,
                        "truncated": False,
                        "timing_seconds": {
                            "action_apply": action_apply_seconds,
                            "settle_requested": args.settle_seconds,
                            "settle_actual": settle_seconds_actual,
                            "state_query": state_query_seconds,
                            "reward": reward_seconds,
                            "total": time.perf_counter() - step_started,
                        },
                    }
                )
                state, raw_metrics = next_state, next_raw_metrics

            episode_idx += 1
            print(
                f"[heuristic episode {episode_idx}] steps={episode_steps} "
                f"reward={episode_reward:.3f} terminated={done}"
            )
    finally:
        logger.write({"event": "close"})
        logger.close()
        finished_at = datetime.now(timezone.utc)
        summary = {
            "event": "heuristic_policy_summary",
            "started_at": started_at.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "finished_at": finished_at.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "wall_time_seconds": time.perf_counter() - started_perf,
            "completed": completed,
            "stop_requested": stop_requested,
            "episodes": episode_idx,
            "steps": total_steps,
            "total_reward": total_reward,
            "env_log_path": args.log_path,
            "summary_path": args.summary_path,
            "args": vars(args),
        }
        _write_summary(args.summary_path, summary)


if __name__ == "__main__":
    main()
