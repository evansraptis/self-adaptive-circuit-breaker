#!/usr/bin/env python3
"""Export the experiment configuration as machine-readable JSON."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.calculate_reward import (
    ACTION_COST,
    CLIP_MAX,
    CLIP_MIN,
    CPU_RELIEF_THRESHOLD,
    RPS_NEUTRAL,
    SLO_P95_MS,
    SLO_SUCCESS,
    W_CPU_PRESSURE,
    W_ERR,
    W_LATENCY,
    W_OVERFLOW_PEN,
    W_OVERFLOW_RELIEF,
    W_SUCCESS,
)
from scripts.get_current_state import METRIC_QUERIES, PROMETHEUS_URL
from scripts.env_config import DEFAULT_FEATURE_BOUNDS
from scripts.monitor_prometheus_metrics import DEFAULT_PROMETHEUS_URL
from scripts import stochastic_profile_config as stochastic_profile
from scripts import stochastic_moderate_profile_config as stochastic_moderate_profile
from train_dqn import ACTION_CONFIGS, CLAMPS, DEFAULT_N_ACTIONS


DEFAULT_INITIAL_BREAKER = (100, 22, 1)


def _expanded_static_grid() -> list[tuple[int, int, int]]:
    configs: list[tuple[int, int, int]] = []
    configs.extend((mc, 22, 1) for mc in [40, 60, 80, 100, 120, 160, 200])
    configs.extend((100, pending, 1) for pending in [8, 12, 18, 22, 28, 36, 48])
    configs.extend((100, 22, mrpc) for mrpc in [1, 2, 4, 8])
    configs.extend([(60, 12, 1), (60, 36, 1), (160, 12, 1), (160, 36, 1), (200, 48, 1)])
    seen: set[tuple[int, int, int]] = set()
    out: list[tuple[int, int, int]] = []
    for cfg in configs:
        if cfg not in seen:
            seen.add(cfg)
            out.append(cfg)
    return out


def _batch_scenarios() -> list[dict[str, Any]]:
    initial = DEFAULT_INITIAL_BREAKER
    max_conns, http1_pending, max_req_per_conn = initial
    return [
        {"name": "no_breaker_no_agent", "breaker": None, "use_agent": False, "use_heuristic": False},
        {
            "name": f"static_{max_conns}_{http1_pending}_{max_req_per_conn}_no_agent",
            "breaker": initial,
            "use_agent": False,
            "use_heuristic": False,
        },
        {"name": "heuristic_slo_rule", "breaker": initial, "use_agent": False, "use_heuristic": True},
        {
            "name": "agent_w0.2_0.8",
            "breaker": initial,
            "use_agent": True,
            "use_heuristic": False,
            "reward_weights": (0.2, 0.8),
        },
        {
            "name": "agent_w0.4_0.6",
            "breaker": initial,
            "use_agent": True,
            "use_heuristic": False,
            "reward_weights": (0.4, 0.6),
        },
        {
            "name": "agent_w0.5_0.5",
            "breaker": initial,
            "use_agent": True,
            "use_heuristic": False,
            "reward_weights": (0.5, 0.5),
        },
        {
            "name": "agent_w0.6_0.4",
            "breaker": initial,
            "use_agent": True,
            "use_heuristic": False,
            "reward_weights": (0.6, 0.4),
        },
        {
            "name": "agent_w0.8_0.2",
            "breaker": initial,
            "use_agent": True,
            "use_heuristic": False,
            "reward_weights": (0.8, 0.2),
        },
    ]


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _jsonable(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return value


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Export action/reward/workload experiment configuration.")
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (default: logs/experiment_config-<ts>.json).",
    )
    return ap.parse_args()


def build_config() -> Dict[str, Any]:
    actions = [
        {"index": idx, "label": label, "factors": factors}
        for idx, (label, factors) in enumerate(ACTION_CONFIGS)
    ]
    scenarios = _batch_scenarios()
    static_grid = _expanded_static_grid()
    return _jsonable(
        {
            "generated_at": datetime.now(timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z"),
            "endpoints": {
                "locust_default_host": stochastic_profile.DEFAULT_HOST,
                "prometheus_state_url": PROMETHEUS_URL,
                "prometheus_monitor_url": DEFAULT_PROMETHEUS_URL,
            },
            "dqn": {
                "n_actions": DEFAULT_N_ACTIONS,
                "clamps": CLAMPS,
                "actions": actions,
                "feature_bounds": DEFAULT_FEATURE_BOUNDS,
            },
            "reward": {
                "slo_success": SLO_SUCCESS,
                "slo_p95_ms": SLO_P95_MS,
                "w_success": W_SUCCESS,
                "w_latency": W_LATENCY,
                "w_error": W_ERR,
                "w_cpu_pressure": W_CPU_PRESSURE,
                "w_overflow_penalty": W_OVERFLOW_PEN,
                "w_overflow_relief": W_OVERFLOW_RELIEF,
                "action_cost": ACTION_COST,
                "rps_neutral": RPS_NEUTRAL,
                "cpu_relief_threshold": CPU_RELIEF_THRESHOLD,
                "clip_min": CLIP_MIN,
                "clip_max": CLIP_MAX,
            },
            "state_metrics": {
                "prometheus_queries": METRIC_QUERIES,
                "rps_normalizer": 5000.0,
            },
            "stochastic_load_profile": {
                "requests_per_user_per_second": stochastic_profile.REQUESTS_PER_USER_PER_SECOND,
                "request_timeout_seconds": stochastic_profile.REQUEST_TIMEOUT_SECONDS,
                "batch_requests_per_task": stochastic_profile.BATCH_REQUESTS_PER_TASK,
                "initial_users": stochastic_profile.INITIAL_USERS,
                "initial_hold_seconds": stochastic_profile.INITIAL_HOLD_SECONDS,
                "initial_ramp_seconds": stochastic_profile.INITIAL_RAMP_SECONDS,
                "regime_user_ranges": stochastic_profile.REGIME_USER_RANGES,
                "regime_mean_durations_seconds": stochastic_profile.REGIME_MEAN_DURATIONS_SECONDS,
                "regime_min_durations_seconds": stochastic_profile.REGIME_MIN_DURATIONS_SECONDS,
                "regime_max_durations_seconds": stochastic_profile.REGIME_MAX_DURATIONS_SECONDS,
                "regime_transitions": stochastic_profile.REGIME_TRANSITIONS,
                "wander_probability": stochastic_profile.WANDER_PROBABILITY,
                "wander_std_users": stochastic_profile.WANDER_STD_USERS,
            },
            "stochastic_moderate_load_profile": {
                "requests_per_user_per_second": stochastic_moderate_profile.REQUESTS_PER_USER_PER_SECOND,
                "request_timeout_seconds": stochastic_moderate_profile.REQUEST_TIMEOUT_SECONDS,
                "batch_requests_per_task": stochastic_moderate_profile.BATCH_REQUESTS_PER_TASK,
                "initial_users": stochastic_moderate_profile.INITIAL_USERS,
                "initial_hold_seconds": stochastic_moderate_profile.INITIAL_HOLD_SECONDS,
                "initial_ramp_seconds": stochastic_moderate_profile.INITIAL_RAMP_SECONDS,
                "regime_user_ranges": stochastic_moderate_profile.REGIME_USER_RANGES,
                "regime_mean_durations_seconds": stochastic_moderate_profile.REGIME_MEAN_DURATIONS_SECONDS,
                "regime_min_durations_seconds": stochastic_moderate_profile.REGIME_MIN_DURATIONS_SECONDS,
                "regime_max_durations_seconds": stochastic_moderate_profile.REGIME_MAX_DURATIONS_SECONDS,
                "regime_transitions": stochastic_moderate_profile.REGIME_TRANSITIONS,
                "wander_probability": stochastic_moderate_profile.WANDER_PROBABILITY,
                "wander_std_users": stochastic_moderate_profile.WANDER_STD_USERS,
            },
            "stochastic_batch": {
                "initial_breaker": DEFAULT_INITIAL_BREAKER,
                "scenarios": scenarios,
                "paired_seed_policy": "seed-base + run_idx - 1, reused across scenarios",
            },
            "static_grid": {
                "configs": static_grid,
                "config_count": len(static_grid),
                "default_runs_per_setting": 2,
                "default_run_time_minutes": 10.0,
                "ranking": "success_rate_pct desc, success_only_p95_ms asc, p95_latency_ms asc",
            },
        }
    )


def main() -> None:
    args = parse_args()
    output = args.output or Path("logs") / f"experiment_config-{_timestamp()}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as fp:
        json.dump(build_config(), fp, indent=2)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
