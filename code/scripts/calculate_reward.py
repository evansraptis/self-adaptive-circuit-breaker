"""Reward function for the Istio RL agent.

Design goals
- Keep the signal compact and smooth so the agent can learn quickly.
- Reward positive slack on caller SLOs while penalising error share.
- Encourage overflow only when backend CPU pressure is high; otherwise discourage it.
- Apply a light action cost when we are already meeting SLOs to avoid churn.

Inputs
- state: dict from scripts.get_current_state.get_current_state()
- action: int (optional), where 0 is the no-op action in train_dqn.py

Returns
- Scalar float reward in approximately [-1.5, 1.5]
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional


# -----------------
# Tunable constants
# -----------------
# SLO thresholds (adjustable as needed)
SLO_SUCCESS = 0.99        # 99% success
SLO_P95_MS = 500.0        # 500 ms p95 latency

def _env_float(name: str, default: float) -> float:
    """Parse a float from environment variables; fall back to default on error."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


# Penalty/bonus weights (tuned for a compact reward range)
W_SUCCESS = _env_float("REWARD_W_SUCCESS", 0.2)      # contribution from positive success slack
W_LATENCY = _env_float("REWARD_W_LATENCY", 0.8)      # contribution from positive latency slack
W_ERR = 0.5               # penalty weight for error share
W_CPU_PRESSURE = 0.4      # penalty for backend CPU above the threshold
W_OVERFLOW_PEN = 0.3      # penalty for overflow when backend is healthy
W_OVERFLOW_RELIEF = 0.6   # credit for overflow when backend is under pressure
ACTION_COST = 0.02        # discourage churn when SLOs are already satisfied

# Low-traffic handling
# If overall RPS is below this threshold, return a neutral reward (0.0).
# This avoids learning from noisy or unrepresentative periods.
RPS_NEUTRAL = 1.0         # req/s

# Backend pressure thresholds
CPU_RELIEF_THRESHOLD = 0.8   # cpu_utilization above this implies distress

# Reward clipping
CLIP_MIN = -1.5
CLIP_MAX = 1.5


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def calculate_reward(state: Optional[Dict[str, Any]] = None, action: Optional[int] = None) -> float:
    from scripts.get_current_state import get_current_state  # local import to avoid cycles

    # Acquire state if not provided
    s = state or get_current_state()

    success_slack = float(s.get("success_slack", -1.0))
    latency_slack = float(s.get("latency_slack", -1.0))
    err_share = float(s.get("error_share", 0.0))
    overflow_share = float(s.get("overflow_share", 0.0))
    cpu_util = float(s.get("cpu_utilization", 0.0))
    rps = float(s.get("rps", 0.0))

    # Low-traffic neutral region: insufficient signal, return 0 reward
    if rps < RPS_NEUTRAL:
        return 0.0

    # Are we meeting SLOs?
    in_slo = (success_slack >= 0.0) and (latency_slack >= 0.0)

    reward = 0.0

    # Positive slack boosts reward linearly, negative slack drags it down.
    reward += W_SUCCESS * success_slack
    reward += W_LATENCY * latency_slack

    # Error share always hurts.
    reward -= W_ERR * min(1.0, err_share)

    # Backend pressure management: overflow is only desirable when CPU is hot.
    cpu_pressure = max(0.0, cpu_util - CPU_RELIEF_THRESHOLD)
    reward -= W_CPU_PRESSURE * cpu_pressure
    if cpu_pressure > 0.0:
        reward += W_OVERFLOW_RELIEF * min(cpu_pressure, overflow_share)
    else:
        reward -= W_OVERFLOW_PEN * overflow_share

    # Light stability bias: when already in SLO, changing settings costs a little.
    if in_slo and action is not None and int(action) != 0:
        reward -= ACTION_COST

    return _clip(float(reward), CLIP_MIN, CLIP_MAX)
