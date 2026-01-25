"""Gymnasium environment wrapping Istio + Prometheus for RL.

This Env exposes a flat, numeric observation vector built by
`scripts.get_current_state.get_current_state()`. Actions are discrete
integers mapped to DestinationRule updates via a user-supplied
`action_mapper(action) -> dict`.

Reward shaping is delegated to a user-supplied `reward_fn(state, action) -> float`.

Typical usage: see `train_dqn.py` at repo root.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import json
import os
from datetime import datetime, timezone

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from scripts.get_current_state import get_current_state
from scripts.set_destinationrule_settings import set_destinationrule_settings


# --------------------------------------
# Default normalization bounds per field
# --------------------------------------
# Values will be clamped into [min, max] and mapped linearly to [0, 1].
# These are conservative, adjustable defaults; pass custom bounds to IstioEnv
# if your deployment uses different scales.
DEFAULT_FEATURE_BOUNDS: Dict[str, Tuple[float, float]] = {
    # Circuit breaker knobs
    "maxConnections": (1.0, 20000.0),
    "http1MaxPendingRequests": (0.0, 20000.0),
    "maxRequestsPerConnection": (1.0, 64.0),
    # Compact health and pressure signals
    "success_slack": (-1.0, 1.0),               # negative => breaching success SLO
    "latency_slack": (-1.0, 1.0),               # negative => breaching latency SLO
    "error_share": (0.0, 1.0),                  # fraction of traffic returning 5xx
    "overflow_share": (0.0, 1.0),               # fraction rejected by breaker
    "cpu_utilization": (0.0, 1.0),              # backend CPU saturation
    "rps_trend": (-1.0, 1.0),                   # recent fractional change in load
    "rps": (0.0, 5000.0),                       # total request rate (still needed for guards)
    "traffic_level": (0.0, 1.0),                # normalised traffic level
}


class IstioEnv(gym.Env):
    """Discrete-action environment for tuning Istio circuit-breaking settings.

    Parameters
    - n_actions: size of the discrete action space (0..n_actions-1)
    - settle_seconds: sleep after applying action to let Prometheus reflect changes
    - max_steps: episode length (termination based on step count)
    - reward_fn: callable(state: dict, action: int) -> float
    - action_mapper: callable(action: int) -> dict of DR settings to apply

    Notes
    - Action 0 is recommended to be a no-op/baseline in your mapper.
    - Only non-empty mappings are applied to the cluster.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        n_actions: int,
        *,
        settle_seconds: float = 2.0,
        max_steps: int = 50,
        reward_fn: Optional[Callable[[Dict[str, Any], int], float]] = None,
        action_mapper: Optional[Callable[[int], Dict[str, Any]]] = None,
        dry_run: bool = False,
        normalize: bool = True,
        feature_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
        # Low-traffic freeze: convert non-no-op actions to no-op when RPS is low
        rps_freeze_threshold: float = 1.0,
        # When SLOs are currently met, force no-op to prefer stability
        freeze_when_in_slo: bool = True,
        # SLO thresholds for optional freeze logic
        slo_success: float = 0.99,
        slo_p95_ms: float = 500.0,
        # Logging: write JSON Lines with per-step details if path is provided
        log_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        assert n_actions >= 1, "n_actions must be >= 1"
        self.n_actions = int(n_actions)
        self.settle_seconds = float(settle_seconds)
        self.max_steps = int(max_steps)
        self.reward_fn = reward_fn or (lambda state, action: 0.0)
        self.action_mapper = action_mapper or (lambda action: {})
        self._dry_run = bool(dry_run)
        self._normalize = bool(normalize)
        self._bounds: Dict[str, Tuple[float, float]] = feature_bounds or DEFAULT_FEATURE_BOUNDS
        # Freeze/rollback configuration
        self._rps_freeze_threshold = float(rps_freeze_threshold)
        self._freeze_when_in_slo = bool(freeze_when_in_slo)
        self._slo_success = float(slo_success)
        self._slo_p95_ms = float(slo_p95_ms)

        # Runtime trackers
        self._last_state: Dict[str, Any] = {}

        # Logging setup
        self._log_path = log_path
        self._log_fp = None
        if self._log_path:
            os.makedirs(os.path.dirname(self._log_path), exist_ok=True)
            # line-buffered for near-real-time writes
            self._log_fp = open(self._log_path, "a", buffering=1)
            self._log({
                "event": "init",
                "n_actions": self.n_actions,
                "settle_seconds": self.settle_seconds,
                "max_steps": self.max_steps,
                "normalize": self._normalize,
                "bounds_keys": list(self._bounds.keys()),
                "rps_freeze_threshold": self._rps_freeze_threshold,
                "freeze_when_in_slo": self._freeze_when_in_slo,
                "slo_success": self._slo_success,
                "slo_p95_ms": self._slo_p95_ms,
                "dry_run": self._dry_run,
            })

        # Bootstrap observation structure from a real state snapshot
        obs0 = get_current_state()
        self._keys: List[str] = list(obs0.keys())
        self._t = 0

        # Continuous observation vector with len(keys) features
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(len(self._keys),), dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.n_actions)

    # -----------------
    # Helper utilities
    # -----------------
    def _vec(self, d: Dict[str, Any]) -> np.ndarray:
        """Convert ordered state dict to np.array with optional normalization.

        - Missing values are treated as 0.0.
        - If normalization is enabled and bounds exist for a key, clamp and
          scale into [0, 1]. Otherwise, pass through the raw value.
        """
        out: List[float] = []
        for k in self._keys:
            v = float(d.get(k, 0.0))
            if self._normalize and k in self._bounds:
                lo, hi = self._bounds[k]
                if hi <= lo:
                    # Avoid division by zero; fall back to raw
                    out.append(v)
                else:
                    vv = min(max(v, lo), hi)
                    out.append((vv - lo) / (hi - lo))
            else:
                out.append(v)
        return np.array(out, dtype=np.float32)

    def _log(self, payload: Dict[str, Any]) -> None:
        if not self._log_fp:
            return
        rec = {
            "ts": datetime.now(timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z"),
            **payload,
        }
        try:
            self._log_fp.write(json.dumps(rec) + "\n")
        except Exception:
            pass

    def _apply_action(self, action: int) -> Dict[str, Any]:
        """Apply DR settings for the given discrete action, if any. Return settings used."""
        settings = self.action_mapper(int(action)) or {}
        if settings:
            set_destinationrule_settings(settings, dry_run=self._dry_run)
        return settings

    def _is_low_traffic(self) -> bool:
        try:
            rps = float(self._last_state.get("rps", 0.0))
        except Exception:
            rps = 0.0
        return rps < self._rps_freeze_threshold

    def _in_slo(self, state: Dict[str, Any]) -> bool:
        """Decide whether the caller-facing SLOs are currently satisfied."""
        try:
            success_slack = float(state.get("success_slack", -1.0))
            latency_slack = float(state.get("latency_slack", -1.0))
        except Exception:
            return False
        return (success_slack >= 0.0) and (latency_slack >= 0.0)

    # --------------
    # Gym API calls
    # --------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self._t = 0
        # Let the system settle and collect a fresh observation
        if self.settle_seconds > 0:
            time.sleep(self.settle_seconds)
        state = get_current_state()
        self._last_state = state
        self._log({
            "event": "reset",
            "t": self._t,
            "state": state,
            "obs": self._vec(state).tolist(),
        })
        return self._vec(state), {}

    def step(self, action: int):
        requested_action = int(action)
        effective_action = requested_action
        freeze_reason = None
        prev_state = self._last_state

        if self._is_low_traffic() and requested_action != 0:
            effective_action = 0
            freeze_reason = "low_traffic"
        elif self._freeze_when_in_slo and self._in_slo(prev_state) and requested_action != 0:
            # Prefer stability when SLOs are currently met
            effective_action = 0
            freeze_reason = "in_slo"

        # Apply action (possibly overridden) and wait for metrics
        applied_settings = self._apply_action(effective_action)
        if self.settle_seconds > 0:
            time.sleep(self.settle_seconds)

        # Observe new state and compute reward
        state = get_current_state()
        reward = float(self.reward_fn(state, int(effective_action)))
        self._t += 1

        # Update trackers for freeze logic
        terminated = self._t >= self.max_steps
        truncated = False
        info = {
            "raw_state": state,
            "t": self._t,
            "requested_action": requested_action,
            "effective_action": effective_action,
            "freeze_reason": freeze_reason,
        }
        self._last_state = state
        # Log full step record
        self._log({
            "event": "step",
            "t": self._t,
            "requested_action": requested_action,
            "effective_action": effective_action,
            "freeze_reason": freeze_reason,
            "applied_settings": applied_settings,
            "prev_state": prev_state,
            "state": state,
            "obs": self._vec(state).tolist(),
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
        })
        return self._vec(state), reward, terminated, truncated, info

    def render(self):  # optional, no-op
        return None

    def close(self):
        try:
            self._log({"event": "close"})
        except Exception:
            pass
        if self._log_fp:
            try:
                self._log_fp.close()
            except Exception:
                pass
        super().close()
