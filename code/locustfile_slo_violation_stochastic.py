"""Stochastic open-loop Locust profile for circuit-breaker evaluation.

Intended usage:
  LOCUST_STOCHASTIC_SEED=42 locust -f locustfile_slo_violation_stochastic.py --headless -t 15m

This profile uses a
seedable Markov-modulated load shape. The offered load moves between low,
near-knee, overload, surge, and recovery regimes with random dwell times,
random target-user levels, and small within-regime wander. The request pacing
remains open-loop: users keep issuing requests at a fixed rate even when the
service slows down or fails.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple
from urllib.parse import urlencode

from locust import HttpUser, LoadTestShape, constant_pacing, events, stats, tag, task
from scripts.stochastic_profile_config import (
    BATCH_REQUESTS_PER_TASK,
    DEFAULT_HOST,
    INITIAL_HOLD_SECONDS,
    INITIAL_RAMP_SECONDS,
    INITIAL_USERS,
    LATENCY_FAILURE_THRESHOLD,
    MAX_RAMP_SECONDS,
    MIN_RAMP_SECONDS,
    REGIME_MAX_DURATIONS_SECONDS,
    REGIME_MEAN_DURATIONS_SECONDS,
    REGIME_MIN_DURATIONS_SECONDS,
    REGIME_TRANSITIONS,
    REGIME_USER_RANGES,
    REQUESTS_PER_USER_PER_SECOND,
    REQUEST_TIMEOUT_SECONDS,
    STOCHASTIC_SEED,
    WANDER_MAX_DELAY_SECONDS,
    WANDER_MIN_DELAY_SECONDS,
    WANDER_PROBABILITY,
    WANDER_RAMP_SECONDS,
    WANDER_STD_USERS,
)


# -----------------------------
# Configurable parameters
# -----------------------------
if STOCHASTIC_SEED is not None:
    random.seed(STOCHASTIC_SEED)

# Load regimes are intentionally broad enough to cross the service saturation
# knee without following the same scripted pattern every cycle.

# Tracks response times for successful requests only
success_only_stats: stats.StatsEntry | None = None


def _clamp(value: int, lower: int, upper: int) -> int:
    return max(lower, min(upper, value))


@events.init.add_listener
def _init_success_only(environment, **_):
    # Create a dedicated stats bucket that we only feed with successes.
    global success_only_stats
    success_only_stats = environment.stats.get("success_only", "all")


@events.request.add_listener
def _log_success_only(request_type, name, response_time, response_length, exception=None, **_):
    # The unified request event includes both successes and failures; only count successes.
    if success_only_stats and exception is None and response_time is not None:
        success_only_stats.log(response_time, response_length)


@events.test_stop.add_listener
def _report_success_only(environment, **_):
    if not success_only_stats or success_only_stats.num_requests == 0:
        return
    p95 = success_only_stats.get_response_time_percentile(0.95)
    print(
        f"[success-only] count={success_only_stats.num_requests} "
        f"avg={success_only_stats.avg_response_time:.1f} ms "
        f"p95={p95:.1f} ms "
        f"max={success_only_stats.max_response_time:.1f} ms"
    )


class ProductPageUser(HttpUser):
    """Generates open-loop traffic to the BookInfo product page."""

    host = DEFAULT_HOST
    wait_time = constant_pacing(1.0 / max(REQUESTS_PER_USER_PER_SECOND, 0.05))

    sample_users = [
        "normal",
        "test",
        "jason",
        "julia",
        "mike",
        "sarah",
        "visitor",
    ]

    @task(1)
    @tag("productpage")
    def load_productpage(self) -> None:
        params = {}
        if random.random() < 0.1:
            params["u"] = random.choice(self.sample_users)
        url = "/productpage"
        if params:
            url = f"{url}?{urlencode(params)}"

        timeout = REQUEST_TIMEOUT_SECONDS if REQUEST_TIMEOUT_SECONDS > 0 else None
        for _ in range(BATCH_REQUESTS_PER_TASK):
            with self.client.get(
                url,
                name="GET /productpage",
                timeout=timeout,
                catch_response=True,
            ) as resp:
                if resp.status_code != 200:
                    resp.failure(f"Unexpected status {resp.status_code}")
                    continue
                # No SLO-based overrides; failures only from non-2xx/timeout.


class StochasticSLOViolationShape(LoadTestShape):
    """Non-periodic load shape with seedable stochastic regime transitions."""

    def __init__(self) -> None:
        super().__init__()
        self._rng = random.Random(STOCHASTIC_SEED)
        self._regime = "knee"
        self._previous_target_users = 0
        self._target_users = INITIAL_USERS
        self._ramp_seconds = INITIAL_RAMP_SECONDS
        self._next_regime_change = float(INITIAL_HOLD_SECONDS)
        self._next_wander = self._sample_wander_delay()
        seed_label = "system-random" if STOCHASTIC_SEED is None else str(STOCHASTIC_SEED)
        print(
            "[stochastic-shape] "
            f"seed={seed_label} initial_users={INITIAL_USERS} "
            f"rpups={REQUESTS_PER_USER_PER_SECOND}"
        )

    def _weighted_choice(self, choices: List[Tuple[str, float]]) -> str:
        total = sum(weight for _, weight in choices)
        threshold = self._rng.random() * total
        cumulative = 0.0
        for value, weight in choices:
            cumulative += weight
            if threshold <= cumulative:
                return value
        return choices[-1][0]

    def _sample_target_users(self, regime: str) -> int:
        low, high = REGIME_USER_RANGES[regime]
        midpoint = (low + high) / 2.0
        return int(round(self._rng.triangular(low, high, midpoint)))

    def _sample_duration(self, regime: str) -> int:
        mean = max(1, REGIME_MEAN_DURATIONS_SECONDS[regime])
        raw = int(round(self._rng.expovariate(1.0 / mean)))
        return _clamp(
            raw,
            REGIME_MIN_DURATIONS_SECONDS[regime],
            REGIME_MAX_DURATIONS_SECONDS[regime],
        )

    def _sample_ramp(self, previous_users: int, target_users: int) -> int:
        span = abs(target_users - previous_users)
        if span <= 0:
            return MIN_RAMP_SECONDS
        # Larger jumps receive slightly longer ramps, with random jitter.
        base = int(round(span / 12))
        jitter = self._rng.randint(-3, 4)
        return _clamp(base + jitter, MIN_RAMP_SECONDS, MAX_RAMP_SECONDS)

    def _sample_wander_delay(self) -> float:
        low = max(1, WANDER_MIN_DELAY_SECONDS)
        high = max(low, WANDER_MAX_DELAY_SECONDS)
        return float(self._rng.randint(low, high))

    def _spawn_rate(self, current_users: int, target_users: int, ramp_seconds: int) -> int:
        span = abs(target_users - current_users)
        if ramp_seconds <= 0:
            return max(1, span)
        return max(1, math.ceil(span / ramp_seconds))

    def _advance_regime(self, run_time: float) -> None:
        next_regime = self._weighted_choice(REGIME_TRANSITIONS[self._regime])
        previous_users = self._target_users
        target_users = self._sample_target_users(next_regime)
        duration = self._sample_duration(next_regime)

        self._regime = next_regime
        self._previous_target_users = previous_users
        self._target_users = target_users
        self._ramp_seconds = self._sample_ramp(previous_users, target_users)
        self._next_regime_change = run_time + duration
        self._next_wander = run_time + self._sample_wander_delay()

        print(
            "[stochastic-shape] "
            f"t={run_time:.0f}s regime={self._regime} "
            f"target_users={self._target_users} duration={duration}s "
            f"ramp={self._ramp_seconds}s"
        )

    def _maybe_wander(self, run_time: float) -> None:
        if run_time < self._next_wander:
            return
        self._next_wander = run_time + self._sample_wander_delay()
        if self._rng.random() > WANDER_PROBABILITY:
            return
        low, high = REGIME_USER_RANGES[self._regime]
        step = int(round(self._rng.gauss(0.0, WANDER_STD_USERS)))
        if step == 0:
            return
        target_users = _clamp(self._target_users + step, low, high)
        if target_users == self._target_users:
            return
        previous_users = self._target_users
        self._previous_target_users = previous_users
        self._target_users = target_users
        self._ramp_seconds = WANDER_RAMP_SECONDS
        print(
            "[stochastic-shape] "
            f"t={run_time:.0f}s regime={self._regime} "
            f"wander {previous_users}->{target_users}"
        )

    def tick(self):
        run_time = self.get_run_time()

        # If Locust paused or tick cadence slipped, catch up cleanly.
        while run_time >= self._next_regime_change:
            self._advance_regime(self._next_regime_change)

        self._maybe_wander(run_time)
        spawn_rate = self._spawn_rate(
            self._previous_target_users,
            self._target_users,
            self._ramp_seconds,
        )
        return self._target_users, spawn_rate


# Alias keeps this profile easy to drop into scripts that expect SLOViolationShape.
SLOViolationShape = StochasticSLOViolationShape
shape = StochasticSLOViolationShape()
