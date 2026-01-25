"""Moderate load profile with brief overload spikes and a near-knee plateau.

Intended usage:
  locust -f locustfile_slo_violation_knee.py --headless -t 15m

This profile cycles through a stable moderate load, short overload spikes,
a recovery dip, then a near-knee plateau.
"""

from __future__ import annotations

import math
import random
from typing import List, Tuple
from urllib.parse import urlencode

from locust import HttpUser, LoadTestShape, constant_pacing, events, stats, tag, task


# -----------------------------
# Configurable parameters
# -----------------------------
DEFAULT_HOST = "http://172.22.73.105:31609"
REQUESTS_PER_USER_PER_SECOND = 2.2
REQUEST_TIMEOUT_SECONDS = 0.4          # set to 0 to let requests block
LATENCY_FAILURE_THRESHOLD = 0.0        # disabled; no latency-based counting
BATCH_REQUESTS_PER_TASK = 1

# Load shape plateaus/durations (total cycle: 420s)
WARMUP_USERS = 120
MODERATE_USERS = 160
OVERLOAD_USERS = 260
RECOVERY_USERS = 140
KNEE_USERS = 210

WARMUP_SECONDS = 60
MODERATE_SECONDS = 120
OVERLOAD_SECONDS = 30
RECOVERY_SECONDS = 60
KNEE_SECONDS = 150

RAMP_SECONDS = 10
SPIKE_RAMP_SECONDS = 6

# Tracks response times for successful requests only
success_only_stats: stats.StatsEntry | None = None


@events.init.add_listener
def _init_success_only(environment, **_):
    # Create a dedicated stats bucket that we only feed with successes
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
    """Generates aggressive open-loop traffic to saturate the product page."""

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
        """Run multiple product page requests per task iteration."""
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
                # No SLO-based overrides: failures only come from non-2xx/timeout.


class SLOViolationKneeShape(LoadTestShape):
    """Repeating shape with moderate baseline, overload spikes, and knee plateau."""

    def __init__(self) -> None:
        super().__init__()
        self._segments: List[Tuple[str, int, int]] = [
            ("warmup", WARMUP_USERS, WARMUP_SECONDS),
            ("moderate", MODERATE_USERS, MODERATE_SECONDS),
            ("overload_spike", OVERLOAD_USERS, OVERLOAD_SECONDS),
            ("recovery", RECOVERY_USERS, RECOVERY_SECONDS),
            ("knee_plateau", KNEE_USERS, KNEE_SECONDS),
        ]
        self._cycle_duration = sum(duration for _, _, duration in self._segments)

    def _spawn_rate(self, current_users: int, target_users: int, ramp_seconds: int) -> int:
        span = abs(target_users - current_users)
        if ramp_seconds <= 0:
            return max(1, span)
        return max(1, math.ceil(span / ramp_seconds))

    def tick(self):
        run_time = self.get_run_time()
        if self._cycle_duration <= 0:
            return None

        cycle_time = run_time % self._cycle_duration
        elapsed = 0
        current_users = WARMUP_USERS
        for phase, target_users, duration in self._segments:
            end = elapsed + duration
            if cycle_time < end:
                ramp = SPIKE_RAMP_SECONDS if phase == "overload_spike" else RAMP_SECONDS
                spawn_rate = self._spawn_rate(current_users, target_users, ramp)
                return target_users, spawn_rate
            elapsed = end
            current_users = target_users

        return KNEE_USERS, self._spawn_rate(KNEE_USERS, KNEE_USERS, RAMP_SECONDS)


shape = SLOViolationKneeShape()
