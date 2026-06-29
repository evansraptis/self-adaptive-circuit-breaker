"""Dependency-free configuration for the stochastic Locust profile."""

from __future__ import annotations

import os
from typing import Dict, List, Tuple


DEFAULT_HOST = os.getenv("LOCUST_HOST", "http://134.169.115.104:31822")
REQUESTS_PER_USER_PER_SECOND = float(os.getenv("LOCUST_RPUPS", "2.2"))
REQUEST_TIMEOUT_SECONDS = float(os.getenv("LOCUST_TIMEOUT_SECONDS", "0.4"))
LATENCY_FAILURE_THRESHOLD = 0.0
BATCH_REQUESTS_PER_TASK = int(os.getenv("LOCUST_BATCH_REQUESTS_PER_TASK", "1"))

_seed_text = os.getenv("LOCUST_STOCHASTIC_SEED", "").strip()
STOCHASTIC_SEED: int | str | None
if not _seed_text:
    STOCHASTIC_SEED = None
else:
    try:
        STOCHASTIC_SEED = int(_seed_text)
    except ValueError:
        STOCHASTIC_SEED = _seed_text

INITIAL_USERS = int(os.getenv("LOCUST_INITIAL_USERS", "120"))
INITIAL_HOLD_SECONDS = int(os.getenv("LOCUST_INITIAL_HOLD_SECONDS", "45"))
INITIAL_RAMP_SECONDS = int(os.getenv("LOCUST_INITIAL_RAMP_SECONDS", "12"))

REGIME_USER_RANGES: Dict[str, Tuple[int, int]] = {
    "low": (90, 150),
    "knee": (170, 230),
    "overload": (230, 290),
    "surge": (290, 360),
    "recovery": (110, 190),
}

REGIME_MEAN_DURATIONS_SECONDS: Dict[str, int] = {
    "low": 85,
    "knee": 120,
    "overload": 105,
    "surge": 35,
    "recovery": 65,
}

REGIME_MIN_DURATIONS_SECONDS: Dict[str, int] = {
    "low": 35,
    "knee": 45,
    "overload": 40,
    "surge": 18,
    "recovery": 30,
}

REGIME_MAX_DURATIONS_SECONDS: Dict[str, int] = {
    "low": 170,
    "knee": 220,
    "overload": 180,
    "surge": 70,
    "recovery": 130,
}

REGIME_TRANSITIONS: Dict[str, List[Tuple[str, float]]] = {
    "low": [("low", 0.20), ("knee", 0.45), ("overload", 0.25), ("recovery", 0.10)],
    "knee": [("low", 0.20), ("knee", 0.25), ("overload", 0.35), ("surge", 0.20)],
    "overload": [("knee", 0.35), ("overload", 0.20), ("surge", 0.20), ("recovery", 0.25)],
    "surge": [("overload", 0.35), ("knee", 0.15), ("recovery", 0.50)],
    "recovery": [("low", 0.30), ("knee", 0.45), ("overload", 0.25)],
}

MIN_RAMP_SECONDS = int(os.getenv("LOCUST_MIN_RAMP_SECONDS", "6"))
MAX_RAMP_SECONDS = int(os.getenv("LOCUST_MAX_RAMP_SECONDS", "22"))
WANDER_MIN_DELAY_SECONDS = int(os.getenv("LOCUST_WANDER_MIN_DELAY_SECONDS", "12"))
WANDER_MAX_DELAY_SECONDS = int(os.getenv("LOCUST_WANDER_MAX_DELAY_SECONDS", "35"))
WANDER_PROBABILITY = float(os.getenv("LOCUST_WANDER_PROBABILITY", "0.55"))
WANDER_STD_USERS = float(os.getenv("LOCUST_WANDER_STD_USERS", "14"))
WANDER_RAMP_SECONDS = int(os.getenv("LOCUST_WANDER_RAMP_SECONDS", "8"))
