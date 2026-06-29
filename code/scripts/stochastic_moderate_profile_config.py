"""Dependency-free configuration for the moderate stochastic Locust profile."""

from __future__ import annotations

import os
from typing import Dict, List, Tuple


DEFAULT_HOST = os.getenv("LOCUST_HOST", "http://134.169.115.104:31822")
REQUESTS_PER_USER_PER_SECOND = float(os.getenv("LOCUST_MODERATE_RPUPS", "1.8"))
REQUEST_TIMEOUT_SECONDS = float(os.getenv("LOCUST_MODERATE_TIMEOUT_SECONDS", "0.6"))
LATENCY_FAILURE_THRESHOLD = 0.0
BATCH_REQUESTS_PER_TASK = int(os.getenv("LOCUST_MODERATE_BATCH_REQUESTS_PER_TASK", "1"))

_seed_text = os.getenv("LOCUST_STOCHASTIC_SEED", "").strip()
STOCHASTIC_SEED: int | str | None
if not _seed_text:
    STOCHASTIC_SEED = None
else:
    try:
        STOCHASTIC_SEED = int(_seed_text)
    except ValueError:
        STOCHASTIC_SEED = _seed_text

INITIAL_USERS = int(os.getenv("LOCUST_MODERATE_INITIAL_USERS", "90"))
INITIAL_HOLD_SECONDS = int(os.getenv("LOCUST_MODERATE_INITIAL_HOLD_SECONDS", "50"))
INITIAL_RAMP_SECONDS = int(os.getenv("LOCUST_MODERATE_INITIAL_RAMP_SECONDS", "14"))

REGIME_USER_RANGES: Dict[str, Tuple[int, int]] = {
    "low": (40, 80),
    "nominal": (80, 125),
    "near_knee": (125, 170),
    "elevated": (170, 220),
    "recovery": (55, 105),
}

REGIME_MEAN_DURATIONS_SECONDS: Dict[str, int] = {
    "low": 95,
    "nominal": 135,
    "near_knee": 120,
    "elevated": 45,
    "recovery": 75,
}

REGIME_MIN_DURATIONS_SECONDS: Dict[str, int] = {
    "low": 40,
    "nominal": 55,
    "near_knee": 45,
    "elevated": 18,
    "recovery": 35,
}

REGIME_MAX_DURATIONS_SECONDS: Dict[str, int] = {
    "low": 180,
    "nominal": 240,
    "near_knee": 210,
    "elevated": 90,
    "recovery": 145,
}

REGIME_TRANSITIONS: Dict[str, List[Tuple[str, float]]] = {
    "low": [("low", 0.20), ("nominal", 0.55), ("near_knee", 0.15), ("recovery", 0.10)],
    "nominal": [("low", 0.15), ("nominal", 0.35), ("near_knee", 0.35), ("elevated", 0.15)],
    "near_knee": [("nominal", 0.30), ("near_knee", 0.35), ("elevated", 0.20), ("recovery", 0.15)],
    "elevated": [("near_knee", 0.35), ("nominal", 0.20), ("recovery", 0.45)],
    "recovery": [("low", 0.35), ("nominal", 0.50), ("near_knee", 0.15)],
}

MIN_RAMP_SECONDS = int(os.getenv("LOCUST_MODERATE_MIN_RAMP_SECONDS", "8"))
MAX_RAMP_SECONDS = int(os.getenv("LOCUST_MODERATE_MAX_RAMP_SECONDS", "26"))
WANDER_MIN_DELAY_SECONDS = int(os.getenv("LOCUST_MODERATE_WANDER_MIN_DELAY_SECONDS", "15"))
WANDER_MAX_DELAY_SECONDS = int(os.getenv("LOCUST_MODERATE_WANDER_MAX_DELAY_SECONDS", "40"))
WANDER_PROBABILITY = float(os.getenv("LOCUST_MODERATE_WANDER_PROBABILITY", "0.45"))
WANDER_STD_USERS = float(os.getenv("LOCUST_MODERATE_WANDER_STD_USERS", "9"))
WANDER_RAMP_SECONDS = int(os.getenv("LOCUST_MODERATE_WANDER_RAMP_SECONDS", "10"))
