"""Dependency-free environment configuration shared by RL tooling."""

from __future__ import annotations

from typing import Dict, Tuple


# Values are clamped into [min, max] and mapped linearly to [0, 1].
DEFAULT_FEATURE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "maxConnections": (1.0, 20000.0),
    "http1MaxPendingRequests": (0.0, 20000.0),
    "maxRequestsPerConnection": (1.0, 64.0),
    "success_slack": (-1.0, 1.0),
    "latency_slack": (-1.0, 1.0),
    "error_share": (0.0, 1.0),
    "overflow_share": (0.0, 1.0),
    "cpu_utilization": (0.0, 1.0),
    "rps_trend": (-1.0, 1.0),
    "rps": (0.0, 5000.0),
    "traffic_level": (0.0, 1.0),
}
