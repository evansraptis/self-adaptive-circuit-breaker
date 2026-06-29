"""Collect the compact state vector consumed by the Istio RL agent.

The goal is to expose just enough signal for the policy to trade off caller
SLOs against callee pressure, while keeping the observation space small for
sample-efficient learning.

Data sources
  1) Current DestinationRule circuit-breaking settings (via get_destinationrule_settings)
  2) A handful of Prometheus metrics summarised into derived features
"""

from __future__ import annotations

from typing import Dict, Any, Optional, Tuple

import math
import requests
from requests import RequestException

from scripts.calculate_reward import SLO_P95_MS, SLO_SUCCESS
from scripts.get_destinationrule_settings import get_destinationrule_settings

# --------------------
# Configuration knobs
# --------------------

# Prometheus HTTP API endpoint (v1/query)
PROMETHEUS_URL = "http://134.169.115.104:30306/api/v1/query"

# PromQL queries we care about. Keep names short and stable for consumers.
METRIC_QUERIES: Dict[str, str] = {
    # Rate of 2xx over last 30s divided by total RPS over last 30s
    "success_percent": (
        'sum(rate(istio_requests_total{reporter="source", source_workload="istio-ingressgateway", '
        'destination_service_name="productpage", response_code=~"2.."}[30s])) '
        '/ sum(rate(istio_requests_total{reporter="source", source_workload="istio-ingressgateway", '
        'destination_service_name="productpage"}[30s]))'
    ),
    # P95 latency over last 30s (milliseconds)
    "success_p95_latency": (
        'histogram_quantile(0.95, sum by (le) (rate(istio_request_duration_milliseconds_bucket{'
        'reporter="source", source_workload="istio-ingressgateway", destination_service_name="productpage", '
        'response_code=~"2.."}[30s])))'
    ),
    # Upstream Overflow (UO) rate over last 30s (req/s)
    "overflow_rate": (
        'sum(rate(istio_requests_total{reporter="source", source_workload="istio-ingressgateway", '
        'destination_service_name="productpage", response_flags=~".*UO.*"}[30s]))'
    ),
    # Total request rate over last 30s (req/s)
    "rps": (
        'sum(rate(istio_requests_total{reporter="source", source_workload="istio-ingressgateway", '
        'destination_service_name="productpage"}[30s]))'
    ),
    # 5xx error rate over last 30s (req/s)
    "rate_5xx": (
        'sum(rate(istio_requests_total{reporter="source", source_workload="istio-ingressgateway", '
        'destination_service_name="productpage", response_code=~"5.."}[30s]))'
    ),
    # CPU utilisation of the productpage workload (fraction of a core)
    "cpu_utilization": (
        'avg(rate(container_cpu_usage_seconds_total{ pod=~"productpage-.*"}[60s]))'
    ),
}


# -------------------------
# Local running estimations
# -------------------------
RPS_NORMALIZER = 5000.0  # keep aligned with DEFAULT_FEATURE_BOUNDS

_prev_rps: Optional[float] = None


def _safe_get(d: Dict[str, Any], path: list[str], default: Any = 0) -> Any:
    """Return nested dict value at path or default if missing.

    Example: _safe_get(dr, ["connectionPool", "tcp", "maxConnections"], 0)
    """
    cur: Any = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _query_prometheus(query: str) -> float:
    """Run a single PromQL query and return a numeric result or 0.0 on failure.

    The function assumes a vector/scalar result and extracts the first value.
    """
    try:
        resp = requests.get(
            PROMETHEUS_URL,
            params={"query": query},
            headers={"Accept": "application/json"},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("data", {}).get("result") or []
        if not results:
            return 0.0
        raw = results[0]["value"][1]
        val = float(raw)
        return val if math.isfinite(val) else 0.0
    except (RequestException, ValueError, KeyError):
        # Request/JSON/shape/parse issues — just return 0.0 to keep state stable.
        return 0.0


def get_raw_metrics() -> Dict[str, float]:
    """Query Prometheus and return the raw metrics used by the state builder."""
    metrics: Dict[str, float] = {}
    for name, query in METRIC_QUERIES.items():
        metrics[name] = _query_prometheus(query)
    return metrics


def build_state_from_metrics(
    destinationrule_settings: Dict[str, Any],
    metrics: Dict[str, float],
) -> Dict[str, Any]:
    """Reduce DestinationRule settings and raw Prometheus metrics to agent state."""
    state: Dict[str, Any] = {}

    # 1) Configuration from DestinationRule (robust to missing keys)
    state["maxConnections"] = _safe_get(
        destinationrule_settings, ["connectionPool", "tcp", "maxConnections"], 0
    )
    state["http1MaxPendingRequests"] = _safe_get(
        destinationrule_settings, ["connectionPool", "http", "http1MaxPendingRequests"], 0
    )
    state["maxRequestsPerConnection"] = _safe_get(
        destinationrule_settings, ["connectionPool", "http", "maxRequestsPerConnection"], 0
    )

    # 2) Runtime metrics from Prometheus
    success = float(metrics.get("success_percent", 0.0))
    p95 = float(metrics.get("success_p95_latency", 0.0))
    rps = float(metrics.get("rps", 0.0))
    rate_5xx = float(metrics.get("rate_5xx", 0.0))
    overflow_rate = float(metrics.get("overflow_rate", 0.0))
    cpu_util = float(metrics.get("cpu_utilization", 0.0))

    # Derived caller SLO slack terms in [-1, 1]
    success_slack = (success - SLO_SUCCESS) / max(SLO_SUCCESS, 1e-6)
    success_slack = max(-1.0, min(1.0, success_slack))

    latency_slack = (SLO_P95_MS - p95) / max(SLO_P95_MS, 1e-6)
    latency_slack = max(-1.0, min(1.0, latency_slack))

    # Error and overflow share (clamped to [0, 1])
    err_share = (rate_5xx / rps) if rps > 1e-6 else 0.0
    err_share = max(0.0, min(1.0, err_share))

    overflow_share = (overflow_rate / rps) if rps > 1e-6 else 0.0
    overflow_share = max(0.0, min(1.0, overflow_share))

    # Lightweight traffic dynamics
    global _prev_rps
    if _prev_rps is None or _prev_rps < 1e-6:
        rps_trend = 0.0
    else:
        rps_trend = (rps - _prev_rps) / max(_prev_rps, 1.0)
        rps_trend = max(-1.0, min(1.0, rps_trend))
    _prev_rps = rps

    # Normalised traffic level keeps the env's low-traffic guard working.
    traffic_level = rps / RPS_NORMALIZER if RPS_NORMALIZER > 0 else 0.0
    traffic_level = max(0.0, min(1.0, traffic_level))

    # CPU utilisation is reported as cores used; approximate utilisation by
    # normalising to 1.0 core and clamping.
    cpu_util_norm = max(0.0, min(1.0, cpu_util))

    state.update(
        {
            "success_slack": success_slack,
            "latency_slack": latency_slack,
            "error_share": err_share,
            "overflow_share": overflow_share,
            "cpu_utilization": cpu_util_norm,
            "rps_trend": rps_trend,
            "rps": rps,
            "traffic_level": traffic_level,
        }
    )
    return state


def get_state_and_raw_metrics() -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Return the compact agent state plus the raw Prometheus sample.

    The state keys remain unchanged for DQN compatibility. Raw metrics are kept
    out-of-band so logs and plots can show reviewer-facing values such as
    success percentage and p95 latency without changing the observation vector.
    """
    dr = get_destinationrule_settings()
    metrics = get_raw_metrics()
    return build_state_from_metrics(dr, metrics), metrics


def get_current_state() -> Dict[str, Any]:
    """Build and return the current state for the RL agent.

    - Pulls key circuit-breaking settings from the DestinationRule.
    - Queries Prometheus for runtime metrics and reduces them to the compact
      derived features expected by the agent.
    """
    state, _metrics = get_state_and_raw_metrics()

    # For ad-hoc runs, print for quick inspection
    print("Current state:", state)
    return state


if __name__ == "__main__":
    get_current_state()
