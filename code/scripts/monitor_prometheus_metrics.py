"""Continuous Prometheus sampler that logs SLO-related metrics to CSV.

Run this script to stream the key Bookinfo metrics (success slack, latency
slack, error share, CPU utilisation) into a CSV file while you run load tests.
Stop with Ctrl+C to print a compliance summary and basic statistics.
"""

from __future__ import annotations

import argparse
import csv
import math
import signal
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Optional

import requests
from requests import RequestException

try:  # Local execution (e.g. `python scripts/monitor_prometheus_metrics.py`)
    from scripts.calculate_reward import (
        CPU_RELIEF_THRESHOLD,
        SLO_P95_MS,
        SLO_SUCCESS,
    )
except ModuleNotFoundError:  # When `scripts` isn’t a package on sys.path
    from calculate_reward import (
        CPU_RELIEF_THRESHOLD,
        SLO_P95_MS,
        SLO_SUCCESS,
    )


# -----------------------------
# Prometheus configuration
# -----------------------------
DEFAULT_PROMETHEUS_URL = "http://134.169.115.104:30306/api/v1/query"

METRIC_QUERIES: Dict[str, str] = {
    "success_percent": (
        'sum(rate(istio_requests_total{reporter="source", source_workload="istio-ingressgateway", '
        'destination_service_name="productpage", response_code=~"2.."}[30s])) '
        '/ sum(rate(istio_requests_total{reporter="source", source_workload="istio-ingressgateway", '
        'destination_service_name="productpage"}[30s]))'
    ),
    "success_p95_latency": (
        'histogram_quantile(0.95, sum by (le) (rate(istio_request_duration_milliseconds_bucket{'
        'reporter="source", source_workload="istio-ingressgateway", destination_service_name="productpage", '
        'response_code=~"2.."}[30s])))'
    ),
    "rps": (
        'sum(rate(istio_requests_total{reporter="source", source_workload="istio-ingressgateway", '
        'destination_service_name="productpage"}[30s]))'
    ),
    "rate_5xx": (
        'sum(rate(istio_requests_total{reporter="source", source_workload="istio-ingressgateway", '
        'destination_service_name="productpage", response_code=~"5.."}[30s]))'
    ),
    "cpu_utilization": (
        'avg(rate(container_cpu_usage_seconds_total{pod=~"productpage-.*"}[60s]))'
    ),
}

FIELDNAMES = [
    "timestamp_utc",
    "success_percent",
    "success_slack",
    "latency_p95_ms",
    "latency_slack",
    "error_share",
    "cpu_utilization",
    "rps",
    "rate_5xx",
]

ERROR_SHARE_SLO = max(0.0, 1.0 - SLO_SUCCESS)
CPU_UTIL_SLO = CPU_RELIEF_THRESHOLD


# -----------------------------
# Data structures
# -----------------------------
@dataclass
class Sample:
    timestamp_iso: str
    success_percent: float
    success_slack: float
    latency_ms: float
    latency_slack: float
    error_share: float
    cpu_util: float
    rps: float
    rate_5xx: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "timestamp_utc": self.timestamp_iso,
            "success_percent": self.success_percent,
            "success_slack": self.success_slack,
            "latency_p95_ms": self.latency_ms,
            "latency_slack": self.latency_slack,
            "error_share": self.error_share,
            "cpu_utilization": self.cpu_util,
            "rps": self.rps,
            "rate_5xx": self.rate_5xx,
        }


# -----------------------------
# Prometheus helpers
# -----------------------------
def _query_prometheus(url: str, query: str, timeout: float) -> float:
    """Execute a single PromQL query and return the first scalar value."""
    try:
        resp = requests.get(
            url,
            params={"query": query},
            headers={"Accept": "application/json"},
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("data", {}).get("result") or []
        if not results:
            return 0.0
        raw_value = results[0]["value"][1]
        value = float(raw_value)
        return value if math.isfinite(value) else 0.0
    except (RequestException, ValueError, KeyError):
        return 0.0


def collect_sample(prom_url: str, timeout: float) -> Sample:
    """Collect a single metrics sample and derive slack values."""
    metrics: Dict[str, float] = {}
    for name, query in METRIC_QUERIES.items():
        metrics[name] = _query_prometheus(prom_url, query, timeout)

    success = float(metrics.get("success_percent", 0.0))
    p95 = float(metrics.get("success_p95_latency", 0.0))
    rps = float(metrics.get("rps", 0.0))
    rate_5xx = float(metrics.get("rate_5xx", 0.0))
    cpu_util = float(metrics.get("cpu_utilization", 0.0))

    success_slack = (success - SLO_SUCCESS) / max(SLO_SUCCESS, 1e-6)
    success_slack = max(-1.0, min(1.0, success_slack))

    latency_slack = (SLO_P95_MS - p95) / max(SLO_P95_MS, 1e-6)
    latency_slack = max(-1.0, min(1.0, latency_slack))

    error_share = (rate_5xx / rps) if rps > 1e-6 else 0.0
    error_share = max(0.0, min(1.0, error_share))

    timestamp_iso = datetime.now(tz=timezone.utc).isoformat()
    return Sample(
        timestamp_iso=timestamp_iso,
        success_percent=success,
        success_slack=success_slack,
        latency_ms=p95,
        latency_slack=latency_slack,
        error_share=error_share,
        cpu_util=cpu_util,
        rps=rps,
        rate_5xx=rate_5xx,
    )


# -----------------------------
# Reporting helpers
# -----------------------------
def _percent_in_slo(samples: Iterable[Sample], predicate) -> float:
    values = list(samples)
    if not values:
        return 0.0
    count = sum(1 for s in values if predicate(s))
    return 100.0 * count / len(values)


def _basic_stats(values: Iterable[float]) -> Dict[str, float]:
    items = list(values)
    if not items:
        return {"min": 0.0, "max": 0.0, "avg": 0.0}
    return {
        "min": min(items),
        "max": max(items),
        "avg": mean(items),
    }


def print_summary(samples: List[Sample]) -> None:
    if not samples:
        print("No samples collected; nothing to report.", file=sys.stderr)
        return

    success_pct = _percent_in_slo(samples, lambda s: s.success_slack >= 0.0)
    latency_pct = _percent_in_slo(samples, lambda s: s.latency_slack >= 0.0)
    error_pct = _percent_in_slo(samples, lambda s: s.error_share <= ERROR_SHARE_SLO)
    cpu_pct = _percent_in_slo(samples, lambda s: s.cpu_util <= CPU_UTIL_SLO)
    all_pct = _percent_in_slo(
        samples,
        lambda s: (
            s.success_slack >= 0.0
            and s.latency_slack >= 0.0
            and s.error_share <= ERROR_SHARE_SLO
            and s.cpu_util <= CPU_UTIL_SLO
        ),
    )

    success_stats = _basic_stats(s.success_percent * 100.0 for s in samples)
    latency_stats = _basic_stats(s.latency_ms for s in samples)

    print("\n===== Prometheus Monitoring Summary =====")
    print(f"Samples collected: {len(samples)}")
    print("SLO compliance (percentage of samples):")
    print(f"  Success ≥ {SLO_SUCCESS * 100:.2f}%      : {success_pct:5.1f}%")
    print(f"  Latency p95 ≤ {SLO_P95_MS:.0f} ms      : {latency_pct:5.1f}%")
    print(f"  Error share ≤ {ERROR_SHARE_SLO:.3f}    : {error_pct:5.1f}%")
    print(f"  CPU utilisation ≤ {CPU_UTIL_SLO:.2f}  : {cpu_pct:5.1f}%")
    print(f"  All metrics within SLO                 : {all_pct:5.1f}%")
    print("\nSuccess rate (% of requests):")
    print(
        f"  min={success_stats['min']:.2f}%, avg={success_stats['avg']:.2f}%, "
        f"max={success_stats['max']:.2f}%"
    )
    print("Latency p95 (ms):")
    print(
        f"  min={latency_stats['min']:.1f} ms, avg={latency_stats['avg']:.1f} ms, "
        f"max={latency_stats['max']:.1f} ms"
    )
    print("==========================================")


# -----------------------------
# Main loop
# -----------------------------
def _default_output_path() -> Path:
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("logs") / f"prometheus_metrics_{timestamp}.csv"


def run_monitor(prom_url: str, interval: float, output_path: Path, timeout: float) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    samples: List[Sample] = []
    interrupted = False

    # Ensure Ctrl+C interrupts sleep promptly on some platforms.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    with output_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        print(f"Streaming Prometheus metrics every {interval:.1f}s → {output_path}")
        print("Press Ctrl+C to stop and see a summary.\n")

        try:
            while True:
                sample = collect_sample(prom_url, timeout)
                samples.append(sample)
                writer.writerow(sample.as_dict())
                fh.flush()
                time.sleep(interval)
        except KeyboardInterrupt:
            interrupted = True
        finally:
            if interrupted:
                print("\nStopping sampling…")

    print_summary(samples)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continuously scrape Prometheus metrics and log them to CSV."
    )
    parser.add_argument(
        "--prometheus-url",
        default=DEFAULT_PROMETHEUS_URL,
        help=f"Prometheus API endpoint (default: {DEFAULT_PROMETHEUS_URL})",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="Sampling interval in seconds (default: 5.0)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="HTTP timeout for Prometheus queries in seconds (default: 10.0)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination CSV path (default: logs/prometheus_metrics_<timestamp>.csv)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    output_path = args.output or _default_output_path()

    if args.interval <= 0:
        raise SystemExit("Sampling interval must be positive.")
    if args.timeout <= 0:
        raise SystemExit("Timeout must be positive.")

    run_monitor(
        prom_url=args.prometheus_url,
        interval=args.interval,
        output_path=output_path,
        timeout=args.timeout,
    )


if __name__ == "__main__":
    main()
