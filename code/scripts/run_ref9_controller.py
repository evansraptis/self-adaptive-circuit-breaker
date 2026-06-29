#!/usr/bin/env python3
"""Run the ref-9 adaptive circuit-breaker controller.

Ref-9 is Sedghpour et al., "Service mesh circuit breaker: From panic button
to performance management tool". The controller periodically estimates the
ratio between tail response time and queue/active requests, smooths that ratio,
and sets the HTTP pending-request threshold from the target response time.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from requests import RequestException

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.calculate_reward import SLO_P95_MS
from scripts.get_current_state import PROMETHEUS_URL
from scripts.get_destinationrule_settings import get_destinationrule_settings
from scripts.set_destinationrule_settings import set_destinationrule_settings


DEFAULT_MAX_PENDING = 1024
MIN_ALPHA = 1e-6


LATENCY_QUERY = (
    'histogram_quantile(0.95, sum by (le) (rate(istio_request_duration_milliseconds_bucket{'
    'reporter="source", source_workload="istio-ingressgateway", '
    'destination_service_name="productpage", response_code=~"2.."}[30s])))'
)


QUEUE_QUERY_CANDIDATES: Tuple[Tuple[str, str], ...] = (
    (
        "envoy_http_inbound_downstream_rq_active",
        'sum(envoy_http_inbound_downstream_rq_active{pod=~"productpage-.*"})',
    ),
    (
        "envoy_http_downstream_rq_active",
        'sum(envoy_http_downstream_rq_active{pod=~"productpage-.*"})',
    ),
    (
        "envoy_cluster_upstream_rq_active_productpage",
        'sum(envoy_cluster_upstream_rq_active{app="productpage", cluster_name!~"xds-grpc|prometheus_stats"})',
    ),
    (
        "envoy_cluster_upstream_rq_active_ingress_to_productpage",
        'sum(envoy_cluster_upstream_rq_active{app="istio-ingressgateway", cluster_name=~".*productpage.*"})',
    ),
    (
        "envoy_cluster_upstream_rq_pending_rate_productpage",
        'sum(rate(envoy_cluster_upstream_rq_pending_total{app="productpage"}[30s]))',
    ),
    (
        "envoy_cluster_upstream_rq_pending_overflow_rate_productpage",
        'sum(rate(envoy_cluster_upstream_rq_pending_overflow{app="productpage"}[30s]))',
    ),
)


@dataclass
class PromSample:
    value: float
    has_result: bool
    query: str
    source: str


class JsonlLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = path.open("a", buffering=1, encoding="utf-8")

    def write(self, payload: Dict[str, Any]) -> None:
        self._fp.write(json.dumps({"ts": _iso_now(), **payload}) + "\n")

    def close(self) -> None:
        self._fp.close()


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _write_summary(path: Path, payload: Dict[str, Any]) -> None:
    _ensure_parent(path)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)


def _query_prometheus(url: str, query: str, source: str, timeout: float) -> PromSample:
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
            return PromSample(0.0, False, query, source)
        raw = results[0]["value"][1]
        value = float(raw)
        if not math.isfinite(value):
            return PromSample(0.0, False, query, source)
        return PromSample(value, True, query, source)
    except (RequestException, ValueError, KeyError, TypeError):
        return PromSample(0.0, False, query, source)


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return default


def _current_pending(default: int) -> Tuple[int, Dict[str, Any]]:
    try:
        dr = get_destinationrule_settings()
    except SystemExit:
        return default, {}
    except Exception:
        return default, {}
    pending = (
        dr.get("connectionPool", {})
        .get("http", {})
        .get("http1MaxPendingRequests", default)
    )
    return _safe_int(pending, default), dr


def _select_queue_signal(prom_url: str, timeout: float, fallback_pending: int) -> PromSample:
    for source, query in QUEUE_QUERY_CANDIDATES:
        sample = _query_prometheus(prom_url, query, source, timeout)
        if sample.has_result:
            return sample
    return PromSample(
        float(max(fallback_pending, 1)),
        True,
        "current DestinationRule http1MaxPendingRequests",
        "configured_pending_fallback",
    )


def _clamp_pending(value: float, min_pending: int, max_pending: int) -> int:
    if not math.isfinite(value):
        return max_pending
    return max(min_pending, min(int(round(value)), max_pending))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run the ref-9 adaptive circuit-breaker controller.")
    ap.add_argument("--target-p95-ms", type=float, default=SLO_P95_MS)
    ap.add_argument("--smoothing", type=float, default=0.9, help="Exponential smoothing factor p.")
    ap.add_argument("--interval-seconds", type=float, default=5.0)
    ap.add_argument("--max-steps", type=int, default=None, help="Optional step limit; default runs until interrupted.")
    ap.add_argument("--min-pending", type=int, default=1)
    ap.add_argument("--max-pending", type=int, default=DEFAULT_MAX_PENDING)
    ap.add_argument("--prometheus-url", type=str, default=PROMETHEUS_URL)
    ap.add_argument("--prometheus-timeout", type=float, default=10.0)
    ap.add_argument("--dry-run", action="store_true", help="Do not apply DestinationRule updates.")
    ap.add_argument("--log-path", type=Path, default=None)
    ap.add_argument("--summary-path", type=Path, default=None)
    ap.add_argument("--namespace", type=str, default=None)
    ap.add_argument("--host", type=str, default=None)
    ap.add_argument("--no-autodiscover", dest="autodiscover", action="store_false", default=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoothing < 0.0 or args.smoothing >= 1.0:
        raise ValueError("--smoothing must be in [0.0, 1.0)")
    if args.target_p95_ms <= 0:
        raise ValueError("--target-p95-ms must be positive")
    if args.interval_seconds < 0:
        raise ValueError("--interval-seconds must be non-negative")
    if args.min_pending < 1:
        raise ValueError("--min-pending must be at least 1")
    if args.max_pending < args.min_pending:
        raise ValueError("--max-pending must be >= --min-pending")

    ts = _timestamp()
    log_path = args.log_path or Path("logs") / f"ref9_controller-{ts}.jsonl"
    summary_path = args.summary_path or Path("logs") / f"ref9_controller_summary-{ts}.json"

    logger = JsonlLogger(log_path)
    started_at = datetime.now(timezone.utc)
    started_perf = time.perf_counter()
    stop_requested = False
    completed = False
    steps = 0
    applied_updates = 0
    smooth_alpha: Optional[float] = None
    last_pending, last_dr = _current_pending(args.min_pending)
    smooth_alpha = max(args.target_p95_ms / max(float(last_pending), 1.0), MIN_ALPHA)

    def _handle_signal(signum, frame) -> None:  # type: ignore[override]
        nonlocal stop_requested
        stop_requested = True
        print("Received interrupt; ref-9 controller will exit after current step.")

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    logger.write(
        {
            "event": "init",
            "controller": "ref9_adaptive_cb",
            "paper": "10.1145/3447851.3458740",
            "dry_run": args.dry_run,
            "target_p95_ms": args.target_p95_ms,
            "smoothing": args.smoothing,
            "interval_seconds": args.interval_seconds,
            "min_pending": args.min_pending,
            "max_pending": args.max_pending,
            "prometheus_url": args.prometheus_url,
            "latency_query": LATENCY_QUERY,
            "queue_query_candidates": [
                {"source": source, "query": query}
                for source, query in QUEUE_QUERY_CANDIDATES
            ],
            "initial_pending": last_pending,
            "initial_smooth_alpha": smooth_alpha,
            "initial_destinationrule": last_dr,
        }
    )

    try:
        while not stop_requested:
            if args.max_steps is not None and steps >= args.max_steps:
                completed = True
                break

            step_started = time.perf_counter()
            current_pending, current_dr = _current_pending(last_pending)
            latency = _query_prometheus(
                args.prometheus_url,
                LATENCY_QUERY,
                "success_p95_latency",
                args.prometheus_timeout,
            )
            queue = _select_queue_signal(
                args.prometheus_url,
                args.prometheus_timeout,
                current_pending,
            )

            alpha = max(latency.value / max(queue.value, 1.0), MIN_ALPHA)
            smooth_alpha = (args.smoothing * smooth_alpha) + ((1.0 - args.smoothing) * alpha)
            smooth_alpha = max(smooth_alpha, MIN_ALPHA)

            desired_pending = _clamp_pending(
                args.target_p95_ms / smooth_alpha,
                args.min_pending,
                args.max_pending,
            )
            settings = {
                "connectionPool": {
                    "http": {"http1MaxPendingRequests": desired_pending},
                }
            }

            warnings: List[str] = []
            apply_started = time.perf_counter()
            try:
                _dr, warnings = set_destinationrule_settings(
                    settings,
                    autodiscover=args.autodiscover,
                    namespace=args.namespace,
                    host=args.host,
                    dry_run=args.dry_run,
                )
                if not args.dry_run:
                    applied_updates += 1
            except Exception as exc:
                warnings = [f"apply_failed: {exc}"]
            apply_seconds = time.perf_counter() - apply_started

            steps += 1
            last_pending = desired_pending
            logger.write(
                {
                    "event": "step",
                    "t": steps,
                    "target_p95_ms": args.target_p95_ms,
                    "latency_p95_ms": latency.value,
                    "latency_has_result": latency.has_result,
                    "latency_query": latency.query,
                    "queue_signal": queue.value,
                    "queue_has_result": queue.has_result,
                    "queue_metric_source": queue.source,
                    "queue_query": queue.query,
                    "alpha": alpha,
                    "smooth_alpha": smooth_alpha,
                    "previous_pending": current_pending,
                    "desired_pending": desired_pending,
                    "applied_settings": settings,
                    "dry_run": args.dry_run,
                    "warnings": warnings,
                    "destinationrule": current_dr,
                    "timing_seconds": {
                        "apply": apply_seconds,
                        "total": time.perf_counter() - step_started,
                    },
                }
            )

            if args.interval_seconds > 0 and not stop_requested:
                time.sleep(args.interval_seconds)
    finally:
        finished_at = datetime.now(timezone.utc)
        summary = {
            "event": "ref9_controller_summary",
            "started_at": started_at.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "finished_at": finished_at.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "wall_time_seconds": time.perf_counter() - started_perf,
            "completed": completed,
            "stop_requested": stop_requested,
            "steps": steps,
            "applied_updates": applied_updates,
            "dry_run": args.dry_run,
            "target_p95_ms": args.target_p95_ms,
            "smoothing": args.smoothing,
            "interval_seconds": args.interval_seconds,
            "min_pending": args.min_pending,
            "max_pending": args.max_pending,
            "log_path": str(log_path),
            "summary_path": str(summary_path),
            "args": vars(args) | {"log_path": str(log_path), "summary_path": str(summary_path)},
        }
        logger.write({"event": "close"})
        logger.close()
        _write_summary(summary_path, summary)


if __name__ == "__main__":
    main()
