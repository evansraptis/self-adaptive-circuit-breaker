#!/usr/bin/env python3
"""Run the Sivakumar et al. adaptive open-state interval controller.

Sivakumar et al. adapt the circuit-breaker open-state interval by smoothing the
current average request time and multiplying it by queue length:

    SATR_t = p * SATR_{t-1} + (1 - p) * CATR_t
    open_interval = queue_length * SATR_t

In Istio this maps to DestinationRule outlierDetection.baseEjectionTime. This
implementation keeps the outlier trigger fields static and only updates
baseEjectionTime during the control loop.
"""

from __future__ import annotations

import argparse
import json
import math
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

from scripts.get_current_state import PROMETHEUS_URL
from scripts.get_destinationrule_settings import get_destinationrule_settings
from scripts.set_destinationrule_settings import set_destinationrule_settings


AVG_REQUEST_TIME_MS_QUERY = (
    'sum(rate(istio_request_duration_milliseconds_sum{'
    'reporter="source", source_workload="istio-ingressgateway", '
    'destination_service_name="productpage", response_code=~"2.."}[30s])) '
    '/ sum(rate(istio_request_duration_milliseconds_count{'
    'reporter="source", source_workload="istio-ingressgateway", '
    'destination_service_name="productpage", response_code=~"2.."}[30s]))'
)

RPS_QUERY = (
    'sum(rate(istio_requests_total{'
    'reporter="source", source_workload="istio-ingressgateway", '
    'destination_service_name="productpage"}[30s]))'
)

QUEUE_QUERY_CANDIDATES: Tuple[Tuple[str, str], ...] = (
    (
        "envoy_pending_active_ingress_to_productpage",
        'sum(envoy_cluster_upstream_rq_pending_active{'
        'app="istio-ingressgateway", cluster_name=~".*productpage.*"})',
    ),
    (
        "envoy_pending_active_productpage_non_xds",
        'sum(envoy_cluster_upstream_rq_pending_active{'
        'app="productpage", cluster_name!~"xds-grpc|prometheus_stats"})',
    ),
    (
        "envoy_pending_active_productpage_canonical_non_xds",
        'sum(envoy_cluster_upstream_rq_pending_active{'
        'service_istio_io_canonical_name="productpage", '
        'cluster_name!~"xds-grpc|prometheus_stats"})',
    ),
)


@dataclass
class PromSample:
    value: float
    has_result: bool
    query: str
    source: str


@dataclass
class QueueSample:
    value: float
    has_result: bool
    query: str
    source: str
    fallback_used: bool
    fallback_inputs: Dict[str, Any]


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


def _current_destinationrule() -> Dict[str, Any]:
    try:
        return get_destinationrule_settings()
    except SystemExit:
        return {}
    except Exception:
        return {}


def _select_queue_signal(
    *,
    prom_url: str,
    timeout: float,
    avg_request_ms: float,
) -> QueueSample:
    for source, query in QUEUE_QUERY_CANDIDATES:
        sample = _query_prometheus(prom_url, query, source, timeout)
        if sample.has_result:
            return QueueSample(
                sample.value,
                True,
                sample.query,
                sample.source,
                False,
                {},
            )

    rps = _query_prometheus(prom_url, RPS_QUERY, "ingress_rps", timeout)
    estimated_queue = max(rps.value, 0.0) * max(avg_request_ms, 0.0) / 1000.0
    return QueueSample(
        estimated_queue,
        rps.has_result,
        "queue_length ~= rps * avg_request_seconds",
        "little_law_fallback",
        True,
        {
            "rps": rps.value,
            "rps_has_result": rps.has_result,
            "rps_query": rps.query,
            "avg_request_ms": avg_request_ms,
        },
    )


def _clamp_ms(value: float, min_ms: float, max_ms: float) -> float:
    if not math.isfinite(value):
        return max_ms
    return max(min_ms, min(value, max_ms))


def _format_duration_ms(value_ms: float) -> str:
    rounded = max(0, int(round(value_ms)))
    return f"{rounded}ms"


def _static_outlier_settings(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "outlierDetection": {
            "consecutive5xxErrors": args.consecutive_5xx_errors,
            "consecutiveGatewayErrors": args.consecutive_gateway_errors,
            "consecutiveLocalOriginFailures": args.consecutive_local_origin_failures,
            "interval": args.outlier_interval,
            "baseEjectionTime": args.initial_base_ejection_time,
            "maxEjectionPercent": args.max_ejection_percent,
            "minHealthPercent": args.min_health_percent,
            "splitExternalLocalOriginErrors": args.split_external_local_origin_errors,
        }
    }


def _apply_settings(
    settings: Dict[str, Any],
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], List[str]]:
    return set_destinationrule_settings(
        settings,
        autodiscover=args.autodiscover,
        namespace=args.namespace,
        host=args.host,
        dry_run=args.dry_run,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run the Sivakumar adaptive open-state interval controller.")
    ap.add_argument("--smoothing", type=float, default=0.9, help="Exponential smoothing factor p.")
    ap.add_argument("--interval-seconds", type=float, default=5.0)
    ap.add_argument("--max-steps", type=int, default=None, help="Optional step limit; default runs until interrupted.")
    ap.add_argument("--prometheus-url", type=str, default=PROMETHEUS_URL)
    ap.add_argument("--prometheus-timeout", type=float, default=10.0)
    ap.add_argument("--initial-smoothed-avg-ms", type=float, default=50.0)
    ap.add_argument("--idle-rps-threshold", type=float, default=1.0)
    ap.add_argument("--min-base-ejection-ms", type=float, default=1.0)
    ap.add_argument("--max-base-ejection-ms", type=float, default=300000.0)
    ap.add_argument("--initial-base-ejection-time", type=str, default="30s")
    ap.add_argument("--outlier-interval", type=str, default="5s")
    ap.add_argument("--consecutive-5xx-errors", type=int, default=5)
    ap.add_argument("--consecutive-gateway-errors", type=int, default=5)
    ap.add_argument("--consecutive-local-origin-failures", type=int, default=5)
    ap.add_argument("--max-ejection-percent", type=int, default=100)
    ap.add_argument("--min-health-percent", type=int, default=0)
    ap.add_argument(
        "--no-split-external-local-origin-errors",
        dest="split_external_local_origin_errors",
        action="store_false",
        default=True,
    )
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
    if args.interval_seconds < 0:
        raise ValueError("--interval-seconds must be non-negative")
    if args.initial_smoothed_avg_ms <= 0:
        raise ValueError("--initial-smoothed-avg-ms must be positive")
    if args.idle_rps_threshold < 0:
        raise ValueError("--idle-rps-threshold must be non-negative")
    if args.min_base_ejection_ms < 0:
        raise ValueError("--min-base-ejection-ms must be non-negative")
    if args.max_base_ejection_ms < args.min_base_ejection_ms:
        raise ValueError("--max-base-ejection-ms must be >= --min-base-ejection-ms")
    for name in (
        "consecutive_5xx_errors",
        "consecutive_gateway_errors",
        "consecutive_local_origin_failures",
    ):
        if getattr(args, name) < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be non-negative")
    if not 0 <= args.max_ejection_percent <= 100:
        raise ValueError("--max-ejection-percent must be in [0, 100]")
    if not 0 <= args.min_health_percent <= 100:
        raise ValueError("--min-health-percent must be in [0, 100]")

    ts = _timestamp()
    log_path = args.log_path or Path("logs") / f"sivakumar_controller-{ts}.jsonl"
    summary_path = args.summary_path or Path("logs") / f"sivakumar_controller_summary-{ts}.json"

    logger = JsonlLogger(log_path)
    started_at = datetime.now(timezone.utc)
    started_perf = time.perf_counter()
    stop_requested = False
    completed = False
    steps = 0
    applied_updates = 0
    static_updates = 0
    smooth_avg_ms: Optional[float] = None
    last_base_ejection_time = args.initial_base_ejection_time
    initial_dr = _current_destinationrule()
    static_settings = _static_outlier_settings(args)
    static_warnings: List[str] = []

    def _handle_signal(signum, frame) -> None:  # type: ignore[override]
        nonlocal stop_requested
        stop_requested = True
        print("Received interrupt; Sivakumar controller will exit after current step.")

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    static_apply_started = time.perf_counter()
    try:
        _dr, static_warnings = _apply_settings(static_settings, args)
        if not args.dry_run:
            static_updates += 1
    except Exception as exc:
        static_warnings = [f"static_apply_failed: {exc}"]
    static_apply_seconds = time.perf_counter() - static_apply_started

    logger.write(
        {
            "event": "init",
            "controller": "sivakumar_adaptive_interval",
            "paper": "10.1109/OCIT65031.2024.00136",
            "dry_run": args.dry_run,
            "smoothing": args.smoothing,
            "interval_seconds": args.interval_seconds,
            "prometheus_url": args.prometheus_url,
            "avg_request_time_query": AVG_REQUEST_TIME_MS_QUERY,
            "rps_query": RPS_QUERY,
            "queue_query_candidates": [
                {"source": source, "query": query}
                for source, query in QUEUE_QUERY_CANDIDATES
            ],
            "initial_smoothed_avg_ms": args.initial_smoothed_avg_ms,
            "idle_rps_threshold": args.idle_rps_threshold,
            "min_base_ejection_ms": args.min_base_ejection_ms,
            "max_base_ejection_ms": args.max_base_ejection_ms,
            "static_outlier_settings": static_settings,
            "static_apply_warnings": static_warnings,
            "initial_destinationrule": initial_dr,
            "timing_seconds": {"static_apply": static_apply_seconds},
        }
    )

    try:
        while not stop_requested:
            if args.max_steps is not None and steps >= args.max_steps:
                completed = True
                break

            step_started = time.perf_counter()
            current_dr = _current_destinationrule()
            current_avg = _query_prometheus(
                args.prometheus_url,
                AVG_REQUEST_TIME_MS_QUERY,
                "success_avg_request_ms",
                args.prometheus_timeout,
            )

            if current_avg.has_result:
                if smooth_avg_ms is None:
                    smooth_avg_ms = max(current_avg.value, 0.0)
                else:
                    smooth_avg_ms = (
                        args.smoothing * smooth_avg_ms
                        + (1.0 - args.smoothing) * max(current_avg.value, 0.0)
                    )
                avg_source = "prometheus"
            elif smooth_avg_ms is None:
                smooth_avg_ms = args.initial_smoothed_avg_ms
                avg_source = "initial_default"
            else:
                avg_source = "held_previous"

            queue = _select_queue_signal(
                prom_url=args.prometheus_url,
                timeout=args.prometheus_timeout,
                avg_request_ms=smooth_avg_ms,
            )
            fallback_rps = queue.fallback_inputs.get("rps") if queue.fallback_used else None
            low_traffic_hold = (
                queue.fallback_used
                and fallback_rps is not None
                and float(fallback_rps) < args.idle_rps_threshold
            )
            if low_traffic_hold:
                raw_interval_ms = 0.0
                desired_interval_ms: Optional[float] = None
                desired_base_ejection_time = last_base_ejection_time
                interval_source = "held_low_traffic"
            else:
                raw_interval_ms = queue.value * smooth_avg_ms
                desired_interval_ms = _clamp_ms(
                    raw_interval_ms,
                    args.min_base_ejection_ms,
                    args.max_base_ejection_ms,
                )
                desired_base_ejection_time = _format_duration_ms(desired_interval_ms)
                last_base_ejection_time = desired_base_ejection_time
                interval_source = "queue_times_smoothed_avg"
            settings = {
                "outlierDetection": {
                    "baseEjectionTime": desired_base_ejection_time,
                }
            }

            warnings: List[str] = []
            apply_started = time.perf_counter()
            try:
                _dr, warnings = _apply_settings(settings, args)
                if not args.dry_run:
                    applied_updates += 1
            except Exception as exc:
                warnings = [f"apply_failed: {exc}"]
            apply_seconds = time.perf_counter() - apply_started

            steps += 1
            logger.write(
                {
                    "event": "step",
                    "t": steps,
                    "current_avg_request_ms": current_avg.value,
                    "current_avg_has_result": current_avg.has_result,
                    "current_avg_query": current_avg.query,
                    "avg_source": avg_source,
                    "smoothed_avg_request_ms": smooth_avg_ms,
                    "queue_signal": queue.value,
                    "queue_has_result": queue.has_result,
                    "queue_metric_source": queue.source,
                    "queue_query": queue.query,
                    "queue_fallback_used": queue.fallback_used,
                    "queue_fallback_inputs": queue.fallback_inputs,
                    "low_traffic_hold": low_traffic_hold,
                    "raw_interval_ms": raw_interval_ms,
                    "desired_interval_ms": desired_interval_ms,
                    "desired_base_ejection_time": desired_base_ejection_time,
                    "interval_source": interval_source,
                    "applied_settings": settings,
                    "static_outlier_settings": static_settings,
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
            "event": "sivakumar_controller_summary",
            "started_at": started_at.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "finished_at": finished_at.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "wall_time_seconds": time.perf_counter() - started_perf,
            "completed": completed,
            "stop_requested": stop_requested,
            "steps": steps,
            "applied_updates": applied_updates,
            "static_updates": static_updates,
            "dry_run": args.dry_run,
            "smoothing": args.smoothing,
            "interval_seconds": args.interval_seconds,
            "initial_smoothed_avg_ms": args.initial_smoothed_avg_ms,
            "idle_rps_threshold": args.idle_rps_threshold,
            "min_base_ejection_ms": args.min_base_ejection_ms,
            "max_base_ejection_ms": args.max_base_ejection_ms,
            "static_outlier_settings": static_settings,
            "log_path": str(log_path),
            "summary_path": str(summary_path),
            "args": vars(args) | {"log_path": str(log_path), "summary_path": str(summary_path)},
        }
        logger.write({"event": "close"})
        logger.close()
        _write_summary(summary_path, summary)


if __name__ == "__main__":
    main()
