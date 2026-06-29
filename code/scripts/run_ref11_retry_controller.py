#!/usr/bin/env python3
"""Run the ref-11 adaptive retry controller.

Ref-11 is Sedghpour et al., "Breaking the Vicious Circle: Self-Adaptive
Microservice Circuit Breaking and Retry". The controller adjusts retry attempts
with additive increase / multiplicative decrease and derives per-try timeout
from the target carried response time.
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
from typing import Any, Dict, List, Optional

import requests
from requests import RequestException

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.calculate_reward import SLO_P95_MS
from scripts.get_current_state import PROMETHEUS_URL
from scripts.virtualservice_retry_settings import (
    DEFAULT_DESTINATION_HOST,
    DEFAULT_NAMESPACE,
    DEFAULT_VIRTUALSERVICE,
    get_virtualservice_retry_policy,
    set_virtualservice_retry_policy,
)


DEFAULT_RETRY_ON = "5xx,connect-failure,refused-stream,unavailable,cancelled"
DEFAULT_MAX_ATTEMPTS = 20

LATENCY_QUERY = (
    'histogram_quantile(0.95, sum by (le) (rate(istio_request_duration_milliseconds_bucket{'
    'reporter="source", source_workload="istio-ingressgateway", '
    'destination_service_name="productpage", response_code=~"2.."}[30s])))'
)

FAILURE_RATE_QUERY = (
    'sum(rate(istio_requests_total{'
    'reporter="source", source_workload="istio-ingressgateway", '
    'destination_service_name="productpage", response_code!~"2.."}[30s]))'
)

CIRCUIT_BROKEN_RATE_QUERY = (
    'sum(rate(istio_requests_total{'
    'reporter="source", source_workload="istio-ingressgateway", '
    'destination_service_name="productpage", response_flags=~".*UO.*"}[30s]))'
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


def _current_retry_policy(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    try:
        policy, _vs, _warnings = get_virtualservice_retry_policy(
            namespace=args.namespace,
            virtualservice_name=args.virtualservice_name,
            destination_host=args.destination_host,
        )
        return policy
    except Exception:
        return None


def _clamp_attempts(value: int, min_attempts: int, max_attempts: int) -> int:
    return max(min_attempts, min(int(value), max_attempts))


def _format_duration_ms(value_ms: float) -> str:
    return f"{max(1, int(value_ms))}ms"


def _retry_policy(attempts: int, target_p95_ms: float, retry_on: str) -> Dict[str, Any]:
    per_try_timeout_ms = max(1, int(target_p95_ms / max(attempts, 1)))
    return {
        "attempts": attempts,
        "perTryTimeout": _format_duration_ms(per_try_timeout_ms),
        "retryOn": retry_on,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run the ref-11 adaptive retry controller.")
    ap.add_argument("--target-p95-ms", type=float, default=SLO_P95_MS)
    ap.add_argument("--interval-seconds", type=float, default=5.0)
    ap.add_argument("--max-steps", type=int, default=None, help="Optional step limit; default runs until interrupted.")
    ap.add_argument("--initial-attempts", type=int, default=1)
    ap.add_argument("--min-attempts", type=int, default=1)
    ap.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    ap.add_argument("--retry-on", type=str, default=DEFAULT_RETRY_ON)
    ap.add_argument(
        "--not-responded-epsilon",
        type=float,
        default=0.0,
        help="Treat failure+overflow rate above this value as not responded requests.",
    )
    ap.add_argument("--prometheus-url", type=str, default=PROMETHEUS_URL)
    ap.add_argument("--prometheus-timeout", type=float, default=10.0)
    ap.add_argument("--namespace", type=str, default=DEFAULT_NAMESPACE)
    ap.add_argument("--virtualservice-name", type=str, default=DEFAULT_VIRTUALSERVICE)
    ap.add_argument("--destination-host", type=str, default=DEFAULT_DESTINATION_HOST)
    ap.add_argument("--dry-run", action="store_true", help="Do not apply VirtualService updates.")
    ap.add_argument("--log-path", type=Path, default=None)
    ap.add_argument("--summary-path", type=Path, default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.target_p95_ms <= 0:
        raise ValueError("--target-p95-ms must be positive")
    if args.interval_seconds < 0:
        raise ValueError("--interval-seconds must be non-negative")
    if args.min_attempts < 1:
        raise ValueError("--min-attempts must be at least 1")
    if args.max_attempts < args.min_attempts:
        raise ValueError("--max-attempts must be >= --min-attempts")
    if args.initial_attempts < 1:
        raise ValueError("--initial-attempts must be at least 1")
    if args.not_responded_epsilon < 0:
        raise ValueError("--not-responded-epsilon must be non-negative")
    if not args.retry_on.strip():
        raise ValueError("--retry-on must not be empty")

    ts = _timestamp()
    log_path = args.log_path or Path("logs") / f"ref11_retry_controller-{ts}.jsonl"
    summary_path = args.summary_path or Path("logs") / f"ref11_retry_controller_summary-{ts}.json"

    logger = JsonlLogger(log_path)
    started_at = datetime.now(timezone.utc)
    started_perf = time.perf_counter()
    stop_requested = False
    completed = False
    steps = 0
    applied_updates = 0
    apply_failures = 0

    initial_policy = _current_retry_policy(args)
    attempts = _safe_int(
        (initial_policy or {}).get("attempts"),
        args.initial_attempts,
    )
    attempts = _clamp_attempts(attempts, args.min_attempts, args.max_attempts)

    def _handle_signal(signum, frame) -> None:  # type: ignore[override]
        nonlocal stop_requested
        stop_requested = True
        print("Received interrupt; ref-11 retry controller will exit after current step.")

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    logger.write(
        {
            "event": "init",
            "controller": "ref11_adaptive_retry",
            "paper": "10.1109/IC2E59103.2023.00012",
            "dry_run": args.dry_run,
            "target_p95_ms": args.target_p95_ms,
            "interval_seconds": args.interval_seconds,
            "min_attempts": args.min_attempts,
            "max_attempts": args.max_attempts,
            "retry_on": args.retry_on,
            "not_responded_epsilon": args.not_responded_epsilon,
            "prometheus_url": args.prometheus_url,
            "latency_query": LATENCY_QUERY,
            "failure_rate_query": FAILURE_RATE_QUERY,
            "circuit_broken_rate_query": CIRCUIT_BROKEN_RATE_QUERY,
            "namespace": args.namespace,
            "virtualservice_name": args.virtualservice_name,
            "destination_host": args.destination_host,
            "initial_retry_policy": initial_policy,
            "initial_attempts": attempts,
        }
    )

    try:
        while not stop_requested:
            if args.max_steps is not None and steps >= args.max_steps:
                completed = True
                break

            step_started = time.perf_counter()
            current_policy = _current_retry_policy(args)
            latency = _query_prometheus(
                args.prometheus_url,
                LATENCY_QUERY,
                "success_p95_latency",
                args.prometheus_timeout,
            )
            failure_rate = _query_prometheus(
                args.prometheus_url,
                FAILURE_RATE_QUERY,
                "non_2xx_failure_rate",
                args.prometheus_timeout,
            )
            circuit_broken_rate = _query_prometheus(
                args.prometheus_url,
                CIRCUIT_BROKEN_RATE_QUERY,
                "circuit_broken_uo_rate",
                args.prometheus_timeout,
            )

            not_responded_rate = failure_rate.value + circuit_broken_rate.value
            decision_reasons: List[str] = []
            if latency.has_result and latency.value > args.target_p95_ms:
                decision_reasons.append("latency_above_target")
            if not_responded_rate > args.not_responded_epsilon:
                decision_reasons.append("not_responded_positive")

            previous_attempts = attempts
            if decision_reasons:
                attempts = _clamp_attempts(
                    int(attempts / 2),
                    args.min_attempts,
                    args.max_attempts,
                )
                decision = "multiplicative_decrease"
            else:
                attempts = _clamp_attempts(
                    attempts + 1,
                    args.min_attempts,
                    args.max_attempts,
                )
                decision = "additive_increase"
                decision_reasons.append("healthy_window")

            policy = _retry_policy(attempts, args.target_p95_ms, args.retry_on)

            warnings: List[str] = []
            apply_started = time.perf_counter()
            try:
                _vs, warnings = set_virtualservice_retry_policy(
                    policy,
                    namespace=args.namespace,
                    virtualservice_name=args.virtualservice_name,
                    destination_host=args.destination_host,
                    dry_run=args.dry_run,
                )
                if not args.dry_run:
                    applied_updates += 1
            except Exception as exc:
                apply_failures += 1
                warnings = [f"apply_failed: {exc}"]
            apply_seconds = time.perf_counter() - apply_started

            steps += 1
            logger.write(
                {
                    "event": "step",
                    "t": steps,
                    "target_p95_ms": args.target_p95_ms,
                    "latency_p95_ms": latency.value,
                    "latency_has_result": latency.has_result,
                    "latency_query": latency.query,
                    "failure_rate": failure_rate.value,
                    "failure_rate_has_result": failure_rate.has_result,
                    "failure_rate_query": failure_rate.query,
                    "circuit_broken_rate": circuit_broken_rate.value,
                    "circuit_broken_rate_has_result": circuit_broken_rate.has_result,
                    "circuit_broken_rate_query": circuit_broken_rate.query,
                    "not_responded_rate": not_responded_rate,
                    "not_responded_epsilon": args.not_responded_epsilon,
                    "decision": decision,
                    "decision_reasons": decision_reasons,
                    "previous_attempts": previous_attempts,
                    "desired_attempts": attempts,
                    "desired_per_try_timeout": policy["perTryTimeout"],
                    "retry_policy_before": current_policy,
                    "applied_retry_policy": policy,
                    "dry_run": args.dry_run,
                    "warnings": warnings,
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
            "event": "ref11_retry_controller_summary",
            "started_at": started_at.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "finished_at": finished_at.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "wall_time_seconds": time.perf_counter() - started_perf,
            "completed": completed,
            "stop_requested": stop_requested,
            "steps": steps,
            "applied_updates": applied_updates,
            "apply_failures": apply_failures,
            "dry_run": args.dry_run,
            "target_p95_ms": args.target_p95_ms,
            "interval_seconds": args.interval_seconds,
            "min_attempts": args.min_attempts,
            "max_attempts": args.max_attempts,
            "retry_on": args.retry_on,
            "namespace": args.namespace,
            "virtualservice_name": args.virtualservice_name,
            "destination_host": args.destination_host,
            "log_path": str(log_path),
            "summary_path": str(summary_path),
            "args": vars(args) | {"log_path": str(log_path), "summary_path": str(summary_path)},
        }
        logger.write({"event": "close"})
        logger.close()
        _write_summary(summary_path, summary)


if __name__ == "__main__":
    main()
