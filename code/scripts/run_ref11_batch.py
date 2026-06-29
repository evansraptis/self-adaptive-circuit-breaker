#!/usr/bin/env python3
"""Run standalone ref-11 adaptive retry + circuit-breaker batch experiments.

This runner intentionally does not integrate with the existing end-to-end
comparison suites. It runs the ref-11 adaptive retry controller together with
the existing ref-9 adaptive circuit-breaker controller under repeated stochastic
Locust seeds and writes separate raw and summary files under logs/.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import gevent
import numpy as np
from locust.env import Environment
from locust.log import setup_logging

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.calculate_reward import SLO_P95_MS
from scripts.run_ref11_retry_controller import DEFAULT_MAX_ATTEMPTS, DEFAULT_RETRY_ON
from scripts.set_destinationrule_settings import set_destinationrule_settings
from scripts.virtualservice_retry_settings import (
    DEFAULT_DESTINATION_HOST,
    DEFAULT_NAMESPACE,
    DEFAULT_VIRTUALSERVICE,
    get_virtualservice_retry_policy,
    set_virtualservice_retry_policy,
)


DEFAULT_INITIAL_BREAKER: Tuple[int, int, int] = (100, 1024, 1)
DEFAULT_PROFILE_MODULE = "locustfile_slo_violation_stochastic"
DEFAULT_OUTPUT_LABEL = "ref11"


@dataclass(frozen=True)
class Scenario:
    name: str
    controller_kind: str
    use_ref9: bool
    use_ref11: bool


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _jsonable(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return value


def _parse_breaker(spec: str) -> Tuple[int, int, int]:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "breaker must be maxConnections,http1MaxPendingRequests,maxRequestsPerConnection"
        )
    try:
        values = tuple(int(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("breaker values must be integers") from exc
    max_conns, http1_pending, max_req_per_conn = values
    if max_conns < 1 or http1_pending < 1 or max_req_per_conn < 1:
        raise argparse.ArgumentTypeError("breaker values must be positive")
    return max_conns, http1_pending, max_req_per_conn


def _build_scenarios() -> Sequence[Scenario]:
    return (
        Scenario(
            "ref11_adaptive_retry_cb",
            controller_kind="ref11+ref9",
            use_ref9=True,
            use_ref11=True,
        ),
    )


def _apply_breaker(settings: Tuple[int, int, int]) -> None:
    max_conns, http1_pending, max_req_per_conn = settings
    _log(
        "Applying breaker settings "
        f"maxConnections={max_conns}, http1MaxPendingRequests={http1_pending}, "
        f"maxRequestsPerConnection={max_req_per_conn}."
    )
    set_destinationrule_settings(
        {
            "connectionPool": {
                "tcp": {"maxConnections": max_conns},
                "http": {
                    "http1MaxPendingRequests": http1_pending,
                    "maxRequestsPerConnection": max_req_per_conn,
                },
            }
        }
    )


def _restore_retry_policy(
    policy: Optional[Dict[str, Any]],
    *,
    namespace: str,
    virtualservice_name: str,
    destination_host: str,
) -> List[str]:
    _policy_label = "clearing retry policy" if policy is None else "restoring retry policy"
    _log(f"{_policy_label} on VirtualService {namespace}/{virtualservice_name}.")
    _updated, warnings = set_virtualservice_retry_policy(
        policy,
        namespace=namespace,
        virtualservice_name=virtualservice_name,
        destination_host=destination_host,
    )
    return warnings


def _run_single_locust(
    profile: Any,
    run_time_seconds: float,
    host: Optional[str],
    stochastic_seed: int,
) -> Dict[str, float]:
    profile.STOCHASTIC_SEED = stochastic_seed
    profile.random.seed(stochastic_seed)
    os.environ["LOCUST_STOCHASTIC_SEED"] = str(stochastic_seed)

    env = Environment(
        user_classes=[profile.ProductPageUser],
        shape_class=profile.StochasticSLOViolationShape(),
        host=host or profile.DEFAULT_HOST,
    )
    success_times: List[float] = []

    def _collect_success(request_type, name, response_time, response_length, exception=None, **_):
        if exception is None and response_time is not None:
            try:
                success_times.append(float(response_time))
            except (TypeError, ValueError):
                pass

    env.events.request.add_listener(_collect_success)
    env.create_local_runner()

    setup_logging("INFO", None)
    env.runner.start_shape()
    gevent.spawn_later(run_time_seconds, env.runner.quit)
    env.runner.greenlet.join()

    total_stats = env.stats.total
    avg_latency = float(total_stats.avg_response_time or 0.0)
    p95_latency = float(total_stats.get_response_time_percentile(0.95) or 0.0)
    num_reqs = float(total_stats.num_requests or 0.0)
    num_failures = float(total_stats.num_failures or 0.0)
    fail_ratio = num_failures / num_reqs if num_reqs > 0 else 0.0

    return {
        "avg_latency_ms": avg_latency,
        "p95_latency_ms": p95_latency,
        "success_rate_pct": 100.0 * (1.0 - fail_ratio),
        "failure_rate_pct": 100.0 * fail_ratio,
        "success_only_avg_ms": float(np.mean(success_times)) if success_times else math.nan,
        "success_only_p95_ms": float(np.percentile(success_times, 95)) if success_times else math.nan,
        "requests": num_reqs,
        "failures": num_failures,
    }


def _start_ref9_controller(
    *,
    log_path: Path,
    summary_path: Path,
    target_p95_ms: float,
    smoothing: float,
    interval_seconds: float,
    min_pending: int,
    max_pending: int,
    prometheus_url: Optional[str],
    namespace: str,
    destination_host: str,
) -> subprocess.Popen:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_ref9_controller.py"),
        "--target-p95-ms",
        str(target_p95_ms),
        "--smoothing",
        str(smoothing),
        "--interval-seconds",
        str(interval_seconds),
        "--min-pending",
        str(min_pending),
        "--max-pending",
        str(max_pending),
        "--namespace",
        namespace,
        "--host",
        destination_host,
        "--log-path",
        str(log_path),
        "--summary-path",
        str(summary_path),
    ]
    if prometheus_url:
        cmd.extend(["--prometheus-url", prometheus_url])
    _log("Starting ref-9 controller: " + " ".join(cmd))
    return subprocess.Popen(cmd, start_new_session=True)


def _start_ref11_controller(
    *,
    log_path: Path,
    summary_path: Path,
    target_p95_ms: float,
    interval_seconds: float,
    initial_attempts: int,
    min_attempts: int,
    max_attempts: int,
    retry_on: str,
    prometheus_url: Optional[str],
    namespace: str,
    virtualservice_name: str,
    destination_host: str,
) -> subprocess.Popen:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_ref11_retry_controller.py"),
        "--target-p95-ms",
        str(target_p95_ms),
        "--interval-seconds",
        str(interval_seconds),
        "--initial-attempts",
        str(initial_attempts),
        "--min-attempts",
        str(min_attempts),
        "--max-attempts",
        str(max_attempts),
        "--retry-on",
        retry_on,
        "--namespace",
        namespace,
        "--virtualservice-name",
        virtualservice_name,
        "--destination-host",
        destination_host,
        "--log-path",
        str(log_path),
        "--summary-path",
        str(summary_path),
    ]
    if prometheus_url:
        cmd.extend(["--prometheus-url", prometheus_url])
    _log("Starting ref-11 retry controller: " + " ".join(cmd))
    return subprocess.Popen(cmd, start_new_session=True)


def _stop_controller(proc: subprocess.Popen, label: str, timeout: float = 45.0) -> None:
    if proc.poll() is not None:
        return
    _log(f"Stopping {label} controller process...")
    try:
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _log(f"{label} controller did not stop after SIGINT; killing process group.")
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5.0)
    except ProcessLookupError:
        return


def _finite_values(values: Iterable[Any]) -> List[float]:
    out: List[float] = []
    for value in values:
        if value is None:
            continue
        try:
            value_f = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value_f):
            out.append(value_f)
    return out


def _metric_stats(values: Iterable[Any]) -> Dict[str, Any]:
    arr = np.array(_finite_values(values), dtype=float)
    if arr.size == 0:
        return {
            "count": 0,
            "median": None,
            "iqr": None,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
        }
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "count": int(arr.size),
        "median": float(med),
        "iqr": float(q3 - q1),
        "mean": float(np.mean(arr)),
        "std": std,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _format_median_iqr(stats: Dict[str, Any]) -> str:
    if stats["median"] is None:
        return "n/a"
    return f"{stats['median']:.2f} ({stats['iqr']:.2f})"


def _format_mean_std(stats: Dict[str, Any]) -> str:
    if stats["mean"] is None:
        return "n/a"
    return f"{stats['mean']:.2f} ({stats['std']:.2f})"


def _build_summary(
    *,
    rows: List[Dict[str, Any]],
    scenarios: Sequence[Scenario],
    raw_path: Path,
    output_label: str,
    profile_module: str,
    initial_breaker: Tuple[int, int, int],
    original_retry_policy: Optional[Dict[str, Any]],
    run_time_minutes: float,
    runs_per_scenario: int,
    seed_base: int,
) -> Dict[str, Any]:
    metric_keys = [
        "avg_latency_ms",
        "p95_latency_ms",
        "success_rate_pct",
        "failure_rate_pct",
        "success_only_avg_ms",
        "success_only_p95_ms",
        "requests",
        "failures",
    ]
    scenario_summaries: List[Dict[str, Any]] = []
    for scenario in scenarios:
        scenario_rows = [r for r in rows if r["scenario"] == scenario.name]
        metrics = {
            key: _metric_stats(r.get(key) for r in scenario_rows)
            for key in metric_keys
        }
        scenario_summaries.append(
            {
                "scenario": scenario.name,
                "controller": scenario.controller_kind,
                "completed_runs": len(scenario_rows),
                "seeds": [r["stochastic_seed"] for r in scenario_rows],
                "metrics": metrics,
                "median_iqr_table": {
                    "Average latency (ms)": _format_median_iqr(metrics["avg_latency_ms"]),
                    "median p95 (ms)": _format_median_iqr(metrics["p95_latency_ms"]),
                    "Success Rate (%)": _format_median_iqr(metrics["success_rate_pct"]),
                    "Failure rate (%)": _format_median_iqr(metrics["failure_rate_pct"]),
                    "success-only average latency (ms)": _format_median_iqr(metrics["success_only_avg_ms"]),
                    "success-only median p95 latency (ms)": _format_median_iqr(metrics["success_only_p95_ms"]),
                },
                "mean_std_table": {
                    "Average latency (ms)": _format_mean_std(metrics["avg_latency_ms"]),
                    "p95 latency (ms)": _format_mean_std(metrics["p95_latency_ms"]),
                    "Success Rate (%)": _format_mean_std(metrics["success_rate_pct"]),
                    "Failure rate (%)": _format_mean_std(metrics["failure_rate_pct"]),
                    "success-only average latency (ms)": _format_mean_std(metrics["success_only_avg_ms"]),
                    "success-only p95 latency (ms)": _format_mean_std(metrics["success_only_p95_ms"]),
                },
            }
        )
    return {
        "event": "ref11_batch_summary",
        "generated_at": _iso_now(),
        "output_label": output_label,
        "profile_module": profile_module,
        "initial_breaker": initial_breaker,
        "original_retry_policy": original_retry_policy,
        "run_time_minutes": run_time_minutes,
        "runs_per_scenario": runs_per_scenario,
        "seed_base": seed_base,
        "raw_path": raw_path,
        "scenarios": scenario_summaries,
    }


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run standalone ref-11 adaptive retry + CB batch experiments.")
    ap.add_argument("--runs-per-scenario", type=int, default=5)
    ap.add_argument("--run-time-minutes", type=float, default=15.0)
    ap.add_argument("--seed-base", type=int, default=_env_int("LOCUST_REF11_SEED_BASE", 45000))
    ap.add_argument(
        "--initial-breaker",
        type=_parse_breaker,
        default=DEFAULT_INITIAL_BREAKER,
        help=(
            "Clean starting settings as maxConnections,http1MaxPendingRequests,"
            "maxRequestsPerConnection. Default uses 100,1024,1."
        ),
    )
    ap.add_argument(
        "--profile-module",
        type=str,
        default=os.getenv("LOCUST_REF11_PROFILE_MODULE", DEFAULT_PROFILE_MODULE),
    )
    ap.add_argument(
        "--output-label",
        type=str,
        default=os.getenv("LOCUST_REF11_OUTPUT_LABEL", DEFAULT_OUTPUT_LABEL),
    )
    ap.add_argument("--host", type=str, default=None)
    ap.add_argument("--output-dir", type=Path, default=Path("logs"))
    ap.add_argument("--settle-seconds", type=float, default=30.0)
    ap.add_argument("--target-p95-ms", type=float, default=SLO_P95_MS)
    ap.add_argument("--ref9-smoothing", type=float, default=0.9)
    ap.add_argument("--controller-interval-seconds", type=float, default=5.0)
    ap.add_argument("--min-pending", type=int, default=1)
    ap.add_argument("--max-pending", type=int, default=1024)
    ap.add_argument("--initial-attempts", type=int, default=1)
    ap.add_argument("--min-attempts", type=int, default=1)
    ap.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    ap.add_argument("--retry-on", type=str, default=DEFAULT_RETRY_ON)
    ap.add_argument("--prometheus-url", type=str, default=None)
    ap.add_argument("--namespace", type=str, default=DEFAULT_NAMESPACE)
    ap.add_argument("--virtualservice-name", type=str, default=DEFAULT_VIRTUALSERVICE)
    ap.add_argument("--destination-host", type=str, default=DEFAULT_DESTINATION_HOST)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.runs_per_scenario < 1:
        raise ValueError("--runs-per-scenario must be at least 1")
    if args.run_time_minutes <= 0:
        raise ValueError("--run-time-minutes must be positive")
    if args.controller_interval_seconds < 0:
        raise ValueError("--controller-interval-seconds must be non-negative")
    if args.max_attempts < args.min_attempts:
        raise ValueError("--max-attempts must be >= --min-attempts")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    profile = importlib.import_module(args.profile_module)
    scenarios = _build_scenarios()
    run_time_seconds = args.run_time_minutes * 60.0
    ts = _timestamp()
    output_label = args.output_label.strip() or DEFAULT_OUTPUT_LABEL
    raw_path = args.output_dir / f"ref11_runs-{output_label}-{ts}.jsonl"
    summary_path = args.output_dir / f"ref11_summary-{output_label}-{ts}.json"

    original_retry_policy, _vs, retry_warnings = get_virtualservice_retry_policy(
        namespace=args.namespace,
        virtualservice_name=args.virtualservice_name,
        destination_host=args.destination_host,
    )
    for warning in retry_warnings:
        _log(f"VirtualService warning: {warning}")

    all_rows: List[Dict[str, Any]] = []
    interrupted = False

    _log(
        "Starting ref-11 batch: "
        f"{len(scenarios)} scenarios x {args.runs_per_scenario} runs each; "
        f"{args.run_time_minutes} minutes per run; seed-base={args.seed_base}; "
        f"initial-breaker={args.initial_breaker}; profile={profile.__name__}; "
        f"original_retry_policy={original_retry_policy}."
    )
    _log(f"Raw run metrics -> {raw_path}")
    _log(f"Summary stats   -> {summary_path}")

    try:
        for scenario in scenarios:
            _log(f"\n=== Scenario: {scenario.name} ===")
            for run_idx in range(1, args.runs_per_scenario + 1):
                stochastic_seed = args.seed_base + run_idx - 1
                ref9_proc: Optional[subprocess.Popen] = None
                ref11_proc: Optional[subprocess.Popen] = None
                ref9_log_path: Optional[Path] = None
                ref9_summary_path: Optional[Path] = None
                ref11_log_path: Optional[Path] = None
                ref11_summary_path: Optional[Path] = None
                ref9_returncode: Optional[int] = None
                ref11_returncode: Optional[int] = None
                retry_restore_warnings: List[str] = []

                try:
                    _apply_breaker(args.initial_breaker)
                    retry_restore_warnings.extend(
                        _restore_retry_policy(
                            original_retry_policy,
                            namespace=args.namespace,
                            virtualservice_name=args.virtualservice_name,
                            destination_host=args.destination_host,
                        )
                    )

                    run_tag = f"{output_label}-{scenario.name}-run{run_idx}-{ts}"
                    if scenario.use_ref9:
                        ref9_log_path = args.output_dir / f"ref9_controller-{run_tag}.jsonl"
                        ref9_summary_path = args.output_dir / f"ref9_controller_summary-{run_tag}.json"
                        ref9_proc = _start_ref9_controller(
                            log_path=ref9_log_path,
                            summary_path=ref9_summary_path,
                            target_p95_ms=args.target_p95_ms,
                            smoothing=args.ref9_smoothing,
                            interval_seconds=args.controller_interval_seconds,
                            min_pending=args.min_pending,
                            max_pending=args.max_pending,
                            prometheus_url=args.prometheus_url,
                            namespace=args.namespace,
                            destination_host=args.destination_host,
                        )

                    if scenario.use_ref11:
                        ref11_log_path = args.output_dir / f"ref11_retry_controller-{run_tag}.jsonl"
                        ref11_summary_path = args.output_dir / f"ref11_retry_controller_summary-{run_tag}.json"
                        ref11_proc = _start_ref11_controller(
                            log_path=ref11_log_path,
                            summary_path=ref11_summary_path,
                            target_p95_ms=args.target_p95_ms,
                            interval_seconds=args.controller_interval_seconds,
                            initial_attempts=args.initial_attempts,
                            min_attempts=args.min_attempts,
                            max_attempts=args.max_attempts,
                            retry_on=args.retry_on,
                            prometheus_url=args.prometheus_url,
                            namespace=args.namespace,
                            virtualservice_name=args.virtualservice_name,
                            destination_host=args.destination_host,
                        )

                    if args.settle_seconds > 0:
                        _log(f"Settling for {args.settle_seconds:.0f} seconds...")
                        time.sleep(args.settle_seconds)

                    _log(
                        f"[{scenario.name}] Run {run_idx}/{args.runs_per_scenario} "
                        f"starting with stochastic_seed={stochastic_seed}..."
                    )
                    run_metrics = _run_single_locust(
                        profile,
                        run_time_seconds,
                        args.host,
                        stochastic_seed,
                    )

                    if ref11_proc is not None:
                        _stop_controller(ref11_proc, "ref-11 retry")
                        ref11_returncode = ref11_proc.returncode
                    if ref9_proc is not None:
                        _stop_controller(ref9_proc, "ref-9")
                        ref9_returncode = ref9_proc.returncode

                    retry_restore_warnings.extend(
                        _restore_retry_policy(
                            original_retry_policy,
                            namespace=args.namespace,
                            virtualservice_name=args.virtualservice_name,
                            destination_host=args.destination_host,
                        )
                    )

                    run_record = {
                        "timestamp": _timestamp(),
                        "scenario": scenario.name,
                        "run_idx": run_idx,
                        "stochastic_seed": stochastic_seed,
                        "initial_breaker": args.initial_breaker,
                        "original_retry_policy": original_retry_policy,
                        "retry_restore_warnings": retry_restore_warnings,
                        "profile_module": profile.__name__,
                        "output_label": output_label,
                        "controller_kind": scenario.controller_kind,
                        "ref9_started": ref9_proc is not None,
                        "ref9_returncode": ref9_returncode,
                        "ref9_log_path": ref9_log_path,
                        "ref9_summary_path": ref9_summary_path,
                        "ref11_started": ref11_proc is not None,
                        "ref11_returncode": ref11_returncode,
                        "ref11_log_path": ref11_log_path,
                        "ref11_summary_path": ref11_summary_path,
                        **run_metrics,
                    }
                    all_rows.append(_jsonable(run_record))
                    with raw_path.open("a", encoding="utf-8") as fp:
                        fp.write(json.dumps(_jsonable(run_record)) + "\n")
                    _log(
                        f"[{scenario.name}] Run {run_idx} done: "
                        f"avg={run_metrics['avg_latency_ms']:.1f}ms, "
                        f"p95={run_metrics['p95_latency_ms']:.1f}ms, "
                        f"success={run_metrics['success_rate_pct']:.1f}%"
                    )
                finally:
                    if ref11_proc is not None and ref11_proc.poll() is None:
                        _stop_controller(ref11_proc, "ref-11 retry")
                    if ref9_proc is not None and ref9_proc.poll() is None:
                        _stop_controller(ref9_proc, "ref-9")
                    try:
                        _restore_retry_policy(
                            original_retry_policy,
                            namespace=args.namespace,
                            virtualservice_name=args.virtualservice_name,
                            destination_host=args.destination_host,
                        )
                    except Exception as exc:
                        _log(f"Failed to restore original retry policy after run {run_idx}: {exc}")
    except KeyboardInterrupt:
        interrupted = True
        _log("Interrupted; writing summary for completed runs.")
    finally:
        try:
            _restore_retry_policy(
                original_retry_policy,
                namespace=args.namespace,
                virtualservice_name=args.virtualservice_name,
                destination_host=args.destination_host,
            )
        except Exception as exc:
            _log(f"Failed final retry-policy restore: {exc}")

        summary = _build_summary(
            rows=all_rows,
            scenarios=scenarios,
            raw_path=raw_path,
            output_label=output_label,
            profile_module=profile.__name__,
            initial_breaker=args.initial_breaker,
            original_retry_policy=original_retry_policy,
            run_time_minutes=args.run_time_minutes,
            runs_per_scenario=args.runs_per_scenario,
            seed_base=args.seed_base,
        )
        summary["interrupted"] = interrupted
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w", encoding="utf-8") as fp:
            json.dump(_jsonable(summary), fp, indent=2)

    _log("\nSummary (median | IQR):")
    for scenario_summary in summary["scenarios"]:
        print(scenario_summary["scenario"])
        for key, value in scenario_summary["median_iqr_table"].items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    if sys.platform.startswith("win"):
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
