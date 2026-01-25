#!/usr/bin/env python3
"""
Automate repeated SLO-violation load tests and summarise the results.

The script runs `locustfile_slo_violation.py` headlessly for each configured
scenario, repeats the run multiple times, and emits both raw per-run metrics
and a median(IQR) summary table.

Key metrics per run:
- Average latency (ms)
- p95 latency (ms)
- Success rate (%)
- Failure rate (%)
- Success-only average latency (ms)
- Success-only p95 latency (ms)

Scenarios covered by default:
1. No breaker / no agent
2. Static 90/18/1 breaker (no agent)
3-7. Agent-enabled with reward weights:
     0.2/0.8, 0.4/0.6, 0.5/0.5, 0.6/0.4, 0.8/0.2 (success/latency)

Notes:
- Agent scenarios assume you pass an agent command via --agent-command. The
  command will be started once per scenario with REWARD_W_SUCCESS /
  REWARD_W_LATENCY set for that scenario.
- Breaker setup uses kubectl to apply/remove DestinationRules. Disable with
  --no-manage-breaker if you prefer to handle it manually.
- Run time defaults to 15 minutes per run.

Resource isolation:
- Use --locust-cpuset (e.g. "4,5" or "2-3,6") to pin Locust to specific CPU
  cores so it does not contend with k8s/agent/OS workloads.
- Use --locust-nice to lower its scheduler priority if desired.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gevent
import numpy as np
from locust.env import Environment
from locust.log import setup_logging

# Ensure repository root (where locustfile_slo_violation.py lives) is importable.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Reuse the locust profile and its success-only tracking.
import locustfile_slo_violation as slo_profile
from scripts.set_destinationrule_settings import set_destinationrule_settings
from scripts.get_destinationrule_settings import (
    discover_productpage_service,
    host_matches,
    run_kubectl_json,
)


# -----------------------------
# Scenario definitions
# -----------------------------
@dataclass
class Scenario:
    name: str
    breaker: Optional[Tuple[int, int, int]]  # maxConnections, http1MaxPendingRequests, maxRequestsPerConnection
    use_agent: bool
    reward_weights: Optional[Tuple[float, float]] = None  # success, latency
    metadata: Dict[str, Any] = field(default_factory=dict)


SCENARIOS: Sequence[Scenario] = (
    Scenario("no_breaker_no_agent", breaker=None, use_agent=False),
    Scenario("static_90_18_1_no_agent", breaker=(90, 18, 1), use_agent=False),
    Scenario("agent_w0.2_0.8", breaker=(90, 18, 1), use_agent=True, reward_weights=(0.2, 0.8)),
    Scenario("agent_w0.4_0.6", breaker=(90, 18, 1), use_agent=True, reward_weights=(0.4, 0.6)),
    Scenario("agent_w0.5_0.5", breaker=(90, 18, 1), use_agent=True, reward_weights=(0.5, 0.5)),
    Scenario("agent_w0.6_0.4", breaker=(90, 18, 1), use_agent=True, reward_weights=(0.6, 0.4)),
    Scenario("agent_w0.8_0.2", breaker=(90, 18, 1), use_agent=True, reward_weights=(0.8, 0.2)),
)


# -----------------------------
# Helpers
# -----------------------------
def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _parse_cpuset(spec: str) -> List[int]:
    """Parse a cpuset string like '0,2-3,6' into a sorted list of ints."""
    cpus: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            try:
                start = int(start_s)
                end = int(end_s)
            except ValueError:
                continue
            if end < start:
                start, end = end, start
            cpus.update(range(start, end + 1))
        else:
            try:
                cpus.add(int(part))
            except ValueError:
                continue
    return sorted(cpus)


def _apply_affinity_and_nice(cpuset: Optional[str], nice: Optional[int]) -> None:
    """Best-effort CPU pinning and niceness adjustments for this process."""
    if cpuset:
        cpus = _parse_cpuset(cpuset)
        if cpus:
            try:
                os.sched_setaffinity(0, cpus)  # type: ignore[attr-defined]
                _log(f"Pinned Locust process to CPUs: {cpus}")
            except AttributeError:
                _log("CPU affinity not supported on this platform; ignoring --locust-cpuset.")
            except PermissionError:
                _log("Insufficient permissions to set CPU affinity; ignoring --locust-cpuset.")
    if nice is not None:
        try:
            os.nice(int(nice))
            _log(f"Adjusted niceness by {nice} for Locust process.")
        except (AttributeError, PermissionError, OSError):
            _log("Unable to adjust niceness; ignoring --locust-nice.")


def _format_field(values: List[float]) -> str:
    arr = np.array([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    if arr.size == 0:
        return "n/a"
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    iqr = q3 - q1
    return f"{med:.2f} ({iqr:.2f})"


def _discover_dr_to_delete() -> Optional[Tuple[str, str]]:
    """Best-effort finder for the productpage DestinationRule (namespace, name)."""
    svc = discover_productpage_service()
    if svc is None:
        return None
    meta = svc.get("metadata", {})
    target_ns = meta.get("namespace", "default")
    target_host = meta.get("name", "productpage")

    try:
        data = run_kubectl_json(["get", "destinationrule", "-A"])
        items: List[Dict[str, Any]] = data.get("items", [])
    except SystemExit:
        return None

    best: Tuple[int, str, str] | None = None  # score, ns, name
    for dr in items:
        dr_meta = dr.get("metadata", {})
        spec = dr.get("spec", {})
        host = spec.get("host", "")
        ns = dr_meta.get("namespace", target_ns)
        name = dr_meta.get("name")
        match, score = host_matches(host, target_host, ns)
        if not match or not name:
            continue
        if best is None or score > best[0]:
            best = (score, ns, name)
    if best is None:
        return None
    _, ns, name = best
    return ns, name


def _delete_destinationrule() -> None:
    target = _discover_dr_to_delete()
    if target is None:
        _log("No DestinationRule found for productpage; skipping delete.")
        return
    ns, name = target
    _log(f"Deleting DestinationRule {name} in namespace {ns} to approximate 'no breaker'.")
    try:
        subprocess.run(
            ["kubectl", "delete", "destinationrule", name, "-n", ns, "--ignore-not-found=true"],
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        _log(f"kubectl delete failed (continuing): {exc}")


def _apply_breaker(settings: Tuple[int, int, int]) -> None:
    max_conns, http1_pending, max_req_per_conn = settings
    _log(f"Applying breaker settings maxConnections={max_conns}, http1MaxPendingRequests={http1_pending}, maxRequestsPerConnection={max_req_per_conn}.")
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


def _start_agent(agent_cmd: str, reward_weights: Tuple[float, float]) -> subprocess.Popen:
    w_success, w_latency = reward_weights
    env = os.environ.copy()
    env["REWARD_W_SUCCESS"] = str(w_success)
    env["REWARD_W_LATENCY"] = str(w_latency)
    _log(f"Starting agent: {agent_cmd} (REWARD_W_SUCCESS={w_success}, REWARD_W_LATENCY={w_latency})")
    return subprocess.Popen(agent_cmd, shell=True, env=env)

def _stop_agent(proc: subprocess.Popen, timeout: float = 10.0) -> None:
    if proc.poll() is not None:
        return
    _log("Stopping agent process...")
    try:
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()


def _run_single_locust(run_time_seconds: float, host: Optional[str]) -> Dict[str, float]:
    """Run one headless locust session and return aggregated metrics."""
    # Build a fresh env and wire success-only tracking explicitly.
    env = Environment(
        user_classes=[slo_profile.ProductPageUser],
        shape_class=slo_profile.SLOViolationShape(),
        host=host or slo_profile.DEFAULT_HOST,
    )
    # Track successes locally to avoid missing data if event wiring changes.
    success_times: List[float] = []

    def _collect_success(request_type, name, response_time, response_length, exception=None, **_):
        if exception is None and response_time is not None:
            try:
                success_times.append(float(response_time))
            except Exception:
                pass

    env.events.request.add_listener(_collect_success)
    env.create_local_runner()

    # Keep locust logs quiet; suppress the periodic printer.
    setup_logging("INFO", None)

    # Start the load shape.
    env.runner.start_shape()

    # Hard stop after the requested duration.
    gevent.spawn_later(run_time_seconds, env.runner.quit)

    # Optional: comment out to see stats in real time
    # gevent.spawn(stats_printer, env.stats)

    env.runner.greenlet.join()

    total_stats = env.stats.total
    success_only = env.stats.get("success_only", "all")

    avg_latency = float(total_stats.avg_response_time or 0.0)
    p95_latency = float(total_stats.get_response_time_percentile(0.95) or 0.0)
    num_reqs = float(total_stats.num_requests or 0.0)
    num_failures = float(total_stats.num_failures or 0.0)
    fail_ratio = num_failures / num_reqs if num_reqs > 0 else 0.0

    success_only_avg = (
        float(np.mean(success_times)) if success_times else math.nan
    )
    success_only_p95 = (
        float(np.percentile(success_times, 95)) if success_times else math.nan
    )

    return {
        "avg_latency_ms": avg_latency,
        "p95_latency_ms": p95_latency,
        "success_rate_pct": 100.0 * (1.0 - fail_ratio),
        "failure_rate_pct": 100.0 * fail_ratio,
        "success_only_avg_ms": success_only_avg,
        "success_only_p95_ms": success_only_p95,
    }


# -----------------------------
# Main driver
# -----------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run locust SLO violation scenarios repeatedly.")
    ap.add_argument("--runs-per-scenario", type=int, default=5, help="Number of repetitions per scenario.")
    ap.add_argument(
        "--run-time-minutes",
        type=float,
        default=15.0,
        help="Duration (in minutes) for each locust run; default 15 minutes.",
    )
    ap.add_argument("--host", type=str, default=None, help="Override host for locust (default: use locustfile default).")
    ap.add_argument(
        "--agent-command",
        type=str,
        default=None,
        help="Command to start the agent for agent scenarios. It will run once per scenario with REWARD_W_SUCCESS/REWARD_W_LATENCY set.",
    )
    ap.add_argument(
        "--no-manage-breaker",
        action="store_true",
        help="Do not touch DestinationRules; assume you manage breaker/agent externally.",
    )
    ap.add_argument(
        "--settle-seconds",
        type=float,
        default=30.0,
        help="Sleep after scenario setup (breaker/agent) before starting locust runs.",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("logs"),
        help="Directory to write raw run metrics and summary tables.",
    )
    ap.add_argument(
        "--locust-cpuset",
        type=str,
        default=None,
        help='Optional CPU set for the Locust process (e.g. "2-3" or "4,5"); helps avoid contention with k8s/agent.',
    )
    ap.add_argument(
        "--locust-nice",
        type=int,
        default=None,
        help="Optional niceness adjustment for the Locust process (positive = lower priority).",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_time_seconds = args.run_time_minutes * 60.0

    ts = _timestamp()
    raw_path = args.output_dir / f"slo_violation_runs-{ts}.jsonl"
    summary_path = args.output_dir / f"slo_violation_summary-{ts}.json"

    all_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    _log(f"Starting batch: {len(SCENARIOS)} scenarios × {args.runs_per_scenario} runs each; {args.run_time_minutes} minutes per run.")
    _log(f"Raw run metrics -> {raw_path}")
    _log(f"Summary table   -> {summary_path}")
    _apply_affinity_and_nice(args.locust_cpuset, args.locust_nice)

    for scenario in SCENARIOS:
        _log(f"\n=== Scenario: {scenario.name} ===")
        agent_proc: Optional[subprocess.Popen] = None

        try:
            if not args.no_manage_breaker:
                if scenario.breaker is None:
                    _delete_destinationrule()
                else:
                    _apply_breaker(scenario.breaker)

            if scenario.use_agent and args.agent_command:
                if scenario.reward_weights is None:
                    raise ValueError("Agent scenario missing reward_weights.")
                agent_proc = _start_agent(args.agent_command, scenario.reward_weights)
            elif scenario.use_agent and not args.agent_command:
                _log("Agent command not provided; running scenario without starting an agent.")

            if args.settle_seconds > 0:
                _log(f"Settling for {args.settle_seconds:.0f} seconds...")
                time.sleep(args.settle_seconds)

            for run_idx in range(1, args.runs_per_scenario + 1):
                _log(f"[{scenario.name}] Run {run_idx}/{args.runs_per_scenario} starting...")
                run_metrics = _run_single_locust(run_time_seconds, args.host)
                run_record = {
                    "timestamp": _timestamp(),
                    "scenario": scenario.name,
                    "run_idx": run_idx,
                    **run_metrics,
                    **(scenario.metadata or {}),
                }
                all_rows.append(run_record)
                with raw_path.open("a", encoding="utf-8") as fp:
                    fp.write(json.dumps(run_record) + "\n")
                _log(f"[{scenario.name}] Run {run_idx} done: avg={run_metrics['avg_latency_ms']:.1f}ms, p95={run_metrics['p95_latency_ms']:.1f}ms, success={run_metrics['success_rate_pct']:.1f}%")
        finally:
            if agent_proc is not None:
                _stop_agent(agent_proc)

    # Build summary table (median and IQR across runs).
    for scenario in SCENARIOS:
        rows = [r for r in all_rows if r["scenario"] == scenario.name]
        summary_rows.append(
            {
                "scenario": scenario.name,
                "Average latency (ms)": _format_field([r["avg_latency_ms"] for r in rows]),
                "median p95 (ms)": _format_field([r["p95_latency_ms"] for r in rows]),
                "Success Rate (%)": _format_field([r["success_rate_pct"] for r in rows]),
                "Failure rate (%)": _format_field([r["failure_rate_pct"] for r in rows]),
                "success-only average latency (ms)": _format_field([r["success_only_avg_ms"] for r in rows]),
                "success-only median p95 latency (ms)": _format_field([r["success_only_p95_ms"] for r in rows]),
            }
        )

    with summary_path.open("w", encoding="utf-8") as fp:
        json.dump(summary_rows, fp, indent=2)

    # Pretty-print the summary table to stdout.
    _log("\nSummary (median | IQR):")
    headers = [
        "scenario",
        "Average latency (ms)",
        "median p95 (ms)",
        "Success Rate (%)",
        "Failure rate (%)",
        "success-only average latency (ms)",
        "success-only median p95 latency (ms)",
    ]
    print("\t".join(headers))
    for row in summary_rows:
        print("\t".join(str(row[h]) for h in headers))


if __name__ == "__main__":
    if sys.platform.startswith("win"):
        # gevent + Windows console ^C handling is quirky; this helps.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
