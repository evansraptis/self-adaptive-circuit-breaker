#!/usr/bin/env python3
"""
Automate repeated runs of the stochastic SLO-violation Locust profile.

This mirrors the deterministic batch runners, but uses
locustfile_slo_violation_stochastic.py and assigns a reproducible stochastic
seed per repetition. By default, the same seed is reused for the same run index
across all scenarios, enabling paired comparisons under identical random load
traces.

Resource isolation:
- Use --locust-cpuset (e.g. "4,5" or "2-3,6") to pin Locust to specific CPU
  cores so it does not contend with k8s/agent/OS workloads.
- Use --locust-nice to lower its scheduler priority if desired.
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
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gevent
import numpy as np
from locust.env import Environment
from locust.log import setup_logging

# Ensure repository root (where the locustfile lives) is importable.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
    use_heuristic: bool = False
    reward_weights: Optional[Tuple[float, float]] = None  # success, latency
    metadata: Dict[str, Any] = field(default_factory=dict)


DEFAULT_INITIAL_BREAKER: Tuple[int, int, int] = (100, 22, 1)
DEFAULT_PROFILE_MODULE = "locustfile_slo_violation_stochastic"
DEFAULT_OUTPUT_LABEL = "stochastic"
slo_profile: Any = None


def build_scenarios(initial_breaker: Tuple[int, int, int] = DEFAULT_INITIAL_BREAKER) -> Sequence[Scenario]:
    """Build stochastic evaluation scenarios using the requested common baseline."""
    max_conns, http1_pending, max_req_per_conn = initial_breaker
    static_name = f"static_{max_conns}_{http1_pending}_{max_req_per_conn}_no_agent"
    return (
        Scenario("no_breaker_no_agent", breaker=None, use_agent=False),
        Scenario(static_name, breaker=initial_breaker, use_agent=False),
        Scenario("heuristic_slo_rule", breaker=initial_breaker, use_agent=False, use_heuristic=True),
        Scenario("agent_w0.2_0.8", breaker=initial_breaker, use_agent=True, reward_weights=(0.2, 0.8)),
        Scenario("agent_w0.4_0.6", breaker=initial_breaker, use_agent=True, reward_weights=(0.4, 0.6)),
        Scenario("agent_w0.5_0.5", breaker=initial_breaker, use_agent=True, reward_weights=(0.5, 0.5)),
        Scenario("agent_w0.6_0.4", breaker=initial_breaker, use_agent=True, reward_weights=(0.6, 0.4)),
        Scenario("agent_w0.8_0.2", breaker=initial_breaker, use_agent=True, reward_weights=(0.8, 0.2)),
    )


# -----------------------------
# Helpers
# -----------------------------
def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _set_profile_module(module_name: str):
    """Switch the Locust profile module used by _run_single_locust."""
    global slo_profile
    slo_profile = importlib.import_module(module_name)
    return slo_profile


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


def _start_controller(command: str, env_overrides: Optional[Dict[str, str]] = None) -> subprocess.Popen:
    env = os.environ.copy()
    env.update(env_overrides or {})
    if env_overrides:
        formatted = ", ".join(f"{k}={v}" for k, v in sorted(env_overrides.items()))
        _log(f"Starting controller: {command} ({formatted})")
    else:
        _log(f"Starting controller: {command}")
    return subprocess.Popen(command, shell=True, env=env, start_new_session=True)


def _start_agent(agent_cmd: str, reward_weights: Tuple[float, float]) -> subprocess.Popen:
    w_success, w_latency = reward_weights
    return _start_controller(
        agent_cmd,
        {
            "REWARD_W_SUCCESS": str(w_success),
            "REWARD_W_LATENCY": str(w_latency),
        },
    )


def _stop_controller(proc: subprocess.Popen, timeout: float = 45.0) -> None:
    if proc.poll() is not None:
        return
    _log("Stopping controller process...")
    try:
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _log("Agent did not stop after SIGINT; killing process group.")
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5.0)
    except ProcessLookupError:
        return


def _run_single_locust(run_time_seconds: float, host: Optional[str], stochastic_seed: int) -> Dict[str, float]:
    """Run one headless locust session and return aggregated metrics."""
    profile = slo_profile if slo_profile is not None else _set_profile_module(DEFAULT_PROFILE_MODULE)
    # Update the imported profile module before instantiating the shape so each
    # run receives an explicit, reproducible stochastic trace.
    profile.STOCHASTIC_SEED = stochastic_seed
    profile.random.seed(stochastic_seed)
    os.environ["LOCUST_STOCHASTIC_SEED"] = str(stochastic_seed)

    env = Environment(
        user_classes=[profile.ProductPageUser],
        shape_class=profile.StochasticSLOViolationShape(),
        host=host or profile.DEFAULT_HOST,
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

    success_only_avg = float(np.mean(success_times)) if success_times else math.nan
    success_only_p95 = float(np.percentile(success_times, 95)) if success_times else math.nan

    return {
        "avg_latency_ms": avg_latency,
        "p95_latency_ms": p95_latency,
        "success_rate_pct": 100.0 * (1.0 - fail_ratio),
        "failure_rate_pct": 100.0 * fail_ratio,
        "success_only_avg_ms": success_only_avg,
        "success_only_p95_ms": success_only_p95,
    }


def _parse_breaker(spec: str) -> Tuple[int, int, int]:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "breaker must be maxConnections,http1MaxPendingRequests,maxRequestsPerConnection"
        )
    try:
        max_conns, http1_pending, max_req_per_conn = (int(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("breaker values must be integers") from exc
    return max_conns, http1_pending, max_req_per_conn


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


# -----------------------------
# Main driver
# -----------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run stochastic Locust SLO violation scenarios repeatedly.")
    ap.add_argument("--runs-per-scenario", type=int, default=5, help="Number of repetitions per scenario.")
    ap.add_argument(
        "--run-time-minutes",
        type=float,
        default=15.0,
        help="Duration (in minutes) for each locust run; default 15 minutes.",
    )
    ap.add_argument(
        "--seed-base",
        type=int,
        default=_env_int("LOCUST_BATCH_SEED_BASE", 42000),
        help="Base stochastic seed. Run i uses seed-base + i - 1 for every scenario.",
    )
    ap.add_argument("--host", type=str, default=None, help="Override host for locust (default: use locustfile default).")
    ap.add_argument(
        "--profile-module",
        type=str,
        default=os.getenv("LOCUST_BATCH_PROFILE_MODULE", DEFAULT_PROFILE_MODULE),
        help="Importable Locust profile module (default: %(default)s).",
    )
    ap.add_argument(
        "--output-label",
        type=str,
        default=os.getenv("LOCUST_BATCH_OUTPUT_LABEL", DEFAULT_OUTPUT_LABEL),
        help="Label embedded in output filenames (default: %(default)s).",
    )
    ap.add_argument(
        "--agent-command",
        type=str,
        default=None,
        help="Command to start the agent for agent scenarios. It will run once per scenario with REWARD_W_SUCCESS/REWARD_W_LATENCY set.",
    )
    ap.add_argument(
        "--heuristic-command",
        type=str,
        default="python3 scripts/run_heuristic_policy.py --settle-seconds 30",
        help="Command to start the heuristic controller for heuristic_slo_rule.",
    )
    ap.add_argument(
        "--initial-breaker",
        type=_parse_breaker,
        default=DEFAULT_INITIAL_BREAKER,
        help=(
            "Initial breaker settings as maxConnections,http1MaxPendingRequests,"
            "maxRequestsPerConnection (default: 100,22,1)."
        ),
    )
    ap.add_argument(
        "--allow-agentless-agent-scenarios",
        action="store_true",
        help="Keep the old behavior and run agent_* scenarios without starting a controller when --agent-command is omitted.",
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
    profile = _set_profile_module(args.profile_module)
    scenarios = build_scenarios(args.initial_breaker)
    if not args.agent_command and any(s.use_agent for s in scenarios) and not args.allow_agentless_agent_scenarios:
        raise SystemExit(
            "This batch includes agent_* scenarios, but --agent-command was not provided. "
            "Pass something like: --agent-command "
            "'python3 run_dqn_policy.py --model-path models/dqn_istio.zip --settle-seconds 30 --deterministic' "
            "or use --allow-agentless-agent-scenarios to intentionally run without the controller."
        )
    if not args.heuristic_command and any(s.use_heuristic for s in scenarios):
        raise SystemExit("This batch includes heuristic_slo_rule, but --heuristic-command is empty.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_time_seconds = args.run_time_minutes * 60.0

    ts = _timestamp()
    output_label = args.output_label.strip() or DEFAULT_OUTPUT_LABEL
    raw_path = args.output_dir / f"slo_violation_runs-{output_label}-{ts}.jsonl"
    summary_path = args.output_dir / f"slo_violation_summary-{output_label}-{ts}.json"

    all_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    _log(
        "Starting batch (stochastic): "
        f"{len(scenarios)} scenarios × {args.runs_per_scenario} runs each; "
        f"{args.run_time_minutes} minutes per run; seed-base={args.seed_base}; "
        f"initial-breaker={args.initial_breaker}; profile={profile.__name__}."
    )
    _log(f"Raw run metrics -> {raw_path}")
    _log(f"Summary table   -> {summary_path}")
    _apply_affinity_and_nice(args.locust_cpuset, args.locust_nice)

    for scenario in scenarios:
        _log(f"\n=== Scenario: {scenario.name} ===")
        controller_proc: Optional[subprocess.Popen] = None
        controller_kind = (
            "dqn"
            if scenario.use_agent
            else "heuristic"
            if scenario.use_heuristic
            else "none"
        )

        try:
            if not args.no_manage_breaker:
                if scenario.breaker is None:
                    _delete_destinationrule()
                else:
                    _apply_breaker(scenario.breaker)

            if scenario.use_agent and args.agent_command:
                if scenario.reward_weights is None:
                    raise ValueError("Agent scenario missing reward_weights.")
                controller_proc = _start_agent(args.agent_command, scenario.reward_weights)
            elif scenario.use_agent and not args.agent_command:
                _log("Agent command not provided; running scenario without starting an agent.")
            elif scenario.use_heuristic and args.heuristic_command:
                controller_proc = _start_controller(args.heuristic_command)

            if args.settle_seconds > 0:
                _log(f"Settling for {args.settle_seconds:.0f} seconds...")
                time.sleep(args.settle_seconds)

            for run_idx in range(1, args.runs_per_scenario + 1):
                stochastic_seed = args.seed_base + run_idx - 1
                _log(
                    f"[{scenario.name}] Run {run_idx}/{args.runs_per_scenario} "
                    f"starting with stochastic_seed={stochastic_seed}..."
                )
                run_metrics = _run_single_locust(run_time_seconds, args.host, stochastic_seed)
                run_record = {
                    "timestamp": _timestamp(),
                    "scenario": scenario.name,
                    "run_idx": run_idx,
                    "stochastic_seed": stochastic_seed,
                    "agent_expected": scenario.use_agent,
                    "agent_started": scenario.use_agent and controller_proc is not None,
                    "controller_kind": controller_kind,
                    "controller_started": controller_proc is not None,
                    "initial_breaker": scenario.breaker,
                    "profile_module": profile.__name__,
                    "output_label": output_label,
                    **run_metrics,
                    **(scenario.metadata or {}),
                }
                all_rows.append(run_record)
                with raw_path.open("a", encoding="utf-8") as fp:
                    fp.write(json.dumps(run_record) + "\n")
                _log(
                    f"[{scenario.name}] Run {run_idx} done: "
                    f"avg={run_metrics['avg_latency_ms']:.1f}ms, "
                    f"p95={run_metrics['p95_latency_ms']:.1f}ms, "
                    f"success={run_metrics['success_rate_pct']:.1f}%"
                )
        finally:
            if controller_proc is not None:
                _stop_controller(controller_proc)

    # Build summary table (median and IQR across runs).
    for scenario in scenarios:
        rows = [r for r in all_rows if r["scenario"] == scenario.name]
        seeds = ",".join(str(r["stochastic_seed"]) for r in rows)
        summary_rows.append(
            {
                "scenario": scenario.name,
                "controller": (
                    "dqn"
                    if scenario.use_agent
                    else "heuristic"
                    if scenario.use_heuristic
                    else "none"
                ),
                "stochastic seeds": seeds,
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
        "controller",
        "stochastic seeds",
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
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
