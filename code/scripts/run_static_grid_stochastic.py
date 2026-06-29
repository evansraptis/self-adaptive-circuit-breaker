#!/usr/bin/env python3
"""Run an expanded static circuit-breaker sensitivity grid under stochastic load."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_slo_violation_batch_stochastic import (
    _apply_affinity_and_nice,
    _apply_breaker,
    _format_field,
    _log,
    _run_single_locust,
    _set_profile_module,
    _timestamp,
    DEFAULT_OUTPUT_LABEL,
    DEFAULT_PROFILE_MODULE,
)


Breaker = Tuple[int, int, int]


def expanded_static_grid() -> List[Breaker]:
    """Return the sparse reviewer-facing grid, deduplicated in stable order."""
    configs: List[Breaker] = []
    configs.extend((mc, 22, 1) for mc in [40, 60, 80, 100, 120, 160, 200])
    configs.extend((100, pending, 1) for pending in [8, 12, 18, 22, 28, 36, 48])
    configs.extend((100, 22, mrpc) for mrpc in [1, 2, 4, 8])
    configs.extend(
        [
            (60, 12, 1),
            (60, 36, 1),
            (160, 12, 1),
            (160, 36, 1),
            (200, 48, 1),
        ]
    )

    seen: set[Breaker] = set()
    out: List[Breaker] = []
    for cfg in configs:
        if cfg in seen:
            continue
        seen.add(cfg)
        out.append(cfg)
    return out


def _parse_breaker(spec: str) -> Breaker:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "breaker must be maxConnections,http1MaxPendingRequests,maxRequestsPerConnection"
        )
    try:
        return tuple(int(p) for p in parts)  # type: ignore[return-value]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("breaker values must be integers") from exc


def _parse_extra_grid(values: Optional[Sequence[str]]) -> List[Breaker]:
    if not values:
        return []
    return [_parse_breaker(value) for value in values]


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _finite(values: Iterable[float]) -> List[float]:
    return [float(v) for v in values if v is not None and math.isfinite(float(v))]


def _median(values: Iterable[float], default: float) -> float:
    finite = _finite(values)
    return float(median(finite)) if finite else default


def _config_name(cfg: Breaker) -> str:
    max_conns, http1_pending, max_req_per_conn = cfg
    return f"static_{max_conns}_{http1_pending}_{max_req_per_conn}"


def _build_grid(extra_configs: Optional[Sequence[str]]) -> List[Breaker]:
    configs = expanded_static_grid() + _parse_extra_grid(extra_configs)
    seen: set[Breaker] = set()
    out: List[Breaker] = []
    for cfg in configs:
        if cfg in seen:
            continue
        seen.add(cfg)
        out.append(cfg)
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run the expanded static grid under stochastic load.")
    ap.add_argument("--runs-per-setting", type=int, default=2)
    ap.add_argument("--run-time-minutes", type=float, default=10.0)
    ap.add_argument("--seed-base", type=int, default=_env_int("LOCUST_GRID_SEED_BASE", 43000))
    ap.add_argument("--host", type=str, default=None)
    ap.add_argument(
        "--profile-module",
        type=str,
        default=os.getenv("LOCUST_GRID_PROFILE_MODULE", DEFAULT_PROFILE_MODULE),
        help="Importable Locust profile module (default: %(default)s).",
    )
    ap.add_argument(
        "--output-label",
        type=str,
        default=os.getenv("LOCUST_GRID_OUTPUT_LABEL", DEFAULT_OUTPUT_LABEL),
        help="Label embedded in output filenames (default: %(default)s).",
    )
    ap.add_argument("--settle-seconds", type=float, default=30.0)
    ap.add_argument("--output-dir", type=Path, default=Path("logs"))
    ap.add_argument(
        "--no-manage-breaker",
        action="store_true",
        help="Do not apply DestinationRules; useful only for external orchestration.",
    )
    ap.add_argument(
        "--extra-config",
        action="append",
        default=None,
        help="Additional static config as maxConnections,http1MaxPendingRequests,maxRequestsPerConnection.",
    )
    ap.add_argument("--locust-cpuset", type=str, default=None)
    ap.add_argument("--locust-nice", type=int, default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    profile = _set_profile_module(args.profile_module)

    grid = _build_grid(args.extra_config)
    run_time_seconds = args.run_time_minutes * 60.0
    ts = _timestamp()
    output_label = args.output_label.strip() or DEFAULT_OUTPUT_LABEL
    raw_path = args.output_dir / f"static_grid_runs-{output_label}-{ts}.jsonl"
    summary_path = args.output_dir / f"static_grid_summary-{output_label}-{ts}.json"

    _log(
        "Starting static grid (stochastic): "
        f"{len(grid)} configs x {args.runs_per_setting} runs each; "
        f"{args.run_time_minutes} minutes per run; seed-base={args.seed_base}; "
        f"profile={profile.__name__}."
    )
    _log(f"Raw grid metrics -> {raw_path}")
    _log(f"Grid summary     -> {summary_path}")
    _apply_affinity_and_nice(args.locust_cpuset, args.locust_nice)

    rows: List[Dict[str, Any]] = []
    for setting_idx, cfg in enumerate(grid, start=1):
        max_conns, http1_pending, max_req_per_conn = cfg
        scenario = _config_name(cfg)
        _log(f"\n=== Grid config {setting_idx}/{len(grid)}: {scenario} ===")
        if not args.no_manage_breaker:
            _apply_breaker(cfg)

        if args.settle_seconds > 0:
            _log(f"Settling for {args.settle_seconds:.0f} seconds...")
            import time

            time.sleep(args.settle_seconds)

        for run_idx in range(1, args.runs_per_setting + 1):
            stochastic_seed = args.seed_base + run_idx - 1
            _log(
                f"[{scenario}] Run {run_idx}/{args.runs_per_setting} "
                f"with stochastic_seed={stochastic_seed}..."
            )
            metrics = _run_single_locust(run_time_seconds, args.host, stochastic_seed)
            record = {
                "timestamp": datetime.now(timezone.utc)
                .isoformat(timespec="seconds")
                .replace("+00:00", "Z"),
                "scenario": scenario,
                "setting_idx": setting_idx,
                "run_idx": run_idx,
                "stochastic_seed": stochastic_seed,
                "maxConnections": max_conns,
                "http1MaxPendingRequests": http1_pending,
                "maxRequestsPerConnection": max_req_per_conn,
                "controller_kind": "none",
                "controller_started": False,
                "profile_module": profile.__name__,
                "output_label": output_label,
                **metrics,
            }
            rows.append(record)
            with raw_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(record) + "\n")
            _log(
                f"[{scenario}] Run {run_idx} done: "
                f"p95={metrics['p95_latency_ms']:.1f}ms, "
                f"success={metrics['success_rate_pct']:.1f}%"
            )

    summary_rows: List[Dict[str, Any]] = []
    for cfg in grid:
        scenario = _config_name(cfg)
        cfg_rows = [r for r in rows if r["scenario"] == scenario]
        success_median = _median([r["success_rate_pct"] for r in cfg_rows], default=-math.inf)
        success_only_p95_median = _median(
            [r["success_only_p95_ms"] for r in cfg_rows],
            default=math.inf,
        )
        p95_median = _median([r["p95_latency_ms"] for r in cfg_rows], default=math.inf)
        summary_rows.append(
            {
                "scenario": scenario,
                "maxConnections": cfg[0],
                "http1MaxPendingRequests": cfg[1],
                "maxRequestsPerConnection": cfg[2],
                "stochastic seeds": ",".join(str(r["stochastic_seed"]) for r in cfg_rows),
                "Success Rate (%)": _format_field([r["success_rate_pct"] for r in cfg_rows]),
                "median success rate raw": success_median,
                "median p95 (ms)": _format_field([r["p95_latency_ms"] for r in cfg_rows]),
                "median p95 raw": p95_median,
                "success-only median p95 latency (ms)": _format_field(
                    [r["success_only_p95_ms"] for r in cfg_rows]
                ),
                "success-only median p95 raw": success_only_p95_median,
                "Average latency (ms)": _format_field([r["avg_latency_ms"] for r in cfg_rows]),
                "Failure rate (%)": _format_field([r["failure_rate_pct"] for r in cfg_rows]),
            }
        )

    summary_rows.sort(
        key=lambda row: (
            -float(row["median success rate raw"]),
            float(row["success-only median p95 raw"]),
            float(row["median p95 raw"]),
        )
    )
    for rank, row in enumerate(summary_rows, start=1):
        row["rank"] = rank

    with summary_path.open("w", encoding="utf-8") as fp:
        json.dump(summary_rows, fp, indent=2)

    _log("\nTop static grid settings:")
    headers = [
        "rank",
        "scenario",
        "Success Rate (%)",
        "success-only median p95 latency (ms)",
        "median p95 (ms)",
    ]
    print("\t".join(headers))
    for row in summary_rows[:10]:
        print("\t".join(str(row[h]) for h in headers))


if __name__ == "__main__":
    main()
