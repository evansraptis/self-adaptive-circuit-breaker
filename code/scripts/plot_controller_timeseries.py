#!/usr/bin/env python3
"""Plot controller time series from RL or heuristic JSONL logs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.calculate_reward import SLO_P95_MS, SLO_SUCCESS
from train_dqn import ACTION_CONFIGS

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - optional dependency
    plt = None


@dataclass
class Record:
    step: int
    event: str
    timestamp: str
    state: Dict[str, Any]
    raw_metrics: Dict[str, Any]
    action: float
    action_label: str
    reward: float
    reason: str
    timing_total: float


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Plot controller dynamics from env JSONL logs.")
    ap.add_argument("--log-file", type=Path, default=None)
    ap.add_argument("--log-dir", type=Path, default=Path("logs"))
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--csv-output", type=Path, default=None)
    ap.add_argument("--smooth-window", type=int, default=1)
    ap.add_argument("--max-records", type=int, default=None)
    ap.add_argument("--title", default="Controller dynamics under stochastic load")
    ap.add_argument("--csv-only", action="store_true", help="Write CSV and skip PNG generation.")
    ap.add_argument("--show", action="store_true")
    return ap.parse_args()


def find_latest_log(log_dir: Path) -> Path:
    candidates = list(log_dir.glob("rl_env-*.jsonl")) + list(log_dir.glob("heuristic_env-*.jsonl"))
    if not candidates:
        raise FileNotFoundError(f"No rl_env-*.jsonl or heuristic_env-*.jsonl logs found in {log_dir}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _to_float(value: Any, default: float = math.nan) -> float:
    if value is None:
        return default
    try:
        value_f = float(value)
    except (TypeError, ValueError):
        return default
    return value_f if math.isfinite(value_f) else default


def _action_label(action: float, entry: Dict[str, Any]) -> str:
    if entry.get("action_label"):
        return str(entry["action_label"])
    if not math.isfinite(action):
        return ""
    idx = int(action)
    if 0 <= idx < len(ACTION_CONFIGS):
        return ACTION_CONFIGS[idx][0]
    return f"action_{idx}"


def _raw_metric(raw: Dict[str, Any], state: Dict[str, Any], key: str) -> float:
    if key in raw:
        return _to_float(raw.get(key))
    if key == "success_percent":
        success_slack = _to_float(state.get("success_slack"))
        return SLO_SUCCESS * (1.0 + success_slack) if math.isfinite(success_slack) else math.nan
    if key == "success_p95_latency":
        latency_slack = _to_float(state.get("latency_slack"))
        return SLO_P95_MS * (1.0 - latency_slack) if math.isfinite(latency_slack) else math.nan
    if key == "rps":
        return _to_float(state.get("rps"))
    if key == "cpu_utilization":
        return _to_float(state.get("cpu_utilization"))
    return math.nan


def load_records(path: Path, max_records: Optional[int]) -> List[Record]:
    records: List[Record] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            if max_records is not None and len(records) >= max_records:
                break
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("event") not in {"reset", "step"}:
                continue
            state = entry.get("state") or {}
            raw_metrics = entry.get("raw_metrics") or {}
            action = _to_float(entry.get("effective_action", entry.get("requested_action")))
            timing = entry.get("timing_seconds") or {}
            records.append(
                Record(
                    step=len(records),
                    event=str(entry.get("event")),
                    timestamp=str(entry.get("ts", "")),
                    state=state,
                    raw_metrics=raw_metrics,
                    action=action,
                    action_label=_action_label(action, entry),
                    reward=_to_float(entry.get("reward")),
                    reason=str(entry.get("reason", entry.get("freeze_reason", "")) or ""),
                    timing_total=_to_float(timing.get("total")),
                )
            )
    if not records:
        raise ValueError(f"No reset/step records found in {path}")
    return records


def moving_average(values: Iterable[float], window: int) -> List[float]:
    if window <= 1:
        return [float(v) for v in values]
    out: List[float] = []
    q: deque[float] = deque(maxlen=window)
    total = 0.0
    for value in values:
        if not math.isfinite(value):
            out.append(math.nan)
            continue
        if len(q) == window:
            total -= q[0]
        q.append(value)
        total += value
        out.append(total / len(q))
    return out


def time_axis_minutes(records: List[Record]) -> Tuple[List[float], str]:
    """Return elapsed minutes when ISO timestamps are available, else samples."""
    try:
        timestamps = [datetime.fromisoformat(rec.timestamp.replace("Z", "+00:00")) for rec in records]
    except ValueError:
        return [float(rec.step) for rec in records], "Controller sample"

    start = timestamps[0]
    return [max(0.0, (timestamp - start).total_seconds() / 60.0) for timestamp in timestamps], "Time (min)"


def _series(records: List[Record], key: str, smooth_window: int) -> List[float]:
    values: List[float] = []
    for rec in records:
        state = rec.state
        raw = rec.raw_metrics
        if key == "success_rate_pct":
            value = 100.0 * _raw_metric(raw, state, "success_percent")
        elif key == "success_p95_latency":
            value = _raw_metric(raw, state, "success_p95_latency")
        elif key == "rps":
            value = _raw_metric(raw, state, "rps")
        elif key == "cpu_utilization":
            value = _raw_metric(raw, state, "cpu_utilization")
        elif key == "action":
            value = rec.action
        elif key == "reward":
            value = rec.reward
        elif key == "timing_total":
            value = rec.timing_total
        else:
            value = _to_float(state.get(key))
        values.append(value)
    if key in {"action"}:
        return values
    return moving_average(values, smooth_window)


def write_csv(path: Path, records: List[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "step",
        "event",
        "timestamp",
        "rps",
        "success_rate_pct",
        "success_p95_latency_ms",
        "success_slack",
        "latency_slack",
        "error_share",
        "overflow_share",
        "cpu_utilization",
        "maxConnections",
        "http1MaxPendingRequests",
        "maxRequestsPerConnection",
        "action",
        "action_label",
        "reason",
        "reward",
        "timing_total_seconds",
    ]
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for rec in records:
            state = rec.state
            raw = rec.raw_metrics
            writer.writerow(
                {
                    "step": rec.step,
                    "event": rec.event,
                    "timestamp": rec.timestamp,
                    "rps": _raw_metric(raw, state, "rps"),
                    "success_rate_pct": 100.0 * _raw_metric(raw, state, "success_percent"),
                    "success_p95_latency_ms": _raw_metric(raw, state, "success_p95_latency"),
                    "success_slack": _to_float(state.get("success_slack")),
                    "latency_slack": _to_float(state.get("latency_slack")),
                    "error_share": _to_float(state.get("error_share")),
                    "overflow_share": _to_float(state.get("overflow_share")),
                    "cpu_utilization": _raw_metric(raw, state, "cpu_utilization"),
                    "maxConnections": _to_float(state.get("maxConnections")),
                    "http1MaxPendingRequests": _to_float(state.get("http1MaxPendingRequests")),
                    "maxRequestsPerConnection": _to_float(state.get("maxRequestsPerConnection")),
                    "action": rec.action,
                    "action_label": rec.action_label,
                    "reason": rec.reason,
                    "reward": rec.reward,
                    "timing_total_seconds": rec.timing_total,
                }
            )


def _require_matplotlib():
    if plt is None:
        raise RuntimeError("matplotlib is required. Install dependencies with: python -m pip install -r requirements.txt")
    return plt


def plot_records(records: List[Record], output: Path, smooth_window: int, title: str, show: bool) -> None:
    mpl = _require_matplotlib()
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "figure.dpi": 120,
        }
    )
    xs, x_label = time_axis_minutes(records)
    fig, axes = mpl.subplots(7, 1, figsize=(11, 13), sharex=True)

    axes[0].plot(xs, _series(records, "rps", smooth_window), color="tab:blue", label="RPS")
    axes[0].set_ylabel("RPS")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(xs, _series(records, "success_rate_pct", smooth_window), color="tab:green", label="Success rate")
    axes[1].axhline(100.0 * SLO_SUCCESS, color="black", linewidth=0.9, linestyle="--", label="SLO")
    axes[1].set_ylabel("Success (%)")
    axes[1].legend(loc="lower right")
    axes[1].grid(True, alpha=0.25)

    axes[2].plot(xs, _series(records, "success_p95_latency", smooth_window), color="tab:red", label="Success p95")
    axes[2].axhline(SLO_P95_MS, color="black", linewidth=0.9, linestyle="--", label="SLO")
    axes[2].set_ylabel("p95 ms")
    axes[2].legend(loc="upper right")
    axes[2].grid(True, alpha=0.25)

    axes[3].plot(xs, _series(records, "error_share", smooth_window), color="tab:orange", label="Error share")
    axes[3].plot(xs, _series(records, "overflow_share", smooth_window), color="tab:purple", label="Overflow share")
    axes[3].set_ylabel("Share")
    axes[3].legend(loc="upper right")
    axes[3].grid(True, alpha=0.25)

    axes[4].plot(xs, _series(records, "cpu_utilization", smooth_window), color="tab:brown", label="CPU")
    axes[4].axhline(0.8, color="black", linewidth=0.9, linestyle="--", label="High CPU")
    axes[4].set_ylabel("CPU")
    axes[4].legend(loc="upper right")
    axes[4].grid(True, alpha=0.25)

    axes[5].plot(xs, _series(records, "maxConnections", smooth_window), color="tab:blue", label="maxConnections")
    axes[5].plot(
        xs,
        _series(records, "http1MaxPendingRequests", smooth_window),
        color="tab:cyan",
        label="http1MaxPendingRequests",
    )
    axes[5].set_ylabel("Connection/pending")
    axes5b = axes[5].twinx()
    axes5b.plot(
        xs,
        _series(records, "maxRequestsPerConnection", smooth_window),
        color="tab:pink",
        label="maxRequestsPerConnection",
    )
    axes5b.set_ylabel("Req/conn")
    lines, labels = axes[5].get_legend_handles_labels()
    lines2, labels2 = axes5b.get_legend_handles_labels()
    axes[5].legend(lines + lines2, labels + labels2, loc="upper right")
    axes[5].grid(True, alpha=0.25)

    axes[6].plot(xs, _series(records, "reward", smooth_window), color="tab:green", label="Reward")
    axes[6].set_ylabel("Reward")
    axes6b = axes[6].twinx()
    axes6b.step(xs, _series(records, "action", 1), where="post", color="tab:gray", label="Action", alpha=0.75)
    axes6b.set_ylabel("Action")
    lines, labels = axes[6].get_legend_handles_labels()
    lines2, labels2 = axes6b.get_legend_handles_labels()
    axes[6].legend(lines + lines2, labels + labels2, loc="upper right")
    axes[6].grid(True, alpha=0.25)
    axes[6].set_xlabel(x_label)

    fig.suptitle(title)
    fig.tight_layout()
    if show:
        mpl.show()
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=300)
        print(f"Wrote {output}")


def main() -> None:
    args = parse_args()
    log_path = args.log_file or find_latest_log(args.log_dir)
    output = args.output or log_path.with_name(f"{log_path.stem}_timeseries.png")
    csv_output = args.csv_output or log_path.with_name(f"{log_path.stem}_timeseries.csv")
    records = load_records(log_path, args.max_records)
    write_csv(csv_output, records)
    print(f"Wrote {csv_output}")
    if args.csv_only:
        return
    plot_records(records, output, max(1, args.smooth_window), args.title, args.show)


if __name__ == "__main__":
    main()
