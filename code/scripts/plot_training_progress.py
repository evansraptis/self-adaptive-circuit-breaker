#!/usr/bin/env python3
"""
Visualise how key training signals evolved during the latest run.

The script parses the newest JSONL log emitted by the Istio RL environment and
produces two line charts:
  * Positive indicators that should climb during training (e.g. success slack).
  * Negative indicators that ideally shrink (e.g. error share, overflow rate).

Usage examples:
  python scripts/plot_training_progress.py            # save plot next to log
  python scripts/plot_training_progress.py --show     # open interactive window
  python scripts/plot_training_progress.py --log-file logs/rl_env-20251015T092557Z.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from statistics import median, pstdev
from typing import Dict, Iterable, List, Tuple

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - optional dependency
    plt = None


# Metrics grouped by the direction we expect them to move during healthy training.
POSITIVE_INDICATORS: Tuple[Tuple[str, str], ...] = (
    ("success_slack", "Success Slack"),
    ("latency_slack", "Latency Slack"),
    ("reward", "Reward"),
)

NEGATIVE_INDICATORS: Tuple[Tuple[str, str], ...] = (
    ("error_share", "Error Share"),
    ("overflow_share", "Overflow Share"),
    ("cpu_utilization", "CPU Utilisation"),
)

STATE_KEYS: Tuple[str, ...] = tuple(
    sorted(
        {
            key
            for group in (POSITIVE_INDICATORS, NEGATIVE_INDICATORS)
            for key, _ in group
            if key != "reward"
        }
    )
)

SUMMARY_SPEC: Dict[str, Dict[str, object]] = {
    "success_slack": {"label": "Success Slack", "comparator": ">=", "threshold": 0.0},
    "latency_slack": {"label": "Latency Slack", "comparator": ">=", "threshold": 0.0},
    "reward": {"label": "Reward", "comparator": ">=", "threshold": 0.0},
    "error_share": {"label": "Error Share", "comparator": "<=", "threshold": 0.01},
    "overflow_share": {"label": "Overflow Share", "comparator": "<=", "threshold": 0.01},
    "cpu_utilization": {"label": "CPU Utilisation", "comparator": "<=", "threshold": 0.8},
}


@dataclass
class Record:
    """Single observation extracted from the log stream."""

    step: int
    episode: int
    episode_step: int
    kind: str  # "reset" or "step"
    timestamp: str
    metrics: Dict[str, float]


@dataclass
class SummaryRow:
    key: str
    label: str
    count: int
    mean: float
    median: float
    std: float
    min: float
    max: float
    comparator: str | None
    threshold: float | None
    compliance: float | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log-file",
        type=Path,
        help="Path to a specific JSONL log. If omitted, the newest file in --log-dir is used.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("logs"),
        help="Directory containing rl_env-*.jsonl logs (default: %(default)s).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Where to store the generated figure (PNG). Defaults to <log-stem>_metrics.png next to the log.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open an interactive window instead of saving to disk.",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=1,
        help="Apply a simple moving average with the given window size (in steps).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Truncate the plot to the first N steps (after resets) to focus on early behaviour.",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        help="Write aggregate metric summaries to the specified CSV file.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        help="Write aggregate metric summaries to the specified JSON file.",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Skip printing the textual summary of aggregate metrics.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Skip plot generation (useful when matplotlib is unavailable).",
    )
    return parser.parse_args()


def find_latest_log(log_dir: Path) -> Path:
    candidates = sorted(log_dir.glob("rl_env-*.jsonl"))
    if not candidates:
        raise FileNotFoundError(f"No rl_env-*.jsonl files found in {log_dir!s}")
    # Most recent by modification time so interrupted runs are handled correctly.
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_records(log_path: Path) -> List[Record]:
    records: List[Record] = []
    episode_idx = -1
    episode_step = -1
    step_idx = -1

    with log_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                # Skip corrupt lines but keep the rest of the series.
                continue

            event = entry.get("event")
            if event not in {"reset", "step"}:
                continue

            state = entry.get("state") or {}
            metrics = {key: _to_float(state.get(key)) for key in STATE_KEYS}
            if event == "step":
                metrics["reward"] = _to_float(entry.get("reward"))
            else:
                metrics["reward"] = math.nan

            timestamp = str(entry.get("ts", ""))

            if event == "reset":
                episode_idx += 1
                episode_step = 0
            else:  # step
                episode_step += 1

            step_idx += 1

            records.append(
                Record(
                    step=step_idx,
                    episode=episode_idx,
                    episode_step=episode_step,
                    kind=event,
                    timestamp=timestamp,
                    metrics=metrics,
                )
            )

    return records


def _to_float(value: object) -> float:
    if value is None:
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def moving_average(series: Iterable[float], window: int) -> List[float]:
    if window <= 1:
        return [float(x) for x in series]

    averaged: List[float] = []
    acc = 0.0
    q: deque[float] = deque(maxlen=window)

    for value in series:
        if math.isnan(value):
            averaged.append(math.nan)
            continue
        if len(q) == window:
            acc -= q[0]
        q.append(value)
        acc += value
        averaged.append(acc / len(q))
    return averaged


def compute_series(
    records: List[Record], window: int, max_steps: int | None
) -> Tuple[List[int], Dict[str, List[float]], List[Record]]:
    if max_steps is not None:
        filtered = [r for r in records if r.step <= max_steps]
    else:
        filtered = list(records)

    if not filtered:
        raise ValueError("No records to plot after applying filters.")

    xs = [r.step for r in filtered]
    series: Dict[str, List[float]] = {}
    for key in {k for k, _ in POSITIVE_INDICATORS + NEGATIVE_INDICATORS}:
        values = [r.metrics.get(key, math.nan) for r in filtered]
        series[key] = moving_average(values, window)
    return xs, series, filtered


def build_summary(records: List[Record]) -> List[SummaryRow]:
    step_records = [r for r in records if r.kind == "step"]
    rows: List[SummaryRow] = []
    for key, config in SUMMARY_SPEC.items():
        label = str(config.get("label", key))
        values = [
            r.metrics.get(key, math.nan)
            for r in step_records
            if not math.isnan(r.metrics.get(key, math.nan))
        ]
        if not values:
            continue
        count = len(values)
        mean_val = float(sum(values) / count)
        median_val = float(median(values))
        std_val = float(pstdev(values)) if count > 1 else 0.0
        min_val = float(min(values))
        max_val = float(max(values))

        comparator = config.get("comparator")
        threshold = config.get("threshold")
        compliance: float | None = None
        if comparator in {">=", "<="} and isinstance(threshold, (int, float)):
            compliance = _compliance_ratio(values, comparator, float(threshold))

        rows.append(
            SummaryRow(
                key=key,
                label=label,
                count=count,
                mean=mean_val,
                median=median_val,
                std=std_val,
                min=min_val,
                max=max_val,
                comparator=str(comparator) if comparator in {">=", "<="} else None,
                threshold=float(threshold) if isinstance(threshold, (int, float)) else None,
                compliance=compliance,
            )
        )
    return rows


def _compliance_ratio(values: List[float], comparator: str, threshold: float) -> float:
    if comparator == ">=":
        hits = sum(1 for v in values if v >= threshold)
    elif comparator == "<=":
        hits = sum(1 for v in values if v <= threshold)
    else:
        hits = 0
    return hits / len(values) if values else float("nan")


def annotate_episode_boundaries(ax: plt.Axes, records: List[Record]) -> None:
    seen_first = False
    for record in records:
        if record.kind == "reset":
            if not seen_first:
                seen_first = True
                continue
            ax.axvline(
                record.step,
                color="grey",
                linestyle="--",
                linewidth=0.8,
                alpha=0.3,
            )


def plot_series(xs: List[int], records: List[Record], series: Dict[str, List[float]], output: Path | None, show: bool, log_path: Path) -> None:
    if plt is None:
        raise SystemExit(
            "matplotlib is required to render plots. Install it via 'pip install matplotlib' or rerun with --summary-only."
        )
    fig, (ax_pos, ax_neg) = plt.subplots(
        nrows=2,
        ncols=1,
        sharex=True,
        figsize=(11, 7),
        constrained_layout=True,
    )

    for key, label in POSITIVE_INDICATORS:
        ax_pos.plot(xs, series[key], label=label, linewidth=1.8)
    ax_pos.axhline(0.0, color="black", linewidth=0.8, linestyle=":", alpha=0.6)
    ax_pos.set_ylabel("Positive Indicators")
    ax_pos.legend(loc="best")
    ax_pos.grid(alpha=0.2)
    annotate_episode_boundaries(ax_pos, records)

    for key, label in NEGATIVE_INDICATORS:
        ax_neg.plot(xs, series[key], label=label, linewidth=1.8)
    ax_neg.set_xlabel("Environment Step (resets included)")
    ax_neg.set_ylabel("Negative Indicators")
    ax_neg.legend(loc="best")
    ax_neg.grid(alpha=0.2)
    annotate_episode_boundaries(ax_neg, records)

    title = f"Training Signals for {log_path.name}"
    fig.suptitle(title, fontsize=14)

    if show:
        plt.show()
        return

    assert output is not None  # guarded by caller
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    print(f"Saved plot to {output}")


def print_summary(rows: List[SummaryRow], records: List[Record], log_path: Path, max_steps: int | None) -> None:
    if not rows:
        return

    analysed_steps = sum(1 for r in records if r.kind == "step")
    analysed_resets = sum(1 for r in records if r.kind == "reset")
    header = f"Aggregate metrics for {log_path.name}"
    if max_steps is not None:
        header += f" (first {max_steps} steps)"
    print(header)
    print(f"Analysed {analysed_steps} step events across {analysed_resets} resets.")

    columns = ("Metric", "Count", "Mean", "Median", "Std", "Min", "Max", "Compliance")

    def format_metric(row: SummaryRow, attr: str) -> str:
        value = getattr(row, attr)
        if attr == "count":
            return str(value)
        return f"{value:.3f}"

    table: List[Tuple[str, ...]] = []
    for row in rows:
        compliance_str = "-"
        if row.compliance is not None and row.threshold is not None and row.comparator:
            compliance_str = f"{row.compliance * 100:5.1f}% {row.comparator} {row.threshold:.3f}"
        table.append(
            (
                row.label,
                format_metric(row, "count"),
                format_metric(row, "mean"),
                format_metric(row, "median"),
                format_metric(row, "std"),
                format_metric(row, "min"),
                format_metric(row, "max"),
                compliance_str,
            )
        )

    col_widths = [len(col) for col in columns]
    for row in table:
        col_widths = [max(width, len(cell)) for width, cell in zip(col_widths, row)]

    def print_row(cells: Tuple[str, ...]) -> None:
        line = "  ".join(cell.ljust(width) for cell, width in zip(cells, col_widths))
        print(line)

    print_row(columns)
    print_row(tuple("-" * width for width in col_widths))
    for row in table:
        print_row(row)
    print()


def write_summary_csv(rows: List[SummaryRow], destination: Path) -> None:
    if not rows:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "metric",
        "label",
        "count",
        "mean",
        "median",
        "std",
        "min",
        "max",
        "comparator",
        "threshold",
        "compliance_ratio",
    ]
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "metric": row.key,
                    "label": row.label,
                    "count": row.count,
                    "mean": row.mean,
                    "median": row.median,
                    "std": row.std,
                    "min": row.min,
                    "max": row.max,
                    "comparator": row.comparator or "",
                    "threshold": row.threshold if row.threshold is not None else "",
                    "compliance_ratio": row.compliance if row.compliance is not None else "",
                }
            )
    print(f"Wrote summary CSV to {destination}")


def write_summary_json(rows: List[SummaryRow], destination: Path) -> None:
    if not rows:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "metric": row.key,
            "label": row.label,
            "count": row.count,
            "mean": row.mean,
            "median": row.median,
            "std": row.std,
            "min": row.min,
            "max": row.max,
            "comparator": row.comparator,
            "threshold": row.threshold,
            "compliance_ratio": row.compliance,
        }
        for row in rows
    ]
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Wrote summary JSON to {destination}")


def main() -> None:
    args = parse_args()

    log_path = args.log_file or find_latest_log(args.log_dir)
    records = load_records(log_path)
    if not records:
        raise SystemExit(f"No usable records found in {log_path}")

    xs, series, filtered_records = compute_series(records, args.smooth_window, args.max_steps)

    summary_rows = build_summary(filtered_records)
    if summary_rows and not args.no_summary:
        print_summary(summary_rows, filtered_records, log_path, args.max_steps)

    if args.summary_csv:
        write_summary_csv(summary_rows, args.summary_csv)
    if args.summary_json:
        write_summary_json(summary_rows, args.summary_json)

    if args.summary_only:
        if plt is None:
            print("matplotlib not available; skipped plot generation (--summary-only).")
        else:
            print("Skipped plot generation (--summary-only).")
        return

    if args.show:
        output = None
    else:
        output = args.output or log_path.with_name(f"{log_path.stem}_metrics.png")

    plot_series(xs, filtered_records, series, output, args.show, log_path)


if __name__ == "__main__":
    main()
