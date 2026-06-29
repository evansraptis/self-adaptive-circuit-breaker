#!/usr/bin/env python3
"""Capture software, model, and cluster metadata for experiment reporting."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.get_current_state import PROMETHEUS_URL
from scripts import stochastic_profile_config as stochastic_profile


PACKAGE_NAMES = [
    "locust",
    "stable-baselines3",
    "gymnasium",
    "torch",
    "tensorboard",
    "matplotlib",
    "requests",
]


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Capture experiment metadata for reproducibility.")
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (default: logs/experiment_metadata-<ts>.json).",
    )
    ap.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/dqn_istio.zip"),
        help="Model checkpoint to hash if present.",
    )
    ap.add_argument(
        "--skip-cluster",
        action="store_true",
        help="Skip kubectl/istioctl/docker commands; useful for local JSON validation.",
    )
    return ap.parse_args()


def _run_command(name: str, args: List[str], timeout: float = 20.0) -> Dict[str, Any]:
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "name": name,
            "args": args,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except FileNotFoundError as exc:
        return {"name": name, "args": args, "error": str(exc), "returncode": None}
    except subprocess.TimeoutExpired as exc:
        return {
            "name": name,
            "args": args,
            "error": f"timed out after {timeout}s",
            "stdout": exc.stdout or "",
            "stderr": exc.stderr or "",
            "returncode": None,
        }


def _commands(command_specs: Iterable[tuple[str, List[str]]]) -> Dict[str, Dict[str, Any]]:
    return {name: _run_command(name, args) for name, args in command_specs}


def _package_versions() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for package in PACKAGE_NAMES:
        try:
            out[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            out[package] = "not-installed"
    return out


def _sha256(path: Path) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_metadata(model_path: Path, skip_cluster: bool) -> Dict[str, Any]:
    git_commands = _commands(
        [
            ("git_commit", ["git", "rev-parse", "HEAD"]),
            ("git_branch", ["git", "branch", "--show-current"]),
            ("git_status_short", ["git", "status", "--short"]),
        ]
    )

    cluster_commands: Dict[str, Dict[str, Any]] = {}
    if not skip_cluster:
        cluster_commands = _commands(
            [
                ("kubectl_client_version", ["kubectl", "version", "--client"]),
                ("kubectl_nodes_wide", ["kubectl", "get", "nodes", "-o", "wide"]),
                ("kubectl_nodes_json", ["kubectl", "get", "nodes", "-o", "json"]),
                ("kubectl_pods_wide", ["kubectl", "get", "pods", "-A", "-o", "wide"]),
                ("kubectl_services_wide", ["kubectl", "get", "svc", "-A", "-o", "wide"]),
                ("kubectl_destinationrules_json", ["kubectl", "get", "destinationrule", "-A", "-o", "json"]),
                ("kubectl_deployments_json", ["kubectl", "get", "deployments", "-A", "-o", "json"]),
                ("kubectl_top_nodes", ["kubectl", "top", "nodes"]),
                ("istioctl_version", ["istioctl", "version"]),
                ("docker_version", ["docker", "--version"]),
                ("docker_ps", ["docker", "ps"]),
            ]
        )

    return {
        "generated_at": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "system": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "packages": _package_versions(),
        "endpoints": {
            "locust_default_host": stochastic_profile.DEFAULT_HOST,
            "prometheus_url": PROMETHEUS_URL,
        },
        "model": {
            "path": str(model_path),
            "exists": model_path.exists(),
            "sha256": _sha256(model_path),
        },
        "git": git_commands,
        "cluster": cluster_commands,
    }


def main() -> None:
    args = parse_args()
    output = args.output or Path("logs") / f"experiment_metadata-{_timestamp()}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as fp:
        json.dump(build_metadata(args.model_path, args.skip_cluster), fp, indent=2)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
