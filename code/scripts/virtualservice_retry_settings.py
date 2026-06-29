#!/usr/bin/env python3
"""Helpers for reading and updating Istio VirtualService retry policy.

The ref-11 controller tunes HTTP retry settings, which live on an Istio
VirtualService rather than on the DestinationRule circuit-breaker object. This
module keeps that surface small: it finds the route whose destination host is
Bookinfo's productpage service, then gets, sets, or clears only its `retries`
field.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_NAMESPACE = "default"
DEFAULT_VIRTUALSERVICE = "bookinfo"
DEFAULT_DESTINATION_HOST = "productpage"

DURATION_RE = re.compile(r"^\s*(?:\d+)(?:\.\d+)?\s*(ns|us|ms|s|m|h)?\s*$", re.IGNORECASE)


def run_kubectl_json(args: List[str]) -> Dict[str, Any]:
    out = subprocess.check_output(["kubectl", *args, "-o", "json"], stderr=subprocess.STDOUT)
    return json.loads(out.decode())


def _host_matches(candidate: str, target: str, namespace: str) -> bool:
    if candidate == target:
        return True
    return candidate in {
        f"{target}.{namespace}",
        f"{target}.{namespace}.svc",
        f"{target}.{namespace}.svc.cluster.local",
    } or candidate.startswith(f"{target}.{namespace}.svc.")


def _route_matches(http_route: Dict[str, Any], destination_host: str, namespace: str) -> bool:
    for route in http_route.get("route") or []:
        destination = route.get("destination") or {}
        host = destination.get("host")
        if isinstance(host, str) and _host_matches(host, destination_host, namespace):
            return True
    return False


def _find_matching_http_indexes(
    virtualservice: Dict[str, Any],
    destination_host: str,
    namespace: str,
) -> List[int]:
    http_routes = virtualservice.get("spec", {}).get("http") or []
    return [
        idx
        for idx, route in enumerate(http_routes)
        if isinstance(route, dict) and _route_matches(route, destination_host, namespace)
    ]


def _load_virtualservice(
    *,
    namespace: Optional[str],
    virtualservice_name: Optional[str],
    destination_host: str,
) -> Tuple[Dict[str, Any], str, str, List[int], List[str]]:
    warnings: List[str] = []
    namespace = namespace or DEFAULT_NAMESPACE
    virtualservice_name = virtualservice_name or DEFAULT_VIRTUALSERVICE

    if virtualservice_name:
        vs = run_kubectl_json(["get", "virtualservice", virtualservice_name, "-n", namespace])
        indexes = _find_matching_http_indexes(vs, destination_host, namespace)
        if not indexes:
            warnings.append(
                f"VirtualService {namespace}/{virtualservice_name} has no HTTP route "
                f"to destination host {destination_host!r}"
            )
        return vs, namespace, virtualservice_name, indexes, warnings

    data = run_kubectl_json(["get", "virtualservice", "-A"])
    candidates: List[Tuple[int, Dict[str, Any], str, str, List[int]]] = []
    for item in data.get("items") or []:
        meta = item.get("metadata") or {}
        item_ns = meta.get("namespace", DEFAULT_NAMESPACE)
        item_name = meta.get("name")
        if not item_name:
            continue
        indexes = _find_matching_http_indexes(item, destination_host, item_ns)
        if not indexes:
            continue
        score = 0
        if item_ns == DEFAULT_NAMESPACE:
            score += 20
        if item_name == DEFAULT_VIRTUALSERVICE:
            score += 20
        score += len(indexes)
        candidates.append((score, item, item_ns, item_name, indexes))

    if not candidates:
        raise RuntimeError(f"No VirtualService route found for destination host {destination_host!r}")

    candidates.sort(key=lambda item: item[0], reverse=True)
    _score, vs, namespace, virtualservice_name, indexes = candidates[0]
    return vs, namespace, virtualservice_name, indexes, warnings


def _is_duration(value: Any) -> bool:
    if isinstance(value, (int, float)):
        return value >= 0
    return isinstance(value, str) and bool(DURATION_RE.match(value))


def _validate_retry_policy(policy: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    warnings: List[str] = []
    cleaned: Dict[str, Any] = {}

    attempts = policy.get("attempts")
    if isinstance(attempts, int) and attempts >= 0:
        cleaned["attempts"] = attempts
    elif attempts is not None:
        warnings.append(f"Rejected invalid retry attempts: {attempts!r}")

    per_try_timeout = policy.get("perTryTimeout")
    if per_try_timeout is not None:
        if _is_duration(per_try_timeout):
            cleaned["perTryTimeout"] = per_try_timeout
        else:
            warnings.append(f"Rejected invalid perTryTimeout: {per_try_timeout!r}")

    retry_on = policy.get("retryOn")
    if retry_on is not None:
        if isinstance(retry_on, str) and retry_on.strip():
            cleaned["retryOn"] = retry_on.strip()
        else:
            warnings.append(f"Rejected invalid retryOn: {retry_on!r}")

    backoff = policy.get("backoff")
    if backoff is not None:
        if _is_duration(backoff):
            cleaned["backoff"] = backoff
        else:
            warnings.append(f"Rejected invalid backoff: {backoff!r}")

    for bool_key in ("retryIgnorePreviousHosts", "retryRemoteLocalities"):
        if bool_key not in policy:
            continue
        value = policy[bool_key]
        if isinstance(value, bool):
            cleaned[bool_key] = value
        else:
            warnings.append(f"Rejected invalid {bool_key}: {value!r}")

    for key in sorted(set(policy) - set(cleaned)):
        if key not in {
            "attempts",
            "perTryTimeout",
            "retryOn",
            "backoff",
            "retryIgnorePreviousHosts",
            "retryRemoteLocalities",
        }:
            warnings.append(f"Ignoring unknown retry field {key!r}")

    if not cleaned:
        warnings.append("Retry policy is empty after validation")
    return cleaned, warnings


def get_virtualservice_retry_policy(
    *,
    namespace: Optional[str] = DEFAULT_NAMESPACE,
    virtualservice_name: Optional[str] = DEFAULT_VIRTUALSERVICE,
    destination_host: str = DEFAULT_DESTINATION_HOST,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], List[str]]:
    """Return the retry policy for the first matching productpage route."""

    vs, namespace, virtualservice_name, indexes, warnings = _load_virtualservice(
        namespace=namespace,
        virtualservice_name=virtualservice_name,
        destination_host=destination_host,
    )
    if not indexes:
        return None, vs, warnings
    http_routes = vs.get("spec", {}).get("http") or []
    policy = http_routes[indexes[0]].get("retries")
    return copy.deepcopy(policy) if isinstance(policy, dict) else None, vs, warnings


def set_virtualservice_retry_policy(
    retry_policy: Optional[Dict[str, Any]],
    *,
    namespace: Optional[str] = DEFAULT_NAMESPACE,
    virtualservice_name: Optional[str] = DEFAULT_VIRTUALSERVICE,
    destination_host: str = DEFAULT_DESTINATION_HOST,
    dry_run: bool = False,
) -> Tuple[Dict[str, Any], List[str]]:
    """Set or clear retry policy on every matching productpage HTTP route."""

    vs, namespace, virtualservice_name, indexes, warnings = _load_virtualservice(
        namespace=namespace,
        virtualservice_name=virtualservice_name,
        destination_host=destination_host,
    )
    if not indexes:
        raise RuntimeError(
            f"No matching HTTP route in VirtualService {namespace}/{virtualservice_name} "
            f"for destination host {destination_host!r}"
        )

    updated = copy.deepcopy(vs)
    http_routes = updated.setdefault("spec", {}).setdefault("http", [])

    if retry_policy is None:
        for idx in indexes:
            http_routes[idx].pop("retries", None)
    else:
        cleaned, validation_warnings = _validate_retry_policy(retry_policy)
        warnings.extend(validation_warnings)
        if not cleaned:
            raise ValueError("Retry policy has no valid fields")
        for idx in indexes:
            http_routes[idx]["retries"] = copy.deepcopy(cleaned)

    if not dry_run:
        payload = json.dumps(updated).encode()
        try:
            subprocess.run(
                ["kubectl", "apply", "-f", "-"],
                input=payload,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except subprocess.CalledProcessError as exc:
            message = (exc.stderr or exc.stdout or b"kubectl apply failed").decode(errors="ignore")
            raise RuntimeError(message.strip() or "kubectl apply failed") from exc

    return updated, warnings


def main() -> None:
    ap = argparse.ArgumentParser(description="Get, set, or clear Bookinfo VirtualService retry policy.")
    ap.add_argument("--namespace", "-n", default=DEFAULT_NAMESPACE)
    ap.add_argument("--virtualservice-name", default=DEFAULT_VIRTUALSERVICE)
    ap.add_argument("--destination-host", default=DEFAULT_DESTINATION_HOST)
    ap.add_argument("--attempts", type=int, default=None)
    ap.add_argument("--per-try-timeout", default=None)
    ap.add_argument("--retry-on", default=None)
    ap.add_argument("--clear", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    try:
        if args.clear:
            updated, warnings = set_virtualservice_retry_policy(
                None,
                namespace=args.namespace,
                virtualservice_name=args.virtualservice_name,
                destination_host=args.destination_host,
                dry_run=args.dry_run,
            )
            print(json.dumps({"virtualservice": updated, "warnings": warnings}, indent=2))
            return

        if args.attempts is not None or args.per_try_timeout is not None or args.retry_on is not None:
            policy: Dict[str, Any] = {}
            if args.attempts is not None:
                policy["attempts"] = args.attempts
            if args.per_try_timeout is not None:
                policy["perTryTimeout"] = args.per_try_timeout
            if args.retry_on is not None:
                policy["retryOn"] = args.retry_on
            updated, warnings = set_virtualservice_retry_policy(
                policy,
                namespace=args.namespace,
                virtualservice_name=args.virtualservice_name,
                destination_host=args.destination_host,
                dry_run=args.dry_run,
            )
            print(json.dumps({"virtualservice": updated, "warnings": warnings}, indent=2))
            return

        policy, virtualservice, warnings = get_virtualservice_retry_policy(
            namespace=args.namespace,
            virtualservice_name=args.virtualservice_name,
            destination_host=args.destination_host,
        )
        print(
            json.dumps(
                {
                    "retry_policy": policy,
                    "virtualservice": {
                        "namespace": virtualservice.get("metadata", {}).get("namespace"),
                        "name": virtualservice.get("metadata", {}).get("name"),
                    },
                    "warnings": warnings,
                },
                indent=2,
            )
        )
    except subprocess.CalledProcessError as exc:
        sys.stderr.write((exc.output or b"kubectl command failed").decode(errors="ignore"))
        raise SystemExit(exc.returncode) from exc


if __name__ == "__main__":
    main()
