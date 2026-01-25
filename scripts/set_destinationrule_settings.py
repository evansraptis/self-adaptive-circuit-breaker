"""
Single public function: set_destinationrule_settings(settings)

Applies ConnectionPool and OutlierDetection fields to the DestinationRule that
targets Bookinfo's productpage service. Autodiscovers the service and an
existing DestinationRule via kubectl; creates a skeleton DR if none found.

Only fields listed in the considered sets are applied; others are ignored.
Unknown or invalid values are skipped with warnings. On success, applies the
updated DR back to the cluster using `kubectl apply -f -`.

Example:
  from scripts.set_destinationrule_settings import set_destinationrule_settings
  set_destinationrule_settings({
      "connectionPool": {
          "http": {"http2MaxRequests": 5000, "maxRequestsPerConnection": 1},
          "tcp": {"maxConnections": 500}
      },
      "outlierDetection": {"consecutiveGatewayErrors": 10, "interval": "5s"}
  })
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import json
import subprocess
import re


# -------------------------------------
# Considered fields (edit as you prefer)
# -------------------------------------

# Only fields listed here will be considered for SET operations. To temporarily
# stop considering a field, remove it from the set; to resume, add it back.

CONSIDER_CONNECTION_POOL_HTTP: "set[str]" = {
    "http1MaxPendingRequests",
    #"http2MaxRequests",
    "maxRequestsPerConnection",
    # "maxRetries",
    # "idleTimeout",
    # "h2UpgradePolicy",
    # "requestHeadersTimeout",
}

CONSIDER_CONNECTION_POOL_TCP: "set[str]" = {
    "maxConnections",
    # "connectTimeout",
}

CONSIDER_TCP_KEEPALIVE: "set[str]" = {
    # "probes",
    # "time",
    # "interval",
}

CONSIDER_OUTLIER_DETECTION: "set[str]" = {
    #"consecutiveGatewayErrors",
    #"interval",
    #"baseEjectionTime",
    #"maxEjectionPercent",
    # "consecutive5xxErrors",
    # "consecutiveLocalOriginFailures",
    # "minHealthPercent",
    # "successRateMinHosts",
    # "successRateRequestVolume",
    # "successRateStdevFactor",
    # "failurePercentageThreshold",
    # "failurePercentageMinimumHosts",
    # "failurePercentageRequestVolume",
    # "splitExternalLocalOriginErrors",
}


def set_destinationrule_settings(
    settings: Dict[str, Any],
    *,
    autodiscover: bool = True,
    namespace: Optional[str] = None,
    host: Optional[str] = None,
    dry_run: bool = False,
) -> Tuple[Dict[str, Any], List[str]]:
    """Apply desired ConnectionPool and OutlierDetection settings to productpage's DR.

    Parameters:
      settings: Dict with keys 'connectionPool' and/or 'outlierDetection'.
                camel_case or snake_case group keys are accepted
                ('connection_pool', 'outlier_detection').
      autodiscover: If True, find service/DR via kubectl; else use namespace/host.
      namespace, host: Override autodiscovery targets when provided.
      dry_run: If True, do not kubectl apply; just return the would-be DR and warnings.

    Returns: (updated_destination_rule_dict, warnings)
    """

    # Inline helpers to avoid exposing extra functions
    DURATION_RE = re.compile(r"^\s*(?:\d+)(?:\.\d+)?\s*(ns|us|ms|s|m|h)?\s*$", re.IGNORECASE)

    def is_duration(v: Any) -> bool:
        if isinstance(v, (int, float)):
            return v >= 0
        return isinstance(v, str) and bool(DURATION_RE.match(v))

    def is_nonneg_int(v: Any) -> bool:
        return isinstance(v, int) and v >= 0

    def is_nonneg_number(v: Any) -> bool:
        return isinstance(v, (int, float)) and v >= 0

    def is_percent(v: Any) -> bool:
        return isinstance(v, int) and 0 <= v <= 100

    def is_bool(v: Any) -> bool:
        return isinstance(v, bool)

    HTTP_FIELDS = {
        "http1MaxPendingRequests": is_nonneg_int,
        "http2MaxRequests": is_nonneg_int,
        "maxRequestsPerConnection": is_nonneg_int,
        "maxRetries": is_nonneg_int,
        "idleTimeout": is_duration,
        "h2UpgradePolicy": lambda v: v in {"DEFAULT", "UPGRADE"},
        "requestHeadersTimeout": is_duration,
    }

    HTTP_SYNONYMS = {
        "maxRequestsPerConn": "maxRequestsPerConnection",
        "h2_upgrade_policy": "h2UpgradePolicy",
    }

    TCP_FIELDS = {
        "maxConnections": is_nonneg_int,
        "connectTimeout": is_duration,
    }

    TCP_KEEPALIVE_FIELDS = {
        "probes": is_nonneg_int,
        "time": is_duration,
        "interval": is_duration,
    }

    OUTLIER_FIELDS = {
        "consecutive5xxErrors": is_nonneg_int,
        "consecutiveGatewayErrors": is_nonneg_int,
        "consecutiveLocalOriginFailures": is_nonneg_int,
        "interval": is_duration,
        "baseEjectionTime": is_duration,
        "maxEjectionPercent": is_percent,
        "minHealthPercent": is_percent,
        "successRateMinHosts": is_nonneg_int,
        "successRateRequestVolume": is_nonneg_int,
        "successRateStdevFactor": is_nonneg_number,
        "failurePercentageThreshold": is_nonneg_int,
        "failurePercentageMinimumHosts": is_nonneg_int,
        "failurePercentageRequestVolume": is_nonneg_int,
        "splitExternalLocalOriginErrors": is_bool,
    }

    OUTLIER_SYNONYMS = {
        "consecutiveErrors": "consecutive5xxErrors",
        "ejectionPercent": "maxEjectionPercent",
        "minHealth": "minHealthPercent",
    }

    def run_kubectl_json(args: List[str]) -> Dict[str, Any]:
        out = subprocess.check_output(["kubectl", *args, "-o", "json"], stderr=subprocess.STDOUT)
        return json.loads(out.decode())

    def host_matches(spec_host: str, target: str, ns: str) -> bool:
        return spec_host in {
            target,
            f"{target}.{ns}",
            f"{target}.{ns}.svc",
            f"{target}.{ns}.svc.cluster.local",
        } or spec_host.startswith(f"{target}.{ns}.svc.")

    def discover_productpage() -> Tuple[str, str, List[str]]:
        notes: List[str] = []
        try:
            data = run_kubectl_json(["get", "svc", "-A"])  # cluster-wide search
        except subprocess.CalledProcessError as e:
            notes.append(e.output.decode(errors="ignore") or "kubectl error on service discovery")
            return "default", "productpage", notes
        items: List[Dict[str, Any]] = data.get("items", [])
        best = None
        best_score = -1
        for svc in items:
            meta = svc.get("metadata", {})
            name = meta.get("name")
            if name != "productpage":
                continue
            ns = meta.get("namespace", "default")
            labels = meta.get("labels", {}) or {}
            score = 10
            if ns == "bookinfo":
                score += 30
            if ns == "default":
                score += 20
            if labels.get("app") == "productpage":
                score += 20
            if labels.get("app.kubernetes.io/name") == "productpage":
                score += 10
            if score > best_score:
                best_score = score
                best = (ns, name)
        if best is None:
            notes.append("productpage Service not found; using default/productpage")
            return "default", "productpage", notes
        return best[0], best[1], notes

    def normalize_keys(d: Dict[str, Any], synonyms: Dict[str, str]) -> Tuple[Dict[str, Any], List[str]]:
        out: Dict[str, Any] = {}
        notes: List[str] = []
        for k, v in (d or {}).items():
            kk = synonyms.get(k, k)
            if kk != k:
                notes.append(f"Normalized key '{k}' -> '{kk}'")
            out[kk] = v
        return out, notes

    def merge_with_validation(target: Dict[str, Any], updates: Dict[str, Any], schema: Dict[str, Any], considered: Optional[set], warnings: List[str]) -> None:
        for k, v in (updates or {}).items():
            if considered is not None and k not in considered:
                warnings.append(f"Skipping not-considered field '{k}'")
                continue
            validator = schema.get(k)
            if validator is None:
                warnings.append(f"Ignoring unknown field '{k}'")
                continue
            try:
                ok = bool(validator(v))
            except Exception:
                ok = False
            if not ok:
                warnings.append(f"Rejected invalid value for '{k}': {v!r}")
                continue
            target[k] = v

    # Determine target namespace/host
    warnings: List[str] = []
    if autodiscover:
        ns_auto, host_auto, notes = discover_productpage()
        warnings.extend(notes)
        namespace = namespace or ns_auto
        host = host or host_auto
    else:
        namespace = namespace or "default"
        host = host or "productpage"

    # Desired settings: allow both camelCase and snake_case containers
    cp = settings.get("connectionPool") or settings.get("connection_pool") or {}
    od = settings.get("outlierDetection") or settings.get("outlier_detection") or {}

    # Fetch existing DR
    try:
        data = run_kubectl_json(["get", "destinationrule", "-n", namespace])
        items: List[Dict[str, Any]] = data.get("items", [])
    except subprocess.CalledProcessError as e:
        warnings.append(e.output.decode(errors="ignore") or "kubectl error getting destinationrules")
        items = []

    chosen: Optional[Dict[str, Any]] = None
    for dr in items:
        spec = dr.get("spec", {})
        spec_host = spec.get("host", "")
        if host_matches(spec_host, host, namespace):
            chosen = dr
            break

    if chosen is None:
        dr: Dict[str, Any] = {
            "apiVersion": "networking.istio.io/v1beta1",
            "kind": "DestinationRule",
            "metadata": {"name": host, "namespace": namespace},
            "spec": {"host": host},
        }
    else:
        dr = chosen

    # Apply updates
    spec = dr.setdefault("spec", {})
    tp = spec.get("trafficPolicy")
    if tp is None:
        tp = {}
        spec["trafficPolicy"] = tp

    if cp:
        cp_target = tp.get("connectionPool") or {}
        # HTTP
        http_raw = cp.get("http")
        if isinstance(http_raw, dict):
            http_updates, notes = normalize_keys(http_raw, HTTP_SYNONYMS)
            warnings.extend(notes)
            http_target = cp_target.get("http") or {}
            merge_with_validation(http_target, http_updates, HTTP_FIELDS, CONSIDER_CONNECTION_POOL_HTTP, warnings)
            if http_target:
                cp_target["http"] = http_target
        # TCP
        tcp_raw = cp.get("tcp")
        if isinstance(tcp_raw, dict):
            tcp_target = cp_target.get("tcp") or {}
            keepalive_raw = tcp_raw.get("tcpKeepalive") if "tcpKeepalive" in tcp_raw else None
            tcp_simple = {k: v for k, v in tcp_raw.items() if k != "tcpKeepalive"}
            merge_with_validation(tcp_target, tcp_simple, TCP_FIELDS, CONSIDER_CONNECTION_POOL_TCP, warnings)
            if isinstance(keepalive_raw, dict):
                ka_target = tcp_target.get("tcpKeepalive") or {}
                merge_with_validation(ka_target, keepalive_raw, TCP_KEEPALIVE_FIELDS, CONSIDER_TCP_KEEPALIVE, warnings)
                if ka_target:
                    tcp_target["tcpKeepalive"] = ka_target
            if tcp_target:
                cp_target["tcp"] = tcp_target
        if cp_target:
            tp["connectionPool"] = cp_target

    if od:
        od_target = tp.get("outlierDetection") or {}
        od_updates, notes = normalize_keys(od, OUTLIER_SYNONYMS)
        warnings.extend(notes)
        merge_with_validation(od_target, od_updates, OUTLIER_FIELDS, CONSIDER_OUTLIER_DETECTION, warnings)
        if od_target:
            tp["outlierDetection"] = od_target

    # Apply to cluster unless dry-run
    if not dry_run:
        try:
            # Use JSON to avoid PyYAML dependency
            payload = json.dumps(dr).encode()
            proc = subprocess.run(["kubectl", "apply", "-f", "-"], input=payload, check=True)
            if proc.returncode != 0:
                warnings.append("kubectl apply returned non-zero status")
        except subprocess.CalledProcessError as e:
            warnings.append(e.output.decode(errors="ignore") or "kubectl apply failed")

    return dr, warnings
