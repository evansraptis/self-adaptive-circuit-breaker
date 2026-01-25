#!/usr/bin/env python3
"""
Importable helper to read circuit-breaking settings (ConnectionPool + OutlierDetection)
for Bookinfo's productpage DestinationRule, with an editable list of considered
fields at the top.

Primary API:
  get_destinationrule_settings(autodiscover=True, namespace=None, host=None) -> dict

The function returns only the settings under the considered fields, as a dict
with optional 'connectionPool' and 'outlierDetection' keys. If no matching
DestinationRule is found, it returns {}.

CLI usage (optional):
  python scripts/get_destinationrule_settings.py [--autodiscover]
  python scripts/get_destinationrule_settings.py --no-autodiscover --namespace default --host productpage
"""
import argparse
import json
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

# -------------------------------------
# Considered fields (edit as you prefer)
# -------------------------------------

# Only fields listed here will be reported. To stop reporting a field, remove
# it from the set; to resume, add it back.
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


def run_kubectl_json(args: List[str]) -> Dict[str, Any]:
    try:
        out = subprocess.check_output(["kubectl", *args, "-o", "json"], stderr=subprocess.STDOUT)
        return json.loads(out.decode())
    except subprocess.CalledProcessError as e:
        sys.stderr.write(e.output.decode())
        raise SystemExit(e.returncode)


def host_matches(spec_host: str, target: str, namespace: str) -> Tuple[bool, int]:
    """Return (match, score) for how well spec_host matches the service target in namespace.

    Higher score indicates a more specific/intended match.
    """
    if spec_host == target:
        return True, 100
    if spec_host == f"{target}.{namespace}":
        return True, 90
    if spec_host == f"{target}.{namespace}.svc":
        return True, 80
    if spec_host.startswith(f"{target}.{namespace}.svc."):
        return True, 70
    return False, 0


def discover_productpage_service() -> Optional[Dict[str, Any]]:
    """Discover the productpage Service across namespaces using kubectl.

    Returns the chosen Service object or None if not found.
    """
    try:
        data = run_kubectl_json(["get", "svc", "-A"])  # cluster-wide search
    except SystemExit:
        return None
    items: List[Dict[str, Any]] = data.get("items", [])
    candidates: List[Tuple[int, Dict[str, Any]]] = []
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
        candidates.append((score, svc))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def extract_cb_fields(dr: Dict[str, Any]) -> Dict[str, Any]:
    spec = dr.get("spec", {})
    tp = spec.get("trafficPolicy", {}) or {}
    cp = tp.get("connectionPool", {}) or {}
    od = tp.get("outlierDetection", {}) or {}

    # Only keep a curated subset of fields relevant to circuit breaking.
    result: Dict[str, Any] = {}

    tcp = cp.get("tcp") or {}
    http = cp.get("http") or {}
    if tcp or http:
        conn_out: Dict[str, Any] = {}
        if tcp:
            tcp_out: Dict[str, Any] = {}
            # flat TCP fields
            for k in CONSIDER_CONNECTION_POOL_TCP:
                if k in tcp:
                    tcp_out[k] = tcp[k]
            # nested tcpKeepalive
            tka = tcp.get("tcpKeepalive") or {}
            if tka and CONSIDER_TCP_KEEPALIVE:
                ka_out = {k: tka[k] for k in CONSIDER_TCP_KEEPALIVE if k in tka}
                if ka_out:
                    tcp_out["tcpKeepalive"] = ka_out
            if tcp_out:
                conn_out["tcp"] = tcp_out
        if http:
            http_out = {k: http[k] for k in CONSIDER_CONNECTION_POOL_HTTP if k in http}
            if http_out:
                conn_out["http"] = http_out
        if conn_out:
            result["connectionPool"] = conn_out

    if od:
        outlier: Dict[str, Any] = {}
        for key in CONSIDER_OUTLIER_DETECTION:
            if key in od:
                outlier[key] = od[key]
        if outlier:
            result["outlierDetection"] = outlier

    return result


def get_destinationrule_settings(
    *,
    autodiscover: bool = True,
    namespace: Optional[str] = None,
    host: Optional[str] = None,
) -> Dict[str, Any]:
    """Return current ConnectionPool and OutlierDetection values for productpage.

    Only returns the keys present in the considered sets defined above.
    """
    if autodiscover:
        svc = discover_productpage_service()
        if svc is not None:
            meta = svc.get("metadata", {})
            namespace = meta.get("namespace", namespace or "default")
            host = meta.get("name", host or "productpage")
        else:
            namespace = namespace or "default"
            host = host or "productpage"
    else:
        namespace = namespace or "default"
        host = host or "productpage"

    data = run_kubectl_json(["get", "destinationrule", "-n", namespace])
    items: List[Dict[str, Any]] = data.get("items", [])

    ranked: List[Tuple[int, Dict[str, Any]]] = []
    for dr in items:
        spec = dr.get("spec", {})
        spec_host = spec.get("host", "")
        matched, score = host_matches(spec_host, host, namespace)
        if matched:
            ts = dr.get("metadata", {}).get("creationTimestamp", "")
            ranked.append((score, {"ts": ts, "dr": dr}))

    if not ranked:
        return {}

    ranked.sort(key=lambda x: (x[0], x[1]["ts"]), reverse=True)
    chosen = ranked[0][1]["dr"]
    return extract_cb_fields(chosen)


def main() -> None:
    ap = argparse.ArgumentParser(description="Print DestinationRule ConnectionPool and OutlierDetection settings for productpage")
    ap.add_argument("--namespace", "-n", default=None, help="Namespace to search (autodiscover if omitted)")
    ap.add_argument("--host", default=None, help="Service host name (autodiscover if omitted)")
    ap.add_argument("--autodiscover", dest="autodiscover", action="store_true", default=True, help="Autodiscover productpage svc/DR (default: on)")
    ap.add_argument("--no-autodiscover", dest="autodiscover", action="store_false", help="Disable autodiscovery")
    args = ap.parse_args()

    result = get_destinationrule_settings(
        autodiscover=args.autodiscover,
        namespace=args.namespace,
        host=args.host,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
