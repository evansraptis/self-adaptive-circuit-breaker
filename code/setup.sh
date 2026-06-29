#!/usr/bin/env bash
set -euo pipefail

### ---------- Config / helpers ----------
RETRIES=5
SLEEP=4
OS="$(uname -s)"
ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64) ARCH_SHORT="amd64" ;;
  aarch64|arm64) ARCH_SHORT="arm64" ;;
  *) echo "Unsupported architecture: $ARCH" >&2; exit 1 ;;
esac

log() { printf "\n\033[1;36m[+] %s\033[0m\n" "$*"; }
warn() { printf "\n\033[1;33m[!] %s\033[0m\n" "$*"; }
err() { printf "\n\033[1;31m[✗] %s\033[0m\n" "$*"; }
retry() {
  local n=0
  until "$@"; do
    n=$((n+1))
    if [ $n -ge $RETRIES ]; then err "Failed after $RETRIES attempts: $*"; return 1; fi
    warn "Retry $n/$RETRIES: $*"; sleep $SLEEP
  done
}

need() { command -v "$1" >/dev/null 2>&1 || { err "Missing dependency: $1"; exit 1; }; }

trap 'err "Something failed. Check the logs above."' ERR

### ---------- Preflight ----------
log "Preflight checks"
need curl
need tar
if [ "$EUID" -ne 0 ]; then
  if command -v sudo >/dev/null 2>&1; then
    sudo -v
  else
    err "This script needs root or sudo for installing binaries/services."
    exit 1
  fi
fi

mkdir -p "$HOME/.local/bin" "$HOME/.kube"
PATH="$HOME/.local/bin:$PATH"

### ---------- Install kubectl (latest stable) ----------
if ! command -v kubectl >/dev/null 2>&1; then
  log "Installing kubectl (latest stable)"
  KVER="$(retry curl -fsSL https://dl.k8s.io/release/stable.txt)"
  TMP_DIR="$(mktemp -d)"
  (
    cd "$TMP_DIR"
    retry curl -fsSLO "https://dl.k8s.io/release/${KVER}/bin/linux/${ARCH_SHORT}/kubectl"
    retry curl -fsSLO "https://dl.k8s.io/${KVER}/bin/linux/${ARCH_SHORT}/kubectl.sha256"
    echo "$(cat kubectl.sha256)  kubectl" | sha256sum --check - >/dev/null 2>&1 || {
      err "kubectl checksum verification failed"; exit 1;
    }
    chmod +x kubectl
    sudo mv kubectl /usr/local/bin/kubectl
  )
  rm -rf "$TMP_DIR"
else
  log "kubectl already present: $(kubectl version --client=true --output=yaml | head -n 1)"
fi

### ---------- Install kustomize (official installer) ----------
if ! command -v kustomize >/dev/null 2>&1; then
  log "Installing kustomize (latest) via official script"
  TMP_DIR="$(mktemp -d)"
  (
    cd "$TMP_DIR"
    retry curl -fsSLo install_kustomize.sh https://raw.githubusercontent.com/kubernetes-sigs/kustomize/master/hack/install_kustomize.sh
    chmod +x install_kustomize.sh
    ./install_kustomize.sh
    # Script drops ./kustomize here:
    sudo mv kustomize /usr/local/bin/kustomize
  )
  rm -rf "$TMP_DIR"
else
  log "kustomize already present: $(kustomize version --short 2>/dev/null || echo found)"
fi

### ---------- Install tiny Kubernetes (K3s) ----------
if systemctl is-active --quiet k3s; then
  log "K3s already running"
else
  log "Installing K3s (disabling Traefik to avoid port overlaps)"
  # Official installer; disable Traefik packaged component
  retry sh -c 'curl -sfL https://get.k3s.io | INSTALL_K3S_EXEC="--disable=traefik" sh -'
fi

# Configure kubectl to use K3s kubeconfig (copy, don’t symlink; keep user perms)
if [ ! -f "$HOME/.kube/config" ]; then
  log "Configuring kubeconfig for kubectl"
  sudo cp /etc/rancher/k3s/k3s.yaml "$HOME/.kube/config"
  sudo chown "$USER":"$USER" "$HOME/.kube/config"
fi
export KUBECONFIG="$HOME/.kube/config"

log "Waiting for Kubernetes node to be Ready"
retry kubectl wait node --all --for=condition=Ready --timeout=180s

### ---------- Install Istio (latest) ----------
if ! command -v istioctl >/dev/null 2>&1; then
  log "Downloading Istio (latest) via official script"
  retry sh -c 'curl -L https://istio.io/downloadIstio | sh -'
  ISTIO_DIR="$(ls -d istio-*/ 2>/dev/null | sort -V | tail -n1 | tr -d /)"
  [ -n "$ISTIO_DIR" ] || { err "Istio download failed"; exit 1; }
  sudo mv "$ISTIO_DIR/bin/istioctl" /usr/local/bin/istioctl
else
  log "istioctl already present: $(istioctl version --remote=false 2>/dev/null || echo found)"
  # still locate the samples directory if present (for redeploys)
  ISTIO_DIR="$(ls -d istio-*/ 2>/dev/null | sort -V | tail -n1 | tr -d / || true)"
fi

log "Installing Istio (demo profile)"
retry istioctl install --set profile=demo -y

log "Label default namespace for sidecar injection"
kubectl label namespace default istio-injection=enabled --overwrite

### ---------- Deploy Bookinfo ----------
if [ -z "${ISTIO_DIR:-}" ]; then
  # If the Istio dir is not present (previous run cleaned up), fetch samples tarball for the version istioctl reports
  IVER="$(istioctl version --remote=false | awk -F'[ -]' '/^1\./{print $1}' | head -n1)"
  TMP_DIR="$(mktemp -d)"
  log "Fetching Bookinfo manifests for Istio ${IVER}"
  retry curl -fsSL -o "$TMP_DIR/istio.tgz" "https://github.com/istio/istio/archive/refs/tags/${IVER}.tar.gz"
  tar -xzf "$TMP_DIR/istio.tgz" -C "$TMP_DIR"
  ISTIO_DIR="$(ls -d "$TMP_DIR"/istio-*/ | head -n1 | tr -d /)"
fi


log "Applying Bookinfo (workloads)"
retry kubectl apply -f "$ISTIO_DIR/samples/bookinfo/platform/kube/bookinfo.yaml"

log "Waiting for Bookinfo pods"
retry kubectl -n default wait --for=condition=Ready pod -l app=productpage --timeout=300s
retry kubectl -n default wait --for=condition=Ready pod -l app=details --timeout=300s
retry kubectl -n default wait --for=condition=Ready pod -l app=reviews --timeout=300s
retry kubectl -n default wait --for=condition=Ready pod -l app=ratings --timeout=300s

log "Applying Bookinfo Gateway + VirtualService"
retry kubectl apply -f "$ISTIO_DIR/samples/bookinfo/networking/bookinfo-gateway.yaml"

### ---------- Deploy Istio add-ons ----------
log "Installing Istio add-ons (Kiali, Grafana, Prometheus, Jaeger)"
retry kubectl apply -f "$ISTIO_DIR/samples/addons"

# Some add-ons create Deployments; wait for them to become Available if present
for d in kiali grafana prometheus; do
  if kubectl -n istio-system get deploy "$d" >/dev/null 2>&1; then
    retry kubectl -n istio-system rollout status deploy/"$d" --timeout=300s
  fi
done

# Jaeger (addon) uses 'tracing' service, often backed by a Deployment/StatefulSet
if kubectl -n istio-system get svc tracing >/dev/null 2>&1; then
  log "Jaeger 'tracing' service detected"
fi

### ---------- Expose via NodePort ----------
log "Switching services to NodePort"

# Ingress gateway (expose Bookinfo)
retry kubectl -n istio-system patch svc istio-ingressgateway -p '{"spec":{"type":"NodePort"}}' >/dev/null

# Add-ons
for svc in kiali grafana prometheus tracing; do
  if kubectl -n istio-system get svc "$svc" >/dev/null 2>&1; then
    kubectl -n istio-system patch svc "$svc" -p '{"spec":{"type":"NodePort"}}' >/dev/null || true
  fi
done

### ---------- Print endpoints ----------
NODE_IP="$(kubectl get node -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')"

INGRESS_PORT="$(kubectl -n istio-system get svc istio-ingressgateway -o jsonpath='{.spec.ports[?(@.name=="http2")].nodePort}')"
KIALI_PORT="$(kubectl -n istio-system get svc kiali -o jsonpath='{.spec.ports[0].nodePort}' 2>/dev/null || true)"
GRAFANA_PORT="$(kubectl -n istio-system get svc grafana -o jsonpath='{.spec.ports[0].nodePort}' 2>/dev/null || true)"
PROM_PORT="$(kubectl -n istio-system get svc prometheus -o jsonpath='{.spec.ports[0].nodePort}' 2>/dev/null || true)"
JAEGER_PORT="$(kubectl -n istio-system get svc tracing -o jsonpath='{.spec.ports[0].nodePort}' 2>/dev/null || true)"

log "All set! Access your services via NodePort:"
echo "  • Bookinfo productpage:  http://${NODE_IP}:${INGRESS_PORT}/productpage"
[ -n "$KIALI_PORT" ]   && echo "  • Kiali:                  http://${NODE_IP}:${KIALI_PORT}/"
[ -n "$GRAFANA_PORT" ] && echo "  • Grafana:                http://${NODE_IP}:${GRAFANA_PORT}/"
[ -n "$PROM_PORT" ]    && echo "  • Prometheus:             http://${NODE_IP}:${PROM_PORT}/"
[ -n "$JAEGER_PORT" ]  && echo "  • Jaeger:                 http://${NODE_IP}:${JAEGER_PORT}/"

echo
kubectl get pods -A
