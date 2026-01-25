# Reinforcement Learning for Istio Traffic Management

This repository implements the control loop described in the thesis: an external RL agent tunes Istio DestinationRule connection-pool limits for the Bookinfo `productpage` service using Prometheus telemetry and explicit SLOs. In line with the thesis framing, we treat Istio "circuit breaking" as continuous admission control (traffic shaping via concurrency and queue limits), not the classic open/closed/half-open breaker state machine.

## Control loop architecture

```
 Locust (traffic) --> Istio ingress --> Productpage service --> Prometheus metrics
                      ^                                         |
                      |                                         v
                      DestinationRule <-- TrainDQN (RL loop) <--+
```

## State design

The environment exposes a compact, normalized state vector built in `scripts/get_current_state.py`:

- **DestinationRule knobs**: `maxConnections`, `http1MaxPendingRequests`, `maxRequestsPerConnection`.
- **SLO slack**: `success_slack = (success - SLO_SUCCESS) / SLO_SUCCESS`, `latency_slack = (SLO_P95_MS - p95) / SLO_P95_MS`, both clamped to [-1, 1]. SLO targets live in `scripts/calculate_reward.py` (defaults: 99% success, 500 ms p95).
- **User impact**: `error_share` (5xx / rps), `overflow_share` (UO / rps), clamped to [0, 1].
- **Backend pressure**: `cpu_utilization`, clamped to [0, 1].
- **Traffic dynamics**: `rps_trend`, raw `rps`, and `traffic_level` (rps normalized).

## Action design

`train_dqn.py` defines 9 discrete actions (no-op plus tighten/loosen moves). Each action scales one or more knobs multiplicatively and then clamps into safe ranges:

- No-op: leave settings unchanged.
- Single-knob moves: multiply one knob by 0.85 (tighten) or 1.15 (loosen).
- All-knobs moves: scale all three knobs together (0.85/1.15 and 0.9/1.1 for `maxRequestsPerConnection`).

The mapper reads current DestinationRule values, applies the multiplier, then clamps using `CLAMPS` in `train_dqn.py`.

## Reward design

`scripts/calculate_reward.py` computes a clipped reward in approximately [-1.5, 1.5]:

- Positive slack adds reward: `W_SUCCESS * success_slack + W_LATENCY * latency_slack`.
- Error share is always penalized.
- CPU above 0.8 incurs a penalty; overflow is rewarded when CPU is hot and penalized otherwise.
- A small action cost applies when both SLOs are met and the action is non-zero.
- If `rps < 1.0`, reward is neutral (0.0) to avoid low-traffic noise.

## Running instructions

Ensure you have a working installation of Python 3.12: 
1. Install Python deps:

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Provision the mesh + Bookinfo + Prometheus:

   ```bash
   ./setup.sh
   ```

   This script installs k3s, Istio, Bookinfo, and Prometheus. It requires sudo and network access.

3. Apply an initial DestinationRule (or use your own):

   ```bash
   kubectl apply -f istio/destinationrule-productpage-relaxed.yaml
   ```

4. Update endpoints if needed:
   - `PROMETHEUS_URL` in `scripts/get_current_state.py`
   - `DEFAULT_HOST` in the locust profiles (`locustfile_slo_violation*.py`)

## Execution instructions

1. Generate load (pick one profile):

   ```bash
   locust -f locustfile_slo_violation.py --headless --host http://<ingress-host>
   ```

2. Train a policy:

   ```bash
   python train_dqn.py --total-timesteps 200000 --settle-seconds 30 --max-steps 50
   ```

3. Run a trained policy:

   ```bash
   python run_dqn_policy.py --model-path models/dqn_istio.zip --settle-seconds 30
   ```

Logs are written to `logs/rl_env-<timestamp>.jsonl` and models to `models/`.

## Warnings / disclaimers

- Intended for controlled experiments in a lab or staging cluster; do not run against production without additional safeguards.
- The RL agent can temporarily degrade user experience during exploration; monitor SLOs and rollback if needed.
- Metrics are sampled from Prometheus with ~30s windows; short spikes may be missed or delayed.
- DestinationRule changes are applied to the live data plane; ensure you have an initial safe baseline and clear recovery plan.
