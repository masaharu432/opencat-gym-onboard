# 01-imitation — factory-gait imitation baseline

`model.zip` (sha256 `9372f681...`), `config.json` in this directory.

This `model.zip` is no longer byte-identical to the private training run's
output because its `data` member's `tensorboard_log` field, which held the
export machine's absolute path, was blanked before publishing -- changing
the archive's sha256 (hence the id above) but not one byte of the policy
weights, which `sim/export_weights.py` reproduces identically from the
laundered file.

[![01-imitation walking in simulation](../../docs/media/sim-01-imitation.jpg)](../../docs/media/sim-01-imitation.mp4)

The clip above is the simulated rollout behind the numbers in this report —
illustrative, not a measurement; see
[docs/05-training-story.md](../../docs/05-training-story.md) for the
before/after against `02-straight`.

## What this policy is

An imitation-learning baseline: the reward tracks a reference trajectory
extracted from the robot's own factory `kwkF` walking gait (phase-indexed
joint targets, `imitation_weight=10.0`, `imitation_sigma_deg=25.0`), plus a
handful of shaping terms that keep the paws from digging into the floor and
keep the hind legs honest. It has **no straightness term** -- nothing in this
config penalizes yaw rate. That is the deliberate contrast with
`policies/02-straight`, which is otherwise the same recipe.

## Training configuration (the terms that matter)

- `steps`: 2,000,000
- `net_arch`: [256, 256]
- Observation: 249-dim = 246 base (quaternion + gyro x/y + 30-step joint
  history) + 1 (`gyro_z_in_obs`) + 2 (`phase_in_obs`, sin/cos of the gait
  clock)
- `rsi: true` -- reference-state initialization, episodes start at a random
  point on the reference cycle rather than always at phase 0
- `imitation_weight: 10.0`, `imitation_sigma_deg: 25.0` -- the imitation
  reward's Gaussian tolerance around the reference joint angles
- `paw_track_penalty: 6.0`, `paw_track_below_only: true` -- penalize a paw
  that ends up below its reference track, not above it
- `hind_speed_penalty: 0.5`, `contact_force_penalty: 0.5`,
  `contact_penalty: 1.0` -- general contact/impact shaping carried over from
  the base sim2real recipe
- **Not present** (defaults / off): `yaw_rate_penalty`,
  `front_stance_speed_penalty`, `front_mirror_penalty` -- this run has no
  straightness incentive at all

## Simulated gait statistics (`sim/gait_stats.py`)

```
steps    : 500 at 40 Hz (12.5 s), falls: 0
reward   : 5440.4   forward: 1.01 m (0.081 m/s)

  metric                  policy           kwkF    tol  verdict
  shoulder range     0.0 .. 84.0   14.0 .. 75.0   20.0  ok
  knee range       -30.0 .. 29.0  -13.0 .. 33.0   20.0  ok
  stride period             1.46           1.46    0.5  ok
  roll p2p                 19.40          14.50   10.0  ok

verdict  : within kwkF envelope
```

No falls over the 500-step (12.5 s) rollout; joint ranges, stride period and
roll peak-to-peak all land within tolerance of the measured factory-gait
baseline.

## Real-robot results

Four bench sessions on the physical robot, tethered over serial
(921600 baud), firmware `1a01f09` (factory-era `B10_250717`) with changes
1-2 of this repo's six firmware changes (see
[docs/04-firmware.md](../../docs/04-firmware.md)), commanded at 40 Hz /
max 85 deg per step, deterministic policy:

| run | surface | steps | comms misses | actual rate | cycle p50 / p95 | IMU-spike gates |
|---|---|---|---|---|---|---|
| 20260731-02 | wood | 400 | 0 | 40.0 Hz | 10.0 ms / 12.3 ms | 0 |
| 20260731-03 | wood | 300 | 0 | 39.9 Hz | 9.8 ms / 12.3 ms | 0 |
| 20260731-04 | wood | 300 | 0 | 39.9 Hz | 10.3 ms / 12.3 ms | 0 |
| 20260731-08 | acrylic | 200 | 0 | 39.9 Hz | 10.4 ms / 12.4 ms | 0 |

All four sessions ran to completion at the commanded 40 Hz control loop with
zero communication misses and zero IMU-spike gating events on both wood and
acrylic floors. The private run records for these sessions do not include a
filled-in qualitative note on walking quality (straightness, drift), so none
is claimed here beyond what was actually logged: this policy walks the
factory gait reliably under tethered control, but was not evaluated for
straightness -- that is exactly what `policies/02-straight` adds.
