# 02-straight — imitation baseline + yaw-rate penalty

`model.zip` (sha256 `c8211f15...`), `config.json` in this directory. This is
the policy whose weights `firmware/OpenCatEsp32/src/policyWeights.h` carries.

This `model.zip` is no longer byte-identical to the private training run's
output because its `data` member's `tensorboard_log` field, which held the
export machine's absolute path, was blanked before publishing -- changing
the archive's sha256 (hence the id above) but not one byte of the policy
weights. `firmware/OpenCatEsp32/src/policyWeights.h` was regenerated from
this laundered archive, so `sim/export_weights.py
policies/02-straight/model.zip` still reproduces it byte-for-byte
(`POLICY_MODEL_ID` here is `model-c8211f15`, matching).

The untethered hardware session described in `docs/04-firmware.md` and this
repository's README predates this laundering and was flashed from the
pre-laundering archive, so it recorded the older id, `model-e4c90c25` --
that id names the session, not what is committed here, and the weights
between the two are byte-identical.

[![02-straight walking in simulation](../../docs/media/sim-02-straight.jpg)](../../docs/media/sim-02-straight.mp4)

The clip above is the simulated rollout behind the numbers in this report —
illustrative, not a measurement; see
[docs/02-training.md](../../docs/02-training.md) for the
before/after against `01-imitation`. The untethered hardware session
described below has its own footage in the repository root
[README](../../README.md).

## What this policy is

The same imitation-of-stock-gait recipe as `policies/01-imitation`
(same observation, same imitation reward, same paw-track and hind-speed
shaping), trained for fewer steps but with three extra reward terms added
on top: `yaw_rate_penalty`, `front_stance_speed_penalty` and
`front_mirror_penalty`. Those are the only substantive differences from
01-imitation, and they are exactly the terms that make the robot walk
straight instead of drifting in yaw. Everything else in this config is
unchanged from the baseline recipe.

## Training configuration (the terms that matter)

- `steps`: 1,000,000 -- but see the warm-start note below: this is the number
  of steps this run *added*, not the number the policy has seen.
- `net_arch`: [256, 256]
- Observation: 249-dim = 246 base + 1 (`gyro_z_in_obs`) + 2 (`phase_in_obs`)
  -- identical shape to 01-imitation
- Same imitation core as 01-imitation: `rsi: true`, `imitation_weight: 10.0`,
  `imitation_sigma_deg: 25.0`, `paw_track_penalty: 6.0`,
  `paw_track_below_only: true`, `hind_speed_penalty: 0.5`,
  `contact_force_penalty: 0.5`, `contact_penalty: 1.0`
- **Added, not present in 01-imitation**:
  - `yaw_rate_penalty: 0.1` -- penalizes sustained yaw angular velocity
  - `front_stance_speed_penalty: 0.5` -- penalizes a front paw moving fast
    while it should be planted (stance phase)
  - `front_mirror_penalty: 0.5` -- penalizes the two front legs moving
    asymmetrically, which otherwise shows up as a yaw torque

## What `config.json` does and does not pin down

`sim/train.py --config policies/02-straight/config.json` reproduces every
reward, randomization and environment setting in this recipe -- a test
asserts that (`sim/tests/test_train_config.py`). Two things it does not
reproduce, and both matter:

- **This run was warm-started**, and the recipe does not work without that.
  It continued from an earlier checkpoint in a tuning chain, so `steps:
  1000000` counts only what this run added; the archive's own counter reads
  4,045,860. Training this config from scratch instead does not produce a
  walking policy at all — it falls within 0.3–0.5 s in every condition, at 1M
  steps and at 2M alike. [docs/02-training.md](../../docs/02-training.md) §8
  has the measurements and the three-stage procedure that does work.
- Training is deterministic under the pinned library versions and the
  config's seed: a verbatim rerun of the staged procedure reproduced this
  policy's network weights (verified by sha256 of `policy.pth`). Different
  library versions can change the result.

`train.py` now records a `_provenance` block -- the resume path, the timesteps
actually completed, and the library versions -- in every config.json it writes,
so runs made from here on do not have this gap. It is a block of provenance,
not settings: `--config` skips it, and will not silently resume from a parent
checkpoint because a recipe mentions one.

## Simulated gait statistics (`sim/gait_stats.py`)

```
steps    : 500 at 40 Hz (12.5 s), falls: 0
reward   : 5996.9   forward: 1.35 m (0.108 m/s)

  metric                  policy           kwkF    tol  verdict
  shoulder range     5.0 .. 77.0   14.0 .. 75.0   20.0  ok
  knee range       -15.0 .. 33.0  -13.0 .. 33.0   20.0  ok
  stride period             1.45           1.46    0.5  ok
  roll p2p                 14.30          14.50   10.0  ok

verdict  : within kwkF envelope
```

No falls; joint ranges, stride and roll p2p all within tolerance of the
stock-gait baseline, and roll p2p (14.30 deg) sits much closer to the
14.50 deg baseline than 01-imitation's 19.40 deg -- consistent with the
added straightness terms tightening the gait as well as the heading.

## Real-robot results

Run `20260731-22`: the first **untethered** session on the physical robot
-- triggered over BLE plus the phone control app, no USB connection, no
tethered logging. Firmware `1a01f09` with all six of this repo's firmware
changes (see [docs/04-firmware.md](../../docs/04-firmware.md); change 6
adds the gyro notch filter, attitude gating, and gz sign-flip on the C
side).
Inference ran fully on-board in float16; the on-device self-test measured
24.1 ms against a 25 ms per-step budget.

- Wood floor: a 7 s and a 9 s take both completed, walking straight.
- Acrylic floor: four takes of 7.5 s (about 4 s of actual walking each) all
  completed without incident.
- The operator then drove the robot continuously from the phone app for
  roughly 5 m (about 50 s) with no breakdown -- the run record calls this
  the point the policy was judged ready for real deployment.
- This was the first untethered session in which a policy meeting every
  target objective (imitation + straightness) was demonstrated on hardware.

No quantitative stride-length or yaw-drift telemetry exists for this run
(it was untethered, so no serial log was captured); the results above are
what the private run record actually states, not a reconstruction.
