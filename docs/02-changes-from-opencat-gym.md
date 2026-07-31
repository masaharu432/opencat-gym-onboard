# 02 — What changed from opencat-gym

[日本語](ja/02-changes-from-opencat-gym.md)

[ger01d/opencat-gym](https://github.com/ger01d/opencat-gym) is where this
project started. It is not what this project runs. This document is the
difference, and the reason for each piece of it.

The short version: upstream's environment was written to make a simulated
Bittle walk. This one was written to make a *particular real* Bittle walk, and
almost every difference follows from a measurement taken on that robot.

## What is still upstream's

| From upstream | Status here |
|---|---|
| `models/bittle_esp32.urdf` | **Used, unmodified.** Fourteen links of hand-written primitives, no meshes. Redistributed as `sim/models/bittle_esp32.urdf` |
| The reward design | **Adopted.** `FAC_MOVEMENT` 1000, `FAC_STABILITY` 0.1, `FAC_ARM_CONTACT` 0.01, `FAC_SMOOTH_1` and `FAC_SMOOTH_2` 1.0, `PENALTY_STEPS` 2e6, and the shape of the sum |
| The observation contract | **Adopted.** `BOUND_ANG` 110 deg, `ANG_FACTOR` 0.1, a 30-entry joint history, 246 floats |
| The action semantics | **Adopted.** Eight outputs in [-1, 1], integrated into joint targets with `STEP_ANGLE` = 11 deg per step |
| `is_fallen()` | **Adopted**, reimplemented in place |
| `step()`, `reset()`, `randomize()` | **Replaced.** These are where all the differences below live |
| `train.py`, `enjoy.py`, the notebook | **Replaced** by `sim/train.py` and `sim/gait_stats.py` |

That is why this repository is not a fork. What was inherited is a design — the
URDF, the way the action space is carved up, the reward terms and their weights
— not a codebase. The runtime is new.

## 1. The observation is the *commanded* joint angle

This is the single most consequential difference, and everything else in the
loop is arranged around it.

The robot cannot report a measured joint angle while it is walking. Reading the
servo potentiometer requires cutting its PWM drive, so measurement and motion
are mutually exclusive. What the firmware's `V` token returns is `currentAng[]`
— the integer degrees the firmware last *commanded*.

Upstream integrates each action onto the *measured* joint state. Here the
command integrates onto itself:

```python
new_command = clip(round(command + action * STEP_ANGLE), lo, hi)
```

Integer degrees, because that is the resolution the firmware accepts, and
clipped per joint group. That command — not the physical angle PyBullet is
simulating — is what goes into the observation history. The simulator's measured
angles are used only for physics and for the reward.

The cost of this is stated plainly in
[05-training-story.md](05-training-story.md): servo tracking error under load is
invisible to the policy. The benefit is that the observation is the same
quantity in training and on hardware, which is the only reason the numbers can
be compared at all.

A second consequence: because the command has no physical anchor (unlike an
integration onto a measured angle, which self-corrects), it can wander. The
`shoulder_bound_deg` / `knee_bound_deg` clamps exist for that, and double as
servo protection on hardware.

## 2. Why `sim/` imports `robot/`

`sim/env.py` begins by putting `robot/` on `sys.path` and importing
`ObservationBuilder`, `BOUND_ANG`, `ANG_FACTOR`, `LENGTH_JOINT_HISTORY` and
`SIZE_OBSERVATION` from `robot/observation.py`. The dependency runs from the
simulator to the robot code, and it is meant to.

Every control step, the environment does not build an observation directly. It
manufactures exactly the telemetry the firmware would send — eight commanded
angles in hardware order as integers, yaw/pitch/roll and the gyro quantised to
0.1 units — and hands that to an `ObservationBuilder`. The same class the
PC-side driver instantiates. The same class
`firmware/OpenCatEsp32/src/policyObs.h` is a C port of.

So the quirks are shared rather than reconciled. Three of them are load-bearing:

- **Roll and the gyro are mirrored.** The firmware reports roll positive when
  the *left* side dips; PyBullet's frame (x forward, y left, z up) has roll
  positive when the right side dips. Pitch agrees between the two. The gyro's
  `gy` is inverted as well, because the firmware's Euler extraction negates the
  standard `asin` for pitch while its Madgwick filter integrates the raw gyro.
  Both were confirmed on the robot rather than derived: hand tilts gave
  `corr(d roll/dt, gx) = +0.96` (n=231) and `corr(d pitch/dt, gy) = -0.94`
  (n=230). `flip_roll=True`, the default, negates roll, `gx` and `gy`.
- **Yaw is discarded.** The IMU is a 6-axis part with no magnetometer, and its
  yaw drifted about 3.4 deg/s while the robot walked. The training environment
  always resets at yaw zero, so a drifting yaw would walk the observation out of
  the training distribution within seconds. `yaw_mode="zero"` is the default and
  the deployed setting.
- **The joint history advances on every second step.** Thirty entries therefore
  span 60 control steps, 1.5 s at 40 Hz — longer than one stride. Inherited from
  upstream and kept, because changing it would invalidate the whole reason the
  reward constants transfer.

The self-test at the bottom of `robot/observation.py` checks the quaternion
against `pybullet.getQuaternionFromEuler` (max abs difference 2.22e-16 over
seven cases), rather than trusting the formula.

Two later options widen the vector; both change its length, so a model trained
one way cannot be loaded the other way:

| Setting | Adds | Length |
|---|---|---|
| base | — | 246 |
| `gyro_z_in_obs` | `gz`, the yaw rate, as a third gyro channel | 247 |
| `phase_in_obs` | `sin` and `cos` of the gait phase clock | +2 |
| both (the bundled policies) | | **249** |

## 3. The control period: 40 Hz, because of the serial link

Upstream's loop runs at 80 Hz — its `opencat_gym_env.py` calls
`p.stepSimulation()` three times per environment step at PyBullet's default
1/240 s timestep, so one control step is 12.5 ms. This one runs at 40 Hz, and
the number came from a stopwatch rather than a preference.

The `V` round trip was measured under three configurations:

| Configuration | round trip p50 | p95 | sustained rate |
|---|---:|---:|---:|
| `V` + newline @115200 | 21–23 ms | 26–28 ms | 26.7 Hz |
| `V~` @115200 | 12.0 ms | 12.7 ms | 83.3 Hz |
| **`V~` @921600** | **8.1 ms** | **8.9 ms** | **121.7 Hz** |

The jump from the first row to the second is not bandwidth. Upper-case tokens in
this firmware take binary arguments and are terminated by `~`, not by a newline
(`moduleManager.h`, `read_serial()`); a newline-terminated `V` therefore waits
out the 10 ms serial timeout on every single round trip. Raising the baud rate
then removes about 3.8 ms of line time; the remaining ~8 ms is USB, host polling
and the device's own main loop, and does not shrink further with baud.

A 25 ms control period leaves the round trip using 32% of the budget. That is
the margin the rest of the loop — inference, command assembly, the `L` write —
has to live in. 40 Hz was chosen for that margin, and `dt` remains configurable
(20/25/30/40 Hz).

Physics runs `round(240 * dt)` substeps of `dt/n` each, about 4.2 ms, close to
PyBullet's own default rate.

## 4. Actuation latency is modelled, not ignored

The 8.1 ms round trip is not just a budget constraint; it is a delay in the
control loop, and the simulator reproduces it. A command issued in response to
an observation takes effect `latency` seconds into the period. Until then the
servos keep tracking the *previous* command:

```python
for _ in range(lat_sub):        # servos still on the old command
    self._substep()
self._apply_motors(new_command)
for _ in range(n_sub - lat_sub):
    self._substep()
```

`latency` defaults to 0.0081 — the measured p50 — and is validated to lie within
`[0, dt]`.

## 5. Domain randomization, anchored to measurements

Every randomization knob defaults to zero, so the base environment is
deterministic and the golden-rollout tests can demand exact agreement.
`sim/train.py --randomize` enables the profile below; the "measured" column is
where each number came from.

| Knob | `--randomize` value | Anchor |
|---|---|---|
| `rand_gain` | ±20% on motor force, per episode | — |
| `rand_mass` | ±10% on every link mass, per episode | — |
| `rand_latency` | ±2 ms, per step | round trip p50 8.1 / p95 8.9 ms |
| `rand_dt` | ±10% on the control period, per step | — |
| `imu_noise_deg` | ±0.2 deg on yaw/pitch/roll, per step | attitude stability at rest, ±0.2 deg |
| `gyro_noise_dps` | ±1 deg/s on gx/gy, per step | — |

Servo resolution needs no knob: commands are rounded to whole degrees on every
step, in simulation exactly as on the robot.

Beyond that profile, `Sim2RealConfig` carries randomizations that exist because
a specific failure was diagnosed on this specific robot, all off by default:

- `rand_gain_asym`, `rand_stiffness`, `rand_series_k` — per-*joint* asymmetry. A
  physical inspection found the right hind leg's shock-absorbing spring
  measurably stiffer than the other three, which a uniform gain cannot express.
- `series_k_nm_rad` — replaces the rigid position servo with spring-PD torque
  control, so joints sag under load the way the real linkage does.
- `slip_mu_s` / `slip_mu_k` / `slip_v_th` — stick-slip paw friction. A single
  Coulomb coefficient cannot say "grip drops once the paw starts sliding", which
  is what happened on an acrylic floor.
- `rand_pull_n`, `rand_push_n` — a constant horizontal pull (the USB cable hangs
  off one side and drags) and transient shoves.
- `rand_friction`, `rand_yaw_drift_dps` — ground friction, and a constant yaw
  bias rate of the kind measured at ~3.4 deg/s.

## 6. Reward shaping on top of the adopted terms

Upstream's penalties ramp in as `session_steps / 2e6`. Across 8 workers that
ramp reaches only about 0.125 over a 2 M-step run, which is cheap enough that a
policy can thrash the commands across the full ±110 deg range and still profit.
It does exactly that: an early run reached a roll peak-to-peak of 87 deg where
the real gait's is 14.5.

The knobs added on top, all defaulting to values that reproduce upstream
behaviour exactly:

| Knob | What it charges |
|---|---|
| `penalty_floor` | a minimum penalty coefficient, so smoothness and stability cost something from step one |
| `stability_scale`, `smooth_scale` | multipliers on the adopted stability and jerk terms |
| `forward_cap_mps` | caps the *rewarded* forward speed. Vibration-driven propulsion reached 0.45 m/s in simulation, a speed this robot cannot walk; backward motion still costs in full |
| `contact_penalty`, `contact_force_penalty` | non-paw links touching the ground, by count and by normal force. Upstream's `FAC_ARM_CONTACT` covers only the front arms, which is how the rear lower legs learned to drag |
| `imitation_weight`, `imitation_sigma_deg` | tracking the measured factory gait; see below |
| `paw_track_penalty`, `contact_track_penalty` | task-space tracking of the reference paw height and contact schedule |
| `hind_speed_penalty`, `front_stance_speed_penalty` | command speed above a deadband, on the hind joints and on front joints during stance |
| `yaw_rate_penalty` | the *stride-mean* signed yaw rate above 1 deg/s |
| `front_mirror_penalty` | front-pair asymmetry under the trot's half-period shift |
| `landing_penalty`, `swing_clearance_w`, `amp_penalty`, `pitch_penalty`, `stance_slip_penalty` | impact speed at touchdown, swing clearance, stride amplitude deficit, standing lean, stance slip |

The imitation term is the one that made the difference, and it is a *positive*
reward rather than a penalty:

```
r = imitation_weight * exp(-mean((command - reference(phase))^2) / sigma^2)
```

Standing still earns nothing from it, so it cannot cause the freeze that
penalty-only shaping did. The reference table comes from
`sim/extract_reference.py` reading `data/kwkF-baseline-7s.tsv`. Both bundled
policies use `imitation_weight=10.0`, `imitation_sigma_deg=25.0`, and
`rsi=true` — Reference State Initialization, which starts each training episode
at a random point on the reference cycle.

## 7. What the policy is

An SB3 PPO checkpoint with a `[256, 256]` actor, 249 inputs and 8 outputs for
the bundled policies. A standard `.zip`, so it loads with
`stable_baselines3.PPO.load` and nothing in this repository is needed to read
it.

Both bundled policies use `dt=0.025`, `latency=0.0081`, `yaw_mode="zero"`,
`penalty_floor=0.5`, `stability_scale=2.0`, `forward_cap_mps=0.1`,
`shoulder_bound_deg=(0, 90)` and `knee_bound_deg=(-30, 50)`. The full
configuration of each is in its `config.json`, and `gait_stats.py` prints it
before it evaluates.

## See also

- [03-physics-model.md](03-physics-model.md) — the other half of the sim-to-real
  gap: what the robot weighs and where
- [04-firmware.md](04-firmware.md) — the `V` token this document keeps
  referring to
