# 04 — The firmware

[日本語](ja/04-firmware.md)

`firmware/OpenCatEsp32/` is Petoi's
[OpenCatEsp32](https://github.com/PetoiCamp/OpenCatEsp32) sketch, imported
verbatim at commit `1a01f09`, with this project's six changes stacked on top as
ordinary commits.

That is the whole delivery mechanism, and it is deliberate. There are no patch
files to apply in the right order and no vendored diff to keep in sync. The
history *is* the change list:

```bash
git log --follow firmware/OpenCatEsp32/src/imu.h
```

reads, newest first: the directory move, the gyro full-scale change, the
median-3 attitude filter, the import. `git log 291166d..HEAD -- firmware/`
gives all of them. If you need the changes as patch files — to apply them to a
different Petoi revision, or to review them one at a time — regenerate them:

```bash
git format-patch --stdout 291166d..8fbb6df -- firmware/ > firmware-changes.patch
```

`291166d` is the import commit and `8fbb6df` is the last one that changes
firmware *source*, so that range is exactly the seven patches: the six
changes below, plus a final commit that moves the sketch into
`firmware/OpenCatEsp32/` so the directory name matches the `.ino` basename
and `arduino-cli` will build it. `git log --follow` carries file history
across that move. (Commits after `8fbb6df` do touch files under
`firmware/` — regenerating `policyWeights.h` when the bundled policy
changed, and one comment-accuracy pass over `policyInfer.h`/`policyLoop.h`/
`policyObs.h` — but neither is a firmware change to package as a patch: the
first is 3.4 MB of generated weights, not source, and the second is prose.
The range stops at `8fbb6df` on purpose.)

## Why this revision and not the current one

The current Petoi `main` (build `B10_260607`) was flashed first and produced a
board whose roll estimate rotated at roughly 150 deg/s with the robot sitting
level and the gyro reading approximately zero. Accelerometer output was normal
(`az = +10.0`), and recalibrating with `gc` did not help. Switching to
`1a01f09` — the same generation as the factory firmware, `B10_250717` — put
pitch and roll back to 0.0 ±0.2 deg on the same board with the same calibration
values.

So: an attitude-estimation regression on this board, in that generation. If you
are reproducing this work, start from the same commit. The joint calibration
offsets live in NVS and survived every reflash.

## The six changes

### 1. `V` — one round trip returns the whole RL state

The stock firmware can report joint angles (`j`) or IMU state (`gp`), not both
in one exchange. A 40 Hz closed loop cannot afford two round trips, so `V`
(`T_RL_STATE`) returns one line of tab-separated integers: eight leg joint
angles in degrees, then yaw, pitch, roll and the angular rates, the latter
scaled by ten to stay integral.

Three details in this change matter more than the token itself:

- **The terminator is `~`, not a newline.** `moduleManager.h`'s `read_serial()`
  picks the terminator by case: `terminator = (token >= 'A' && token <= 'Z') ?
  '~' : '\n'`. Upper-case tokens take binary arguments. A newline-terminated
  `V` therefore blocks until the 10 ms serial timeout expires, on every step,
  and that single fact accounted for most of the original 21–23 ms round trip.
- **UART0 was raised to 921600.** All host-side tools open at that rate; the
  boot banner comes out at it too.
- **`V` had to be added to the skill-resume whitelist** in `reaction.h`. Any
  token not on that list stops skill playback, so the very first test froze the
  robot mid-walk with a single `V`. `j` was on the list; `V` obviously was not.

The reply is written with `snprintf` straight to the USB serial, rather than
through `printToAllPorts`, which had been mirroring every reply to the voice
module on Serial2.

Measured after this change:

| Configuration | p50 | p95 | sustained | share of a 25 ms tick |
|---|---:|---:|---:|---:|
| `V` + newline @115200 | 21–23 ms | 26–28 ms | 26.7 Hz | 93% |
| `V~` @115200 | 12.0 ms | 12.7 ms | 83.3 Hz | 48% |
| **`V~` @921600** | **8.1 ms** | **8.9 ms** | **121.7 Hz** | **32%** |

Of the 12.0 → 8.1 ms improvement, about 3.8 ms is line time for the 44-byte
reply. The remaining ~8 ms is USB, host polling and the device main loop, and
does not move with baud rate.

A separate finding, worth knowing before you poll a factory skill: high-rate
polling *slows the skill down*. At 58.6 Hz the `kwkF` stride stretched from
1458 ms to 1983 ms. At 15.8 Hz it measured 1409 ms — the same gait. Each token
costs the main loop about 4.5 ms. This does not affect the RL loop, which does
not use skill playback at all, but it does affect anyone capturing reference
data.

### 2. No low-battery melody on USB power

When the pack voltage reads below `NO_BATTERY_VOLTAGE2` (4.8 V), the robot is
being run from USB with the battery switch off, not running flat. In that case
the ten-second warning melody is suppressed. On USB alone the reading is about
2.2 V. Genuine low battery on a live pack (6.8–7.0 V on a 7.4 V pack) still
beeps, still prints `Low power:` and still triggers the rest posture.

This is a bench-comfort change, but the serial chatter it removes is real: the
host parser locates the data line by shape precisely because warnings and
exceptions interleave with replies.

### 3. Median-3 attitude filter on the `V` reply

Under walking vibration, pitch or roll would jump by ±48 to 90 degrees for a
single sample and come straight back — eight times in a 400-step run. A ±90 deg
excursion and return inside 25 ms is not physically possible for this robot, so
the transient is in the firmware's Euler estimation, not in the world.

`imu.h` keeps a three-sample ring of attitude at the IMU update rate and reports
the per-sample **median** in the `V` reply. Because the IMU updates faster than
`V` is polled, this removes the spike *before* sampling, at essentially zero
added delay — which is strictly better than a host-side gate that can only
suppress a spike it has already received.

What the firmware itself reads for balance and fall detection is the
*unfiltered* `ypr[]`. Only the `V` reply is filtered.

After flashing: `V~` answered 200 out of 200, p50 7.9 ms — unchanged.

### 4. Gyro full-scale range 250 → 2000 dps

`icm.init(200, 2, 250)` becomes `icm.init(200, 2, 2000)`.

At ±250 dps the gyro saturated on walking jerk, and a saturated gyro feeds a
Madgwick filter a lie, which is one of the sources of the pitch transients
above. Widening the range also removes clipping from the gyro *observation*,
which moves the hardware distribution towards the simulator's — the simulator
never clips.

Verification: hand-swinging the robot produced `gx` to ±490 and `gy` to ±440
dps, with 218 samples beyond the old limit; isolated pitch spikes went to zero;
at-rest standard deviation was 0.06 deg. The scale factor tracks the range
argument automatically.

**This change makes `gc` mandatory.** Gyro offsets are stored in NVS as raw LSB
counts, so they mean something different after the range changes. Recalibrate
with the robot flat and untouched.

### 5. `gz` as the `V` reply's fourteenth field

The yaw rate (`icm.gz_real * 10`, units of 0.1 dps) is appended. When a sequence
tag is in play it stays last, so a tagged reply has fifteen fields. The host
parser accepts 13, 14 and 15 fields, which keeps it compatible with firmware
from before this change.

`gz` is what made straight-line walking trainable; see
[05-training-story.md](05-training-story.md).

### 6. On-board inference — the `y` token

Three new headers, `policyInfer.h`, `policyObs.h` and `policyLoop.h`, plus the
generated `policyWeights.h`, plus token wiring:

| Token | Effect |
|---|---|
| `y` | start / stop on-board walking |
| `yt` | golden-vector self-test |
| `yq` | toggle telemetry |

All three work over Bluetooth as well as over USB serial, and that came for
free: `bleUart.h`'s `onWrite` sets the same `token` and fills the same `newCmd`
buffer that the serial reader does, so a token added to the dispatch is reachable
from both. `BT_BLE` stays defined in `OpenCat.h` for exactly this reason —
starting `y` over BLE is what makes an untethered run possible without a USB
cable in the frame. Write to the Nordic UART RX characteristic
(`6E400002-B5A3-F393-E0A9-E50E24DCCA9E`); the token is lower-case, so it is
newline-terminated. No BLE client is shipped here — any Nordic-UART terminal, or
Petoi's own mobile app, will do.

`policyLoop.h` is a state machine driven from `loop()`:
`kbalance` → gyro balance off → ramp to the training start pose → settle →
reset the observation history → run at 40 Hz, observing, inferring, integrating
the command and writing servo targets. It stops on the token again, or when
|pitch| or |roll| exceeds 60 degrees — the same fall criterion the simulator
terminates an episode on — and always hands the joints back through the rest
task.

It also ports the PC-side driver's attitude gate: a single-sample pitch or roll
jump greater than 30 degrees is treated as a glitch and the previous sample is
held, re-accepting after three consecutive gated steps. Median-3 catches
single-sample transients; this catches longer ones. A real fall moves at about
7 deg/step and passes through untouched.

`policyWeights.h` is generated by `sim/export_weights.py` and is about 3.4 MB of
text. It carries both a float32 and a float16 image of the weights, selected at
compile time by `-DPOLICY_F16`; biases are always float32. The default build is
float16.

#### Making it fit the tick

A 40 Hz tick is 25,000 µs, and inference has to leave room for the observation,
the servo writes and everything else the main loop does. First measurements on
hardware:

| Build | inference |
|---|---:|
| float16, naive | 30,400 µs |
| float32, naive | 29,129 µs |

The near-tie is the finding: float16 was not half the time of float32, so the
bottleneck was arithmetic, not flash bandwidth — a plain `-Os` loop with
per-element half decoding, around 55 cycles per multiply-accumulate.

`policyInfer.h` alone was optimised, inside a `#pragma GCC optimize("O3")`
block so nothing else in the sketch is affected, and with the arithmetic
unchanged in form:

- the dense-layer inner loop was split across eight accumulators, to break the
  dependency chain on an in-order FPU;
- the half-precision decode was made branchless — shift the 10-bit mantissa into
  float32 position, reinterpret, multiply by `0x1p112f` to fix the exponent bias
  and renormalise subnormals in one step, then reattach the sign. All 63,488
  finite half bit patterns were verified bit-identical to the previous
  branching decode. The exporter guarantees `|weight| < 65504`, so NaN and Inf
  cannot occur;
- the weight arrays were given `__attribute__((aligned(4)))` by the exporter and
  are read as `uint32_t` with `__builtin_assume_aligned`, because this core has
  no unaligned 32-bit load and the compiler otherwise only knew the rows were
  16-bit aligned.

Result: **22,826 µs**, a 25% reduction, and the golden error was *identical* to
before optimisation — which is what "bit-identical decode" is supposed to mean.

The bundled `02-straight` policy (`model-e4c90c25`, 249 inputs) measures
**24,082 µs** on hardware, roughly 0.9 ms of margin inside the 25,000 µs
budget, measured with **ESP32 core 2.0.12**. The `yt` self-test reported
`err 1.41e-04`, matching the host's float16 golden result exactly.

`model-e4c90c25` names that hardware session specifically, not the archive
in `policies/02-straight/` you'll find in this repository today: this
model's `.zip` was stripped of the exporting machine's path before
publishing, which changes its id (`sim/export_weights.py
policies/02-straight/model.zip` now reports `model-c8211f15`, the id the
committed `policyWeights.h` carries) without moving a single weight.

The float16 binary size moves by a few KB with the host OS and `arduino-cli`
version, even at the same ESP32 core, so here it is on both toolchains this
project has actually built with, each labelled:

| Toolchain | Binary | Sketch | RAM |
|---|---:|---:|---:|
| Windows, `arduino-cli` 1.5.1 | 1,599,136 bytes (81%) | 1,593,385 bytes (81%) | 54,992 bytes (16%) |
| Linux, `arduino-cli` 1.1.1 | 1,595,273 bytes (81%) | — | — |

The Windows row is `flash.ps1 -CompileOnly`'s own printout, compiling today's
`policies/02-straight` (`model-c8211f15`) — that command has been run and
verified by execution, on the toolchain [01-install.md](01-install.md) pins.
The Linux row is a clean-clone rebuild from an earlier session that did not
print a separate sketch/RAM line. If your build lands within a few KB of
whichever row matches your platform, that is this effect, not a wrong core.

Margin that thin is worth watching. If a tick overruns, the phase clock drifts
away from real time, and the phase is part of the observation. The telemetry
carries the measured inference time per step for exactly this reason.

A float32 build is available (`flash.ps1 -F32`) for an A/B, but at 29 ms it does
not fit a 40 Hz loop.

## The host-side goldens

This is what makes "the robot computes the same numbers it was trained on" a
claim you can check rather than one you have to believe.

```bash
make -C firmware/hosttest check
```

`firmware/hosttest/Makefile` compiles with `-I../OpenCatEsp32/src`. It is not a
reimplementation or a copy: it includes the *same headers the firmware
includes*, on the host, and runs them against vectors exported from Python.

| Test | Compares | Tolerance | Measured |
|---|---|---:|---:|
| `test_infer` | `policy_forward` against 8 SB3 `predict` outputs, float32 | 5e-4 | 1.192e-07 |
| `test_infer_f16` | the same, float16 weights | 5e-2 | 1.409e-04 |
| `test_obs` (gz) | `obs_step_gz` against `ObservationBuilder(use_gz=True)`, 10 steps | 1e-5 | 5.960e-08 |
| `test_obs` (notch) | the biquad against the PC-side driver's | 1e-4 | 5.722e-06 |
| `test_obs` (base) | `obs_step` against `ObservationBuilder`, 10 steps | 1e-5 | 4.899e-06 |

The two inference tolerances say different things. **5e-4** on the float32 path
is a numerical-noise budget: the C forward pass and PyTorch's should agree to
about float32 epsilon, and they do, three and a half orders of magnitude inside
it. **5e-2** on the float16 path is a quantisation budget, and it is loose on
purpose — it is a smoke test that quantisation did not destroy the network, not
an acceptance criterion. What actually accepts a float16 build is the gait: the
`gait_stats.py` envelope check, then the robot.

**1e-5** on the observation port is the strict one, and it is the important one.
The observation is where a sign error or an off-by-one in the history cadence
would hide, and neither would announce itself. The exported scenario is chosen
to hurt: reset tiling, the every-second-step history advance, the roll/`gx`/`gy`
sign flips, yaw being discarded, the gyro's rad × 0.1 scaling *and* its ±1 clip
(one step feeds ±700 dps specifically to hit it). The goldens come from
`sim/export_obs_golden.py`, which is deterministic, so `obs_golden.h` is
committed and only needs regenerating when `robot/observation.py` changes.

The chain, end to end, is: `robot/observation.py` defines the observation;
`sim/env.py` imports it, so training sees it; `sim/export_obs_golden.py` freezes
it into C test vectors; `policyObs.h` is compiled against those vectors on the
host; the robot flashes that same header; and `yt` re-runs the inference goldens
on the ESP32 itself and reports an error the host can be compared against.

## Building and flashing

See [01-install.md](01-install.md) for the toolchain versions, the required core
patch, the board settings and the flashing procedure.
