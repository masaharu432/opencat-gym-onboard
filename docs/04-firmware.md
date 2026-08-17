# 04 — The firmware

[日本語](ja/04-firmware.md)

`firmware/OpenCatEsp32/` is Petoi's
[OpenCatEsp32](https://github.com/PetoiCamp/OpenCatEsp32) sketch, imported
verbatim at commit `1a01f09`, with this project's six changes stacked on top as
ordinary commits.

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
[02-training.md](02-training.md).

### 6. On-board inference — the `y` token

The change that runs the policy network on the ESP32 itself. Large enough to
have its own document: [06-onboard-inference.md](06-onboard-inference.md).


## Building and flashing

[01-install.md](01-install.md) pins the toolchain and the board settings; this
is the procedure once they are in place.

The connection is simple: **the robot's BiBoard V1 USB port, straight to the
PC's USB port, with one USB cable.** No hub, no programmer. The board appears
as a USB serial port (a name like `COM4` on Windows, `/dev/ttyUSB0` or so on
Linux), and that name is what `flash.ps1 -Port` takes. Flashing and all the
serial traffic afterwards go over this one cable.

`firmware/flash.ps1` (PowerShell, Windows) compiles and uploads in one step, on
purpose: uploading a binary that is older than the source is an easy and
expensive mistake. It refuses to start if `src/policyWeights.h` is missing, and
it prints the model id it is about to flash.

It resolves the sketch relative to its own location, but the examples below are
written from `firmware/`:

```powershell
cd firmware
.\flash.ps1 -CompileOnly            # build only, print the binary size
.\flash.ps1 -Port COM4              # build and upload
.\flash.ps1 -Port COM4 -ArduinoCli 'C:\tools\arduino-cli\arduino-cli.exe'
```

The script invokes `arduino-cli` by name, so it must be on `PATH` — if you
unpacked the pinned build into a directory instead, as
[01-install.md](01-install.md) suggests, pass the executable's full path as
`-ArduinoCli` (third example). Forgetting this is the script's most likely
first failure: PowerShell stops with `CommandNotFoundException` before the
compile starts.

Both paths have been verified by execution on Windows with `arduino-cli`
1.5.1: `-CompileOnly` enforced the weights-header precondition, printed the
model id it was about to flash, and produced a 1,599,136-byte binary; a full
`flash.ps1` upload then put that build on a robot, which passed `yt` and
walked — the measurements in
[06-onboard-inference.md](06-onboard-inference.md) are from that board.

The default build quantises the policy weights to float16 (`-DPOLICY_F16`);
`-F32` builds the full-precision variant, which is useful for an A/B but does
not fit the 40 Hz budget. Both are covered in
[06-onboard-inference.md](06-onboard-inference.md), which also explains where
`policyWeights.h` comes from.

**Flash with the battery switched off.** The servos are unpowered then, so a
half-written firmware cannot drive the robot. Switch the battery on only when
you intend the robot to move — on USB power alone the servos do not hold, which
looks like a policy that froze rather than a robot that was never powered.

### Bring-up check

Open a serial monitor at **921600 baud** and send:

```
V~
```

Note the terminator. Upper-case tokens take binary arguments and end with `~`,
not with a newline; sending `V` followed by a newline works but costs a 10 ms
timeout on every round trip (§1). A healthy reply is one line of 14
tab-separated integers: eight joint angles in degrees, then yaw, pitch, roll and
the three angular rates, the latter six scaled by ten to stay integral (the
joint angles are not scaled). That single line is the whole observation the
policy consumes, so a reply of the right shape is most of the bring-up.

**After any flash that changes the IMU configuration or the firmware
generation, recalibrate the gyro**: put the robot flat, hands off, and send
`gc`. The offsets in NVS are stored as raw LSB counts, so they do not survive
the full-scale-range change of §4.

## Where to go next

- [05-tethered-inference.md](05-tethered-inference.md) — walk the policy with
  the PC in the loop, over this firmware
- [06-onboard-inference.md](06-onboard-inference.md) — move the network onto
  the board and cut the cable
