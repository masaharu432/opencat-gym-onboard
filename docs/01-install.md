# 01 — Installing

[日本語](ja/01-install.md)

Two halves that can be installed independently:

- the **Python side**, which trains policies and evaluates them in simulation.
  No hardware needed.
- the **firmware side**, which puts a trained policy on the robot. Needs a
  Bittle X V2 with a BiBoard V1_0, a USB cable, and a Windows host for the
  Arduino toolchain.

Every section below ends with a command whose output tells you whether that
section worked.

---

## 1. Python side

Tested with **Python 3.12.3**. The pinned versions are in
[`requirements.txt`](../requirements.txt).

From the repository root:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

On Debian and Ubuntu, `python3 -m venv` needs the matching `venv` package
installed first (`apt install python3.12-venv`); without it the first command
fails with "ensurepip is not available". On Windows use
`py -3.12 -m venv .venv` and `.venv\Scripts\activate`.

`torch` is the large download here. `requirements.txt` points it at PyTorch's
CPU-only wheel index (`--extra-index-url .../whl/cpu`, package
`torch==2.13.0+cpu`) rather than the default PyPI build: everything in this
repository trains on CPU (`sim/train.py` pins `device="cpu"`), and the default
PyPI wheel would otherwise pull several GB of CUDA/cuDNN/triton packages that
are never used. `pybullet` builds from source on Linux, so a C++ compiler must
be present; on Debian and Ubuntu that is `build-essential`.

### Check

```bash
make test
```

`make test` runs the five self-executing test files — there is no pytest
dependency. It should end with `all passed` five times and exit 0. The last of
the five loads both bundled policies and pushes a freshly built observation
through them, so a clean run also proves that the checkpoints in `policies/`
match the observation builder:

```
test_policy_accepts_it:
  01-imitation: policy consumed a 249-float observation, action=[-0.058  1.    -0.567  0.809 -0.136  0.423 -0.047  0.348]
  02-straight: policy consumed a 249-float observation, action=[ 0.024  0.409 -0.374  0.267 -0.35   0.318 -0.123 -0.001]

all passed
```

`sim/tests/test_env.py` is the big one: 58 tests, four of which replay a golden
rollout and require exact agreement, not a tolerance.

If `make` is not available, run the same five files by hand — they are listed
in the [`Makefile`](../Makefile).

---

## 2. Try a bundled policy in simulation

Nothing to install; this uses what you already have.

```bash
python sim/gait_stats.py --model policies/02-straight/model.zip
```

This rolls the policy for 500 control steps (12.5 s at 40 Hz) and compares its
joint ranges, stride period and roll amplitude against `kwkF`, the robot's
factory walking gait as measured on hardware. The verdict line should read
`within kwkF envelope`. Add `--video walk.mp4` to also render the rollout.

### Check

```bash
python sim/gait_stats.py --model policies/01-imitation/model.zip
```

The other bundled policy, for contrast: same recipe without the straightness
terms. It also lands within the envelope, but with a visibly larger roll
peak-to-peak (19.40 deg against 14.30). Both policies' numbers are recorded in
their `report.md`.

---

## 3. A training smoke run

```bash
python sim/train.py --steps 20000 --name docs_smoke
```

PPO with 8 parallel environments. `--steps` is a lower bound: the rollout
buffer rounds it up, so 20,000 becomes 32,768. It writes
`sim/runs/docs_smoke_1/` containing `model.zip`, `config.json` and the
TensorBoard event file, and prints the `gait_stats.py` command for the model it
just wrote. `sim/runs/` is gitignored.

Twenty thousand steps is a plumbing test, not training — the result will not
walk. A real run is 1–2 M steps; see
[05-training-story.md](05-training-story.md) for what the bundled policies were
actually trained with.

### Check

The final lines name the artefacts (the elapsed time and rate are of course
whatever your machine does):

```
elapsed   : 46.6s for 32,768 steps (703 steps/s with 8 envs)
model     : .../sim/runs/docs_smoke_1/model.zip
config    : .../sim/runs/docs_smoke_1/config.json

evaluate the gait against the real kwkF baseline:
  ./gait_stats.py --model .../sim/runs/docs_smoke_1/model.zip --dt 0.025
```

---

## 4. On-board math, checked on the host

This needs a C++ compiler and `make`, but no robot. It compiles the very
headers the firmware compiles and runs them against goldens exported from
Python.

```bash
make -C firmware/hosttest check
```

Expected — five lines, all `PASS`:

```
policy_forward PASS: max abs err 1.192e-07 (tol 5.0e-04) over 8 vectors
policy_forward PASS: max abs err 1.409e-04 (tol 5.0e-02) over 8 vectors
obs port (gz) PASS: max abs err 5.960e-08 (tol 1.0e-05) over 10 steps
notch PASS: max abs err 5.722e-06 (tol 1e-4)
obs port PASS: max abs err 4.899e-06 (tol 1.0e-05) over 10 steps
```

The first two lines are the same forward pass built twice, float32 and float16.
What the tolerances mean, and why this is the check that makes "the robot
computes the same numbers as training" a testable claim rather than a hope, is
in [04-firmware.md](04-firmware.md).

---

## 5. Firmware side

Everything below needs the robot. It is also the part where a wrong version
silently costs you a day, so the versions are exact.

**Read [04-firmware.md](04-firmware.md) before flashing.** Reflashing replaces
the factory firmware; that document explains what the changes are and why.

### Toolchain

| Item | Version | Note |
|---|---|---|
| arduino-cli | 1.5.1 | `latest` redirects to release candidates; pin it |
| ESP32 core | 2.0.12 exactly | 2.0.13 and later do not boot on this board; 3.x is incompatible |
| ArduinoJson | 7.4.3 | the sketch uses the v7 `JsonDocument` API; 6.x will not compile |
| MU Vision Sensor 3 | 1.2.2 | not in the library index; install by hand from <https://github.com/mu-opensource/MuVisionSensor3> |

The MU Vision Sensor library is required even with the camera disabled:
`firmware/OpenCatEsp32/src/camera.h` includes `MuVisionSensor.h` outside the
feature guard, and `camera.h` is itself included unconditionally.

One patch to the ESP32 core itself, appended to the `qio_qspi` variant of
`sdkconfig.h` inside the installed 2.0.12 package (`qio_qspi` because the flash
mode below is QIO):

```c
#define CONFIG_DISABLE_HAL_LOCKS 1
```

### Board settings

No source edits are needed to select the board: `OpenCatEsp32.ino` already has
`#define BITTLE` and `#define BiBoard_V1_0`. In the Arduino IDE choose the
ESP32 Dev Module with:

| Setting | Value |
|---|---|
| Partition Scheme | **Minimal SPIFFS** |
| Flash Mode | QIO |
| Flash Frequency | 80 MHz |
| Flash Size | 4 MB |
| CPU Frequency | 240 MHz |
| PSRAM | disabled |
| Core Debug Level | none |
| Upload Speed | 921600 |

The partition scheme is not optional. The default scheme gives the application
1,310,720 bytes and the sketch does not fit; Minimal SPIFFS gives it 1,966,080.

As one `arduino-cli` FQBN, which is what `flash.ps1` uses:

```
esp32:esp32:esp32:UploadSpeed=921600,CPUFreq=240,FlashFreq=80,FlashMode=qio,FlashSize=4M,PartitionScheme=min_spiffs,DebugLevel=none,PSRAM=disabled
```

### The weights header

The build will not start without `firmware/OpenCatEsp32/src/policyWeights.h`.
It is generated from a checkpoint, and the copy in this repository is the one
for `policies/02-straight`. To regenerate it, or to point the firmware at a
different policy:

```bash
python sim/export_weights.py policies/02-straight/model.zip
```

The header carries both a float32 and a float16 image of the weights, the
network dimensions, the command-integration constants, a short content hash of
the model as `POLICY_MODEL_ID`, and eight golden (observation, action) pairs
that both the host tests and the robot's own self-test compare against.

### Build and flash

`firmware/flash.ps1` (PowerShell, Windows) compiles and uploads in one step, on
purpose: uploading a binary that is older than the source is an easy and
expensive mistake. It refuses to start if the weights header is missing, and it
prints the model id it is about to flash.

It resolves the sketch relative to its own location, but the examples below are
written from `firmware/`:

```powershell
cd firmware
.\flash.ps1 -CompileOnly            # build only, print the binary size
.\flash.ps1 -Port COM4              # build and upload
```

`-CompileOnly` needs only the toolchain above, not the robot, and has been
verified by execution on Windows with `arduino-cli` 1.5.1: it enforced the
weights-header precondition, printed the model id it was about to flash, and
produced a 1,599,136-byte binary (see [04-firmware.md](04-firmware.md) for
the toolchain-by-toolchain sizes). Uploading with `-Port COM4` and the
on-board `yt` self-test below are **hardware-gated** — they need the robot in
hand and remain unverified without it.

The default build quantises the weights to float16 (`-DPOLICY_F16`). `-F32`
builds the full-precision variant, which is useful for an A/B but does not fit
the 40 Hz budget on this hardware.

**After any flash that changes the IMU configuration or the firmware
generation, recalibrate the gyro**: put the robot flat, hands off, and send
`gc`. The offsets in NVS are stored as raw LSB counts, so they do not survive a
change of full-scale range.

### Check

Open a serial monitor at **921600 baud** and send:

```
V~
```

Note the terminator. Upper-case tokens take binary arguments and end with `~`,
not with a newline; sending `V` followed by a newline works but costs a 10 ms
timeout on every round trip. A healthy reply is one line of 14 tab-separated
integers: eight joint angles in degrees, then yaw, pitch, roll and the three
angular rates, the latter six scaled by ten to stay integral (the joint
angles are not scaled).

Then, to confirm the on-board policy:

```
yt
```

The self-test runs the eight golden vectors through the network on the ESP32
and prints the model id, the worst error against the goldens, and the
inference time in microseconds. The error must match what
`make -C firmware/hosttest check` reported for the float16 build on the host —
that agreement is the whole point of the golden vectors. On the bundled
`02-straight` policy the measured inference time was 24,082 µs against a
25,000 µs budget.

`y` alone starts and stops on-board walking. Have the robot on the floor with
its battery switched on, and keep a hand near it.

### PC-driven inference

The middle of the three ways to run a policy (see the [README](../README.md)):
not on-board, but not simulated either. `robot/run_policy.py` closes the loop
over a direct serial connection or the TCP bridge
(`scripts/bittle_bridge.ps1`), reading the `V` token, running the network on
the PC, and writing joint targets back with `L`:

```bash
python robot/run_policy.py --model policies/02-straight/model.zip --serial COM4
```

**Hardware-gated**: needs the robot connected and its battery on, and there is
no simulated stand-in for `--serial COM4` -- use whatever port your OS
enumerates the robot as. `--host`/`--port` talk to the TCP bridge instead, for
running this from WSL without `usbipd`.

---

## Where to go next

- [02-changes-from-opencat-gym.md](02-changes-from-opencat-gym.md) — what this
  environment does differently, and why
- [05-training-story.md](05-training-story.md) — how the bundled policies were
  arrived at
