# 01 — Installing

[日本語](ja/01-install.md)

Three parts. **Two Python environments** — the training side (`sim/`) and the
robot side (`robot/`) need different packages, so each venv lives next to its
code.

| | What for | Verified on |
|---|---|---|
| **1. Training-side Python** (`sim/.venv`) | Train policies and evaluate them in simulation. No hardware needed | WSL2 (Ubuntu 24.04) |
| **2. Robot-side Python** (`robot/.venv`) | Drive the robot | Windows |
| **3. Firmware toolchain** | Flash a policy onto the robot. Needs a Bittle X V2 with a BiBoard V1_0 and a USB cable | Windows |

**The right column means "this is where it was verified", not a requirement.**
On bare-metal Linux everything runs on Linux — `arduino-cli` ships Linux
(x86_64, ARM64, ARMv6/7) and macOS builds too, and the serial port is visible
as usual. The split here simply reflects that this project's host is
Windows + WSL2.

The two Python environments, though, are split for a substantive reason.
Training needs `pybullet`, and **pybullet publishes manylinux wheels only** —
on Windows it builds from a `.tar.gz` and needs a C++ toolchain. The robot side
never touches pybullet (`run_policy.py` loads a `model.zip` and runs the
network; `walk.py` sends one token), so it gets its own list,
[`requirements-robot.txt`](../requirements-robot.txt).

This document is only about getting the two toolchains in place. What to *run*
once they are is in the [README](../README.md)'s quick start, the test suites
are in [09-tests.md](09-tests.md), and the on-robot bring-up checks are in
[04-firmware.md](04-firmware.md).

---

## 1. Training-side Python

Tested with **Python 3.12.3**. The pinned versions are in
[`requirements.txt`](../requirements.txt).

**System packages first.** On Debian and Ubuntu:

```bash
sudo apt install python3.12-venv build-essential
```

`python3.12-venv` because `python3 -m venv` fails with "ensurepip is not
available" without it, and `build-essential` because `pybullet` builds from
source on Linux and needs a C++ compiler.

Then, from the repository root — the venv goes next to the training code, at
`sim/.venv` (the reason is in the next section):

```bash
python3 -m venv sim/.venv
. sim/.venv/bin/activate
pip install -r requirements.txt
```

`torch` is the large download here. `requirements.txt` points it at PyTorch's
CPU-only wheel index (`--extra-index-url .../whl/cpu`, package
`torch==2.13.0+cpu`) rather than the default PyPI build: everything in this
repository trains on CPU (`sim/train.py` pins `device="cpu"`), and the default
PyPI wheel would otherwise pull several GB of CUDA/cuDNN/triton packages that
are never used.

`make -C firmware/hosttest check` additionally needs a C++ compiler and `make`,
but no robot; on Debian and Ubuntu `build-essential` above already covers it.

---

## 2. Robot-side Python

The robot here is connected to the Windows side, so the Python that drives it
lives on Windows too. Tested with **Python 3.12.10**. If your robot is
connected to a Linux machine, do the same thing in a venv made with
`python3 -m venv robot/.venv`.

The venv goes next to the robot code, at `robot/.venv`:

```powershell
py -3.12 -m venv robot\.venv
robot\.venv\Scripts\activate
pip install -r requirements-robot.txt
```

### Why two venvs in two places

Not cosmetics. **If the repository is mounted from both Windows and WSL,
creating both venvs in the same directory breaks them.**

- A venv is platform-specific: Linux creates `bin/`, Windows creates
  `Scripts/`.
- There is exactly one `pyvenv.cfg` per directory, and its `home =` holds the
  **absolute path** of whichever side created it.

So with both in one `.venv/`, whichever is created second overwrites
`pyvenv.cfg` and breaks the first. The directory does not disappear, which
makes it easy to miss — you are left with `bin/` and `Scripts/` coexisting.

With `sim/.venv` and `robot/.venv` the collision cannot happen. Both are
covered by `.gitignore`'s `.venv/` rule, so neither can wander into a commit.
Putting a venv outside the repository (`%USERPROFILE%\venvs\bittle`, say)
works too — the point is simply not to share the location.

### Why the robot side has no pybullet

[`requirements-robot.txt`](../requirements-robot.txt) contains **neither
pybullet nor tensorboard.** That is intent, not an omission: the robot side
simulates nothing. It also means the Windows install is wheels all the way
down — no C++ toolchain needed.

---

## 3. Firmware toolchain

This is the part where a wrong version silently costs you a day, so the
versions are exact. Nothing here needs the robot yet —
what to *do* with the toolchain is in
[04-firmware.md](04-firmware.md).

### Versions

| Item | Version | Note |
|---|---|---|
| arduino-cli | 1.5.1 | `latest` redirects to release candidates; pin it |
| ESP32 core | 2.0.12 exactly | 2.0.13 and later do not boot on this board; 3.x is incompatible |
| ArduinoJson | 7.4.3 | the sketch uses the v7 `JsonDocument` API; 6.x will not compile |
| MU Vision Sensor 3 | 1.2.2 | not in the library index; install by hand from <https://github.com/mu-opensource/MuVisionSensor3> |

### Getting them

`arduino-cli` is a single executable. Take the pinned Windows build from the
GitHub releases page rather than `latest`, which redirects to release
candidates:

<https://github.com/arduino/arduino-cli/releases/tag/v1.5.1> —
`arduino-cli_1.5.1_Windows_64bit.zip`

Unzip it anywhere and either put it on `PATH` or pass its full path to
`flash.ps1 -ArduinoCli`. Then, from that executable:

```powershell
arduino-cli config init
arduino-cli core update-index --additional-urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli core install esp32:esp32@2.0.12 --additional-urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli lib install "ArduinoJson@7.4.3"
```

`arduino-cli core list` and `arduino-cli lib list` should then show exactly
those versions. The Arduino IDE works equally well; it is the versions that
matter, not the front end.

The MU Vision Sensor library is not in the index — download it from
<https://github.com/mu-opensource/MuVisionSensor3> and drop it in the Arduino
`libraries/` folder. It is required **even though the camera is disabled**:
`firmware/OpenCatEsp32/src/camera.h` includes `MuVisionSensor.h` outside the
feature guard, and `camera.h` is itself included unconditionally.

### One patch to the core

Append this to the `qio_qspi` variant of `sdkconfig.h` inside the installed
2.0.12 package (`qio_qspi` because the flash mode below is QIO):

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

### Serial port

Connect the robot's BiBoard V1 USB port straight to the PC's USB port with a
USB cable and the board enumerates as a USB serial port — a name like `COM4`
on Windows, `/dev/ttyUSB0` or so on Linux (the driver is CH343). The examples
use `COM4` only because this project's robot is connected to the Windows side.

Everything that talks to the robot — `flash.ps1`, the PowerShell helpers in
`robot/scripts/`, `robot/run_policy.py --serial`, `robot/walk.py --device` —
needs that port free. Stop any bridge or policy runner holding it open before
flashing.

WSL2 cannot see a Windows COM port directly. For read-only use, run
`robot/scripts/bittle_bridge.ps1` (a COM↔TCP bridge) on the Windows side and
point `run_policy.py --host/--port` at it. But **the 40 Hz closed loop runs
natively on Windows** (`--serial COM4`) — the why and the measurements are in
[05-tethered-inference.md](05-tethered-inference.md).

---

## Where to go next

In the order the work actually goes:

- [02-training.md](02-training.md) — train a policy
- [03-simulation-check.md](03-simulation-check.md) — watch it and measure it
  before it touches hardware
- [04-firmware.md](04-firmware.md) — what the firmware changes are, and how to
  build and flash it
- [05-tethered-inference.md](05-tethered-inference.md) — walk it with the PC in
  the loop
- [06-onboard-inference.md](06-onboard-inference.md) — move the network onto
  the board and cut the cable

Background, for when you want the why rather than the how:
[07-environment-design.md](07-environment-design.md) and
[08-physics-model.md](08-physics-model.md).
