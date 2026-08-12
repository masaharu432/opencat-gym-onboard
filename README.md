# opencat-gym-onboard

[日本語](README.ja.md)

Reinforcement-learned walking for the Petoi Bittle X V2. A Stable-Baselines3 PPO
policy is trained in a PyBullet simulation and then runs as inference on the
BiBoard V1 (ESP32) the robot already carries.

## What works

The bundled `policies/02-straight` in simulation, and then the same policy on
the physical robot — on battery, no cable, no PC in the loop, started over
Bluetooth:

[![02-straight walking in simulation](docs/media/sim-02-straight.jpg)](docs/media/sim-02-straight.mp4)
[![Bittle walking untethered, side view](docs/media/onboard-untethered-side.jpg)](docs/media/onboard-untethered-side.mp4)
[![Bittle walking untethered, top-diagonal view showing the lit BLE LED and no USB cable](docs/media/onboard-untethered-topdiag.jpg)](docs/media/onboard-untethered-topdiag.mp4)

What those clips are evidence of:

- **In simulation**, 500 control steps at 40 Hz with no falls, 1.35 m covered
  at 0.108 m/s, and joint ranges, stride period and roll peak-to-peak all
  within tolerance of the measured stock gait (the walking gait that comes
  built into OpenCat).
- **On the robot, tethered**, the 40 Hz loop closes over serial with zero
  communication misses and a median cycle time of 9.8–10.4 ms against a 25 ms
  budget.
- **On the robot alone**, inference runs on the ESP32 in 24.1 ms against that
  same 25 ms budget, and the robot walked roughly 5 m in about 50 s with no
  breakdown.

The clips are short cuts; the numbers describe the whole runs. The 5 m
untethered walk produced no telemetry, so nothing quantitative is claimed about
its straightness — [docs/02-training.md](docs/02-training.md) §5–6 is explicit
about which claims are measured and which are not.

## The three stages

The same policy runs in three places, and you can walk them in that order.

**1. Training, in simulation.** `sim/train.py` trains PPO on
`BittleSim2RealEnv`, a PyBullet environment matched to the robot: 40 Hz control,
observations built from *commanded* joint angles, 8.1 ms of actuation latency,
measured mass properties, and a reward that imitates a capture of the robot's
stock gait — the walking gait built into OpenCat — captured on the real
robot. `sim/gait_stats.py` then rolls a trained policy and compares
it against that capture.
→ [docs/02-training.md](docs/02-training.md),
[docs/03-simulation-check.md](docs/03-simulation-check.md)

**2. Tethered inference, PC in the loop.** `robot/run_policy.py` closes the loop
over serial (or a TCP bridge). Each step it sends the `V` token, gets back the
eight commanded joint angles plus attitude and angular rates, builds the
observation, runs the network on the PC, and writes new joint targets back with
`L`. At 921600 baud the `V` round trip has a median of 8.1 ms, which is what
makes a 40 Hz loop possible at all.
→ [docs/04-firmware.md](docs/04-firmware.md),
[docs/05-tethered-inference.md](docs/05-tethered-inference.md)

**3. On-board inference, robot alone.** The firmware carries the policy weights
and runs the same network on the BiBoard V1 (ESP32). The `y` token starts and
stops walking with no PC in the loop — and because the sketch is OpenCat, that
token arrives over Bluetooth just as it does over USB serial: `bleUart.h` writes
into the same command buffer the serial reader does, so the new token became
BLE-reachable without any BLE work of its own. So the cable can come off
entirely.
→ [docs/06-onboard-inference.md](docs/06-onboard-inference.md)

The three agree numerically because they share one observation builder,
`robot/observation.py`. The simulator imports it, the PC-side driver imports it,
and the firmware's `policyObs.h` is a C port of it that is compiled and checked
against goldens exported from that same Python.

## Quick start

The same three stages, as commands. **Two Python environments** — training
(`sim/`) and robot (`robot/`) need different packages, so each venv lives next
to its code, at `sim/.venv` and `robot/.venv`.

The commands below are the **configuration this was verified on**: training on
WSL2, robot operation on Windows. That split is not a requirement — on
bare-metal Linux everything, robot side included, runs on Linux
(`arduino-cli` ships Linux builds too).

```bash
# 1. training side — WSL2 / Linux
sudo apt install python3.12-venv build-essential
python3 -m venv sim/.venv
. sim/.venv/bin/activate
pip install -r requirements.txt
```

```powershell
# 2. robot side — Windows
py -3.12 -m venv robot\.venv
robot\.venv\Scripts\activate
pip install -r requirements-robot.txt
```

The full version is [docs/01-install.md](docs/01-install.md) — the firmware
toolchain, why the robot side does not need pybullet, and why the two venvs
must not share a directory.

**1. Train.** **One training run gets you a robot that imitates the stock
gait and walks.**

```bash
python sim/train.py --config policies/01-imitation/config.json
```

That is the command that produced `policies/01-imitation`. Every run writes a
`config.json`, so handing one back reproduces that recipe; the bundled
policies' configs are those records. CPU-only, about 45 minutes for its 2M
steps on a 20-core machine with `--n-envs 14`. What comes out is a gait with no
falls over 500 steps, inside the stock-gait envelope, which held 40 Hz on the
real robot with zero missed exchanges. Flags written after `--config` win, so
adding `--steps 20000` gives a short trial of the same recipe.

**What comes after that — walking straight, landing symmetrically, front legs
that do not shake — is obtained by adding one penalty at a time on top of that
gait.** That is `policies/02-straight`. Training the same config from scratch
in one go falls over within 0.3–0.5 s in every condition, at 1M steps and at
2M alike (measured); trained in stages, it walks. **The model walking in the
clips above, and carried by the firmware, was trained exactly that way.** The
procedure is in [docs/02-training.md](docs/02-training.md) §8 (three stages,
4M total, about an hour and a half).

Training is deterministic: with the pinned versions in `requirements.txt` and
the same seed, you get the same weights (the procedure is verified by
execution — [docs/02-training.md](docs/02-training.md) §8). Different library
versions can change the result.

**If you would rather skip training**, both policies are already in
`policies/`, and everything below works against them unchanged.

**2. Check it in simulation.** No hardware needed:

```bash
python sim/gait_stats.py --model policies/02-straight/model.zip --video walk.mp4
python sim/gait_stats.py --model policies/02-straight/model.zip
```

```
model    : .../policies/02-straight/model.zip (sha256 c8211f15)
steps    : 500 at 40 Hz (12.5 s), falls: 0
reward   : 5996.9   forward: 1.35 m (0.108 m/s)

  metric                  policy           kwkF    tol  verdict
  shoulder range     5.0 .. 77.0   14.0 .. 75.0   20.0  ok
  knee range       -15.0 .. 33.0  -13.0 .. 33.0   20.0  ok
  stride period             1.45           1.46    0.5  ok
  roll p2p                 14.30          14.50   10.0  ok

verdict  : within kwkF envelope
```

Watch the video first, then read the numbers. A gait that merely farmed reward
— scraping on its knees, hopping, dragging a foot — can hide in the scalars
but is obvious in ten seconds of footage.
→ [docs/03-simulation-check.md](docs/03-simulation-check.md)

**3. Flash the matching firmware onto the robot.**

Connect the robot's **BiBoard V1 USB port to the Windows PC's USB port with a
USB cable**; the board then shows up as a COM port (`COM4` here). **Keep the
battery switch OFF** — with the servos unpowered, a half-written firmware
cannot move the robot. Run from Windows PowerShell:

```powershell
cd firmware
.\flash.ps1 -CompileOnly            # build only, print the size
.\flash.ps1 -Port COM4              # build and upload
```

→ [docs/04-firmware.md](docs/04-firmware.md) (the `V~` bring-up check is
there too)

**4. Walk it, tethered, with the PC in the loop.**

USB still connected, battery now ON. Suspend the robot for the first run.
From Windows PowerShell:

```powershell
python robot/run_policy.py --model policies/02-straight/model.zip --serial COM4
```

`--serial` takes whatever port your OS enumerates the robot as. **Run the
closed loop natively on Windows** — the Windows-side Python opens `--serial
COM4` directly.
→ [docs/05-tethered-inference.md](docs/05-tethered-inference.md)

**5. Run inference on the robot's own BiBoard V1 and walk untethered.**

Export the weights the simulation and the tethered run just validated into a
C header, then build and flash the firmware that includes it:

```bash
python sim/export_weights.py policies/02-straight/model.zip   # -> firmware/OpenCatEsp32/src/policyWeights.h
cd firmware; .\flash.ps1
```

Starting and stopping the walk is a single token, `y`, and it works over USB
and over Bluetooth alike. One example script is included; without `--seconds`
each run **toggles** (the firmware's `y` is itself a toggle, so there is no
separate start and stop), with it the robot walks that long and stops:

```bash
python robot/walk.py --device COM4              # USB; run again to stop
python robot/walk.py --device BT                # Bluetooth, found by name scan
python robot/walk.py --device BT --seconds 7    # walk 7 s, stop automatically
```

Only `--device` changes between transports; everything after it is shared.
Petoi's own mobile app works too — connect and register `y` as a custom
command.

→ [docs/06-onboard-inference.md](docs/06-onboard-inference.md) (the checks to
run right after flashing are there too)

Steps 3 onward need the hardware.

## Verified on

| Stage | Where it was run |
|---|---|
| Training and simulation | WSL2 (Ubuntu 24.04, Python 3.12.3), CPU-only. `requirements.txt` |
| Tethered inference, on-board walk control | Windows (Python 3.12.10). The Windows-side Python opens `--serial COM4` directly. `requirements-robot.txt` |
| Firmware build and flash | Windows, `arduino-cli` 1.5.1 with `esp32` core 2.0.12 |

The training side has never been run on Windows: `pybullet` publishes no
Windows wheel, so it would build from source there, and that path has not been
exercised — so no claim is made that it works.

**No GPU is used anywhere — not for training and not for inference.**
`sim/train.py` pins `device="cpu"`, `requirements.txt` deliberately installs the
CPU-only `torch` wheel rather than the default PyPI build, and the policy is
small enough (two hidden layers of 256) that inference runs on a PC CPU at
40 Hz in stage 2 and on a 240 MHz ESP32 in stage 3.

## Tests

Everything runs without the robot: 91 Python tests, and a C side that compiles
the same headers the firmware compiles and checks them against goldens.

```bash
make test
make -C firmware/hosttest check
```

What they check and how is in [docs/09-tests.md](docs/09-tests.md).

## Repository layout

| Path | What is there |
|---|---|
| `sim/` | Training. `env.py` (the environment), `train.py`, `gait_stats.py`, the two exporters, `extract_reference.py`, plus `models/`, `reference/` and `tests/` |
| `robot/` | PC side. `observation.py` (**the observation contract**), `run_policy.py` (the tethered closed loop), `walk.py` (start/stop the on-board walk over USB or BT), `probe.py`, and `scripts/` (PowerShell serial bridge and logging helpers) |
| `firmware/` | `OpenCatEsp32/` is Petoi's sketch with this project's changes on top; `hosttest/` compiles the on-board math on the host and checks it against Python goldens; `flash.ps1` builds and uploads |
| `policies/` | `01-imitation/` and `02-straight/`, each `model.zip` + `config.json` + `report.md` |
| `data/` | `kwkF-baseline-7s.tsv`, the 7 s capture of the stock gait the imitation reward is built from |
| `docs/` | The eight documents listed below |

`sim/env.py` imports `robot/observation.py`, not the other way round. That
direction is deliberate: what the robot can actually report defines what an
observation is, and the simulator conforms to it.

## Documentation

| Document | Contents |
|---|---|
In the order the work actually goes:

| Document | Contents |
|---|---|
| [docs/01-install.md](docs/01-install.md) | Install and set up: the Python environment, and where to get the pinned Arduino/ESP32 toolchain plus the board settings |
| [docs/02-training.md](docs/02-training.md) | Train: how this got from "PPO does not walk" to a robot walking straight on its own, with references |
| [docs/03-simulation-check.md](docs/03-simulation-check.md) | Check in simulation: watch the rollout, then measure it against the real stock gait |
| [docs/04-firmware.md](docs/04-firmware.md) | The firmware the robot needs: the `V` token, the IMU changes, and how to build and flash |
| [docs/05-tethered-inference.md](docs/05-tethered-inference.md) | Walk it with the PC in the loop, over serial or the TCP bridge |
| [docs/06-onboard-inference.md](docs/06-onboard-inference.md) | Move the network onto the ESP32, verify it over the wire, then cut the cable |
| [docs/09-tests.md](docs/09-tests.md) | The tests: 91 on the Python side, plus host-side goldens compiled from the firmware's own headers |

Background, for the why rather than the how:

| Document | Contents |
|---|---|
| [docs/07-environment-design.md](docs/07-environment-design.md) | What differs from upstream: commanded-angle observations, 40 Hz, the latency model, domain randomization, the reward-shaping knobs |
| [docs/08-physics-model.md](docs/08-physics-model.md) | Replacing the URDF's shape-derived inertia with measured mass properties |

Japanese: [README.ja.md](README.ja.md), and the same eight documents under
[docs/ja/](docs/ja/).

## Licence and attribution

MIT, Copyright (c) 2026 masaharu432 — see [LICENSE](LICENSE).

Third-party material, each with its own licence text kept in place:

- **[ger01d/opencat-gym](https://github.com/ger01d/opencat-gym)** (MIT,
  (c) 2021 ger01d) — the Bittle URDF, redistributed unmodified, and the reward
  design. This project is not a fork of opencat-gym; the environment is new
  code, and the reward constants and the `is_fallen()` criterion are credited
  where they are defined in `sim/env.py`.
- **[PetoiCamp/OpenCatEsp32](https://github.com/PetoiCamp/OpenCatEsp32)** (MIT,
  (c) 2021 Rongzhong Li) — the firmware sketch under `firmware/OpenCatEsp32/`,
  imported at commit `1a01f09` and then modified by the commits that follow the
  import. Its `LICENSE` stays at `firmware/OpenCatEsp32/LICENSE`, and the
  libraries Petoi redistributes inside `src/` keep their own licences.
- **[MarcHesse/bittle-mujoco](https://github.com/MarcHesse/bittle-mujoco)**
  (Apache-2.0) — `sim/models/bittle.xml`, the source of the measured mass
  properties.

See [NOTICE](NOTICE) for the details.
