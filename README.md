# opencat-gym-onboard

[日本語](README.ja.md)

Reinforcement-learned walking for the Petoi Bittle X V2. The policy is trained
with Stable-Baselines3 PPO in a PyBullet simulation, and then runs as inference
on the robot's own ESP32.

## What it does

The same policy runs in three places, and you can walk them in that order.

**1. In simulation.** `sim/gait_stats.py` rolls a trained policy in
`BittleSim2RealEnv` for 500 control steps and compares the result against a
measurement of the robot's own factory walking gait:

```
$ python sim/gait_stats.py --model policies/02-straight/model.zip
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

**2. On the real robot, driven by a PC.** `robot/run_policy.py` closes the loop
over serial (or a TCP bridge). Each step it sends the `V` token, gets back the
eight commanded joint angles plus attitude and angular rates, builds the
observation, runs the network, and writes new joint targets back with `L`. At
921600 baud the `V` round trip has a median of 8.1 ms, which is what makes a
40 Hz loop possible at all.

**3. On the robot alone.** The firmware carries the policy weights and runs the
same network on the BiBoard V1 (ESP32) the robot already has. The `y` token
starts and stops walking, with no PC in the loop — and because the sketch is
OpenCat, that token arrives over Bluetooth just as it does over USB serial:
`bleUart.h` writes into the same command buffer the serial reader does, so the
new token became BLE-reachable without any BLE work of its own. So the cable
can come off entirely. Measured on hardware: 24.1 ms of inference against the
25 ms budget of a 40 Hz tick, untethered, running the `02-straight` policy
(`model-e4c90c25` — that id names the hardware session, not the archive shipped
here; see [docs/04-firmware.md](docs/04-firmware.md) for why they differ).

The three agree numerically because they share one observation builder,
`robot/observation.py`. The simulator imports it, the PC-side driver imports it,
and the firmware's `policyObs.h` is a C port of it that is compiled and checked
against goldens exported from that same Python. See
[docs/02-changes-from-opencat-gym.md](docs/02-changes-from-opencat-gym.md).

## Seeing it walk

The claim in point 3 above is the one nobody can check by reading code: no
tether, no PC in the loop, inference running on the robot's own ESP32. Here it
is on battery, started over Bluetooth, running `policies/02-straight`:

[![Bittle walking untethered, side view](docs/media/onboard-untethered-side.jpg)](docs/media/onboard-untethered-side.mp4)
[![Bittle walking untethered, top-diagonal view showing the lit BLE LED and no USB cable](docs/media/onboard-untethered-topdiag.jpg)](docs/media/onboard-untethered-topdiag.mp4)

Measured on that run: 24.1 ms of inference against the 25 ms budget of a 40 Hz
tick, and roughly 5 m covered in about 50 s with no breakdown. Both clips are
short cuts from that session; the numbers above describe the whole run, not
just the clip.

The two training-time simulations behind `01-imitation` and `02-straight` —
the before/after of adding the straightness terms — are in
[docs/05-training-story.md](docs/05-training-story.md), next to the numbers
they illustrate.

## Quick start

Two policies are bundled, so neither hardware nor training is needed to see
something run:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
make test
python sim/gait_stats.py --model policies/02-straight/model.zip
```

Full instructions, firmware side included, are in
[docs/01-install.md](docs/01-install.md).

## Repository layout

| Path | What is there |
|---|---|
| `sim/` | Training. `env.py` (the environment), `train.py`, `gait_stats.py`, the two exporters, `extract_reference.py`, plus `models/`, `reference/` and `tests/` |
| `robot/` | PC side. `observation.py` (**the observation contract**), `run_policy.py`, `probe.py`, and `scripts/` (PowerShell serial bridge and logging helpers) |
| `firmware/` | `OpenCatEsp32/` is Petoi's sketch with this project's changes on top; `hosttest/` compiles the on-board math on the host and checks it against Python goldens; `flash.ps1` builds and uploads |
| `policies/` | `01-imitation/` and `02-straight/`, each `model.zip` + `config.json` + `report.md` |
| `data/` | `kwkF-baseline-7s.tsv`, the 7 s capture of the factory gait the imitation reward is built from |
| `docs/` | The five documents listed below |

`sim/env.py` imports `robot/observation.py`, not the other way round. That
direction is deliberate: what the robot can actually report defines what an
observation is, and the simulator conforms to it.

## Documentation

| Document | Contents |
|---|---|
| [docs/01-install.md](docs/01-install.md) | Python environment and firmware toolchain, each section ending in a command that tells you whether it worked |
| [docs/02-changes-from-opencat-gym.md](docs/02-changes-from-opencat-gym.md) | What differs from upstream: commanded-angle observations, 40 Hz, the latency model, domain randomization, the reward-shaping knobs |
| [docs/03-physics-model.md](docs/03-physics-model.md) | Replacing the URDF's shape-derived inertia with measured mass properties |
| [docs/04-firmware.md](docs/04-firmware.md) | The `V` token, the IMU changes, and on-board inference |
| [docs/05-training-story.md](docs/05-training-story.md) | How this got from "PPO does not walk" to a robot walking straight on its own, with references |

Japanese: [README.ja.md](README.ja.md), and the same five documents under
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
