# 05 — Tethered inference

[日本語](ja/05-tethered-inference.md)

The middle of the three ways to run a policy: on the real robot, but with the
network still running on the PC. It needs the firmware of
[04-firmware.md](04-firmware.md) already on the board, and it is the stage where
a policy stops being a simulation result.

Run it before [06-onboard-inference.md](06-onboard-inference.md). Everything
that can go wrong with the observation, the sign conventions or the joint limits
goes wrong here too, and here you can print it, log it and stop it.

## The loop

`robot/run_policy.py` closes the loop at 40 Hz. Each step:

1. send `V~` and read back one line of 14 integers — eight *commanded* joint
   angles, then yaw, pitch, roll and the three angular rates;
2. feed them to `robot.observation.ObservationBuilder`, the same class
   `sim/env.py` imports, which produces the 246-, 247-, 248- or 249-float
   observation the policy was trained on;
3. run the network;
4. integrate the action into joint targets — `target += action × 11°`, clipped
   to the per-joint bounds from the model's `config.json`, rounded to whole
   degrees — and write them with the binary `L` token.

The integration base is the commanded angle `V` reports back, not a measured
one. That choice is what makes the simulator and the robot able to agree at all;
[07-environment-design.md](07-environment-design.md) explains why.

At 921600 baud the `V` round trip has a median of 8.1 ms, which is what makes a
40 Hz loop possible; a stock firmware needing two round trips would not fit.

## Running it

```bash
python robot/run_policy.py --model policies/02-straight/model.zip --serial COM4
```

**Hardware-gated**: the robot must be connected and its battery switched on.
There is no simulated stand-in for `--serial COM4` — use whatever port your OS
enumerates the robot as.

**Run the closed loop natively on Windows** — the Windows-side Python opens
`--serial COM4` directly. Launching it from a WSL shell through
`powershell.exe` is fine; what matters is that the serial I/O stays inside
Windows.

WSL2 cannot see a Windows COM port directly, so a COM↔TCP bridge
(`robot/scripts/bittle_bridge.ps1`) exists and `--host`/`--port` talk to it —
and early runs did use it. A same-model, same-condition comparison then
switched everything to native:

| Path | 200-step result | Cycle time |
|---|---|---|
| via the TCP bridge | 190/200, **10 misses** | median comparable, but spikes of ~50 ms |
| native Windows `--serial COM4` | **200/200, 0 misses** | p50 8.7 ms / p95 9.4 ms, max 8.9 ms over 200 |

The difference is in the tail, not the bandwidth: the medians barely differ,
but the bridge adds ~50 ms spikes, and in a 40 Hz loop with a 25 ms budget a
single spike is a dropped step. Every hardware run since that comparison is
native; the bridge remains for light, read-only use from WSL.

| Flag | What it is for |
|---|---|
| `--serial COMx` | direct serial connection |
| `--host`/`--port` | the TCP bridge (`robot/scripts/bittle_bridge.ps1`) instead — for reading from WSL; not for the closed loop (see below) |
| `--observe` | no motor commands at all; stream pitch/roll/gyro/quaternion so the IMU sign conventions can be checked by tilting the robot in your hands |
| `--dry-run` | the full pipeline including inference, but `L` is never sent |
| `--steps N` | how many control steps to run (default 400, i.e. 10 s) |
| `--log FILE` | TSV log: per-step cycle time, observation, action, targets |

**Suspend the robot for the first run of any new policy.** `--observe` first,
then `--dry-run`, then a suspended closed loop, then the floor. A wrong sign in
the observation is obvious when the robot is hanging and merely embarrassing
when it is not.

Battery on. On USB power alone the servos do not hold, and the result looks
like a policy that froze rather than a robot that was never powered.

## What this stage established here

`policies/01-imitation` ran four bench sessions over serial at 921600 baud, 200
to 400 steps each, on wood and on acrylic. All four completed at the commanded
40 Hz with **zero communication misses and zero IMU-gate events**, and per-step
cycle time held at a median of 9.8–10.4 ms against the 25 ms budget.

That establishes the loop, not the gait. Straightness was not evaluated in those
sessions, and nothing is claimed about it — see
[02-training.md](02-training.md) §6, which is explicit about which claims are
measured and which are not.

## Where to go next

- [06-onboard-inference.md](06-onboard-inference.md) — move the network onto
  the board and cut the cable
- [07-environment-design.md](07-environment-design.md) — why the observation is
  built from commanded angles
