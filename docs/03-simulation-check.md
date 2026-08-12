# 03 — Checking a policy in simulation

[日本語](ja/03-simulation-check.md)

Training prints a reward curve. A reward curve does not tell you whether the
robot walks. Before a policy is allowed anywhere near the hardware it has to
clear two checks that are about the gait itself: watch it, and measure it
against the real robot.

Neither needs hardware.

## Watch it

```bash
python sim/gait_stats.py --model policies/02-straight/model.zip --video walk.mp4
```

`--video auto` names the file after the model and its hash
(`walk_<run>_<sha8>.mp4`) so clips do not get separated from what produced them.
`.gif` also works, by extension.

This is the cheapest bug detector in the repository. A policy that reward-hacked
its way to a high score — shuffling on its knees, hopping on two legs, dragging
a foot, cycling at double frequency — is instantly obvious in ten seconds of
video and can be invisible in the scalar reward. Look before you measure.

The two bundled policies' clips are in
[the README](../README.md) and in
[02-training.md](02-training.md) §5.

## Measure it

```bash
python sim/gait_stats.py --model policies/02-straight/model.zip
```

This rolls the policy for 500 control steps — 12.5 s at 40 Hz — and compares it
against `kwkF`, OpenCat's built-in stock gait as captured on hardware
(`data/kwkF-baseline-7s.tsv`):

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

What each line is for:

| Line | Why it is checked |
|---|---|
| `falls` | anything above 0 over 500 steps disqualifies the policy outright |
| shoulder / knee range | a gait that uses a range the real servos cannot reach in the time available will not transfer |
| stride period | the imitation reward targets the measured 1.470 s; a policy at half or double that is cycling wrong, not walking fast |
| roll p2p | the robot's body roll is where an unstable gait shows first; the measured baseline is 14.5 deg |

The verdict line is a screening test, not a certificate. It reports joint
ranges, stride and roll — **not heading**. A policy can sit inside the envelope
and still curve away steadily; that is exactly what happened here, and it is why
[02-training.md](02-training.md) §5 exists.

For contrast, the other bundled policy — same recipe without the straightness
terms — also lands within the envelope, but with a visibly larger roll
peak-to-peak (19.40 deg against 14.30):

```bash
python sim/gait_stats.py --model policies/01-imitation/model.zip
```

Both policies' numbers are recorded in their `report.md`.

## Where to go next

- [04-firmware.md](04-firmware.md) — put the matching firmware on the robot
- [02-training.md](02-training.md) — what the two bundled policies differ in,
  and what the difference did and did not establish
