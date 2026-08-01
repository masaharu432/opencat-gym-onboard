# 05 — How this policy was arrived at

[日本語](ja/05-training-story.md)

This is the reasoning trail, not a tutorial. It exists because the interesting
part of this project was not the algorithm — it is stock PPO — but the sequence
of things that had to be true before stock PPO produced a gait that survived
contact with a real robot.

---

## 1. Why plain PPO does not walk

Give the environment a forward-progress reward and let PPO run, and it does find
policies that move the robot forward. All of them are useless, in three
recognisable stages.

**It thrashes.** The action integrates into a joint command bounded at ±110
degrees, and with upstream's penalty schedule that whole range is nearly free.
Upstream ramps its smoothness and stability penalties as
`session_steps / 2e6`, which across eight parallel workers reaches only about
0.125 over a 2 M-step run. A policy can swing every joint across the full range
and still come out ahead. One such run reached a roll peak-to-peak of 87 degrees.
The real robot's normal walk is 14.5.

**It vibrates.** Suppress the thrashing and the next optimum is high-frequency
oscillation: the body chatters, contact friction rectifies the chatter into net
motion, and the reward is collected without anything resembling a step. In
simulation this reached 0.45 m/s — several times what this robot can actually
walk. It also does not transfer, because it is exploiting the contact model.

**It crawls.** Suppress that too and the policy stops using the legs as legs. It
drops onto the knees and shins and drags itself forward. Upstream's contact
penalty (`FAC_ARM_CONTACT`) only charges the two front arms, so the rear lower
legs are free to scrape — and on the real robot, they did.

The tempting response is more penalties. It does not work, and the failure mode
is specific: penalties are the only signal with a sign, so the policy is
balanced on a knife edge between thrashing and standing perfectly still.
Standing still scores zero, and zero beats a penalised gait, so runs would
converge to a frozen robot. Every penalty added to fix a degenerate gait pushes
the optimum further toward not moving at all.

What was missing was something *positive* to be rewarded for that was not raw
forward speed.

---

## 2. Imitating a reference motion

The Bittle ships with a hand-authored walking gait, `kwkF`, in its factory
firmware. It is an open-loop trajectory — it does not react to anything — but it
walks. So it can be used as an answer key.

`data/kwkF-baseline-7s.tsv` is a 7 s serial capture of the real robot walking
`kwkF`, logging the commanded joint angles. `sim/extract_reference.py` turns it
into a phase-averaged table:

```
$ python sim/extract_reference.py --mode joints --out sim/reference/gait_kwkF.json
samples : 98 over 6.9 s
period  : 1.470 s
table   : 64 x 8, shoulders 14..75 deg, knees -12..33 deg
phase 0 : [55.  6. 34. -6. 51.  4. 68. -1.] (nearest to the reset pose)
```

Sixty-four phase points across one 1.47 s stride, eight joints. The table is
rotated so that phase 0 is the pose nearest the environment's reset pose, which
means deployment can start at phase 0 and be consistent with training.

The reward is a Gaussian on the tracking error, and — importantly — it is
**positive**:

```
r_imit = imitation_weight * exp(-mean((command - reference(phase))^2) / sigma^2)
```

Both bundled policies use `imitation_weight = 10.0` and
`imitation_sigma_deg = 25.0`. Because standing still earns nothing from this
term, it cannot produce the freeze that penalty-only shaping did. The policy now
has something to do.

Two supporting pieces were needed before this actually converged:

- **A phase clock in the observation** (`phase_in_obs`): `sin` and `cos` of the
  gait phase, appended to the vector. It was added after two runs ignored the
  reference period entirely — the policy has no other way to know where in the
  cycle it is. The clock needs only the host's step counter and the reference
  period, so it stays realisable on hardware.
- **Reference State Initialization** (`rsi`): start each training episode at a
  random phase, with the joints on the reference at that phase, so every phase
  is experienced from step one instead of only the ones reachable from the rest
  pose. This is DeepMimic's technique [1]. It was added after four runs all
  converged to the same local optimum — a double-frequency trot with the
  tracking error pinned around 22 degrees regardless of weight and sigma, while
  an open-loop replay of the very same reference walked fine.

A second, task-space reference comes out of the same capture. Replaying the
joint table through the simulator and phase-averaging the paw heights gives a
reference *arc* for each foot:

```
$ python sim/extract_reference.py --mode paw-height --out sim/reference/pawh_kwkF.json
front paw height: max 8.5mm  median 0.0mm
duty per paw: [0.61, 0.63, 0.8, 0.79]
```

> **`--n-phase` caveat.** In `--mode paw-height`, `--n-phase` now sets the
> resolution of the *replayed* reference as well as the binning of the output.
> At the default 64 the output is byte-identical to that of the two separate
> scripts this tool replaced; at any other value it will differ from what those
> scripts produced, because a different number of phase points is being replayed
> through the plant, not merely re-binned afterwards.

Joint-space imitation at σ = 25 deg leaves a lot of freedom, and policies used
it to shrink their swing amplitude and scuff along the floor while still
scoring well. `paw_track_penalty` with `paw_track_below_only` charges a paw for
dipping *below* its reference arc and lets it fly higher for free, which fixed
the scuffing without inviting a new exploit.

Imitation as a reward is well-trodden ground: DeepMimic [1] for characters,
Peng et al. [2] for transferring animal motion capture to a quadruped, and
adversarial variants that learn the style term instead of hand-writing it
[3][4]. What is different here is only the source of the reference — not motion
capture and not another robot, but this robot's own factory firmware, recorded
through the same telemetry channel the policy will later observe. The reference
and the observation are the same quantity, in the same units, from the same
device.

---

## 3. What this robot cannot tell you

Here is the part that anyone reproducing this needs to read before they are
confused by their own results.

What the `V` token returns, and therefore what the policy can observe:

| Available | |
|---|---|
| 8 joint angles | **the commanded angle**, `currentAng[]`, integer degrees |
| attitude | yaw, pitch, roll, 0.1 deg |
| angular rate | `gx`, `gy`, `gz`, 0.1 deg/s |

| Not available | Why |
|---|---|
| measured joint angle | reading the servo potentiometer requires cutting its PWM drive; you can measure or you can move |
| joint velocity | follows from the above |
| foot contact | no contact sensors on this hardware |
| absolute heading | 6-axis IMU, no magnetometer; yaw drifted ~3.4 deg/s while walking |

The line that matters is the first one. **The robot reports the angle it was
told to go to, not the angle it reached.** The observation is a history of
*commands* plus IMU, not a history of joint states.

This project sits in the lineage of blind, proprioception-only legged
locomotion — Hwangbo et al. [5], Lee et al. [6], RMA [7], Siekmann et al. [8] —
in the sense that it uses no exteroception at all: no camera, no lidar, no
height map. But every one of those works has real joint encoders. Their
proprioception includes measured joint positions and velocities. Ours does not.

**The assumption here is therefore strictly stronger than theirs**, and the
price is specific: servo tracking error under load is invisible. When a leg
takes the robot's weight and the servo falls behind its command, or when the
linkage's shock-absorbing spring compresses, the observation does not change.
The policy sees the world it asked for, not the world it got. Anything the
policy learns about load, sag or a stalled joint, it learns indirectly through
the IMU or not at all.

This is not a small caveat. It is the reason several sim-to-real gaps in this
project were closed on the *plant* side rather than the observation side: the
series-elastic joint model (`series_k_nm_rad`), the per-joint stiffness
randomization (`rand_stiffness`), and the mass-property port in
[03-physics-model.md](03-physics-model.md) all exist to make the simulator sag
and tip the way the real robot does, precisely because the policy will never be
told that it is happening.

If you reproduce this on hardware with real encoders, you have more information
than this design assumes, and you should expect to do better.

One thing this constraint gives back: because the observed joint signal is a
command, it is *identical* in simulation and on the robot by construction. There
is no encoder noise model to get wrong, no calibration drift, and no
measurement-versus-command mismatch. That is what allows the host golden tests
in [04-firmware.md](04-firmware.md) to demand agreement to 1e-5.

---

## 4. "So why not just use the factory gait?"

The obvious objection, and it deserves a direct answer.

The factory gait is good. It walks, it is cheap, and the imitation reward is
built from it, so at best the policy reproduces it. If reproducing it were the
goal, the whole exercise would be pointless.

Imitation here is a *starting point*, not a destination. What it buys is a
policy that already occupies the right region of behaviour space — one that
looks like walking — which is the region penalty-only shaping could never reach
without freezing. From there you can add properties the open-loop gait
structurally cannot have, because it does not observe anything:

- it cannot correct a heading it does not measure;
- it cannot respond to a floor with different friction;
- it cannot react to being pushed, or to a cable dragging off one side;
- it cannot adjust when one leg's linkage is stiffer than the other three.

Every one of those was a real, observed failure on this robot. The first one is
the one this project actually closed, and it is the next section.

---

## 5. Holding a heading with the gyro

The imitation policies walked, and they turned. On one hardware run the yaw rate
went from about +10 deg/s in the first half to about −74 deg/s in the second: a
gait that starts straight and curves away. The causes were physical and
uninteresting — the USB cable hanging off one side, one hind spring stiffer than
the others, floor friction — and the point is that an open-loop gait has no
mechanism to care.

The first instinct was to penalise heading error directly, in the world frame.
That route was tried four times and killed forward progress every time. It is
easy to see why in hindsight: with yaw discarded from the observation, the
policy is being charged for a quantity it cannot see, and the only reliable way
to reduce a heading penalty you cannot observe is to stop moving.

So the yaw rate went into the observation instead. Firmware change 5 in
[04-firmware.md](04-firmware.md) adds `gz` as the `V` reply's fourteenth field;
`gyro_z_in_obs` adds it to the vector as a third gyro channel. Now the policy
can see the thing it is being asked to control. This is the same commanded-rate
tracking idea used since Tan et al. [9] and standard in massively-parallel
locomotion training [10], reduced to its simplest case: the commanded yaw rate
is always zero.

The penalty then needed one more idea to work. Charging the *instantaneous* yaw
rate does not train straight walking — it trains standing still. A trotting
quadruped yaws back and forth as a normal part of its gait: a healthy policy
here swung about ±21 deg/s instantaneously while its net heading held. Penalising
that charges the gait for being a gait, and both attempts collapsed to a policy
resting on its belly.

`yaw_rate_penalty` therefore charges the **stride-mean** signed yaw rate above a
1 deg/s deadband. Averaging over one stride cancels the gait's own oscillation
and leaves only net turning. `policies/02-straight` uses
`yaw_rate_penalty = 0.1`, together with `front_stance_speed_penalty = 0.5` and
`front_mirror_penalty = 0.5` — front-leg asymmetry shows up as a yaw torque, so
symmetry and straightness are the same problem approached from two sides.

`policies/01-imitation` and `policies/02-straight` are the same recipe with and
without those three terms, which is why both are bundled. Before and after,
in simulation:

[![01-imitation walking in simulation, no straightness terms](media/sim-01-imitation.jpg)](media/sim-01-imitation.mp4)
[![02-straight walking in simulation, with the yaw-rate and mirror penalties](media/sim-02-straight.jpg)](media/sim-02-straight.mp4)

These are illustrative, not a measurement — see the two caveats right after
the table below. In simulation:

| | 01-imitation | 02-straight |
|---|---:|---:|
| training steps | 2,000,000 | 1,000,000 |
| forward over 12.5 s | 1.01 m (0.081 m/s) | 1.35 m (0.108 m/s) |
| roll peak-to-peak | 19.40 deg | 14.30 deg |
| stride period | 1.46 s | 1.45 s |
| falls in 500 steps | 0 | 0 |

The measured factory gait's roll peak-to-peak is 14.5 degrees, so 02-straight's
14.30 sits closer to it than 01-imitation's 19.40.

Two things that table does **not** establish, and it is worth being explicit
about both. First, it shows no straightening: `gait_stats.py` reports joint
ranges, stride period and roll, not heading. Straightness was never evaluated
for `01-imitation` on hardware (its `report.md` says so), and the untethered
`02-straight` session produced no telemetry (§6), so there is no measured
before-and-after on the quantity the terms were added for. Second, the two runs
differ in training length as well as in reward — 2 M steps against 1 M — so the
roll difference cannot be cleanly attributed to the three added terms. What can
be said is that the recipe with the straightness terms produced a gait that
walked straight on hardware for about 5 m; what cannot be said is by how much
those terms improved anything.

---

## 6. Confirming it on the robot

Simulation numbers are a filter, not a result.

**Tethered, PC in the loop.** `policies/01-imitation` ran four bench sessions
over serial at 921600 baud, 200 to 400 steps each, on wood and on acrylic. All
four completed at the commanded 40 Hz with zero communication misses and zero
IMU-gate events; per-step cycle time held at a median of 9.8–10.4 ms against the
25 ms budget. That establishes the loop, not the gait: straightness was not
evaluated in those sessions, and nothing is claimed about it here.

**Untethered, robot alone.** `policies/02-straight` was exported into
`policyWeights.h`, flashed, and run from the `y` token with no USB connection —
triggered over Bluetooth. Inference measured 24.1 ms against the 25 ms budget,
and the on-device self-test's error matched the host's float16 goldens exactly.

On wood, a 7 s and a 9 s take both completed, walking straight; one take had a
single forward stumble around the 10 s mark, and a phase-desynchronisation
hypothesis for it was raised and then rejected after a subsequent clean 5 m
walk. On acrylic, four takes of 7.5 s completed without incident. The robot was
then driven continuously for roughly 5 m — about 50 s — with no breakdown.

Because the session was untethered there is no serial log, so there is no
quantitative stride-length or yaw-drift telemetry for it. What is written above
is what the run record states.

The full per-policy records are in
[`policies/01-imitation/report.md`](../policies/01-imitation/report.md) and
[`policies/02-straight/report.md`](../policies/02-straight/report.md).

---

## 7. What is not done

**Fall recovery.** The policy stops when |pitch| or |roll| exceeds 60 degrees
and hands the joints back to the firmware's rest posture. It cannot get up. A
learned recovery controller is a solved problem in the literature — as a
standalone skill [11], and as one mode among several in a multi-skill
controller [5] — but it needs a separate reward, a separate termination
condition, and probably a separate policy with a mode switch.

**Rough terrain.** Everything here was trained and tested on flat ground, and
the two floors it has seen are wood and acrylic. Blind locomotion over
challenging terrain has been demonstrated on much larger robots with encoders
[6][8], and with exteroception [12]. Whether the same is reachable on a 273.5 g
robot whose only proprioception is its own command history is genuinely open.

**Velocity and yaw-rate commands.** The straightness work is the degenerate case
of command tracking: the commanded yaw rate is fixed at zero and there is no
speed command at all. Generalising to a commanded (v, ω) [9][10] is the natural
next step, and the mechanism is already in place — `gz` is observed, and the
phase clock gives the policy a notion of gait timing to modulate.

**How far command-only proprioception can go.** The honest open question from
section 3. Everything achieved here was achieved without a single measured joint
angle. Where the ceiling of that is — how much of the encoder-based literature
transfers, and how much of the gap has to be paid for on the simulator side
instead — is not something this project answers.

---

## References

[1] X. B. Peng, P. Abbeel, S. Levine, M. van de Panne, "DeepMimic:
Example-Guided Deep Reinforcement Learning of Physics-Based Character Skills,"
*ACM Transactions on Graphics* (SIGGRAPH 2018), vol. 37, no. 4, art. 143, 2018.
doi:10.1145/3197517.3201311, arXiv:1804.02717

[2] X. B. Peng, E. Coumans, T. Zhang, T.-W. E. Lee, J. Tan, S. Levine,
"Learning Agile Robotic Locomotion Skills by Imitating Animals," *Robotics:
Science and Systems (RSS) XVI*, 2020. doi:10.15607/RSS.2020.XVI.064,
arXiv:2004.00784

[3] X. B. Peng, Z. Ma, P. Abbeel, S. Levine, A. Kanazawa, "AMP: Adversarial
Motion Priors for Stylized Physics-Based Character Control," *ACM Transactions
on Graphics* (SIGGRAPH 2021), vol. 40, no. 4, art. 144, 2021.
doi:10.1145/3450626.3459670, arXiv:2104.02180

[4] A. Escontrela, X. B. Peng, W. Yu, T. Zhang, A. Iscen, K. Goldberg,
P. Abbeel, "Adversarial Motion Priors Make Good Substitutes for Complex Reward
Functions," *IEEE/RSJ International Conference on Intelligent Robots and Systems
(IROS)*, 2022, pp. 25–32. doi:10.1109/IROS47612.2022.9981973, arXiv:2203.15103

[5] J. Hwangbo, J. Lee, A. Dosovitskiy, D. Bellicoso, V. Tsounis, V. Koltun,
M. Hutter, "Learning agile and dynamic motor skills for legged robots,"
*Science Robotics*, vol. 4, no. 26, eaau5872, 2019.
doi:10.1126/scirobotics.aau5872, arXiv:1901.08652

[6] J. Lee, J. Hwangbo, L. Wellhausen, V. Koltun, M. Hutter, "Learning
quadrupedal locomotion over challenging terrain," *Science Robotics*, vol. 5,
no. 47, eabc5986, 2020. doi:10.1126/scirobotics.abc5986, arXiv:2010.11251

[7] A. Kumar, Z. Fu, D. Pathak, J. Malik, "RMA: Rapid Motor Adaptation for
Legged Robots," *Robotics: Science and Systems (RSS) XVII*, 2021.
doi:10.15607/RSS.2021.XVII.011, arXiv:2107.04034

[8] J. Siekmann, K. Green, J. Warila, A. Fern, J. Hurst, "Blind Bipedal Stair
Traversal via Sim-to-Real Reinforcement Learning," *Robotics: Science and
Systems (RSS) XVII*, 2021. doi:10.15607/RSS.2021.XVII.061, arXiv:2105.08328

[9] J. Tan, T. Zhang, E. Coumans, A. Iscen, Y. Bai, D. Hafner, S. Bohez,
V. Vanhoucke, "Sim-to-Real: Learning Agile Locomotion For Quadruped Robots,"
*Robotics: Science and Systems (RSS) XIV*, 2018.
doi:10.15607/RSS.2018.XIV.010, arXiv:1804.10332

[10] N. Rudin, D. Hoeller, P. Reist, M. Hutter, "Learning to Walk in Minutes
Using Massively Parallel Deep Reinforcement Learning," *Proceedings of the 5th
Conference on Robot Learning (CoRL 2021)*, PMLR vol. 164, pp. 91–100, 2022.
arXiv:2109.11978

[11] J. Lee, J. Hwangbo, M. Hutter, "Robust Recovery Controller for a
Quadrupedal Robot using Deep Reinforcement Learning," arXiv:1901.07517, 2019.
(preprint; no peer-reviewed version)

[12] T. Miki, J. Lee, J. Hwangbo, L. Wellhausen, V. Koltun, M. Hutter,
"Learning robust perceptive locomotion for quadrupedal robots in the wild,"
*Science Robotics*, vol. 7, no. 62, eabk2822, 2022.
doi:10.1126/scirobotics.abk2822, arXiv:2201.08117
