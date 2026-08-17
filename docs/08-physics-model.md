# 08 — The physics model

[日本語](ja/08-physics-model.md)

The URDF this project inherited describes the robot's *shape* well and its
*mass distribution* not at all. Every link carries a mass and a zero inertia
tensor, which means PyBullet quietly computes the inertia from the collision
primitives instead. The links are boxes and cylinders, so what it computes is
the inertia of a box.

That matters more than it sounds. The Bittle's head is a lump of servo and
electronics hanging off the front, and its battery sits low under the belly.
Neither exists in the inherited model: the torso is one 111 g box with its
centre of mass at its geometric centre, and the battery is a 68 g box at the
joint origin. A model like that will not fall forwards the way the real robot
does, will not bounce the way it does, and will not agree with it about how
hard it is to lift the front legs.

What is missing comes from another model of the same robot, built in far more
detail. `sim/models/port_inertia.py` converts the mass properties of a MuJoCo
model built from weighed parts into this URDF's links and frames, and writes
`sim/models/bittle_esp32_v2inertia.urdf`. Masses, centres of mass and inertia
tensors only — it changes nothing else.

## Where the numbers come from

They are taken wholesale from
[MarcHesse/bittle-mujoco](https://github.com/MarcHesse/bittle-mujoco)
(Apache-2.0), a MuJoCo model of the same robot built from weighed parts — every
number this project needs is already in it. That is why its `bittle.xml` is
redistributed here as `sim/models/bittle.xml`, and it has exactly one use: input
to the porting script. Nothing at runtime reads it.

## What the port produces

Run it from `sim/models/`:

```bash
python port_inertia.py
```

It prints the mapping, the before/after tables and a verification report, and
writes the new URDF. It is deterministic — re-running it reproduces the
committed file byte for byte.

| Link | old mass | new mass | new CoM in link frame [mm] |
|---|---:|---:|---|
| torso | 111 g | **138.5 g** | (+9.3, −0.7, +5.7) |
| battery | 68 g | **55 g** | (−17.2, 0, −30.9) |
| upper leg ×4 | 5 g | **6 g** | (+4.5, 0, −21.9) |
| lower leg ×4 | 17 g | **13.5 g** | (−5.0, ±15.9, −6.2) |
| paw ×4 | 0.5 g | 0.5 g | origin |
| **total** | **269.0 g** | **273.5 g** | matches the weighed 273.5 g |

Two entries carry most of the physics.

**The torso gains a head.** 138.5 g is the 77 g base plus an 18.7 g head plus
four 10.7 g shoulder servos, and the head sits 66 mm forward. The result is a
torso centre of mass **9.3 mm forward** of the geometric centre — a lever the
old model did not have.

**The battery moves down.** It is lighter than assumed (55 g, not 68 g) but its
centre of mass sits at −30.9 mm inside a link whose joint is at −15 mm in the
torso frame, so it ends up at −45.9 mm rather than −15 mm. That is the bulk of
the correction that drops the whole-body centre of mass.

The inertia tensors go from all-zero (i.e. shape-derived) to explicit values.
For the torso:

| axis | old (shape-derived) | new (measured) |
|---|---:|---:|
| roll, `ixx` | 6.29e-05 | 1.64e-04 |
| **pitch, `iyy`** | **1.06e-04** | **4.17e-04** |
| yaw, `izz` | 1.61e-04 | 4.91e-04 |

Pitch inertia rises by about a factor of four. The head at 66 mm and the
shoulder servos at ±60 mm are long levers, and pitch is the axis that governs
forward tipping and bounce — the two failure modes this project spent the most
time on.

## What it does to the robot's behaviour

The script loads both URDFs and reports, so these are outputs, not predictions:

| | old | new |
|---|---|---|
| whole-body CoM at the start pose | (−9.2, −0.0, 62.3) mm | (−7.6, −0.4, **58.1**) mm |
| base height after standing 3 s | 74.0 mm | 79.5 mm |
| attitude after standing 3 s | (0.0, −0.1, 0.0) deg | (−1.5, **−6.1**, −1.4) deg |

The new model settles nose-down by 6.1 degrees. That is not a defect — it is
the head's weight, and the real robot leans too. The old model stood level
because it had no head.

## Kinematics were deliberately left alone

The MJCF and the URDF disagree slightly about where the joints are: shoulder x
at ±52.5 mm against the URDF's ±55, shoulder y at ±48.5 against ±50, and the
upper leg segment 46.0 mm long against the URDF's 45.0. **None of that was
ported.** The link frames, joint axes and limits are exactly as inherited. Only
`<inertial>` elements changed.

The reason is that a change of kinematics invalidates every trained policy and
every reference table at once, while a change of inertia does not touch the
observation or the action at all. Keeping the two separable is worth more than
one millimetre of link length. The discrepancies are printed by the script so
they are on the record rather than lost.

Four judgement calls the script makes, all reported in its output:

1. **Frames.** The MJCF's torso frame puts the shoulder joint plane at
   z = +0.022; the URDF puts it at z = 0. Everything in the torso frame is
   shifted by (0, 0, −0.022).
2. **The head.** Read as a body-local position, the MJCF's head inertial
   position lands at x = 114 mm, z = +91 mm — outside the robot. Read as mesh
   vertex coordinates (i.e. in the torso frame) it lands at (66, −5.4, 32.9) mm,
   which is where the head is. The second reading is used.
3. **The shank tensor.** The MJCF's shank inertia has its long axis along the
   joint axis, which is physically impossible for a shank. It is recomputed
   instead as a slender rod: 2.8 g (3.3 g less the 0.5 g paw), 50 mm long.
4. **Leg orientation.** The MJCF carries no body rotations — every frame is
   parallel to the torso. At zero pose its legs point backwards horizontally
   while the URDF's point straight down, so leg inertias are rotated about y to
   bring the segment direction onto the link's −z (−75 deg for the upper
   segment, 39.8 deg for knee-to-foot).

## The trap

PyBullet ignores inertia tensors in a URDF unless you ask for them:

```bash
python sim/train.py --urdf models/bittle_esp32_v2inertia.urdf --file-inertia
```

Without `--file-inertia` (`use_file_inertia` in `Sim2RealConfig`), the loader
silently recomputes inertia from the collision shapes and the entire port has no
effect. There is no warning. You get a training run that looks exactly like a
run of the new model and behaves exactly like the old one.

The two flags belong together. `Sim2RealConfig` defaults to
`urdf_path="models/bittle_esp32.urdf"` and `use_file_inertia=False`, which
reproduces the inherited behaviour bit for bit — that is what the golden-rollout
tests in `sim/tests/test_env.py` pin down.
