#!/usr/bin/env python3
"""Build the opencat-gym observation vector from real-robot telemetry.

The trained policy expects exactly what `OpenCatGymEnv.step()` produced:

    observation = hstack(state_robot, angle_history)          -> 246 floats
      state_robot[0:4]  quaternion (x, y, z, w), PyBullet order
      state_robot[4:6]  angular velocity about x and y, rad/s * 0.1, clipped +-1
      angle_history     30 blocks of 8 joint angles, oldest first,
                        each normalised by BOUND_ANG = 110 deg

Three things make the real robot differ from the simulator, and each is handled
here rather than left to the caller.

**Quaternion scale.** The reference sim2real implementation feeds the policy a
quaternion scaled by pi/180. Its firmware prints `q * 1000` and the host does
`np.deg2rad(raw)[0:4] / 1000`, so a level robot's `qw = 1.0` arrives as 0.0175
and the orientation input is effectively dead. `deg2rad` is needed for the gyro,
which is in deg/s, but it must not touch the quaternion. See
`test_reference_bug_is_reproduced`.

**No quaternion from this IMU.** The board carries an ICM42670, whose driver
exposes only yaw/pitch/roll (in degrees, despite the header comment). The MPU6050
path the reference relied on returned a DMP quaternion. So the quaternion is
built here, and it must agree with `p.getQuaternionFromEuler` because that is
what generated the training data.

**Yaw is out of distribution.** `reset()` always spawns the robot at
`getQuaternionFromEuler([0, 0, 0])` and the reward only counts +x travel, so the
policy only ever saw yaw near zero. A 6-axis IMU has no magnetometer and its yaw
drifts freely, which would walk the observation out of the training distribution
within seconds. `yaw_mode` decides what to do about it; the default discards yaw.
"""

from __future__ import annotations

import math

import numpy as np

# ger01d/opencat-gym @12b39ff, opencat_gym_env.py:24-39 (BOUND_ANG,
# ANG_FACTOR, LENGTH_JOINT_HISTORY, SIZE_OBSERVATION). Defined once, here;
# sim/env.py imports these constants from this module rather than
# redefining them, so they cannot drift apart within this repo.
BOUND_ANG = 110           # deg; joint normalisation divisor
ANG_FACTOR = 0.1          # angular velocity scale before clipping
LENGTH_JOINT_HISTORY = 30
N_JOINTS = 8
SIZE_OBSERVATION = LENGTH_JOINT_HISTORY * N_JOINTS + 6   # 246

# Hardware joint order (firmware indices 8..15) -> simulation order.
# ger01d/opencat-gym-sim2real @18764ab, opencat_gym_env_sim2real.py:238-260
# (read_robot_state(), the HARDWARE -> SIMULATION mapping table):
#   HARDWARE --> SIMULATION: HARDWAREVECTOR[0, 4, 1, 5, 2, 6, 3, 7]
HW_TO_SIM = [0, 4, 1, 5, 2, 6, 3, 7]
SIM_TO_HW = [0, 2, 4, 6, 1, 3, 5, 7]

BOUND_ANG_RAD = math.radians(BOUND_ANG)


def ypr_to_quat(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Euler angles in degrees -> quaternion (x, y, z, w).

    Matches `pybullet.getQuaternionFromEuler([roll, pitch, yaw])`, which is the
    convention the training observations were generated with. Verified against
    pybullet itself in the self-test below rather than trusted from the formula.
    """
    r, p, y = math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    cr, sr = math.cos(r * 0.5), math.sin(r * 0.5)
    cp, sp = math.cos(p * 0.5), math.sin(p * 0.5)
    cy, sy = math.cos(y * 0.5), math.sin(y * 0.5)
    return np.array([
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ])


def parse_rl_state(reply: bytes | str, with_seq: bool = False):
    """Parse a reply to the `V` token into (joints_deg, ypr_deg, gyro_dps).

    The firmware emits one line of tab-separated integers -- eight leg joint
    angles in degrees, then yaw/pitch/roll and the angular rates, both scaled
    by 10 to stay integral. Field count depends on firmware generation and
    command mode:
      13  pre-gz plain V              (gx, gy)
      14  pre-gz + seq tag, OR the gz firmware's plain V (gx, gy, gz)
      15  the gz firmware + seq tag
    The 14-field ambiguity is harmless: a seq tag is only echoed when the
    host just sent one, and the gz firmware makes that reply 15 fields, so a
    14-field line is a seq echo exactly when the caller expects a seq.

    This function deliberately returns only (gx, gy): it is the reader for
    the 246-float observation contract, which has no yaw-rate channel. It
    does not fail on a gz-carrying reply, it just ignores the extra field.
    Both bundled policies DO use gz (`gyro_z_in_obs: true`, 249 inputs) --
    for those, use `parse_rl_state_gz` below, which returns gz separately.

    The board also echoes the token on its own line and may interleave
    unsolicited chatter (low-battery warnings, knock exceptions), so the
    line is located by shape rather than by position.

    with_seq=True returns (joints, ypr, gyro, seq) where seq is the last
    field of a 14/15-field line, None on a 13-field line. Returns None if no
    line carries 13-15 integers.
    """
    if isinstance(reply, bytes):
        reply = reply.decode("utf-8", errors="replace")
    for line in reply.splitlines():
        parts = [p for p in line.replace(",", "\t").split("\t") if p.strip()]
        if len(parts) not in (13, 14, 15):
            continue
        try:
            v = [int(p) for p in parts]
        except ValueError:
            continue
        joints = [float(x) for x in v[0:8]]
        ypr = [x / 10.0 for x in v[8:11]]
        gyro = [x / 10.0 for x in v[11:13]]
        if with_seq:
            return joints, ypr, gyro, (v[-1] if len(v) >= 14 else None)
        return joints, ypr, gyro
    return None


def parse_rl_state_gz(reply: bytes | str):
    """Like parse_rl_state but for gz-capable firmware (docs/04-firmware.md
    change 5: V carries gz).

    Returns (joints, ypr, gyro2, gz_dps, seq) where gyro2 stays (gx, gy) --
    the observation contract is unchanged; gz rides separately for logging
    and future use. Field counts: 14 = plain (last is gz), 15 = seq-tagged
    (gz then seq). A 13-field line (pre-gz firmware) yields gz None.
    """
    if isinstance(reply, bytes):
        reply = reply.decode("utf-8", errors="replace")
    for line in reply.splitlines():
        parts = [p for p in line.replace(",", "\t").split("\t") if p.strip()]
        if len(parts) not in (13, 14, 15):
            continue
        try:
            v = [int(p) for p in parts]
        except ValueError:
            continue
        joints = [float(x) for x in v[0:8]]
        ypr = [x / 10.0 for x in v[8:11]]
        gyro = [x / 10.0 for x in v[11:13]]
        gz = v[13] / 10.0 if len(v) >= 14 else None
        seq = v[14] if len(v) == 15 else None
        return joints, ypr, gyro, gz, seq
    return None


class ObservationBuilder:
    """Assembles the 246-vector across control steps, tracking joint history.

    yaw_mode:
      "zero"     discard the measured yaw and build the quaternion at yaw = 0.
                 Puts the observation at the centre of the training
                 distribution. Default.
      "relative" subtract the yaw seen at reset. Closer to what the simulator
                 actually shows (the robot may turn slightly while walking) and
                 tolerable because an episode is only 250 steps = 6.25 s at
                 40 Hz, over which gyro yaw drift stays small.
      "raw"      pass the measured yaw through. Included for comparison only --
                 expect the policy to degrade as yaw drifts.

    flip_roll:
      The firmware reports roll POSITIVE when the LEFT side dips (measured by
      hand on 2026-07-28: left-side-down -> roll +29, nose-down -> pitch +36).
      The training sim (pybullet, x forward / y left / z up) has roll positive
      when the RIGHT side dips, while pitch agrees (positive = nose down).
      The firmware's gy is ALSO inverted: its pitch extraction is minus the
      standard aerospace asin while Madgwick integrates the gyro directly, so
      firmware gy positive = nose-UP rate, the opposite of sim. Confirmed on
      the robot 2026-07-29 (hand pitch tilts, corr(d pitch/dt, gy) = -0.94,
      n=230); gx was confirmed the same way as roll (walking-log corr +0.93).
      With flip_roll=True (default) roll, gx and gy are all negated so the
      observation follows the simulation convention. Do not disable except to
      demonstrate the mismatch.
    """

    def __init__(self, yaw_mode: str = "zero", gyro_in_degrees: bool = True,
                 flip_roll: bool = True, use_gz: bool = False):
        if yaw_mode not in ("zero", "relative", "raw"):
            raise ValueError(f"unknown yaw_mode: {yaw_mode}")
        self.yaw_mode = yaw_mode
        self.gyro_in_degrees = gyro_in_degrees
        self.flip_roll = flip_roll
        # docs/04-firmware.md change 5 adds gz (yaw rate) as the V response's
        # 14th field. With use_gz the observation grows to 247: quat 0-3,
        # gx/gy/gz 4-6, joint history 7..246. Default off keeps the legacy
        # 246-dim contract bit-for-bit. gz is NOT flipped by flip_roll: the
        # caller (robot/run_policy.py: `gyro = [gyro[0], gyro[1], -gz]`)
        # already negates the firmware's raw gz before it reaches this
        # class, so flipping it again here would double-negate it. gx/gy
        # get no such pre-correction, so this class flips them below.
        self.use_gz = use_gz
        self.step_counter = 0
        self._yaw_ref: float | None = None
        self.angle_history = np.zeros(LENGTH_JOINT_HISTORY * N_JOINTS)

    # -- joint angles ----------------------------------------------------
    @staticmethod
    def normalise_joints(joint_deg_hw) -> np.ndarray:
        """8 hardware joint angles in degrees -> normalised, simulation order."""
        a = np.asarray(joint_deg_hw, dtype=float)
        if a.shape != (N_JOINTS,):
            raise ValueError(f"expected {N_JOINTS} joint angles, got {a.shape}")
        return np.deg2rad(a)[HW_TO_SIM] / BOUND_ANG_RAD

    def reset(self, joint_deg_hw, yaw_deg: float = 0.0) -> None:
        """Prime the history the way the reference does: tile the current pose.

        `jointAngles_history = np.tile(jointAngles, 30)` in
        ger01d/opencat-gym-sim2real @18764ab, opencat_gym_env_sim2real.py:139
        (reset()).
        """
        self.step_counter = 0
        self._yaw_ref = float(yaw_deg)
        self.angle_history = np.tile(self.normalise_joints(joint_deg_hw),
                                     LENGTH_JOINT_HISTORY)

    # -- assembly --------------------------------------------------------
    def _quat(self, yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
        if self.yaw_mode == "zero":
            yaw = 0.0
        elif self.yaw_mode == "relative":
            if self._yaw_ref is None:
                self._yaw_ref = yaw_deg
            yaw = yaw_deg - self._yaw_ref
        else:
            yaw = yaw_deg
        return ypr_to_quat(yaw, pitch_deg, roll_deg)

    def step(self, joint_deg_hw, ypr_deg, gyro_xy) -> np.ndarray:
        """One control step. Returns the 246-float observation (247 with
        use_gz).

        joint_deg_hw : 8 leg joint angles in degrees, hardware order
        ypr_deg      : (yaw, pitch, roll) in degrees, as the firmware reports
        gyro_xy      : angular velocity about x and y (deg/s unless
                       gyro_in_degrees=False); with use_gz, (x, y, z)
        """
        joints = self.normalise_joints(joint_deg_hw)

        # The simulator appends to the history on every 2nd step, so 30 entries
        # span 60 control steps -- 1.5 s at 40 Hz, longer than a gait cycle.
        self.step_counter += 1
        if self.step_counter % 2 == 0:
            self.angle_history = np.append(self.angle_history, joints)
            self.angle_history = np.delete(self.angle_history, np.s_[0:N_JOINTS])

        yaw, pitch, roll = (float(v) for v in ypr_deg)
        gyro = np.asarray(gyro_xy, dtype=float)
        want = (3,) if self.use_gz else (2,)
        if gyro.shape != want:
            raise ValueError(f"expected {want[0]} gyro values, got {gyro.shape}")
        if self.flip_roll:
            roll = -roll
            flip = np.ones_like(gyro)
            flip[0] = flip[1] = -1.0        # gz stays 1.0: caller already sign-corrected it, see use_gz above
            gyro = gyro * flip
        quat = self._quat(yaw, pitch, roll)
        if self.gyro_in_degrees:
            gyro = np.deg2rad(gyro)
        gyro = np.clip(gyro * ANG_FACTOR, -1.0, 1.0)

        obs = np.hstack((quat, gyro, self.angle_history))
        assert obs.shape == (SIZE_OBSERVATION + (1 if self.use_gz else 0),), \
            obs.shape
        return obs.astype(np.float32)


# ======================================================================
# Self-test. Run this file directly. Requires pybullet for the quaternion
# comparison; the rest runs without it.
# ======================================================================

def test_quaternion_matches_pybullet() -> None:
    import pybullet as p
    cases = [(0, 0, 0), (15, -10, 0), (0, 30, -45), (170, 5, -5),
             (-120, 44, 33), (90, 90, 90), (-179, -89, 179)]
    worst = 0.0
    for yaw, pitch, roll in cases:
        mine = ypr_to_quat(yaw, pitch, roll)
        theirs = np.asarray(p.getQuaternionFromEuler(
            [math.radians(roll), math.radians(pitch), math.radians(yaw)]))
        worst = max(worst, float(np.abs(mine - theirs).max()))
        assert np.allclose(mine, theirs, atol=1e-12), (
            f"ypr={yaw},{pitch},{roll}\n  mine  ={mine}\n  pybullet={theirs}")
        assert abs(np.linalg.norm(mine) - 1.0) < 1e-12
    print(f"  quaternion vs pybullet: max abs diff {worst:.2e} over "
          f"{len(cases)} cases, all unit norm")


def test_reference_bug_is_reproduced() -> None:
    """Show the reference pipeline collapses the quaternion, and that we do not.

    ger01d/opencat-gym-sim2real @18764ab, opencat_gym_env_sim2real.py:215
    (read_robot_state()):
        state_robot = np.deg2rad(np.fromstring(raw, sep='\\t'))
        state_robot = concat((state_robot[0:4]/1000, clip(state_robot[4:]*0.1)))
    with firmware printing q*1000 -> q * pi/180.
    """
    q = ypr_to_quat(0, 0, 0)                    # level: (0,0,0,1)
    firmware_prints = q * 1000
    reference = np.deg2rad(firmware_prints) / 1000
    assert abs(np.linalg.norm(q) - 1.0) < 1e-12
    ref_norm = float(np.linalg.norm(reference))
    assert abs(ref_norm - math.pi / 180) < 1e-9, ref_norm
    print(f"  reference pipeline turns |q|=1.0 into |q|={ref_norm:.4f} "
          f"(= pi/180); ours keeps 1.0")


def test_observation_shape_and_layout() -> None:
    b = ObservationBuilder(yaw_mode="zero")
    rest = [74, 74, 74, 74, -56, -56, -56, -56]
    b.reset(rest, yaw_deg=100.0)
    obs = b.step(rest, ypr_deg=(100.0, -3.4, -3.2), gyro_xy=(2.0, -1.0))

    assert obs.shape == (246,)
    # yaw_mode="zero" must ignore the 100 deg heading entirely; the default
    # flip_roll converts firmware roll (+ = left down) to sim roll (+ = right
    # down), negating roll and gx.
    expected_q = ypr_to_quat(0.0, -3.4, +3.2)
    assert np.allclose(obs[0:4], expected_q, atol=1e-6), obs[0:4]
    assert abs(float(np.linalg.norm(obs[0:4])) - 1.0) < 1e-6
    # gyro: deg/s -> flip gx and gy -> rad/s -> *0.1 -> clip
    assert np.allclose(obs[4:6], np.clip(np.deg2rad([-2.0, 1.0]) * 0.1, -1, 1))
    # history primed by tiling: every block equals the normalised rest pose
    block = b.normalise_joints(rest)
    for k in range(LENGTH_JOINT_HISTORY):
        assert np.allclose(obs[6 + k * 8: 14 + k * 8], block)
    print("  layout: quat[0:4] gyro[4:6] history[6:246], yaw discarded, "
          "history tiled at reset")


def test_history_updates_every_second_step() -> None:
    b = ObservationBuilder()
    rest = [0] * 8
    b.reset(rest)
    moved = [40, 0, 0, 0, 0, 0, 0, 0]
    o1 = b.step(moved, (0, 0, 0), (0, 0))     # step 1 -> no history update
    o2 = b.step(moved, (0, 0, 0), (0, 0))     # step 2 -> update
    newest = b.normalise_joints(moved)
    assert np.allclose(o1[-8:], np.zeros(8)), "step 1 must not touch history"
    assert np.allclose(o2[-8:], newest), "step 2 must append the newest pose"
    print("  history appends on even steps only, newest last")


def test_yaw_modes() -> None:
    rest = [0] * 8
    for mode, yaw_in, want_yaw in (("zero", 137.0, 0.0),
                                   ("relative", 137.0, 0.0),
                                   ("raw", 137.0, 137.0)):
        b = ObservationBuilder(yaw_mode=mode)
        b.reset(rest, yaw_deg=137.0)
        obs = b.step(rest, (yaw_in, 0, 0), (0, 0))
        assert np.allclose(obs[0:4], ypr_to_quat(want_yaw, 0, 0), atol=1e-6), mode
    # relative tracks drift away from the reference
    b = ObservationBuilder(yaw_mode="relative")
    b.reset(rest, yaw_deg=137.0)
    obs = b.step(rest, (145.0, 0, 0), (0, 0))
    assert np.allclose(obs[0:4], ypr_to_quat(8.0, 0, 0), atol=1e-6)
    print("  yaw_mode zero/relative/raw all behave as documented")


def test_joint_remap_is_an_involution_pair() -> None:
    a = np.arange(8)
    assert list(a[HW_TO_SIM][SIM_TO_HW]) == list(a), "HW/SIM remaps disagree"
    print("  HW_TO_SIM and SIM_TO_HW round-trip")


def test_parse_rl_state() -> None:
    """Feed it what the firmware actually emits, chatter and all."""
    joints = [74, 74, 74, 74, -56, -56, -56, -56]
    ypr10 = [1002, -34, -32]          # 100.2, -3.4, -3.2 deg
    gyro10 = [628, -20]               # 62.8, -2.0 deg/s
    line = "\t".join(str(x) for x in joints + ypr10 + gyro10)

    got = parse_rl_state(f"G\r\n{line}\r\nV\r\n".encode())
    assert got is not None, "clean reply must parse"
    j, y, g = got
    assert j == [74.0, 74.0, 74.0, 74.0, -56.0, -56.0, -56.0, -56.0], j
    assert y == [100.2, -3.4, -3.2], y
    assert g == [62.8, -2.0], g

    # Unsolicited output really happens: a low-battery warning and a knock
    # exception were both observed mid-command on this hardware.
    noisy = ("Low power: 2.21V. The robot won't move.\r\n"
             "EXCEPTION: Knocked\r\n"
             f"{line}\r\n"
             "ICM  -3.2  -3.4 100.2\t\r\nV\r\n")
    assert parse_rl_state(noisy) == got, "must find the line among chatter"

    # A 16-value 'j' reply must not be mistaken for a 13-value 'V' reply.
    j_reply = "=\r\n" + "\t".join(str(i) for i in range(16)) + "\r\n" \
              + "".join(f"{v},\t" for v in range(16)) + "\r\nj\r\n"
    assert parse_rl_state(j_reply) is None, "13-int shape must not match 'j'"
    assert parse_rl_state("") is None
    print("  parses the V reply, survives chatter, rejects a 'j' reply")


def test_parse_feeds_the_builder() -> None:
    """End to end: firmware bytes -> observation the policy can consume."""
    line = "\t".join(str(x) for x in
                     [74, 74, 74, 74, -56, -56, -56, -56, 1002, -34, -32, 628, -20])
    joints, ypr, gyro = parse_rl_state(line.encode())
    b = ObservationBuilder(yaw_mode="zero")
    b.reset(joints, yaw_deg=ypr[0])
    obs = b.step(joints, ypr, gyro)
    assert obs.shape == (SIZE_OBSERVATION,)
    assert np.allclose(obs[0:4], ypr_to_quat(0.0, -3.4, +3.2), atol=1e-6)
    assert np.allclose(obs[4:6], np.clip(np.deg2rad([-62.8, 2.0]) * 0.1, -1, 1))
    assert np.all(np.isfinite(obs))
    print("  firmware bytes -> 246-float observation, quaternion unit, yaw dropped, "
          "roll/gx/gy flipped to sim convention")


def test_roll_flip_matches_hand_measurement() -> None:
    """Physical checks: 2026-07-28, left side down read roll=+29 on the
    firmware, which must become NEGATIVE sim roll; nose down read pitch=+36,
    which stays positive; gx follows roll (walking-log corr +0.93).
    2026-07-29, hand pitch tilts: corr(d pitch/dt, gy) = -0.94 over 230
    samples -- firmware gy is a nose-UP rate, so gy flips too."""
    flipped = ObservationBuilder(yaw_mode="zero")
    raw = ObservationBuilder(yaw_mode="zero", flip_roll=False)
    rest = [0.0] * 8
    for b in (flipped, raw):
        b.reset(rest)
    o_f = flipped.step(rest, ypr_deg=(0.0, 36.0, 29.0), gyro_xy=(10.0, 5.0))
    o_r = raw.step(rest, ypr_deg=(0.0, 36.0, -29.0), gyro_xy=(-10.0, -5.0))
    assert np.allclose(o_f, o_r), "flip_roll must equal manual negation"
    assert np.allclose(o_f[0:4], ypr_to_quat(0.0, 36.0, -29.0))
    print("  left-side-down becomes negative sim roll; pitch untouched; "
          "gx and gy both flip")


def test_policy_accepts_it() -> None:
    """The real check: does the trained model consume this without complaint?

    Loads every bundled checkpoint under policies/*/model.zip (repo root);
    skips gracefully if none has been added yet. Each policy's config.json
    says whether it was trained with gyro_z_in_obs and/or phase_in_obs
    (imitG_1 onward); the observation built here must match, exactly as
    run_policy.py assembles it for the real robot: the builder's 246 (247
    with gz), then [sin 2*pi*phi, cos 2*pi*phi] appended when phase_in_obs,
    phi = 0 at the first policy step.
    """
    import json
    import pathlib
    from stable_baselines3 import PPO
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    candidates = sorted(repo_root.glob("policies/*/model.zip"))
    if not candidates:
        print(f"  SKIP: no policies/*/model.zip under {repo_root} "
              f"(bundled policies have not been added yet)")
        return
    for model_path in candidates:
        cfg_file = model_path.parent / "config.json"
        cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
        use_gz = bool(cfg.get("gyro_z_in_obs"))
        phase_in_obs = bool(cfg.get("phase_in_obs"))
        obs_dim = SIZE_OBSERVATION + (1 if use_gz else 0) + (2 if phase_in_obs else 0)

        model = PPO.load(str(model_path), device="cpu")
        exp = model.observation_space.shape
        assert exp == (obs_dim,), (
            f"{model_path}: policy wants {exp}, we build {obs_dim} "
            f"(gyro_z_in_obs={use_gz}, phase_in_obs={phase_in_obs})")

        b = ObservationBuilder(use_gz=use_gz)
        rest = [74, 74, 74, 74, -56, -56, -56, -56]
        b.reset(rest)
        gyro = (2.0, -1.0, 0.5) if use_gz else (2.0, -1.0)
        obs = b.step(rest, (100.0, -3.4, -3.2), gyro)
        if phase_in_obs:
            obs = np.concatenate([obs, [0.0, 1.0]])  # sin/cos of phi=0
        action, _ = model.predict(obs, deterministic=True)
        assert action.shape == (8,), action.shape
        assert np.all(np.isfinite(action))
        print(f"  {model_path.parent.name}: policy consumed a "
              f"{obs_dim}-float observation, action={np.round(action, 3)}")


if __name__ == "__main__":
    import warnings
    warnings.simplefilter("ignore")
    tests = [
        test_quaternion_matches_pybullet,
        test_reference_bug_is_reproduced,
        test_observation_shape_and_layout,
        test_history_updates_every_second_step,
        test_yaw_modes,
        test_parse_rl_state,
        test_parse_feeds_the_builder,
        test_joint_remap_is_an_involution_pair,
        test_roll_flip_matches_hand_measurement,
        test_policy_accepts_it,
    ]
    failed = 0
    for t in tests:
        print(f"{t.__name__}:")
        try:
            t()
        except Exception as e:            # noqa: BLE001
            failed += 1
            print(f"  FAIL {type(e).__name__}: {e}")
    print()
    print("all passed" if not failed else f"{failed}/{len(tests)} FAILED")
    raise SystemExit(1 if failed else 0)
