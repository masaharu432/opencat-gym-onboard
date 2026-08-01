#!/usr/bin/env python3
"""Tests for BittleSim2RealEnv, the training env matched to the real V-token loop.

Run directly:

    python sim/tests/test_env.py

Self-running, like robot/observation.py (no pytest dependency). PyBullet keeps
one connection per process, so every test builds its env, uses it, and closes
it before the next one starts.

What is being pinned down, in terms of the measured real-robot facts:

- the joint observation is the *commanded* angle (currentAng), integer degrees,
  integrated on the previous command -- never the simulator's measured angle
- the observation vector is byte-for-byte what robot/observation.py builds from
  the same telemetry, yaw discarded by default
- the control period is dt = 1/40 s by default (V~ @921600: p50 8.1 ms round
  trip) and configurable (20/25/30/40 Hz)
- the serial round trip (~8.1 ms) is modelled: a command takes effect `latency`
  seconds after the observation it responded to was captured
- domain randomization (actuator gain, latency, mass, IMU noise) is
  configurable and seeded
"""

from __future__ import annotations

import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent          # sim/tests
sys.path.insert(0, str(HERE.parent.parent / "robot"))   # observation contract
sys.path.insert(0, str(HERE.parent))                    # sim/

import numpy as np  # noqa: E402

from observation import (  # noqa: E402
    ObservationBuilder, SIZE_OBSERVATION, ypr_to_quat,
)
from env import (  # noqa: E402
    BittleSim2RealEnv, ReferenceGait, Sim2RealConfig, MOTOR_FORCE,
    START_POSE_DEG,
)

import pybullet as p  # noqa: E402


REST_ACTION = np.zeros(8, dtype=np.float32)


def make(cfg: Sim2RealConfig | None = None) -> BittleSim2RealEnv:
    return BittleSim2RealEnv(config=cfg or Sim2RealConfig())


# ----------------------------------------------------------------------
def test_spaces_and_reset() -> None:
    env = make()
    try:
        obs, info = env.reset(seed=0)
        assert env.action_space.shape == (8,)
        assert env.observation_space.shape == (SIZE_OBSERVATION,)
        assert obs.shape == (SIZE_OBSERVATION,)
        assert obs.dtype == np.float32
        assert np.all(np.isfinite(obs))
        # reset pose is upstream's: shoulders/hips 50 deg, elbows/knees 0
        assert list(env.command_deg) == [50, 0, 50, 0, 50, 0, 50, 0]
        # quaternion of a level robot at yaw 0
        assert np.allclose(obs[0:4], [0, 0, 0, 1], atol=1e-3), obs[0:4]
    finally:
        env.close()
    print("  spaces 8 -> 246, reset pose 50/0, level quaternion")


def test_command_integration_is_exact_integer_degrees() -> None:
    """New command = previous *command* + action*STEP_ANGLE, rounded, clipped.

    The real loop integrates on currentAng (what V returns), never on a
    measured angle, and the firmware only takes integer degrees.
    """
    env = make()
    try:
        env.reset(seed=0)
        cmd0 = env.command_deg.copy()
        action = np.array([1.0, -1.0, 0.5, -0.5, 0.25, 0.0, 1.0, -1.0])
        env.step(action)
        want = np.clip(np.round(cmd0 + action * 11), -110, 110)
        assert np.array_equal(env.command_deg, want), (env.command_deg, want)
        assert env.command_deg.dtype.kind == "i", env.command_deg.dtype

        # second step integrates on the *new* command, not on physics
        cmd1 = env.command_deg.copy()
        env.step(action)
        want2 = np.clip(np.round(cmd1 + action * 11), -110, 110)
        assert np.array_equal(env.command_deg, want2)

        # saturation at +-110 like BOUND_ANG
        for _ in range(30):
            env.step(np.ones(8))
        assert env.command_deg.max() == 110
    finally:
        env.close()
    print("  command integrates on itself, integer degrees, clipped at 110")


def test_telemetry_joints_are_the_command() -> None:
    """V returns currentAng: telemetry joints == command, in hardware order."""
    env = make()
    try:
        env.reset(seed=0)
        env.step(np.array([1.0, 0, 0, 0, 0, 0, 0, 0]))
        t = env.last_telemetry
        hw = np.asarray(t["joints_hw_deg"], dtype=float)
        # builder maps hw -> sim with HW_TO_SIM = [0,4,1,5,2,6,3,7]
        sim = hw[[0, 4, 1, 5, 2, 6, 3, 7]]
        assert np.array_equal(sim, env.command_deg.astype(float)), (sim, env.command_deg)
        assert np.array_equal(hw, np.round(hw)), "V carries integers only"
    finally:
        env.close()
    print("  telemetry joints == command, hardware order, integers")


def test_obs_replays_through_the_observation_builder() -> None:
    """The env's observation must be exactly what the real pipeline builds.

    Log the raw telemetry the env produced, replay it through a *fresh*
    ObservationBuilder (the code that runs against the robot) and require
    identical observations, step by step -- *including the reset observation*.

    The deployment contract this pins down: at episode start the robot player
    polls V once, calls `builder.reset(joints, yaw)` and then
    `builder.step(...)` on that same telemetry to form the first observation.
    Only public ObservationBuilder calls; if the env assembled its reset obs
    any other way, the history parity would silently diverge on the robot.
    """
    env = make()
    try:
        obs0, _ = env.reset(seed=3)
        t0 = env.last_telemetry
        b = ObservationBuilder(yaw_mode="zero")
        b.reset(t0["joints_hw_deg"], yaw_deg=t0["ypr_deg"][0])
        replay0 = b.step(t0["joints_hw_deg"], t0["ypr_deg"], t0["gyro_dps"])
        assert np.array_equal(obs0, replay0), "reset obs != builder contract"

        rng = np.random.default_rng(7)
        for k in range(7):
            action = rng.uniform(-1, 1, 8)
            obs, *_ = env.step(action.astype(np.float32))
            t = env.last_telemetry
            replay = b.step(t["joints_hw_deg"], t["ypr_deg"], t["gyro_dps"])
            assert np.array_equal(obs, replay), f"step {k}: env obs != builder replay"
    finally:
        env.close()
    print("  env observation == ObservationBuilder replay of its own telemetry")


def test_yaw_is_discarded_by_default() -> None:
    """yaw_mode='zero': even a robot facing 30 deg off must observe yaw 0."""
    env = make()
    try:
        env.reset(seed=0)
        pos, _ = p.getBasePositionAndOrientation(env.robot_id)
        p.resetBasePositionAndOrientation(
            env.robot_id, pos, p.getQuaternionFromEuler([0, 0, math.radians(30)]))
        obs, *_ = env.step(REST_ACTION)
        yaw = p.getEulerFromQuaternion(obs[0:4])[2]
        assert abs(yaw) < math.radians(1.0), f"yaw leaked into obs: {math.degrees(yaw)}"
        assert abs(env.last_telemetry["ypr_deg"][0] - 30) < 3, "telemetry keeps raw yaw"
    finally:
        env.close()

    env = make(Sim2RealConfig(yaw_mode="raw"))
    try:
        env.reset(seed=0)
        pos, _ = p.getBasePositionAndOrientation(env.robot_id)
        p.resetBasePositionAndOrientation(
            env.robot_id, pos, p.getQuaternionFromEuler([0, 0, math.radians(30)]))
        obs, *_ = env.step(REST_ACTION)
        yaw = p.getEulerFromQuaternion(obs[0:4])[2]
        assert abs(math.degrees(yaw) - 30) < 3, f"raw mode must keep yaw, got {math.degrees(yaw)}"
    finally:
        env.close()
    print("  yaw zeroed in obs by default, kept with yaw_mode='raw'")


def test_telemetry_uses_firmware_sign_convention() -> None:
    """The firmware reports roll POSITIVE when the LEFT side dips (measured on
    the robot 2026-07-28; observation.py flips roll and gx back to the sim frame,
    flip_roll=True default). The env's telemetry must therefore be emitted in
    the FIRMWARE convention, so that after the builder's flip the observation
    matches the simulation's physical truth. If the env leaked sim-convention
    roll into the builder, every trained policy would see mirrored roll on the
    robot -- and every internal replay test would still pass."""
    env = make()
    try:
        env.reset(seed=0)
        pos, _ = p.getBasePositionAndOrientation(env.robot_id)
        # right side dips: sim roll positive
        p.resetBasePositionAndOrientation(
            env.robot_id, [pos[0], pos[1], 0.12],
            p.getQuaternionFromEuler([0.35, 0, 0]))
        obs, *_ = env.step(REST_ACTION)

        true_roll = math.degrees(p.getEulerFromQuaternion(
            p.getBasePositionAndOrientation(env.robot_id)[1])[0])
        assert true_roll > 5, f"robot should still be rolled right, got {true_roll}"

        tel_roll = env.last_telemetry["ypr_deg"][2]
        assert abs(tel_roll + true_roll) < 1.0, (
            f"telemetry roll must be firmware-convention (= -sim): "
            f"sim {true_roll:.1f}, telemetry {tel_roll:.1f}")

        obs_roll = math.degrees(p.getEulerFromQuaternion(obs[0:4])[0])
        assert abs(obs_roll - true_roll) < 1.0, (
            f"observation roll must match sim truth: "
            f"sim {true_roll:.1f}, obs {obs_roll:.1f}")

        # gx likewise: telemetry = -body rate, observation = +body rate
        omega_world = np.asarray(p.getBaseVelocity(env.robot_id)[1])
        rot = np.asarray(p.getMatrixFromQuaternion(
            p.getBasePositionAndOrientation(env.robot_id)[1])).reshape(3, 3)
        gx_sim = math.degrees((rot.T @ omega_world)[0])
        tel_gx = env.last_telemetry["gyro_dps"][0]
        assert abs(tel_gx + gx_sim) < 0.5, (gx_sim, tel_gx)
        assert abs(float(obs[4]) - np.clip(math.radians(gx_sim) * 0.1, -1, 1)) < 0.01
        # gy: the tilt test (2026-07-29, corr -0.94 over 230 samples) proved
        # the firmware's gy is a nose-UP rate -- inverted vs sim, exactly as
        # the driver source predicts (its pitch is minus the standard asin).
        # So telemetry carries firmware-convention gy (= -sim) and the builder
        # flips it back; the observation must equal sim truth. Spin the body
        # about the pitch axis so gy is far from zero (a roll tilt leaves it
        # near 0 and the assertion would pass no matter the sign).
        pos, _ = p.getBasePositionAndOrientation(env.robot_id)
        p.resetBasePositionAndOrientation(
            env.robot_id, [pos[0], pos[1], 0.3], [0, 0, 0, 1])
        p.resetBaseVelocity(env.robot_id, angularVelocity=[0, 3.0, 0])
        obs, *_ = env.step(REST_ACTION)
        quat2 = p.getBasePositionAndOrientation(env.robot_id)[1]
        rot2 = np.asarray(p.getMatrixFromQuaternion(quat2)).reshape(3, 3)
        gy_sim = math.degrees(
            (rot2.T @ np.asarray(p.getBaseVelocity(env.robot_id)[1]))[1])
        assert abs(gy_sim) > 30, f"test needs a real pitch rate, got {gy_sim}"
        tel_gy = env.last_telemetry["gyro_dps"][1]
        assert abs(tel_gy + gy_sim) < 1.0, (
            f"telemetry gy must be firmware-convention (= -sim): "
            f"sim {gy_sim:.1f}, telemetry {tel_gy:.1f}")
        assert abs(float(obs[5]) - np.clip(math.radians(gy_sim) * 0.1, -1, 1)) < 0.02
    finally:
        env.close()
    print("  telemetry roll/gx in firmware convention; obs matches sim truth")


def test_dt_configurations() -> None:
    """dt is configurable; physics substeps track it at ~1/240 s each."""
    for hz in (20, 25, 30, 40):
        cfg = Sim2RealConfig(dt=1.0 / hz)
        env = make(cfg)
        try:
            env.reset(seed=0)
            assert env.n_substeps == round(240 / hz), (hz, env.n_substeps)
            fixed = p.getPhysicsEngineParameters()["fixedTimeStep"]
            assert abs(fixed * env.n_substeps - cfg.dt) < 1e-9, (hz, fixed)
        finally:
            env.close()
    print("  dt 1/20, 1/25, 1/30, 1/40 -> substeps 12, 10, 8, 6 at ~1/240 s")


def test_defaults_match_the_measured_loop() -> None:
    """Defaults pin the 2026-07-28 evening measurements: V~ @921600 gives
    p50 8.1 ms round trip and the design doc's cross-session facts say the
    training control period may be dt = 1/40."""
    cfg = Sim2RealConfig()
    assert abs(cfg.dt - 1 / 40) < 1e-12, cfg.dt
    assert abs(cfg.latency - 0.0081) < 1e-12, cfg.latency
    print("  defaults: dt 1/40 s, latency 8.1 ms (V~ @921600)")


def test_latency_defers_command_application() -> None:
    """With latency ~ dt the new command barely acts before the next obs."""
    moved = {}
    for name, lat in (("none", 0.0), ("nearly_full", 0.036)):
        env = make(Sim2RealConfig(dt=0.04, latency=lat))
        try:
            env.reset(seed=0)
            j0 = np.array([s[0] for s in p.getJointStates(env.robot_id, env.joint_id)])
            env.step(np.ones(8, dtype=np.float32))
            j1 = np.array([s[0] for s in p.getJointStates(env.robot_id, env.joint_id)])
            moved[name] = float(np.abs(j1 - j0).sum())
        finally:
            env.close()
    assert moved["nearly_full"] < 0.6 * moved["none"], moved
    print(f"  latency defers actuation: moved {moved['none']:.3f} rad (0 ms) vs "
          f"{moved['nearly_full']:.3f} rad (36 ms)")


def test_episode_truncates_at_episode_length() -> None:
    env = make(Sim2RealConfig(episode_length=5))
    try:
        env.reset(seed=0)
        for k in range(5):
            _, _, terminated, truncated, _ = env.step(REST_ACTION)
            assert not terminated
            assert not truncated, f"truncated early at step {k+1}"
        _, _, terminated, truncated, _ = env.step(REST_ACTION)
        assert truncated and not terminated
    finally:
        env.close()
    print("  truncates after episode_length steps")


def test_termination_on_fall_gives_zero_reward() -> None:
    env = make()
    try:
        env.reset(seed=0)
        pos, _ = p.getBasePositionAndOrientation(env.robot_id)
        p.resetBasePositionAndOrientation(
            env.robot_id, [pos[0], pos[1], 0.15],
            p.getQuaternionFromEuler([1.5, 0, 0]))
        _, reward, terminated, truncated, _ = env.step(REST_ACTION)
        assert terminated and not truncated
        assert reward == 0.0
    finally:
        env.close()
    print("  fall -> terminated, reward 0")


def test_seed_determinism_with_randomization() -> None:
    cfg = Sim2RealConfig(rand_gain=0.2, rand_mass=0.1, rand_latency=0.005,
                         imu_noise_deg=0.2, gyro_noise_dps=1.0)
    rng = np.random.default_rng(11)
    actions = rng.uniform(-1, 1, size=(6, 8)).astype(np.float32)

    def rollout():
        env = make(cfg)
        try:
            obs, _ = env.reset(seed=42)
            out = [obs]
            for a in actions:
                obs, *_ = env.step(a)
                out.append(obs)
            return np.stack(out)
        finally:
            env.close()

    a, b = rollout(), rollout()
    assert np.array_equal(a, b), "same seed must reproduce the same trajectory"
    print("  seeded rollouts identical under full randomization")


def test_randomization_ranges() -> None:
    """Per-episode draws stay inside the configured bounds and actually vary."""
    cfg = Sim2RealConfig(rand_gain=0.2, rand_mass=0.1)
    env = make(cfg)
    try:
        gains, masses = [], []
        base_mass = None
        for seed in range(6):
            env.reset(seed=seed)
            gains.append(env.motor_force)
            m = p.getDynamicsInfo(env.robot_id, -1)[0]
            masses.append(m)
            if base_mass is None:
                base_mass = env.nominal_base_mass
        gains, masses = np.array(gains), np.array(masses)
        assert np.all(gains >= MOTOR_FORCE * 0.8 - 1e-12)
        assert np.all(gains <= MOTOR_FORCE * 1.2 + 1e-12)
        assert gains.std() > 0, "gain never varied"
        assert np.all(masses >= base_mass * 0.9 - 1e-12)
        assert np.all(masses <= base_mass * 1.1 + 1e-12)
        assert masses.std() > 0, "mass never varied"
    finally:
        env.close()

    # randomization off -> exactly nominal
    env = make(Sim2RealConfig())
    try:
        env.reset(seed=0)
        assert env.motor_force == MOTOR_FORCE
        assert p.getDynamicsInfo(env.robot_id, -1)[0] == env.nominal_base_mass
    finally:
        env.close()
    print("  gain/mass draws bounded, varying, and exactly nominal when off")


def test_penalty_floor_raises_the_penalty_from_step_one() -> None:
    """Upstream ramps penalties with session steps (~0 early in training);
    penalty_floor imposes a minimum coefficient so jerky gaits pay from the
    start. Same seed, same jerky actions -> strictly lower reward with floor."""
    totals = {}
    for floor in (0.0, 1.0):
        env = make(Sim2RealConfig(penalty_floor=floor))
        try:
            env.reset(seed=0)
            total = 0.0
            for k in range(10):
                a = np.ones(8) if k % 2 else -np.ones(8)   # max jerk
                _, r, *_ = env.step(a.astype(np.float32))
                total += r
            totals[floor] = total
        finally:
            env.close()
    assert totals[1.0] < totals[0.0] - 0.5, totals
    print(f"  jerky rollout reward {totals[0.0]:.2f} -> {totals[1.0]:.2f} with floor")


def test_stability_scale_penalises_body_rates() -> None:
    """stability_scale multiplies the roll/pitch-rate penalty. Upstream's
    FAC_STABILITY (0.1, further ramped) charges ~0.01/step even while the
    body whips at 4 rad/s -- no optimisation pressure on roll at all.
    Same seed, same wild actions -> strictly lower reward when scaled."""
    rng = np.random.default_rng(5)
    actions = np.sign(rng.uniform(-1, 1, size=(12, 8))).astype(np.float32)
    totals = {}
    for scale in (1.0, 200.0):
        env = make(Sim2RealConfig(penalty_floor=1.0, stability_scale=scale))
        try:
            env.reset(seed=0)
            total = 0.0
            for a in actions:
                _, r, terminated, truncated, _ = env.step(a)
                total += r
                if terminated or truncated:
                    break
            totals[scale] = total
        finally:
            env.close()
    assert totals[200.0] < totals[1.0] - 0.05, totals
    print(f"  wild rollout reward {totals[1.0]:.2f} -> {totals[200.0]:.2f} "
          "with stability_scale 200")


def test_smooth_scale_penalises_dither() -> None:
    """smooth_scale multiplies the jerk penalty. The observed exploit: the
    policy keeps action std ~0.6 and rides the +-7 deg/step dither as
    vibration propulsion (0.45 m/s stochastic, backward deterministic);
    upstream's smoothness charge on that dither is ~0.1/step vs ~11/step
    forward reward."""
    rng = np.random.default_rng(9)
    actions = np.sign(rng.uniform(-1, 1, size=(12, 8))).astype(np.float32)
    totals = {}
    for scale in (1.0, 50.0):
        env = make(Sim2RealConfig(penalty_floor=1.0, smooth_scale=scale))
        try:
            env.reset(seed=0)
            total = 0.0
            for a in actions:
                _, r, terminated, truncated, _ = env.step(a)
                total += r
                if terminated or truncated:
                    break
            totals[scale] = total
        finally:
            env.close()
    assert totals[50.0] < totals[1.0] - 0.5, totals
    print(f"  dither rollout reward {totals[1.0]:.2f} -> {totals[50.0]:.2f} "
          "with smooth_scale 50")


def test_forward_cap_limits_the_movement_reward() -> None:
    """forward_cap_mps caps the rewarded forward speed so physically
    implausible sim locomotion (vibration at 0.45 m/s) earns no more than a
    kwkF-speed walk. Backward motion still costs in full; 0 disables."""
    env = make(Sim2RealConfig(forward_cap_mps=0.15))
    try:
        env.reset(seed=0)
        dt = env.cfg.dt
        assert env._movement_reward(0.001) == 1000 * 0.001          # under cap
        assert env._movement_reward(0.02) == 1000 * 0.15 * dt       # capped
        assert env._movement_reward(-0.02) == 1000 * -0.02          # backward full
    finally:
        env.close()
    env = make()
    try:
        env.reset(seed=0)
        assert env._movement_reward(0.02) == 1000 * 0.02, "0 must disable the cap"
    finally:
        env.close()
    print("  forward reward capped at forward_cap_mps, backward uncapped, 0=off")


def test_ground_contact_penalty_charges_non_paw_contact() -> None:
    """contact_penalty charges every non-paw link touching the ground, per
    step, unramped. Motivation (real-robot observation): the learned forward
    gait drags its knees; upstream only penalises the front arms (links
    1,2,4,5) so rear lower legs 8,11 crawl for free. Paws are 3,6,9,12."""
    from env import GROUND_PENALTY_LINKS, PAW_LINKS
    assert set(GROUND_PENALTY_LINKS).isdisjoint(PAW_LINKS)
    assert {2, 5, 8, 11} <= set(GROUND_PENALTY_LINKS), "lower legs must be in"

    def flat_rollout(penalty):
        env = make(Sim2RealConfig(contact_penalty=penalty))
        env.reset(seed=0)
        pos, orn = p.getBasePositionAndOrientation(env.robot_id)
        p.resetBasePositionAndOrientation(env.robot_id, [pos[0], pos[1], 0.015], orn)
        total, count = 0.0, 0
        for _ in range(8):
            _, r, terminated, *_ = env.step(REST_ACTION)
            total += r
            count = max(count, env._ground_contact_count())
            if terminated:
                break
        env.close()
        return total, count

    base_total, contacts = flat_rollout(0.0)
    pen_total, _ = flat_rollout(2.0)
    assert contacts >= 1, "belly-flop pose must touch with non-paw links"
    assert pen_total < base_total - 1.0, (base_total, pen_total)

    # standing at the reset pose: paw contact only, no charge
    env = make(Sim2RealConfig(contact_penalty=2.0))
    try:
        env.reset(seed=0)
        for _ in range(8):
            env.step(REST_ACTION)
        assert env._ground_contact_count() == 0, "standing must be free"
    finally:
        env.close()
    print(f"  belly flop: {contacts} non-paw contacts charged; standing: 0")


def test_command_bounds_per_joint_group() -> None:
    """shoulder/knee command bounds clamp the integrated command (servo
    protection + keeps the policy inside the kwkF envelope)."""
    cfg = Sim2RealConfig(shoulder_bound_deg=(0, 90), knee_bound_deg=(-30, 50))
    env = make(cfg)
    try:
        env.reset(seed=0)
        for _ in range(30):
            env.step(np.ones(8, dtype=np.float32))
        assert env.command_deg[[0, 2, 4, 6]].max() == 90, env.command_deg
        assert env.command_deg[[1, 3, 5, 7]].max() == 50, env.command_deg
        for _ in range(30):
            env.step(-np.ones(8, dtype=np.float32))
        assert env.command_deg[[0, 2, 4, 6]].min() == 0, env.command_deg
        assert env.command_deg[[1, 3, 5, 7]].min() == -30, env.command_deg
    finally:
        env.close()

    # defaults keep the full +-110 range
    env = make()
    try:
        env.reset(seed=0)
        for _ in range(30):
            env.step(np.ones(8, dtype=np.float32))
        assert env.command_deg.max() == 110
    finally:
        env.close()
    print("  shoulders clamp to (0,90), knees to (-30,50); default stays +-110")


def _write_reference(path, table, period=1.46):
    ReferenceGait(period_s=period, table_deg=np.asarray(table, float)).save(path)


def test_imitation_reward_tracks_the_reference() -> None:
    """r_imit = w*exp(-mean(err^2)/sigma^2) against the phase-interpolated
    reference; a command matching the reference earns w, a far one ~0."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        ref_path = pathlib.Path(td) / "ref.json"
        # constant reference equal to the reset pose
        _write_reference(ref_path, np.tile([50.0, 0.0] * 4, (8, 1)))
        cfg = Sim2RealConfig(imitation_weight=2.0, imitation_sigma_deg=15.0,
                             reference_gait_path=str(ref_path))
        env = make(cfg)
        try:
            env.reset(seed=0)
            w = 2.0
            exact = env._imitation_reward(np.array([50, 0] * 4, float), 0.0)
            assert abs(exact - w) < 1e-9, exact
            one_sigma = env._imitation_reward(
                np.array([65, 0] * 4, float), 0.0)   # 15 deg on 4 of 8 joints
            assert abs(one_sigma - w * math.exp(-0.5)) < 1e-9, one_sigma
            far = env._imitation_reward(np.full(8, 110.0), 0.0)
            assert far < 0.05 * w, far

            # integrated: standing at the (constant) reference collects ~w per
            # step on top of the weight-0 reward, reported in info
            _, r1, _, _, info = env.step(REST_ACTION)
            assert abs(info["imitation_reward"] - w) < 0.2, info
        finally:
            env.close()

        env0 = make(Sim2RealConfig())
        try:
            env0.reset(seed=0)
            _, r0, _, _, info0 = env0.step(REST_ACTION)
            assert info0["imitation_reward"] == 0.0
            assert abs((r1 - r0) - info["imitation_reward"]) < 1e-6, (r0, r1)
        finally:
            env0.close()
    print("  r_imit: w at the reference, w*e^-0.5 at one sigma, ~0 far away; "
          "additive on top of the base reward")


def test_imitation_phase_clock_wraps_with_the_period() -> None:
    """The phase advances dt/T per step and wraps; the reference is sampled
    accordingly (distinct table entries at phase 0 and 0.5)."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        ref_path = pathlib.Path(td) / "ref.json"
        table = np.tile([50.0, 0.0] * 4, (8, 1))
        table[4] = [70.0, 20.0] * 4          # phase 0.5 wants another pose
        _write_reference(ref_path, table, period=0.2)   # 8 steps at dt=1/40
        cfg = Sim2RealConfig(imitation_weight=1.0,
                             reference_gait_path=str(ref_path))
        env = make(cfg)
        try:
            env.reset(seed=0)
            r_at = {}
            for k in range(8):
                _, _, _, _, info = env.step(REST_ACTION)
                r_at[k] = info["imitation_reward"]
            # step 4 is phase 0.5 -> the still robot mismatches the reference
            assert r_at[4] < 0.5 * r_at[0], r_at
            # after wrap (step 8 ~ phase 0) reward recovers
            _, _, _, _, info = env.step(REST_ACTION)
            assert info["imitation_reward"] > 0.8 * r_at[0]
        finally:
            env.close()
    print("  phase clock advances dt/T, samples the table, wraps at 1")


def test_phase_obs_appends_sin_cos() -> None:
    """phase_in_obs=True appends [sin 2pi*phi, cos 2pi*phi] of the episode
    clock after the builder's 246 floats (248 total); phi is the phase the
    NEXT command will be judged at (0 right after reset). Default stays 246."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        ref_path = pathlib.Path(td) / "ref.json"
        _write_reference(ref_path, np.tile([50.0, 0.0] * 4, (8, 1)),
                         period=0.2)                     # 8 steps at dt=1/40
        cfg = Sim2RealConfig(imitation_weight=1.0, phase_in_obs=True,
                             reference_gait_path=str(ref_path))
        env = make(cfg)
        try:
            assert env.observation_space.shape == (248,)
            obs, _ = env.reset(seed=0)
            assert obs.shape == (248,)
            assert abs(obs[-2] - 0.0) < 1e-6 and abs(obs[-1] - 1.0) < 1e-6
            obs = env.step(REST_ACTION)[0]
            assert abs(obs[-2] - math.sin(2 * math.pi * 0.125)) < 1e-6, obs[-2:]
            assert abs(obs[-1] - math.cos(2 * math.pi * 0.125)) < 1e-6, obs[-2:]
            for _ in range(7):
                obs = env.step(REST_ACTION)[0]
            # one full period -> the clock wraps back to phase 0
            assert abs(obs[-2]) < 1e-6 and abs(obs[-1] - 1.0) < 1e-6, obs[-2:]
        finally:
            env.close()

        env0 = make(Sim2RealConfig())
        try:
            assert env0.observation_space.shape == (246,)
            assert env0.reset(seed=0)[0].shape == (246,)
        finally:
            env0.close()
    print("  phase_in_obs: 248 dims, sin/cos of the episode clock, wraps at "
          "one period; default config keeps the 246 contract")


def test_phase_obs_loads_reference_even_at_weight_zero() -> None:
    """Evaluation replays may run weight=0 but still need the reference
    period for the clock: phase_in_obs alone must load the table (and stay
    loud when the file is missing)."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        ref_path = pathlib.Path(td) / "ref.json"
        _write_reference(ref_path, np.tile([50.0, 0.0] * 4, (8, 1)))
        env = make(Sim2RealConfig(phase_in_obs=True, imitation_weight=0.0,
                                  reference_gait_path=str(ref_path)))
        try:
            obs, _ = env.reset(seed=0)
            assert obs.shape == (248,)
            assert env.step(REST_ACTION)[4]["imitation_reward"] == 0.0
        finally:
            env.close()
    try:
        make(Sim2RealConfig(phase_in_obs=True,
                            reference_gait_path="/nonexistent/ref.json"))
    except FileNotFoundError:
        print("  weight-0 + phase_in_obs loads the reference; missing file loud")
        return
    raise AssertionError("phase_in_obs accepted a missing reference file")


def test_rsi_starts_episodes_at_a_random_reference_phase() -> None:
    """rsi=True: reset samples phi0 ~ U[0,1) (seed-deterministic), starts the
    robot and the command at ref(phi0), and offsets the phase clock so the
    imitation reward and the phase observation agree with the pose. Default
    off keeps phi0 = 0 and the START_POSE reset."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        ref_path = pathlib.Path(td) / "ref.json"
        table = np.linspace([10.0] * 8, [70.0] * 8, 8)   # phase-distinct poses
        _write_reference(ref_path, table, period=0.2)
        cfg = Sim2RealConfig(imitation_weight=1.0, phase_in_obs=True, rsi=True,
                             reference_gait_path=str(ref_path))
        env = make(cfg)
        try:
            obs, _ = env.reset(seed=7)
            phi0 = env._phase()
            expect = np.clip(np.round(env._ref.at_phase(phi0)),
                             env._cmd_lo, env._cmd_hi)
            assert np.array_equal(env.command_deg, expect.astype(int)), \
                (env.command_deg, expect)
            assert abs(obs[-2] - math.sin(2 * math.pi * phi0)) < 1e-6
            assert abs(obs[-1] - math.cos(2 * math.pi * phi0)) < 1e-6
            # same seed -> same phi0; different seed -> (almost surely) different
            env.reset(seed=7)
            assert abs(env._phase() - phi0) < 1e-12
            phis = set()
            for s in range(8):
                env.reset(seed=s)
                phis.add(round(env._phase(), 6))
            assert len(phis) > 4, f"phi0 not varying across seeds: {phis}"
        finally:
            env.close()

        env0 = make(Sim2RealConfig(imitation_weight=1.0,
                                   reference_gait_path=str(ref_path)))
        try:
            env0.reset(seed=7)
            assert env0._phase() == 0.0
            assert np.array_equal(env0.command_deg,
                                  START_POSE_DEG.astype(int))
        finally:
            env0.close()
    print("  rsi: reset at ref(phi0), clock offset matches, seed-deterministic; "
          "default keeps phi0=0 and START_POSE")


def test_rsi_requires_the_reference_table() -> None:
    try:
        make(Sim2RealConfig(rsi=True,
                            reference_gait_path="/nonexistent/ref.json"))
    except FileNotFoundError:
        print("  rsi without a reference file is loud")
        return
    raise AssertionError("rsi accepted a missing reference file")


def test_per_joint_gain_asymmetry() -> None:
    """rand_gain_asym samples an independent gain factor per joint each
    episode (the real robot's left hind leg is weaker than the rest -- a
    uniform gain cannot cover that). Default keeps the scalar motor force."""
    env = make(Sim2RealConfig(rand_gain_asym=0.3))
    try:
        env.reset(seed=3)
        f = np.asarray(env.motor_force, dtype=float) * np.ones(8)
        assert f.shape == (8,)
        assert np.ptp(f) > 1e-4, "per-joint forces must differ"
        assert np.all(f >= MOTOR_FORCE * 0.7 - 1e-9)
        assert np.all(f <= MOTOR_FORCE * 1.3 + 1e-9)
        first = f.copy()
        env.reset(seed=3)
        assert np.allclose(np.asarray(env.motor_force) * np.ones(8), first), \
            "same seed must resample the same gains"
        env.reset(seed=4)
        assert not np.allclose(np.asarray(env.motor_force) * np.ones(8), first)
    finally:
        env.close()
    env0 = make(Sim2RealConfig())
    try:
        env0.reset(seed=3)
        assert np.isscalar(env0.motor_force) or np.asarray(env0.motor_force).ndim == 0
        assert float(np.asarray(env0.motor_force)) == MOTOR_FORCE
    finally:
        env0.close()
    print("  rand_gain_asym: independent per-joint forces within bounds, "
          "seed-deterministic; default stays scalar")


def test_friction_randomization() -> None:
    """rand_friction scales the ground plane's lateral friction per episode
    (stick-slip robustness). Default leaves it at the URDF value."""
    env0 = make(Sim2RealConfig())
    try:
        env0.reset(seed=0)
        nominal = p.getDynamicsInfo(env0.plane_id, -1)[1]
    finally:
        env0.close()
    env = make(Sim2RealConfig(rand_friction=0.3))
    try:
        seen = set()
        for s in range(6):
            env.reset(seed=s)
            mu = p.getDynamicsInfo(env.plane_id, -1)[1]
            assert nominal * 0.7 - 1e-9 <= mu <= nominal * 1.3 + 1e-9, mu
            seen.add(round(mu, 6))
        assert len(seen) > 3, f"friction not varying: {seen}"
    finally:
        env.close()
    print(f"  rand_friction: plane mu varies within +-30% of {nominal}")


def test_yaw_drift_accumulates_in_telemetry() -> None:
    """rand_yaw_drift_dps: a per-episode constant bias rate on the reported
    yaw (measured 3.4 deg/s on hardware), accumulating dt*rate per step.
    The true (physics) yaw is untouched -- only the telemetry lies."""
    env = make(Sim2RealConfig(rand_yaw_drift_dps=5.0, yaw_mode="raw"))
    try:
        env.reset(seed=1)
        rate = env._yaw_drift_dps
        assert -5.0 <= rate <= 5.0 and rate != 0.0
        for _ in range(40):
            env.step(REST_ACTION)
        expect = rate * 40 * env.cfg.dt
        assert abs(env._yaw_bias - expect) < 1e-9, (env._yaw_bias, expect)
        # telemetry yaw carries the bias (0.1-deg quantisation tolerance)
        _, quat = p.getBasePositionAndOrientation(env.robot_id)
        true_yaw = math.degrees(p.getEulerFromQuaternion(quat)[2])
        reported = env.last_telemetry["ypr_deg"][0]
        assert abs((reported - true_yaw) - env._yaw_bias) < 0.5, \
            (reported, true_yaw, env._yaw_bias)
    finally:
        env.close()
    env0 = make(Sim2RealConfig())
    try:
        env0.reset(seed=1)
        env0.step(REST_ACTION)
        assert env0._yaw_bias == 0.0
    finally:
        env0.close()
    print("  yaw drift: bias ramps at the sampled rate, physics yaw untouched")


def test_heading_and_lateral_penalties() -> None:
    """heading_penalty * yaw_rad^2 and lateral_penalty * y^2 charge the true
    pose each step (unramped, like contact_penalty). Verified as the reward
    delta between a penalised env and a default one on the same teleported
    state."""
    import pybullet as pb

    def one_step_reward(cfg):
        env = make(cfg)
        try:
            env.reset(seed=0)
            pos, _ = pb.getBasePositionAndOrientation(env.robot_id)
            pb.resetBasePositionAndOrientation(
                env.robot_id, [pos[0], 0.5, pos[2]],
                pb.getQuaternionFromEuler([0, 0, math.radians(30)]))
            _, r, _, _, _ = env.step(REST_ACTION)
            _, quat = pb.getBasePositionAndOrientation(env.robot_id)
            yaw = pb.getEulerFromQuaternion(quat)[2]
            y = pb.getBasePositionAndOrientation(env.robot_id)[0][1]
            return r, yaw, y
        finally:
            env.close()

    r0, yaw, y = one_step_reward(Sim2RealConfig())
    r1, _, _ = one_step_reward(Sim2RealConfig(heading_penalty=5.0))
    r2, _, _ = one_step_reward(Sim2RealConfig(lateral_penalty=2.0))
    assert abs((r0 - r1) - 5.0 * yaw ** 2) < 0.05, (r0, r1, yaw)
    assert abs((r0 - r2) - 2.0 * y ** 2) < 0.05, (r0, r2, y)
    print("  heading/lateral penalties charge yaw^2 and y^2 on the true pose")


def test_stiffness_randomization() -> None:
    """rand_stiffness: per-joint servo position gain, log-uniform in
    [base/(1+r), base*(1+r)]. Models the series-elastic linkage springs the
    URDF lacks -- the real right hind spring measured ~stiffer than the other
    three legs, and emulating that alone reproduced the left-hind jitter and
    the turn. Default must not pass positionGains at all (bit-identical
    physics to before the knob existed)."""
    BASE = 0.1
    env = make(Sim2RealConfig(rand_stiffness=2.0))
    try:
        env.reset(seed=11)
        g = env._position_gains
        assert g is not None and np.asarray(g).shape == (8,)
        assert np.all(g >= BASE / 3.0 - 1e-9) and np.all(g <= BASE * 3.0 + 1e-9)
        assert np.ptp(g) > 1e-4, "per-joint gains must differ"
        first = np.asarray(g).copy()
        env.reset(seed=11)
        assert np.allclose(env._position_gains, first)
        env.reset(seed=12)
        assert not np.allclose(env._position_gains, first)

        # must reach the physics: same actions, different joint trajectories
        env.reset(seed=11)
        for _ in range(10):
            env.step(REST_ACTION)
        j_rand = [p.getJointState(env.robot_id, j)[0] for j in env.joint_id]
    finally:
        env.close()
    env0 = make(Sim2RealConfig())
    try:
        assert env0._position_gains is None
        env0.reset(seed=11)
        assert env0._position_gains is None
        for _ in range(10):
            env0.step(REST_ACTION)
        j_def = [p.getJointState(env0.robot_id, j)[0] for j in env0.joint_id]
    finally:
        env0.close()
    assert not np.allclose(j_rand, j_def, atol=1e-5), \
        "randomized gains must change the joint physics"
    print("  rand_stiffness: log-uniform per-joint gains, seeded, reach physics; "
          "default passes no positionGains")


def test_cable_pull_disturbance() -> None:
    """rand_pull_n: a cable-like constant horizontal pull, applied every
    substep at a rear-right body point (where the real USB cable attaches).
    Magnitude U(0.25, 1)*knob, world-horizontal direction sampled per
    episode. Must actually reach the physics: a strong pull displaces the
    standing robot relative to the no-pull rollout."""
    import pybullet as pb

    def rollout(cfg, steps=30):
        env = make(cfg)
        try:
            env.reset(seed=2)
            for _ in range(steps):
                _, _, te, _, _ = env.step(REST_ACTION)
                if te:
                    break
            return np.array(pb.getBasePositionAndOrientation(env.robot_id)[0])
        finally:
            env.close()

    p0 = rollout(Sim2RealConfig())
    p1 = rollout(Sim2RealConfig(rand_pull_n=6.0))
    assert np.linalg.norm((p1 - p0)[:2]) > 0.01, (p0, p1)

    env = make(Sim2RealConfig(rand_pull_n=6.0))
    try:
        env.reset(seed=2)
        f = env._pull_force
        assert f.shape == (3,) and f[2] == 0.0
        mag = float(np.linalg.norm(f))
        assert 0.25 * 6.0 - 1e-9 <= mag <= 6.0 + 1e-9, mag
        first = f.copy()
        env.reset(seed=2)
        assert np.allclose(env._pull_force, first)
        env.reset(seed=5)
        assert not np.allclose(env._pull_force, first)
    finally:
        env.close()
    env0 = make(Sim2RealConfig())
    try:
        env0.reset(seed=2)
        assert np.allclose(env0._pull_force, 0.0)
    finally:
        env0.close()
    print("  cable pull: horizontal, bounded, seed-deterministic, reaches physics")


def test_series_elastic_sags_under_load() -> None:
    """series_k_nm_rad > 0 replaces the rigid position servo with spring-PD
    torque control: tau = clip(k*(cmd - theta) - c*thetadot, +-tau_max).
    A standing robot must sag under gravity by roughly tau/k -- so the
    command-vs-measured joint error must shrink when k grows. Default 0
    keeps POSITION_CONTROL (existing replay tests pin bit-identity)."""

    def standing_error(k):
        env = make(Sim2RealConfig(series_k_nm_rad=k))
        try:
            env.reset(seed=0)
            errs = []
            for i in range(40):
                _, _, terminated, _, _ = env.step(REST_ACTION)
                z = p.getBasePositionAndOrientation(env.robot_id)[0][2]
                assert not terminated, f"k={k}: standing robot fell at step {i}"
                assert z < 0.12, f"k={k}: spring injected energy, z={z:.2f}"
                if i >= 20:
                    meas = np.degrees([p.getJointState(env.robot_id, j)[0]
                                       for j in env.joint_id])
                    errs.append(np.abs(meas - env.command_deg).mean())
            return float(np.mean(errs))
        finally:
            env.close()

    soft, stiff = standing_error(0.5), standing_error(2.0)
    assert soft > 1.0, f"a soft spring must sag visibly, got {soft} deg"
    assert soft > 1.8 * stiff, f"sag must shrink with k: {soft} vs {stiff}"

    env0 = make(Sim2RealConfig())
    try:
        env0.reset(seed=0)
        assert env0._series_k is None, "default must stay a rigid position servo"
    finally:
        env0.close()
    print(f"  series elastic: sag {soft:.1f} deg at k=0.5, {stiff:.1f} at k=2.0; "
          "default rigid")


def test_series_k_per_joint_randomization() -> None:
    """rand_series_k: per-joint +- fraction on the spring constant per
    episode (the real right hind spring is stiffer than the rest)."""
    env = make(Sim2RealConfig(series_k_nm_rad=1.0, rand_series_k=0.5))
    try:
        env.reset(seed=4)
        k = np.asarray(env._series_k)
        assert k.shape == (8,)
        assert np.all(k >= 0.5 - 1e-9) and np.all(k <= 1.5 + 1e-9)
        assert np.ptp(k) > 1e-3
        first = k.copy()
        env.reset(seed=4)
        assert np.allclose(env._series_k, first)
        env.reset(seed=5)
        assert not np.allclose(env._series_k, first)
    finally:
        env.close()
    env1 = make(Sim2RealConfig(series_k_nm_rad=1.0))
    try:
        env1.reset(seed=4)
        assert np.allclose(np.asarray(env1._series_k), 1.0)
    finally:
        env1.close()
    print("  rand_series_k: per-joint spring constants, bounded, seeded")


def test_stick_slip_friction_transition() -> None:
    """slip_mu_s > 0 enables the static->kinetic friction approximation the
    point-contact Coulomb model lacks (the real acrylic failure mechanism:
    a support paw starts sliding and its grip DROPS). Each paw's
    lateralFriction is mu_s while stuck and mu_k while its contact point
    slides faster than slip_v_th. Default off leaves friction untouched.
    Plan: floor-robustness addendum (approved via real 19:43)."""
    from env import PAW_LINKS

    env = make(Sim2RealConfig(slip_mu_s=0.5, slip_mu_k=0.2, slip_v_th=0.02))
    try:
        env.reset(seed=0)
        for link in PAW_LINKS:
            mu = p.getDynamicsInfo(env.robot_id, link)[1]
            assert abs(mu - 0.5) < 1e-9, f"stuck paw must carry mu_s, got {mu}"
        # settle, then drag the base sideways: contact points now slide
        for _ in range(4):
            env.step(REST_ACTION)
        p.resetBaseVelocity(env.robot_id, linearVelocity=[1.0, 0, 0])
        env.step(REST_ACTION)
        mus = [p.getDynamicsInfo(env.robot_id, link)[1] for link in PAW_LINKS]
        assert any(abs(m - 0.2) < 1e-9 for m in mus), \
            f"sliding paws must drop to mu_k, got {mus}"
    finally:
        env.close()

    env0 = make(Sim2RealConfig())
    try:
        env0.reset(seed=0)
        before = [p.getDynamicsInfo(env0.robot_id, link)[1] for link in PAW_LINKS]
        env0.step(REST_ACTION)
        after = [p.getDynamicsInfo(env0.robot_id, link)[1] for link in PAW_LINKS]
        assert before == after, "default must never touch paw friction"
    finally:
        env0.close()

    for bad in (dict(slip_mu_s=0.5, slip_mu_k=0.6),      # mu_k > mu_s
                dict(slip_mu_s=0.5, slip_mu_k=0.0),
                dict(slip_mu_s=0.5, slip_v_th=0.0)):
        try:
            Sim2RealConfig(**bad)
        except ValueError:
            continue
        raise AssertionError(f"config accepted invalid {bad}")
    print("  stick-slip: mu_s while stuck, mu_k while sliding, default "
          "untouched, bad configs rejected")


def test_transient_push_disturbance() -> None:
    """rand_push_n: transient shoves (0.1-0.3 s, random direction, mean one
    per ~2 s) that force whole-leg stepping responses instead of gyro-twitch
    vibration (user directive 2026-07-29). Default off. Seed-deterministic
    schedule; forces bounded by the knob; must reach the physics."""
    import pybullet as pb

    def rollout(cfg, steps=200):
        env = make(cfg)
        try:
            env.reset(seed=6)
            active = []
            for _ in range(steps):
                _, _, te, _, _ = env.step(REST_ACTION)
                active.append(float(np.linalg.norm(env._push_force)))
                if te:
                    break
            pos = np.array(pb.getBasePositionAndOrientation(env.robot_id)[0])
            return np.array(active), pos
        finally:
            env.close()

    a1, p1 = rollout(Sim2RealConfig(rand_push_n=3.0))
    assert (a1 > 0).any(), "at least one push must fire in 5 s"
    assert a1.max() <= 3.0 + 1e-9, a1.max()
    # pushes come in bursts (several consecutive steps), not single ticks
    on = np.flatnonzero(a1 > 0)
    assert len(on) >= 4, f"push must last multiple control steps: {on}"
    a2, _ = rollout(Sim2RealConfig(rand_push_n=3.0))
    assert np.allclose(a1[:len(a2)], a2[:len(a1)]), "same seed, same schedule"

    a0, p0 = rollout(Sim2RealConfig())
    assert not (a0 > 0).any()
    assert np.linalg.norm((p1 - p0)[:2]) > 0.005, "pushes must reach physics"
    print("  transient pushes: bounded, bursty, seeded, reach the physics")


def test_soft_landing_penalty() -> None:
    """landing_penalty charges the square of each paw's downward speed at
    touchdown (unramped). The factory gait decelerates the foot just before
    contact ('soft touchdown', user observation on acrylic); policies that
    scratch down at speed must pay. Default off changes nothing."""
    def one(cfg):
        env = make(cfg)
        try:
            env.reset(seed=0)
            # lift the robot so the next steps land the paws with real speed
            import pybullet as pb
            pos, quat = pb.getBasePositionAndOrientation(env.robot_id)
            pb.resetBasePositionAndOrientation(
                env.robot_id, [pos[0], pos[1], pos[2] + 0.05], quat)
            total_r, total_i = 0.0, 0.0
            for _ in range(8):
                _, r, te, _, _ = env.step(REST_ACTION)
                total_r += r
                total_i += env.last_impact_v2
                if te:
                    break
            return total_r, total_i
        finally:
            env.close()

    r0, i0 = one(Sim2RealConfig())
    r1, i1 = one(Sim2RealConfig(landing_penalty=5.0))
    assert i1 > 0, "a dropped robot must register touchdown impacts"
    assert abs((r0 - r1) - 5.0 * i1) < 1e-6, (r0, r1, i1)
    assert i0 == 0.0, "default env must not spend time measuring impacts"
    try:
        Sim2RealConfig(landing_penalty=-1)
    except ValueError:
        print("  soft landing: impact v^2 charged, default off, negative rejected")
        return
    raise AssertionError("negative landing_penalty accepted")


def test_swing_clearance_reward() -> None:
    """swing_clearance_w credits each completed swing with the paw's max
    height above its liftoff point, normalised by swing_h_cap_m and capped at
    1 per paw (imitY_1 walked with front paws never leaving the floor --
    'scratch walking', wood/acrylic runs 36-38). Verified as the reward delta
    between a credited env and a default one on the same jump trajectory.
    Default off must not spend time tracking."""
    import pybullet as pb

    def one(cfg):
        env = make(cfg)
        try:
            env.reset(seed=0)
            env.step(REST_ACTION)          # establish ground contact state
            pb.resetBaseVelocity(env.robot_id, [0, 0, 1.2], [0, 0, 0])
            total_r, total_c = 0.0, 0.0
            for _ in range(15):
                _, r, te, _, _ = env.step(REST_ACTION)
                total_r += r
                total_c += env.last_swing_clearance
                if te:
                    break
            return total_r, total_c
        finally:
            env.close()

    r0, c0 = one(Sim2RealConfig())
    r1, c1 = one(Sim2RealConfig(swing_clearance_w=2.0))
    assert c1 >= 2.5, f"a jump must credit most paws with full clearance: {c1}"
    assert abs((r1 - r0) - 2.0 * c1) < 1e-6, (r0, r1, c1)
    assert c0 == 0.0, "default env must not measure swing clearance"
    for bad in (dict(swing_clearance_w=-1), dict(swing_h_cap_m=0),
                dict(swing_h_cap_m=-0.01)):
        try:
            Sim2RealConfig(**bad)
        except ValueError:
            continue
        raise AssertionError(f"config accepted invalid {bad}")
    print("  swing clearance: jump credits ~1/paw, delta exact, default off")


def test_swing_clearance_requires_mirror_swings() -> None:
    """Clearance credit is capped by the MIRROR paw's recent swing peak
    (pairs FL-FR, BL-BR, 120-step window, full-trust grace at episode
    start). imitAA_1 farmed the naive credit one-sidedly: right paws lifted
    19-22 mm while the left pair dragged (BL duty 0.84) -- a stilt-turn
    gait with roll 28 deg. One-sided lifting must earn ~nothing once the
    grace window expires."""
    import pybullet as pb

    def jump_credit(idle_steps):
        env = make(Sim2RealConfig(swing_clearance_w=2.0))
        try:
            env.reset(seed=0)
            for _ in range(idle_steps):
                env.step(REST_ACTION)
            pb.resetBaseVelocity(env.robot_id, [0, 0, 1.2], [0, 0, 0])
            total = 0.0
            for _ in range(15):
                _, _, te, _, _ = env.step(REST_ACTION)
                total += env.last_swing_clearance
                if te:
                    break
            return total
        finally:
            env.close()

    early = jump_credit(1)          # inside the grace window
    late = jump_credit(130)         # grace expired, no paw has swung yet
    assert early >= 2.5, f"grace-window jump must credit most paws: {early}"
    # In a symmetric jump the SECOND lander of each pair still earns (its
    # mirror just swung), so the observable effect is ~halving, not zero;
    # zero is reserved for genuinely one-sided gaits where the mirror never
    # swings at all.
    assert late < 0.7 * early, (
        f"after the grace window, credit must require recent mirror swings: "
        f"early {early} vs late {late}")
    print(f"  mirror pairing: early jump {early:.2f}, stale-mirror jump "
          f"{late:.2f} (halved: first lander of each pair uncredited)")


def test_swing_clearance_solo_floor() -> None:
    """swing_clearance_solo_floor lets a paw earn up to floor*cap without a
    recent mirror swing. The strict mirror cap starves the gradient when a
    pair STARTS at zero clearance (imitAL3f2: fronts kept scuffing at
    -1.2/-2.0mm even with a front-only credit -- one paw lifting earns 0
    because its mirror's peak is 0, so lifting never pays). The floor must
    bound the one-sided exploit: a stale-mirror jump earns ~floor per paw,
    not the full credit."""
    import pybullet as pb

    def jump_credit(cfg, idle_steps):
        env = make(cfg)
        try:
            env.reset(seed=0)
            for _ in range(idle_steps):
                env.step(REST_ACTION)
            pb.resetBaseVelocity(env.robot_id, [0, 0, 1.2], [0, 0, 0])
            total = 0.0
            for _ in range(15):
                _, _, te, _, _ = env.step(REST_ACTION)
                total += env.last_swing_clearance
                if te:
                    break
            return total
        finally:
            env.close()

    strict = Sim2RealConfig(swing_clearance_w=2.0)
    floored = Sim2RealConfig(swing_clearance_w=2.0,
                             swing_clearance_solo_floor=0.3)
    late_strict = jump_credit(strict, 130)     # grace expired, mirror stale
    late_floor = jump_credit(floored, 130)
    early_floor = jump_credit(floored, 1)      # inside grace: full credit
    assert late_floor > late_strict + 0.3, (
        f"solo floor must open a bounded one-sided gradient: "
        f"strict {late_strict} vs floored {late_floor}")
    # Every touchdown can earn at most floor (0.3) without a mirror swing
    # (bounces included), so the stale-mirror total must stay clearly below
    # the full symmetric credit -- a stilt gait earns 30% per event, not
    # 100%.
    assert late_floor < 0.85 * early_floor, (
        f"one-sided credit must stay bounded by the floor: "
        f"{late_floor} vs full {early_floor}")
    assert early_floor >= 2.5, f"grace-window jump unaffected: {early_floor}"
    for bad in (dict(swing_clearance_solo_floor=-0.1),
                dict(swing_clearance_solo_floor=1.1)):
        try:
            Sim2RealConfig(**bad)
        except ValueError:
            continue
        raise AssertionError(f"config accepted invalid {bad}")
    print(f"  solo floor: stale-mirror credit {late_strict:.2f} -> "
          f"{late_floor:.2f} (bounded by floor), grace unaffected")


def test_swing_clearance_front_only() -> None:
    """swing_clearance_front_only restricts the credit to the front pair
    (FL/FR). imitAL3w2_1 farmed the all-paw credit with the CHEAP hind legs
    (hind clearance 6.7/7.7 mm while the fronts kept scuffing at ~0 mm and
    forward collapsed 0.106 -> 0.041 m/s); w=5 parked FL mid-air (duty 0.00,
    tripod stand). Fronts carry the load, so an unrestricted credit always
    leaks to the hind pair. On a symmetric jump the flag must roughly halve
    the credited total (2 paws instead of 4) and hind touchdowns must earn
    exactly nothing."""
    import pybullet as pb

    def jump_credit(cfg):
        env = make(cfg)
        try:
            env.reset(seed=0)
            env.step(REST_ACTION)
            pb.resetBaseVelocity(env.robot_id, [0, 0, 1.2], [0, 0, 0])
            total_r, total_c = 0.0, 0.0
            for _ in range(15):
                _, r, te, _, _ = env.step(REST_ACTION)
                total_r += r
                total_c += env.last_swing_clearance
                if te:
                    break
            return total_r, total_c
        finally:
            env.close()

    _, c_all = jump_credit(Sim2RealConfig(swing_clearance_w=2.0))
    r_front, c_front = jump_credit(Sim2RealConfig(
        swing_clearance_w=2.0, swing_clearance_front_only=True))
    r_base, _ = jump_credit(Sim2RealConfig())
    assert c_all >= 2.5, f"all-paw jump must credit most paws: {c_all}"
    # A paw may legitimately touch down more than once (bounce), so the
    # front total is not hard-capped at 2; what the flag must remove is the
    # hind pair's full credit (>= ~1.8 of the all-paw total on this jump).
    assert c_front >= 1.0, (
        f"front paws must still earn credit: {c_front} (all-paw {c_all})")
    assert c_front <= c_all - 1.8, (
        f"front-only must drop the hind credit: {c_front} vs {c_all}")
    assert abs((r_front - r_base) - 2.0 * c_front) < 1e-6, (
        r_base, r_front, c_front)
    print(f"  front-only clearance: all-paw {c_all:.2f} -> front {c_front:.2f}"
          f" (hind touchdowns uncredited)")


def test_series_c_scales_with_sqrt_k() -> None:
    """series_c_ref_k > 0 keeps the spring's damping RATIO constant across k
    by scaling jointDamping with sqrt(k_j / ref_k), per joint. The constant-c
    legacy behaviour made k >= 8 numerically unusable (zeta ~ 0.25 vibration
    read as instant falls -- 2026-07-29 inverse-ID dead end); default 0 must
    reproduce it bit-for-bit."""
    import env as mod

    def damping_calls(cfg, seed=0):
        real = mod.p.changeDynamics
        calls = []

        def spy(body, link, **kw):
            if "jointDamping" in kw:
                calls.append(kw["jointDamping"])
            return real(body, link, **kw)

        mod.p.changeDynamics = spy
        try:
            env = make(cfg)
            env.reset(seed=seed)
            env.close()
        finally:
            mod.p.changeDynamics = real
        return calls

    legacy = damping_calls(Sim2RealConfig(series_k_nm_rad=16.0))
    assert legacy[-8:] == [0.005] * 8, legacy[-8:]
    scaled = damping_calls(Sim2RealConfig(series_k_nm_rad=16.0,
                                          series_c_ref_k=4.0))
    assert all(abs(c - 0.01) < 1e-12 for c in scaled[-8:]), scaled[-8:]
    # per-joint k randomization must scale damping per joint
    per_joint = damping_calls(Sim2RealConfig(series_k_nm_rad=16.0,
                                             series_c_ref_k=4.0,
                                             rand_series_k=0.5), seed=3)
    assert len(set(round(c, 9) for c in per_joint[-8:])) > 1, per_joint[-8:]
    try:
        Sim2RealConfig(series_c_ref_k=-1)
    except ValueError:
        print("  series_c scaling: sqrt(k/ref) per joint, legacy default exact")
        return
    raise AssertionError("negative series_c_ref_k accepted")


def test_stance_slip_penalty() -> None:
    """stance_slip_penalty charges the tangential speed^2 of paws WHILE in
    ground contact (substep-accumulated, dt-invariant). Kick-off propulsion,
    scratching and dragging all appear as stance-phase paw slip; footfall
    carrying does not (user directive: propel by leg placement, not by
    pushing off). Verified as a reward delta on the same dragged state."""
    import pybullet as pb

    def one(cfg):
        env = make(cfg)
        try:
            env.reset(seed=0)
            env.step(REST_ACTION)          # settle into ground contact
            pb.resetBaseVelocity(env.robot_id, [0.4, 0, 0], [0, 0, 0])
            total_r, total_s = 0.0, 0.0
            for _ in range(4):
                _, r, te, _, _ = env.step(REST_ACTION)
                total_r += r
                total_s += env.last_stance_slip
                if te:
                    break
            return total_r, total_s
        finally:
            env.close()

    r0, s0 = one(Sim2RealConfig())
    r1, s1 = one(Sim2RealConfig(stance_slip_penalty=3.0))
    assert s1 > 0.001, f"a dragged robot must register stance slip: {s1}"
    assert abs((r0 - r1) - 3.0 * s1) < 1e-6, (r0, r1, s1)
    assert s0 == 0.0, "default env must not measure stance slip"
    try:
        Sim2RealConfig(stance_slip_penalty=-1)
    except ValueError:
        print("  stance slip: dragged contact charged, delta exact, default off")
        return
    raise AssertionError("negative stance_slip_penalty accepted")


def test_pitch_penalty() -> None:
    """pitch_penalty * pitch_rad^2 charges the true pose each step, like
    heading_penalty (imitY_1 leaned -6.5 deg forward on hardware, killing
    front-paw clearance). Verified as a reward delta on a tilted state."""
    import pybullet as pb

    def one_step(cfg):
        env = make(cfg)
        try:
            env.reset(seed=0)
            pos, _ = pb.getBasePositionAndOrientation(env.robot_id)
            pb.resetBasePositionAndOrientation(
                env.robot_id, [pos[0], pos[1], pos[2] + 0.01],
                pb.getQuaternionFromEuler([0, math.radians(10), 0]))
            _, r, _, _, _ = env.step(REST_ACTION)
            _, quat = pb.getBasePositionAndOrientation(env.robot_id)
            return r, pb.getEulerFromQuaternion(quat)[1]
        finally:
            env.close()

    r0, pitch = one_step(Sim2RealConfig())
    r1, _ = one_step(Sim2RealConfig(pitch_penalty=5.0))
    assert abs(pitch) > 0.05, f"tilted start must still be pitched: {pitch}"
    assert abs((r0 - r1) - 5.0 * pitch ** 2) < 0.05, (r0, r1, pitch)
    try:
        Sim2RealConfig(pitch_penalty=-1)
    except ValueError:
        print("  pitch penalty charges pitch^2 on the true pose, negative rejected")
        return
    raise AssertionError("negative pitch_penalty accepted")


def test_front_stance_speed_penalty() -> None:
    """front_stance_speed_penalty charges front-joint command speed above a
    deadband ONLY while that leg's paw is in ground contact: w * sum over
    front legs touching of max(0, |dcmd| - 3)^2, ramped. Real finding
    (run 20260731-14): 85% of the hardware HF lives in the front legs
    (front knees 876/893 vs hind 70-224 after the hind penalty), and the
    sim calibration shows the excess is stance-phase (ftm05 stance p95
    6.0 vs kwkF 3.0 deg/step; swing 7.0 vs 6.0 is nearly reference).
    Swing speed must stay free -- clearance needs it. Standing with fast
    front commands must be charged exactly; the same commands while
    airborne must be free."""
    import pybullet as pb

    fast_front = np.zeros(8, dtype=np.float32)
    fast_front[0] = 1.0                    # FL shoulder full-rate

    def one(cfg, airborne):
        env = make(cfg)
        try:
            env.reset(seed=0)
            quat = pb.getBasePositionAndOrientation(env.robot_id)[1]
            total_r, total_e = 0.0, 0.0
            act = fast_front.copy()
            for t in range(12):
                if airborne:
                    pb.resetBasePositionAndOrientation(
                        env.robot_id, [0, 0, 0.25], quat)
                    pb.resetBaseVelocity(env.robot_id, [0, 0, 0], [0, 0, 0])
                act = -act                 # oscillate: sustained |dcmd|
                _, r, te, _, _ = env.step(act)
                total_r += r
                total_e += env.last_front_stance_excess
                if te:
                    break
            return total_r, total_e
        finally:
            env.close()

    base = dict(imu_noise_deg=0.0, gyro_noise_dps=0.0, penalty_floor=1.0)
    r0, e0 = one(Sim2RealConfig(**base), airborne=False)
    r1, e1 = one(Sim2RealConfig(**base, front_stance_speed_penalty=0.5),
                 airborne=False)
    _, e_air = one(Sim2RealConfig(**base, front_stance_speed_penalty=0.5),
                   airborne=True)
    assert e1 > 50.0, (
        f"a full-rate front command in stance must exceed the deadband: {e1}")
    assert abs((r0 - r1) - 0.5 * e1) < 1e-6, (r0, r1, e1)
    assert e_air < 0.1 * e1, (
        f"the same commands airborne (paws off the ground) must be free: "
        f"{e_air} vs {e1} -- swing speed is where clearance comes from")
    assert e0 == 0.0, "default env must not measure front stance speed"
    try:
        Sim2RealConfig(front_stance_speed_penalty=-1)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "config accepted negative front_stance_speed_penalty")
    print(f"  front stance speed: grounded fast front charged {e1:.0f} "
          f"(exact), airborne free, default off")


def test_front_mirror_penalty() -> None:
    """front_mirror_penalty charges the front pair's trajectory asymmetry
    under the trot's half-period shift: w * sum(|FLs(t)-FRs(t-T/2)| +
    |FLk(t)-FRk(t-T/2)|) / 10 deg, ramped, once the half-stride buffer
    fills. User observation (2026-07-31, run -05 video): the left-front
    lands with the knee EXTENDED (shin contact) while the right-front
    lands flexed; sim reproduces it (AL5b10 touchdown knee FL -4 vs
    FR +12, 16 deg; kwkF reference is symmetric at 1 deg). A symmetric
    trot has FL equal to FR half a period later, touchdown pose included.
    Constant commands are trivially mirror-symmetric (charge 0); driving
    only the FL knee must charge the exact clamped divergence."""
    def one(cfg, action, steps=50):
        env = make(cfg)
        try:
            env.reset(seed=0)
            total_r, total_e = 0.0, 0.0
            for _ in range(steps):
                _, r, te, _, _ = env.step(action)
                total_r += r
                total_e += env.last_front_mirror_err
                if te:
                    break
            return total_r, total_e
        finally:
            env.close()

    base = dict(imu_noise_deg=0.0, gyro_noise_dps=0.0, penalty_floor=1.0)
    fl_knee_only = np.zeros(8, dtype=np.float32)
    fl_knee_only[1] = 1.0                     # drive FL knee to its clamp
    r0, e0 = one(Sim2RealConfig(**base), fl_knee_only)
    r1, e1 = one(Sim2RealConfig(**base, front_mirror_penalty=1.0),
                 fl_knee_only)
    _, e_rest = one(Sim2RealConfig(**base, front_mirror_penalty=1.0),
                    REST_ACTION)
    assert e1 > 20.0, (
        f"a one-sided FL knee drive must accumulate mirror error: {e1}")
    assert abs((r0 - r1) - e1) < 1e-6, (r0, r1, e1)
    assert e_rest < 1e-9, (
        f"constant commands are mirror-symmetric, must be free: {e_rest}")
    assert e0 == 0.0, "default env must not track mirror symmetry"
    try:
        Sim2RealConfig(front_mirror_penalty=-1)
    except ValueError:
        pass
    else:
        raise AssertionError("config accepted negative front_mirror_penalty")
    print(f"  front mirror: one-sided knee charged {e1:.1f} (exact), "
          f"constant free, default off")


def test_yaw_rate_penalty() -> None:
    """yaw_rate_penalty charges the body yaw rate ABOVE a deadband:
    w * max(0, |yaw dps| - 6)^2 per step, ramped. Deadband = kwkF replay's
    p95 (6.1 deg/s, calibrated 2026-07-31) so the standard gait's own yaw
    oscillation walks free while real turning pays. World-frame heading /
    lateral penalties killed forward 4 times (route closed); the rate is
    body-frame, matches the policy's gz channel, and standing still earns
    nothing extra (deadband already free). User directive: the learned
    gait must actively NOT turn -- otherwise it is just a kwkF copy."""
    import pybullet as pb

    def one(cfg, mode, steps=70):
        env = make(cfg)
        try:
            env.reset(seed=0)
            quat = pb.getBasePositionAndOrientation(env.robot_id)[1]
            total_r, total_e = 0.0, 0.0
            for t in range(steps):
                if mode != "still":
                    # Hover the base each step: ground friction cancels an
                    # imposed spin within one control period, so a sustained
                    # rotation can only be staged airborne.
                    pb.resetBasePositionAndOrientation(
                        env.robot_id, [0, 0, 0.2], quat)
                    w = (0.5 if mode == "spin"          # ~29 deg/s steady
                         else (1.0 if t % 2 == 0 else -1.0))
                    pb.resetBaseVelocity(env.robot_id, [0, 0, 0], [0, 0, w])
                _, r, te, _, _ = env.step(REST_ACTION)
                total_r += r
                total_e += env.last_yaw_rate_excess
                if te:
                    break
            return total_r, total_e
        finally:
            env.close()

    base = dict(imu_noise_deg=0.0, gyro_noise_dps=0.0, penalty_floor=1.0)
    r0, e0 = one(Sim2RealConfig(**base), "spin")
    r1, e1 = one(Sim2RealConfig(**base, yaw_rate_penalty=0.01), "spin")
    _, e_wob = one(Sim2RealConfig(**base, yaw_rate_penalty=0.01), "wobble")
    _, e_still = one(Sim2RealConfig(**base, yaw_rate_penalty=0.01), "still")
    assert e1 > 100.0, f"a steady ~29 deg/s turn must be charged: {e1}"
    assert abs((r0 - r1) - 0.01 * e1) < 1e-6, (r0, r1, e1)
    assert e_wob < 0.02 * e1, (
        f"zero-mean oscillation must cancel in the stride window: "
        f"wobble {e_wob} vs steady {e1} -- charging the instantaneous rate "
        f"is the AL5yr trap (both runs collapsed to belly-rest standing)")
    assert e_still < 1.0, f"standing must be free: {e_still}"
    assert e0 == 0.0, "default env must not measure yaw-rate excess"
    try:
        Sim2RealConfig(yaw_rate_penalty=-1)
    except ValueError:
        pass
    else:
        raise AssertionError("config accepted negative yaw_rate_penalty")
    print(f"  yaw rate: steady turn charged {e1:.0f} (exact), zero-mean "
          f"wobble {e_wob:.1f} ~ free, standing free, default off")


def test_contact_track_penalty() -> None:
    """contact_track_penalty charges the mismatch between each paw's contact
    state and the kwkF replay's phase-locked contact SCHEDULE (the 'contact'
    table in sim/reference/pawh_kwkF.json): w * sum_paws |touching -
    ref_contact(phase)|, ramped. Gait anatomy (2026-07-31): the policy's
    main swing already clears 9-14mm like the reference -- the scuffing
    metric is dominated by 3-4 micro-swings/stutter-steps per stride
    (replay: ONE clean swing, airborne-window contact 0.02 vs policy 0.13).
    The schedule penalty forbids exactly that. A standing robot (all paws
    down) must be charged the reference's airborne fraction, exactly."""
    def one(cfg, steps=70):
        env = make(cfg)
        try:
            env.reset(seed=0)
            total_r, total_e = 0.0, 0.0
            for _ in range(steps):
                _, r, te, _, _ = env.step(REST_ACTION)
                total_r += r
                total_e += env.last_contact_track_err
                if te:
                    break
            return total_r, total_e
        finally:
            env.close()

    base = dict(imu_noise_deg=0.0, gyro_noise_dps=0.0, penalty_floor=1.0)
    r0, e0 = one(Sim2RealConfig(**base))
    r1, e1 = one(Sim2RealConfig(**base, contact_track_penalty=1.0))
    assert e1 > 1.0, (
        f"standing through the reference swing phases must accumulate "
        f"schedule mismatch: {e1}")
    assert abs((r0 - r1) - e1) < 1e-6, (r0, r1, e1)
    assert e0 == 0.0, "default env must not track the contact schedule"
    try:
        Sim2RealConfig(contact_track_penalty=-1)
    except ValueError:
        pass
    else:
        raise AssertionError("config accepted negative contact_track_penalty")
    print(f"  contact track: standing charged {e1:.2f} over 70 steps "
          f"(exact), default off")


def test_paw_track_penalty() -> None:
    """paw_track_penalty charges the FRONT paws' height deviation from the
    kwkF reference paw-height trajectory (sim/reference/pawh_kwkF.json, phase-
    locked task-space imitation): w * sum_front |h - h_ref(phase)| / cap,
    ramped. Amplitude probes showed the AL2 lineage's command p2p already
    EXCEEDS the reference while the front paws skim the floor -- the
    pathology is joint phasing, so track the paw height itself. A standing
    robot (paws at ~0mm) must be charged exactly during the reference's
    swing phases, and the default env must not track."""
    def one(cfg, steps=70):
        env = make(cfg)
        try:
            env.reset(seed=0)
            total_r, total_e = 0.0, 0.0
            for _ in range(steps):
                _, r, te, _, _ = env.step(REST_ACTION)
                total_r += r
                total_e += env.last_paw_track_err
                if te:
                    break
            return total_r, total_e
        finally:
            env.close()

    base = dict(imu_noise_deg=0.0, gyro_noise_dps=0.0, penalty_floor=1.0)
    r0, e0 = one(Sim2RealConfig(**base))
    r1, e1 = one(Sim2RealConfig(**base, paw_track_penalty=1.0))
    assert e1 > 0.5, (
        f"standing through the reference swing phases must accumulate "
        f"height error: {e1}")
    assert abs((r0 - r1) - e1) < 1e-6, (r0, r1, e1)
    assert e0 == 0.0, "default env must not track paw heights"
    # below-only variant: a paw ON THE FLOOR is below the reference arc
    # exactly as much as |h - ref| says, so standing charges the same;
    # the asymmetry only matters when flying ABOVE the arc (free there).
    r2, e2 = one(Sim2RealConfig(**base, paw_track_penalty=1.0,
                                paw_track_below_only=True))
    assert abs(e2 - e1) < 1e-6, (
        f"standing at 0mm must charge equally in below-only mode: "
        f"{e2} vs {e1}")
    try:
        Sim2RealConfig(paw_track_penalty=-1)
    except ValueError:
        pass
    else:
        raise AssertionError("config accepted negative paw_track_penalty")
    print(f"  paw track: standing charged {e1:.2f} over 70 steps (exact), "
          f"below-only equal on floor, default off")


def test_amp_penalty() -> None:
    """amp_penalty charges the per-joint p2p amplitude DEFICIT of the last
    stride vs the kwkF reference: w * sum_j max(0, 1 - p2p_j/ref_p2p_j),
    ramped, charged only once the one-stride command buffer is full. This is
    plan option B: the sigma-25 imitation reward lets amplitudes shrink 40-60%
    almost free ('scratch walking' -- every clearance-credit design so far was
    farmed or gradient-starved: AL3w/f/g). Frozen commands have p2p 0, so the
    deficit is exactly 1 per joint = 8 total; the charge must be exact and
    absent both before the buffer fills and by default."""
    stride_steps = None

    def one(cfg, steps):
        nonlocal stride_steps
        env = make(cfg)
        try:
            env.reset(seed=0)
            stride_steps = env._amp_window if env._amp_window else stride_steps
            total_r, charged = 0.0, 0
            for _ in range(steps):
                _, r, te, _, _ = env.step(REST_ACTION)
                total_r += r
                charged += env.last_amp_deficit > 0
                if te:
                    break
            return total_r, charged
        finally:
            env.close()

    base_cfg = dict(imu_noise_deg=0.0, gyro_noise_dps=0.0,
                    penalty_floor=1.0)          # pin the ramp at 1
    n = 70                                       # > one 1.46s stride (59)
    r0, c0 = one(Sim2RealConfig(**base_cfg), n)
    r1, c1 = one(Sim2RealConfig(**base_cfg, amp_penalty=0.5), n)
    assert stride_steps and 50 <= stride_steps <= 65, stride_steps
    expect = 0.5 * 8.0 * (n - stride_steps + 1)
    assert abs((r0 - r1) - expect) < 1e-6, (
        f"frozen commands must charge exactly w*8 per step after the buffer "
        f"fills: delta {r0 - r1} vs expected {expect}")
    assert c1 == n - stride_steps + 1, (c1, stride_steps)
    assert c0 == 0, "default env must not track amplitude"
    try:
        Sim2RealConfig(amp_penalty=-1)
    except ValueError:
        pass
    else:
        raise AssertionError("config accepted negative amp_penalty")
    print(f"  amp penalty: stride buffer {stride_steps} steps, frozen-cmd "
          f"deficit 8.0 exact, default off")


def test_hind_speed_penalty() -> None:
    """hind_speed_penalty charges hind-joint command speed ABOVE a deadband:
    sum over the 4 hind joints of max(0, |dcmd_deg| - 5)^2 per step. The
    deadband is the kwkF replay's p95 (5.0 deg/step, calibrated 2026-07-30),
    so the standard gait walks free while bounce spikes pay -- the hind
    bounce is the measured rotation/fall source (AK spun, AKb fell)."""
    def one(cfg, action):
        env = make(cfg)
        try:
            env.reset(seed=0)
            total_r, total_h = 0.0, 0.0
            for _ in range(4):
                _, r, te, _, _ = env.step(action)
                total_r += r
                total_h += env.last_hind_speed_excess
                if te:
                    break
            return total_r, total_h
        finally:
            env.close()

    # full-speed hind action: STEP_ANGLE = 11 deg/step >> 5 deg deadband.
    # penalty_floor=1.0 pins the ramp at 1 so the delta check stays exact
    # (the charge is RAMPED -- unramped it retrains 'freeze the hind legs'
    # before walking, the imitAL 1.5M failure).
    hind_fast = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float32)
    r0, h0 = one(Sim2RealConfig(penalty_floor=1.0), hind_fast)
    r1, h1 = one(Sim2RealConfig(penalty_floor=1.0, hind_speed_penalty=2.0),
                 hind_fast)
    assert h1 > 10.0, f"11 deg/step on 4 hind joints must exceed deadband: {h1}"
    assert abs((r0 - r1) - 2.0 * h1) < 1e-6, (r0, r1, h1)
    assert h0 == 0.0, "default env must not measure hind speed"
    # slow hind motion (4 deg/step < deadband) must be free
    hind_slow = np.array([0, 0, 0, 0, 0.36, 0.36, 0.36, 0.36], dtype=np.float32)
    _, h2 = one(Sim2RealConfig(penalty_floor=1.0, hind_speed_penalty=2.0),
                hind_slow)
    assert h2 == 0.0, f"below-deadband motion must be free: {h2}"
    try:
        Sim2RealConfig(hind_speed_penalty=-1)
    except ValueError:
        print("  hind speed: spikes charged exactly, deadband free, "
              "negative rejected")
        return
    raise AssertionError("negative hind_speed_penalty accepted")


def test_gyro_notch_filter() -> None:
    """gyro_notch_hz applies the SAME RBJ biquad band-stop the robot player
    runs (--gyro-notch, robot/run_policy.py): the real-side notch at 6.3 Hz
    (Q 1.6) is the standard anti-vibration filter, so training must see the
    filtered gyro too or the observation contracts diverge. Checked by
    feeding a synthetic gyro sinusoid through the telemetry path: the 6.3 Hz
    component must be crushed (deep null), DC must pass exactly (unity gain,
    first-sample state init means no startup transient), and hz=0 must stay
    bit-identical to the unfiltered default."""
    import math as m

    def run(cfg, freq_hz, amp=50.0, steps=120):
        env = make(cfg)
        try:
            env.reset(seed=0)
            base = dict(env.last_telemetry)

            def fake():
                t = fake.n * cfg.dt
                fake.n += 1
                g = amp * m.sin(2 * m.pi * freq_hz * t) if freq_hz else amp
                return {"joints_hw_deg": base["joints_hw_deg"],
                        "ypr_deg": (0.0, 0.0, 0.0),
                        "gyro_dps": (g, 0.0)}
            fake.n = 0
            # Install the synthetic gyro BEFORE the reset that initialises
            # the filter state: the player inits on the run's first sample.
            env._read_telemetry = fake
            env.reset(seed=0)
            out = []
            for _ in range(steps):
                obs, *_ = env.step(REST_ACTION)
                out.append(obs[4])          # gx channel
            return np.array(out)
        finally:
            env.close()

    quiet = Sim2RealConfig(imu_noise_deg=0.0, gyro_noise_dps=0.0)
    notched = Sim2RealConfig(imu_noise_deg=0.0, gyro_noise_dps=0.0,
                             gyro_notch_hz=6.3)
    # 6.3 Hz sinusoid: steady-state output amplitude must collapse.
    raw = run(quiet, 6.3)
    filt = run(notched, 6.3)
    a_raw = np.abs(raw[40:]).max()
    a_filt = np.abs(filt[40:]).max()
    assert a_raw > 0, "sinusoid must reach the gx observation channel"
    assert a_filt < 0.15 * a_raw, (
        f"6.3 Hz must be notched out: raw {a_raw:.4f} vs filt {a_filt:.4f}")
    # DC: unity gain from the very first sample (player-identical state init).
    dc_raw = run(quiet, 0.0, steps=10)
    dc_filt = run(notched, 0.0, steps=10)
    assert np.allclose(dc_raw, dc_filt, atol=1e-9), (dc_raw, dc_filt)
    # Default off: bit-identical to an unfiltered env on the same seed.
    e0 = run(quiet, 6.3)
    assert np.array_equal(raw, e0), "hz=0 default must not alter the path"
    for bad in (dict(gyro_notch_hz=-1), dict(gyro_notch_hz=20.0),
                dict(gyro_notch_hz=6.3, gyro_notch_q=0.0)):
        try:
            Sim2RealConfig(**bad)
        except ValueError:
            continue
        raise AssertionError(f"config accepted invalid {bad}")
    print(f"  gyro notch: 6.3 Hz crushed ({a_filt/a_raw:.3f}x), DC exact, "
          f"default off, Nyquist/Q validated")


def test_gyro_z_observation() -> None:
    """gyro_z_in_obs appends the yaw rate gz as a third gyro channel
    (obs index 6, after quat 0-3 and gx/gy 4-5), normalised like gx/gy.
    Counterpart of docs/04-firmware.md change 5 (V response 14th field): rotation
    suppression wants the instantaneous yaw RATE, not the drifting angle.
    Default off must keep the 246-dim contract bit-for-bit."""
    import pybullet as pb

    env0 = make(Sim2RealConfig())
    try:
        assert env0.observation_space.shape == (246,)
    finally:
        env0.close()

    env = make(Sim2RealConfig(gyro_z_in_obs=True))
    try:
        obs, _ = env.reset(seed=0)
        assert env.observation_space.shape == (247,)
        assert obs.shape == (247,)
        # spin the robot about z: gz must reach obs[6] with yaw-positive sign
        # (fresh reset per direction -- ground friction kills a spin within
        # one control step once the paws are loaded)
        pb.resetBaseVelocity(env.robot_id, [0, 0, 0], [0, 0, 2.0])
        obs, _, _, _, _ = env.step(REST_ACTION)
        assert obs[6] > 0.05, f"positive yaw spin must show at obs[6]: {obs[6]}"
        env.reset(seed=0)
        pb.resetBaseVelocity(env.robot_id, [0, 0, 0], [0, 0, -2.0])
        obs, _, _, _, _ = env.step(REST_ACTION)
        assert obs[6] < -0.05, f"negative spin must flip the sign: {obs[6]}"
    finally:
        env.close()

    env2 = make(Sim2RealConfig(gyro_z_in_obs=True, phase_in_obs=True,
                               imitation_weight=1.0))
    try:
        obs, _ = env2.reset(seed=0)
        assert obs.shape == (249,), "gz and phase must stack: 246+1+2"
    finally:
        env2.close()
    print("  gyro z obs: 247/249 dims, spin sign correct, default 246 intact")


def test_contact_force_penalty() -> None:
    """contact_force_penalty charges the NORMAL FORCE (N) non-paw links
    press into the ground, not just their count. imitQ_1 leans its front
    shins in with median 4 N on ~1 step in 5 -- visually indistinguishable
    from paw contact in the animation -- while the kwkF replay carries zero
    non-paw force with the same collision geometry. Force grading separates
    a graze (0.05 N) from load-bearing (4 N)."""
    import pybullet as pb

    def one(cfg):
        env = make(cfg)
        try:
            env.reset(seed=0)
            # fold the legs away so the belly settles onto the ground and
            # rests there (~0.9 N steady; robot stays upright, no fall)
            fold = np.array([-1.0, 1.0] * 4, dtype=np.float32)
            total_r, total_f = 0.0, 0.0
            for _ in range(20):
                _, r, te, _, _ = env.step(fold)
                total_r += r
                total_f += env.last_nonpaw_force
                if te:
                    break
            return total_r, total_f
        finally:
            env.close()

    r0, f0 = one(Sim2RealConfig())
    r1, f1 = one(Sim2RealConfig(contact_force_penalty=0.5))
    assert f1 > 3.0, f"a belly-resting robot must press >3 N total: {f1}"
    assert abs((r0 - r1) - 0.5 * f1) < 1e-6, (r0, r1, f1)
    assert f0 == 0.0, "default env must not measure non-paw forces"
    try:
        Sim2RealConfig(contact_force_penalty=-1)
    except ValueError:
        print(f"  contact force: belly-rest {f1:.1f} N charged exactly, "
              f"negative rejected")
        return
    raise AssertionError("negative contact_force_penalty accepted")


def test_landing_impact_cap() -> None:
    """landing_impact_cap clips the per-touchdown v_z^2 charge. Without it,
    early-training stomping pays orders of magnitude more than any gait-level
    signal ('never touch down' local optimum: imitAH tripod, imitAH2 drag --
    both on the rigid plant where no spring softens exploration impacts).
    Steady-state shaping is unchanged: a good gait's impacts sit below the
    cap (kwkF rigid mean 0.0018/step)."""
    import pybullet as pb

    def one(cfg):
        env = make(cfg)
        try:
            env.reset(seed=0)
            pos, quat = pb.getBasePositionAndOrientation(env.robot_id)
            pb.resetBasePositionAndOrientation(
                env.robot_id, [pos[0], pos[1], pos[2] + 0.08], quat)
            total_i = 0.0
            for _ in range(10):
                _, r, te, _, _ = env.step(REST_ACTION)
                total_i += env.last_impact_v2
                if te:
                    break
            return total_i
        finally:
            env.close()

    raw = one(Sim2RealConfig(landing_penalty=1.0))
    capped = one(Sim2RealConfig(landing_penalty=1.0, landing_impact_cap=0.01))
    assert raw > 0.05, f"a high drop must register hard impacts: {raw}"
    assert capped < raw * 0.5, (raw, capped)
    assert capped > 0, "capped impacts must still be charged"
    try:
        Sim2RealConfig(landing_impact_cap=-1)
    except ValueError:
        print(f"  landing cap: drop {raw:.3f} -> {capped:.3f} capped, "
              f"negative rejected")
        return
    raise AssertionError("negative landing_impact_cap accepted")


def test_imitation_config_validation() -> None:
    for bad in (dict(imitation_weight=-1),
                dict(imitation_sigma_deg=0),
                dict(imitation_sigma_deg=-5)):
        try:
            Sim2RealConfig(**bad)
        except ValueError:
            continue
        raise AssertionError(f"config accepted invalid {bad}")
    # weight > 0 with a missing reference file must fail at env construction
    cfg = Sim2RealConfig(imitation_weight=1.0,
                         reference_gait_path="/nonexistent/ref.json")
    try:
        env = make(cfg)
    except FileNotFoundError:
        print("  negative weight/sigma rejected; missing reference file loud")
        return
    env.close()
    raise AssertionError("env accepted a missing reference file")


def test_config_rejects_invalid_values() -> None:
    for bad in (dict(dt=0), dict(latency=0.05),          # latency > dt
                dict(rand_gain=-0.1), dict(rand_mass=-1),
                dict(rand_latency=-0.001), dict(rand_dt=-0.5),
                dict(imu_noise_deg=-0.2), dict(gyro_noise_dps=-1),
                dict(yaw_mode="typo"),
                dict(penalty_floor=-0.1), dict(stability_scale=-1),
                dict(smooth_scale=-1), dict(forward_cap_mps=-0.1),
                dict(contact_penalty=-1),
                dict(shoulder_bound_deg=(90, 0)),        # min >= max
                dict(knee_bound_deg=(-200, 50))):        # outside +-110
        try:
            Sim2RealConfig(**bad)
        except ValueError:
            continue
        raise AssertionError(f"config accepted invalid {bad}")
    print("  invalid dt/latency/negative rand_* / yaw_mode all rejected")


def test_imu_noise_is_bounded_and_applied() -> None:
    cfg = Sim2RealConfig(imu_noise_deg=0.2)
    env = make(cfg)
    try:
        env.reset(seed=0)
        diffs = []
        for _ in range(10):
            env.step(REST_ACTION)
            true_rpy = p.getEulerFromQuaternion(
                p.getBasePositionAndOrientation(env.robot_id)[1])
            t = env.last_telemetry
            diffs.append(t["ypr_deg"][1] - math.degrees(true_rpy[1]))  # pitch
            diffs.append(t["ypr_deg"][2] - math.degrees(true_rpy[0]))  # roll
        diffs = np.array(diffs)
        # bound = noise (0.2) + V-token quantisation (integers of 0.1 deg -> 0.05)
        assert np.all(np.abs(diffs) <= 0.2 + 0.05 + 1e-9), diffs
        assert np.abs(diffs).max() > 0, "noise configured but never applied"
        # telemetry must be quantised the way the firmware sends it: x10 integers
        ypr10 = np.asarray(t["ypr_deg"]) * 10
        assert np.allclose(ypr10, np.round(ypr10), atol=1e-6), t["ypr_deg"]
    finally:
        env.close()
    print("  IMU noise bounded by +-0.2 deg + 0.05 quantisation, 0.1-deg grid")


def test_golden_rollout():
    """The refactor must not change a single observation or reward.

    golden_rollout.json was captured from the pre-refactor code (dev repo,
    2026-07-31). Path fields are retargeted because the layout changed; every
    other field is replayed verbatim.
    """
    import json
    here = pathlib.Path(__file__).resolve().parent
    golden = json.loads((here / "golden_rollout.json").read_text())

    remap = {
        "reference_gait_kwkF.json": "reference/gait_kwkF.json",
        "reference_pawh_kwkF.json": "reference/pawh_kwkF.json",
    }
    for case in golden["cases"]:
        cfg_fields = dict(case["config"])
        for key in ("reference_gait_path", "paw_track_ref_path"):
            cfg_fields[key] = remap.get(cfg_fields[key], cfg_fields[key])
        for key in ("shoulder_bound_deg", "knee_bound_deg"):
            cfg_fields[key] = tuple(cfg_fields[key])

        env = BittleSim2RealEnv(config=Sim2RealConfig(**cfg_fields))
        obs, _ = env.reset(seed=case["seed"])
        np.testing.assert_allclose(obs, case["obs"][0], rtol=0, atol=0,
                                   err_msg=f"{case['name']}: reset observation")
        for i, action in enumerate(case["actions"]):
            obs, reward, _, _, _ = env.step(np.array(action))
            np.testing.assert_allclose(
                obs, case["obs"][i + 1], rtol=0, atol=0,
                err_msg=f"{case['name']}: observation at step {i}")
            assert reward == case["reward"][i], (
                f"{case['name']}: reward at step {i}: "
                f"{reward} != {case['reward'][i]}")
        env.close()
        print(f"  golden {case['name']}: {len(case['actions'])} steps exact")


# ----------------------------------------------------------------------
if __name__ == "__main__":
    import warnings
    warnings.simplefilter("ignore")
    tests = [
        test_spaces_and_reset,
        test_command_integration_is_exact_integer_degrees,
        test_telemetry_joints_are_the_command,
        test_obs_replays_through_the_observation_builder,
        test_yaw_is_discarded_by_default,
        test_telemetry_uses_firmware_sign_convention,
        test_dt_configurations,
        test_defaults_match_the_measured_loop,
        test_latency_defers_command_application,
        test_episode_truncates_at_episode_length,
        test_termination_on_fall_gives_zero_reward,
        test_seed_determinism_with_randomization,
        test_randomization_ranges,
        test_penalty_floor_raises_the_penalty_from_step_one,
        test_stability_scale_penalises_body_rates,
        test_smooth_scale_penalises_dither,
        test_forward_cap_limits_the_movement_reward,
        test_ground_contact_penalty_charges_non_paw_contact,
        test_imitation_reward_tracks_the_reference,
        test_imitation_phase_clock_wraps_with_the_period,
        test_phase_obs_appends_sin_cos,
        test_phase_obs_loads_reference_even_at_weight_zero,
        test_rsi_starts_episodes_at_a_random_reference_phase,
        test_rsi_requires_the_reference_table,
        test_per_joint_gain_asymmetry,
        test_friction_randomization,
        test_yaw_drift_accumulates_in_telemetry,
        test_heading_and_lateral_penalties,
        test_cable_pull_disturbance,
        test_stiffness_randomization,
        test_series_elastic_sags_under_load,
        test_series_k_per_joint_randomization,
        test_stick_slip_friction_transition,
        test_transient_push_disturbance,
        test_soft_landing_penalty,
        test_landing_impact_cap,
        test_contact_force_penalty,
        test_gyro_notch_filter,
        test_gyro_z_observation,
        test_hind_speed_penalty,
        test_swing_clearance_reward,
        test_swing_clearance_requires_mirror_swings,
        test_swing_clearance_solo_floor,
        test_swing_clearance_front_only,
        test_pitch_penalty,
        test_stance_slip_penalty,
        test_front_stance_speed_penalty,
        test_front_mirror_penalty,
        test_yaw_rate_penalty,
        test_contact_track_penalty,
        test_paw_track_penalty,
        test_amp_penalty,
        test_series_c_scales_with_sqrt_k,
        test_imitation_config_validation,
        test_command_bounds_per_joint_group,
        test_config_rejects_invalid_values,
        test_imu_noise_is_bounded_and_applied,
        test_golden_rollout,
    ]
    failed = 0
    for t in tests:
        print(f"{t.__name__}:")
        try:
            t()
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"  FAIL {type(e).__name__}: {e}")
    print()
    print("all passed" if not failed else f"{failed}/{len(tests)} FAILED")
    raise SystemExit(1 if failed else 0)
