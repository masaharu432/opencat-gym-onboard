#!/usr/bin/env python3
"""Training environment matched to the real Bittle's V-token control loop.

`BittleSim2RealEnv` keeps the URDF and the reward shape of ger01d/opencat-gym
(MIT), but replaces the control/observation loop with what was measured on the
real robot:

1. **The joint observation is the commanded angle.** The V token returns
   `currentAng[]` -- the command, integer degrees -- not a measured angle.
   Upstream integrates the action on the *measured* joint state; here the
   command integrates on itself (`cmd += action * STEP_ANGLE`, rounded to whole
   degrees, clipped to +-BOUND_ANG), and that command is what enters the
   observation history. The simulator's measured angles drive only physics and
   reward.

2. **Observations are built by robot/observation.py.** Every step the env
   produces the exact telemetry the firmware sends (8 command angles in
   hardware order, ypr and 2-axis gyro quantised to 0.1 units) and feeds it to
   an `ObservationBuilder` -- the same class the PC-side driver and the
   on-board exporter use. Whatever quirk that pipeline has, training sees it
   too. Yaw is discarded by default (`yaw_mode="zero"`), matching deployment.

3. **The control period is dt = 1/40 s.** With the `~` terminator and 921600
   baud the measured V round trip is p50 8.1 ms (sustained 121.7 Hz), so a
   40 Hz closed loop fits with room to spare. Physics runs `round(240*dt)`
   substeps of dt/n each (~4.2 ms, near PyBullet's default). dt is
   configurable (20/25/30/40 Hz).

4. **The serial round trip is modelled as actuation latency.** A command takes
   effect `latency` seconds (default 8.1 ms) after the observation it responded
   to; until then the servos keep tracking the previous command.

5. **Domain randomization is configurable and seeded**: actuator gain
   (motor force), latency jitter, control-period jitter, per-link mass, IMU
   attitude noise (measured +-0.2 deg) and gyro noise. All default to zero so
   the base env is deterministic.

Paths in `Sim2RealConfig` (URDF, reference tables) are resolved relative to
this directory, so the module can be imported from anywhere.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import math
import os
import pathlib
import sys
import warnings

_HERE = pathlib.Path(__file__).resolve().parent
_ROBOT = _HERE.parent / "robot"          # the observation contract
if str(_ROBOT) not in sys.path:
    sys.path.insert(0, str(_ROBOT))

import gymnasium as gym            # noqa: E402
import numpy as np                 # noqa: E402
import pybullet as p               # noqa: E402
import pybullet_data               # noqa: E402

from observation import (          # noqa: E402
    ANG_FACTOR, BOUND_ANG, LENGTH_JOINT_HISTORY, ObservationBuilder,
    SIM_TO_HW, SIZE_OBSERVATION,
)

# --- constants adopted from ger01d/opencat-gym @12b39ff (MIT) --------------
# opencat_gym_env.py lines 9-38. They are the reward design this project
# started from; the shaping knobs in Sim2RealConfig sit on top of them.
# BOUND_ANG (:24), ANG_FACTOR (:26), LENGTH_JOINT_HISTORY (:35) and
# SIZE_OBSERVATION (:39) belong to this block too, but are imported from
# robot/observation.py above: they are the observation contract, and it is
# defined once, there, so sim and deployment cannot drift apart.
EPISODE_LENGTH = 250       # steps per episode
PENALTY_STEPS = 2e6        # penalty ramps in as step_counter / PENALTY_STEPS
FAC_MOVEMENT = 1000        # reward forward (x) movement
FAC_STABILITY = 0.1        # punish roll and pitch rates
FAC_Z_VELOCITY = 0.0       # punish vertical body movement
FAC_SLIP = 0.0             # punish paw slip
FAC_ARM_CONTACT = 0.01     # punish crawling on the front arms
FAC_SMOOTH_1 = 1.0         # punish jerk, 1st order
FAC_SMOOTH_2 = 1.0         # punish jerk, 2nd order
FAC_CLEARANCE = 0.0        # foot-clearance credit toward PAW_Z_TARGET
PAW_Z_TARGET = 0.005       # target paw height during swing [m]
LENGTH_RECENT_ANGLES = 3   # recent-joint-angle buffer
STEP_ANGLE = 11            # max commanded change per control step [deg] (:25)
# --- end adopted constants ------------------------------------------------

MOTOR_FORCE = 0.2                          # N*m, upstream's servo torque limit
PHYSICS_HZ = 240                           # nominal substep rate
# Upstream's reset pose: shoulders/hips at 50 deg, elbows/knees at 0.
START_POSE_DEG = np.array([1, 0, 1, 0, 1, 0, 1, 0]) * 50

# URDF link indices (models/bittle_esp32.urdf). Only the paws may touch the
# ground; everything else -- belly (base), battery, upper and lower leg
# segments -- is charged by contact_penalty. Upstream's FAC_ARM_CONTACT only
# covers the front arms (1,2,4,5), which is how the rear lower legs learned to
# drag on the real robot.
PAW_LINKS = (3, 6, 9, 12)
GROUND_PENALTY_LINKS = (-1, 0, 1, 2, 4, 5, 7, 8, 10, 11)
# Swing-clearance credit pairs each paw with its lateral mirror (FL-FR,
# BL-BR): a swing earns at most what the mirror achieved on ITS last swing
# within this window. Kills the one-sided stilt-turn exploit (imitAA_1:
# right paws 19-22 mm, left pair dragging, roll 28 deg).
MIRROR_PAW = (1, 0, 3, 2)
SWING_PAIR_WINDOW_STEPS = 120          # ~2 strides; also the initial grace
HIND_JOINTS = (4, 5, 6, 7)             # sim order: hind shoulders + knees
HIND_SPEED_DEADBAND_DEG = 5.0          # kwkF replay p95 |dcmd|/step (calibrated)
YAW_RATE_DEADBAND_DPS = 1.0            # on the STRIDE-MEAN signed yaw rate
FRONT_LEG_JOINTS = ((0, 1), (2, 3))    # (shoulder, knee) per front leg FL, FR
FRONT_STANCE_DEADBAND_DEG = 3.0        # kwkF replay stance-phase p95 |dcmd|


@dataclasses.dataclass
class ReferenceGait:
    """One phase-averaged stride of commanded joint angles, in sim order.

    The table is produced from a capture of the real robot's factory gait by
    `sim/extract_reference.py` and shipped as `sim/reference/gait_kwkF.json`;
    the imitation, phase, RSI, amplitude and mirror terms all read it through
    `at_phase()`. The loader lives here, with its consumer, so that the
    environment depends on nothing but the JSON file.
    """
    period_s: float
    table_deg: np.ndarray          # (n_phase, 8), sim order

    def at_phase(self, phi: float) -> np.ndarray:
        """Linear interpolation on the cyclic table, phi in [0, 1]."""
        n = len(self.table_deg)
        x = (phi % 1.0) * n
        i = int(x) % n
        frac = x - int(x)
        return (1 - frac) * self.table_deg[i] + frac * self.table_deg[(i + 1) % n]

    def save(self, path) -> None:
        pathlib.Path(path).write_text(json.dumps({
            "period_s": self.period_s,
            "n_phase": len(self.table_deg),
            "table_deg": self.table_deg.tolist(),
            "order": "simulation (even=shoulder, odd=knee; HW_TO_SIM applied)",
            "source": "kwkF factory gait, measured commanded angles",
        }, indent=1) + "\n")

    @classmethod
    def load(cls, path) -> "ReferenceGait":
        raw = json.loads(pathlib.Path(path).read_text())
        return cls(period_s=float(raw["period_s"]),
                   table_deg=np.asarray(raw["table_deg"], dtype=float))


@dataclasses.dataclass
class Sim2RealConfig:
    """Control-loop timing and domain randomization. Zeros = deterministic.

    Measured values to enable for a randomized run (the measurements are
    tabulated in docs/04-firmware.md): latency 0.0081 is already the default
    -- the `V~` round trip at 921600 baud is p50 8.1 / p95 8.9 ms;
    imu_noise_deg 0.2 is the attitude stability at rest. Servo resolution
    of 1 deg is always on, via command rounding.
    """
    dt: float = 1.0 / 40               # control period [s]; 20/25/30/40 Hz supported
    latency: float = 0.0081            # actuation delay [s], measured V~ p50
    episode_length: int = EPISODE_LENGTH   # 250 steps
    yaw_mode: str = "zero"             # "zero" | "relative" | "raw" (observation.py)

    rand_gain: float = 0.0             # +- fraction on motor force, per episode
    rand_mass: float = 0.0             # +- fraction on every link mass, per episode
    rand_latency: float = 0.0          # +- seconds on latency, per step
    rand_dt: float = 0.0               # +- fraction on control period, per step
    imu_noise_deg: float = 0.0         # +- deg uniform on yaw/pitch/roll, per step
    gyro_noise_dps: float = 0.0        # +- deg/s uniform on gx/gy, per step
    # Hardware-asymmetry randomization: the real unit's left hind leg is
    # consistently the jitteriest, which a uniform gain cannot express.
    rand_gain_asym: float = 0.0        # +- fraction on motor force, per JOINT, per episode
    rand_friction: float = 0.0         # +- fraction on ground lateral friction, per episode
    # Series-elastic linkage springs (not in the URDF): per-joint servo
    # position gain, log-uniform in [0.1/(1+r), 0.1*(1+r)] per episode.
    # Measured on the real unit: the right hind spring is stiffer than the
    # other three legs, and emulating exactly that in sim reproduced both the
    # left-hind command jitter and the turn observed on hardware.
    rand_stiffness: float = 0.0
    # True series elasticity:
    # when series_k_nm_rad > 0 the rigid position servo is replaced by
    # spring-PD torque control, tau = clip(k*(cmd - theta) - c*thetadot,
    # +-motor_force), so joints SAG under load the way the real linkage
    # springs do -- the dynamics gap behind imitM's deterministic hardware
    # fall (commands stayed on-reference while the body pitched over).
    series_k_nm_rad: float = 0.0       # spring constant [N*m/rad]; 0 = rigid servo
    series_c: float = 0.005            # spring damping [N*m*s/rad]; ~critical at k=1
    # Constant series_c leaves the damping RATIO falling as 1/sqrt(k), which
    # made k >= 8 numerically unusable (zeta ~ 0.25 vibration read as instant
    # falls). When > 0, jointDamping = series_c * sqrt(k_j / series_c_ref_k)
    # per joint, holding zeta at its value at k = series_c_ref_k. 0 = legacy.
    series_c_ref_k: float = 0.0        # reference k for damping-ratio scaling
                                       # (larger values destabilize the substepping)
    rand_series_k: float = 0.0         # +- fraction on k, per JOINT, per episode
    # Stick-slip contact (floor-robustness plan addendum): the point-contact
    # Coulomb model has one mu and cannot express "grip drops once a paw
    # starts sliding" -- the adjudicated mechanism of the acrylic falls
    # (support-tripod slip -> knee-first contact -> nose-dive). When
    # slip_mu_s > 0, each paw carries lateralFriction mu_s while stuck and
    # mu_k while its contact slides faster than slip_v_th. Parameters are
    # anchored by inverse search (reproduce imitQ's 3.5 s acrylic fall).
    slip_mu_s: float = 0.0             # static-side paw friction; 0 = model off
    slip_mu_k: float = 0.3             # kinetic-side paw friction (<= mu_s)
    slip_v_th: float = 0.02            # tangential speed threshold [m/s]
    # Cable-like disturbance ("the USB cable hangs off the right side"):
    # a constant world-horizontal pull of U(0.25, 1)*this many Newtons in a
    # random direction, applied every substep at a rear-right body point.
    rand_pull_n: float = 0.0
    # Transient shoves (user directive 2026-07-29: with only a twitchy gyro
    # to sense by, policies answer tilt with vibration and fall harder --
    # train them to answer with whole-leg stepping instead). Mean one push
    # per ~2 s, lasting 0.1-0.3 s, magnitude U(0.3,1)*this many Newtons in
    # a random horizontal direction at the base.
    rand_push_n: float = 0.0
    # Reported yaw drifts on hardware (~3.4 deg/s measured). A per-episode
    # constant drift rate teaches the policy not to chase the bias when the
    # yaw is actually observed (yaw_mode "relative"/"raw").
    rand_yaw_drift_dps: float = 0.0    # +- deg/s constant bias rate on telemetry yaw
    # Straight-walking shaping, unramped like contact_penalty: charged on the
    # TRUE physics pose, not the (possibly drifting) telemetry.
    heading_penalty: float = 0.0       # * yaw_rad^2 per step
    lateral_penalty: float = 0.0       # * y_m^2 per step
    # Soft touchdown (user observation: the factory gait decelerates the
    # foot just before contact; policies scratch down at speed and that
    # scratching is the acrylic failure's signature). Charges the square of
    # each paw's downward speed at the substep it first touches, unramped.
    landing_penalty: float = 0.0       # * sum(impact v_z^2) [m^2/s^2] per step
    # Per-touchdown clip on the charged v_z^2. Without it, early-training
    # stomping on a rigid plant pays orders of magnitude more than any
    # gait-level signal and PPO learns 'never touch down' (imitAH tripod,
    # imitAH2 diagonal drag). A good gait's impacts sit far below any sane
    # cap (kwkF rigid: 0.0018/step total). 0 = uncapped (legacy).
    landing_impact_cap: float = 0.0    # max v_z^2 charged per touchdown
    # Swing clearance (user observation on imitY_1: front paws never left the
    # floor -- 'scratch walking'; amplitude imitation collapsed while phase
    # held). Each completed swing credits the paw's max height above its
    # liftoff point, normalised by swing_h_cap_m and capped at 1 per paw so
    # jumping cannot farm reward.
    swing_clearance_w: float = 0.0     # * sum(min(swing max h / cap, 1)) per step
    swing_h_cap_m: float = 0.015       # clearance credit saturates here [m]
    # The fronts carry the load, so an all-paw credit leaks to the cheap hind
    # legs (imitAL3w2: hind 6.7/7.7 mm farmed while fronts kept scuffing) or
    # parks a leg mid-air (w5: FL duty 0.00 tripod). Restrict credit to FL/FR.
    swing_clearance_front_only: bool = False
    # The strict mirror cap starves the gradient when a pair starts at zero
    # clearance (imitAL3f2: one paw lifting earns 0 because its mirror's
    # peak is 0, so lifting never pays). Fraction of swing_h_cap_m a paw may
    # earn without a recent mirror swing; bounds the one-sided exploit.
    swing_clearance_solo_floor: float = 0.0
    # Plan option B (2026-07-30 swing-clearance plan): charge the per-joint
    # p2p amplitude DEFICIT of the last stride vs the kwkF reference,
    # w * sum_j max(0, 1 - p2p_j / ref_p2p_j), ramped. The sigma-25
    # imitation reward lets amplitudes shrink 40-60% almost free (scratch
    # walking); every clearance-credit design was farmed or gradient-starved
    # (AL3w/f/g), so charge the amplitude shrinkage itself: dense gradient,
    # left/right symmetric by construction, overshoot earns nothing.
    amp_penalty: float = 0.0
    # Task-space imitation of the reference PAW HEIGHT (plan option E): the
    # amp probe showed command p2p already exceeds the reference while the
    # front paws skim the floor -- the pathology is joint PHASING, which
    # joint-space imitation at sigma 25 leaves free. Charge the front paws'
    # deviation from the kwkF replay's phase-locked height trajectory:
    # w * sum_front |h - h_ref(phase)| / swing_h_cap_m, ramped. Tracking a
    # reference cannot be farmed (overshoot is charged too).
    paw_track_penalty: float = 0.0
    paw_track_ref_path: str = "reference/pawh_kwkF.json"   # relative to sim/
    # Contact-SCHEDULE imitation (gait anatomy 2026-07-31): the policy's
    # main swing already clears 9-14mm -- scuffing is 3-4 micro-swings /
    # stutter-steps per stride (replay: ONE clean swing, airborne-window
    # contact 0.02 vs policy 0.13). Charge each paw's mismatch against the
    # replay's phase-locked contact table: w * sum_paws |touching -
    # ref_contact(phase)|, ramped. Same reference file as paw_track.
    contact_track_penalty: float = 0.0
    # Asymmetric variant of paw_track: charge only the paw's DROP below the
    # reference arc, max(0, ref_h - h) / cap. Gait anatomy: the policy's
    # swing arc dips to touch mid-window (chopping one swing into 3-4
    # scuff segments) while the replay's arc is a monotone 8.5mm hump --
    # dipping is the defect, flying higher is not.
    paw_track_below_only: bool = False
    # Active straightness (user directive 2026-07-31: the learned gait must
    # NOT turn, otherwise it is just a kwkF copy). Charge the STRIDE-MEAN
    # signed yaw rate above a deadband: w * max(0, |mean dps| - 1)^2 per
    # step once the one-stride buffer fills, ramped. The mean cancels the
    # gait's own yaw oscillation (pb6 swings +-21 dps instantaneously --
    # charging the instantaneous rate made both AL5yr runs collapse to
    # belly-rest standing) and keeps only net turning. World-frame
    # heading/lateral penalties killed forward 4 times (route closed).
    yaw_rate_penalty: float = 0.0
    # Front-pair trajectory mirror symmetry under the trot's half-period
    # shift (user observation 2026-07-31: the left-front lands with the
    # knee EXTENDED -- shin contact -- while the right-front lands flexed;
    # sim reproduces the 16 deg touchdown asymmetry, kwkF reference is
    # symmetric at 1 deg). Charge w * (|FLs(t)-FRs(t-T/2)| +
    # |FLk(t)-FRk(t-T/2)|) / 10 deg per step once the half-stride buffer
    # fills, ramped. Dense, event-free; a symmetric touchdown pose is the
    # special section of a symmetric trajectory.
    front_mirror_penalty: float = 0.0
    # Stance-phase front-joint speed (user final requirement 2026-07-31:
    # "the front-leg vibration is the last thing"). 85% of the hardware HF
    # lives in the front legs (front knees 876/893 vs hind 70-224, run -14)
    # and the sim excess is stance-phase (ftm05 stance p95 6.0 vs kwkF 3.0
    # deg/step; swing is nearly reference). Charge w * max(0, |dcmd|-3)^2
    # over front joints ONLY while that leg's paw touches the ground,
    # ramped. Swing speed stays free -- clearance needs it.
    front_stance_speed_penalty: float = 0.0
    # Real-side standard anti-vibration filter (player --gyro-notch): RBJ
    # biquad band-stop on the gyro observation. Training must run the SAME
    # filter or the observation contracts diverge (sim2real gyro pipeline).
    gyro_notch_hz: float = 0.0         # 0 = off; robot standard is 6.3 Hz
    gyro_notch_q: float = 1.6          # matches the player's hardcoded Q
    # The hardware lean (-6.5 deg mean pitch) eats front clearance; charge the
    # standing tilt like heading_penalty charges yaw.
    pitch_penalty: float = 0.0         # * pitch_rad^2 per step (true pose)
    # Anti-kick (user directive: propel by footfall, not by pushing off).
    # Charges the substep-mean of sum-over-contacting-paws tangential speed^2.
    # CAUTION (footfall-signature probe, 2026-07-30): in the spring-k4 plant
    # the kwkF replay itself slips MORE than trained policies (0.015 vs
    # 0.008 /step), so this knob can fight the imitation reward -- calibrate
    # against the reference's own slip before leaning on it.
    stance_slip_penalty: float = 0.0   # * mean paw stance v_t^2 per step

    # Hind-bounce suppression (AK/AKb hardware adjudication: the hind-leg
    # bounce is the rotation source AND the fall source). Charges hind-joint
    # command speed ABOVE a deadband: sum over the 4 hind joints of
    # max(0, |dcmd_deg| - HIND_SPEED_DEADBAND_DEG)^2 per step. The deadband
    # is the kwkF replay's p95 hind speed, so the standard gait walks free
    # while bounce spikes pay.
    hind_speed_penalty: float = 0.0    # * sum max(0,|dcmd|-5)^2 [deg^2] per step

    # Yaw-rate observation channel (docs/04-firmware.md change 5: V response
    # carries gz as its 14th field). Rotation suppression wants the instantaneous
    # rate, not the drifting integrated angle. Grows the observation to 247
    # (+phase 2 = 249); models trained either way are incompatible.
    gyro_z_in_obs: bool = False

    # Force-graded version of contact_penalty (user directive 2026-07-30):
    # charge the NORMAL FORCE [N] non-paw links press into the ground, so a
    # graze (~0.05 N) costs almost nothing while load-bearing shin contact
    # (imitQ_1: median 4 N on the front shins, 1 step in 5) is expensive.
    # The kwkF replay carries zero non-paw force with the same geometry.
    contact_force_penalty: float = 0.0  # * sum of non-paw normal forces [N] per step

    # Gait-shaping knobs. Defaults reproduce upstream behaviour exactly.
    # Upstream ramps its penalties by session_steps/2e6, which across 8 workers
    # tops out at ~0.125 over a 2 M-step run -- cheap enough that a policy can
    # thrash the commands across the full +-110 range and still profit (observed:
    # roll p2p 87 deg vs the real gait's 14.5). penalty_floor sets a minimum
    # coefficient so smoothness/stability cost applies from step one; the bounds
    # clamp the integrated command per joint group (the V-loop command has no
    # physical anchor, unlike upstream's measured-angle integration) and double
    # as servo protection on hardware.
    # Imitation of the measured kwkF reference gait (sim/reference/):
    # r_imit = weight * exp(-mean((cmd - ref(phase))^2) / sigma^2), a positive
    # reward: standing still earns nothing, so it cannot cause the freeze that
    # pure penalties did. The phase clock lives in the env only -- the
    # observation contract (246 floats) is untouched and deployment needs no
    # change. weight=0 (default) disables everything.
    imitation_weight: float = 0.0
    imitation_sigma_deg: float = 15.0
    reference_gait_path: str = "reference/gait_kwkF.json"   # relative to sim/
    # Fallback, enacted after two runs ignored the reference period: append
    # [sin 2pi*phi, cos 2pi*phi] of the same episode clock to the observation
    # (246 -> 248 floats). phi needs only the host's step counter and the
    # reference period, so deployment stays hardware-realizable; the default
    # keeps the 246-float contract byte-identical.
    phase_in_obs: bool = False
    # Reference State Initialization (DeepMimic): reset at a random phase
    # phi0 with the joints on ref(phi0), so every phase is experienced from
    # step one. Enacted after imitC..F all converged to a double-frequency
    # trot with the tracking error pinned at ~22 deg regardless of (w, sigma)
    # while an open-loop replay of the reference walks fine -- a local optimum
    # RSI is the standard cure for.
    # Training-only: deployment always starts at phi0 = 0, the rest pose.
    rsi: bool = False

    # A/B model swap: alternative URDF carrying the measured bittle-mujoco
    # mass properties (generated by sim/models/port_inertia.py). Defaults
    # keep behaviour byte-identical.
    # use_file_inertia MUST be set together with a URDF that carries real
    # inertia tensors -- without the flag PyBullet silently ignores them and
    # recomputes inertia from the collision shapes.
    urdf_path: str = "models/bittle_esp32.urdf"   # relative to sim/
    use_file_inertia: bool = False

    penalty_floor: float = 0.0         # min penalty coefficient (upstream ramp still applies above it)
    stability_scale: float = 1.0       # multiplies the roll/pitch-rate penalty (FAC_STABILITY term)
    smooth_scale: float = 1.0          # multiplies the jerk penalty (FAC_SMOOTH terms)
    forward_cap_mps: float = 0.0       # cap on rewarded forward speed [m/s]; 0 = off
    contact_penalty: float = 0.0       # per step, per non-paw link on the ground; unramped; 0 = off
    shoulder_bound_deg: tuple = (-BOUND_ANG, BOUND_ANG)   # command clamp, sim even indices
    knee_bound_deg: tuple = (-BOUND_ANG, BOUND_ANG)       # command clamp, sim odd indices

    def __post_init__(self):
        if self.dt <= 0:
            raise ValueError(f"dt must be positive, got {self.dt}")
        if self.yaw_mode not in ("zero", "relative", "raw"):
            raise ValueError(f"unknown yaw_mode: {self.yaw_mode}")
        if not 0 <= self.latency <= self.dt:
            raise ValueError(f"latency must be within [0, dt], got {self.latency}")
        for name in ("rand_gain", "rand_mass", "rand_latency", "rand_dt",
                     "imu_noise_deg", "gyro_noise_dps", "penalty_floor",
                     "stability_scale", "smooth_scale", "forward_cap_mps",
                     "contact_penalty", "imitation_weight", "rand_gain_asym",
                     "rand_friction", "rand_yaw_drift_dps", "heading_penalty",
                     "lateral_penalty", "rand_pull_n", "rand_stiffness",
                     "series_k_nm_rad", "series_c", "rand_series_k",
                     "series_c_ref_k",
                     "rand_push_n", "landing_penalty", "swing_clearance_w",
                     "pitch_penalty", "stance_slip_penalty",
                     "landing_impact_cap", "contact_force_penalty",
                     "hind_speed_penalty", "amp_penalty",
                     "paw_track_penalty", "contact_track_penalty",
                     "yaw_rate_penalty", "front_mirror_penalty",
                     "front_stance_speed_penalty"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if self.swing_h_cap_m <= 0:
            raise ValueError(
                f"swing_h_cap_m must be > 0, got {self.swing_h_cap_m}")
        if not 0 <= self.swing_clearance_solo_floor <= 1:
            raise ValueError(
                f"swing_clearance_solo_floor must be in [0, 1], got "
                f"{self.swing_clearance_solo_floor}")
        if self.gyro_notch_hz < 0 or self.gyro_notch_hz >= 0.5 / self.dt:
            raise ValueError(
                f"gyro_notch_hz must be in [0, Nyquist={0.5 / self.dt:.1f}), "
                f"got {self.gyro_notch_hz}")
        if self.gyro_notch_hz and self.gyro_notch_q <= 0:
            raise ValueError(
                f"gyro_notch_q must be > 0, got {self.gyro_notch_q}")
        if self.imitation_sigma_deg <= 0:
            raise ValueError(
                f"imitation_sigma_deg must be > 0, got {self.imitation_sigma_deg}")
        if self.slip_mu_s > 0:
            if not 0 < self.slip_mu_k <= self.slip_mu_s:
                raise ValueError(
                    f"slip_mu_k must satisfy 0 < mu_k <= mu_s, got "
                    f"{self.slip_mu_k} vs {self.slip_mu_s}")
            if self.slip_v_th <= 0:
                raise ValueError(
                    f"slip_v_th must be > 0, got {self.slip_v_th}")
        for name in ("shoulder_bound_deg", "knee_bound_deg"):
            lo, hi = getattr(self, name)
            if not (-BOUND_ANG <= lo < hi <= BOUND_ANG):
                raise ValueError(
                    f"{name} must satisfy -{BOUND_ANG} <= min < max <= "
                    f"{BOUND_ANG}, got {(lo, hi)}")


class BittleSim2RealEnv(gym.Env):
    """opencat-gym physics with the measured real-robot control loop on top."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 40}

    def __init__(self, config: Sim2RealConfig | None = None, gui: bool = False,
                 render_mode: str | None = None,
                 width: int = 640, height: int = 480,
                 camera_distance: float = 0.6, camera_yaw: float = -170.0,
                 camera_pitch: float = -25.0):
        self.cfg = config or Sim2RealConfig()
        # Series-elastic mode needs finer substeps: the explicit spring
        # torque on the tiny link inertias is only stable for
        # omega*dt = sqrt(k/I)*dt < 2, so run the physics 4x finer there.
        mult = 4 if self.cfg.series_k_nm_rad > 0 else 1
        self.n_substeps = round(PHYSICS_HZ * mult * self.cfg.dt)
        self._substep_dt = self.cfg.dt / self.n_substeps

        # PyBullet session. Adopted from opencat-gym's OpenCatGymEnv.__init__
        # (MIT), with GUI made a constructor argument instead of a module
        # constant so SubprocVecEnv workers do not each open a window.
        if render_mode not in (None, "human", "rgb_array"):
            raise ValueError(
                f"render_mode must be None, 'human' or 'rgb_array', got {render_mode!r}")
        self.render_mode = render_mode
        self.gui = bool(gui)

        if self.gui:
            display = os.environ.get("DISPLAY", "").strip()
            if not display and pathlib.Path("/tmp/.X11-unix/X0").exists():
                display = ":0"
            if not display:
                raise RuntimeError(
                    "gui=True but no X display is reachable. p.connect(p.GUI) would "
                    "terminate this process from C++ (exit 1) rather than fail "
                    "cleanly, so the check has to happen here. Use gui=False with "
                    "render_mode='rgb_array' for headless rendering.")
            os.environ["DISPLAY"] = display

        p.connect(p.GUI if self.gui else p.DIRECT)
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        p.resetDebugVisualizerCamera(cameraDistance=0.5, cameraYaw=-170,
                                     cameraPitch=-40,
                                     cameraTargetPosition=[0.4, 0, 0])

        self.step_counter = 0
        self.step_counter_session = 0
        self.state_history = np.array([])
        self.angle_history = np.array([])
        self.bound_ang = np.deg2rad(BOUND_ANG)

        self.action_space = gym.spaces.Box(np.array([-1] * 8), np.array([1] * 8))
        self.observation_space = gym.spaces.Box(
            np.array([-1] * SIZE_OBSERVATION), np.array([1] * SIZE_OBSERVATION))

        # Camera for render(mode='rgb_array'); tracks the robot's base.
        self._width = width
        self._height = height
        self._camera = dict(distance=camera_distance, yaw=camera_yaw,
                            pitch=camera_pitch)
        self._warned_human_headless = False

        self.metadata = dict(self.metadata,
                             render_fps=round(1.0 / self.cfg.dt))
        self._builder = ObservationBuilder(yaw_mode=self.cfg.yaw_mode,
                                           use_gz=self.cfg.gyro_z_in_obs)
        self.command_deg = START_POSE_DEG.astype(int).copy()
        self.last_telemetry: dict = {}
        self.motor_force = MOTOR_FORCE
        self.nominal_base_mass: float = 0.0
        self.step_counter_session = 0
        # Per-joint command clamps in sim order (even = shoulder, odd = knee).
        sh, kn = self.cfg.shoulder_bound_deg, self.cfg.knee_bound_deg
        self._cmd_lo = np.array([sh[0], kn[0]] * 4)
        self._cmd_hi = np.array([sh[1], kn[1]] * 4)

        self._ref = None
        self._phase0 = 0.0
        self._yaw_bias = 0.0
        self._yaw_drift_dps = 0.0
        self._pull_force = np.zeros(3)
        self._position_gains = None
        self._series_k = None
        self._sea_target_rad = None
        self._paw_mu = None
        self._push_force = np.zeros(3)
        self._push_steps_left = 0
        self._paw_airborne_vz = np.zeros(len(PAW_LINKS))
        self._paw_in_contact = np.zeros(len(PAW_LINKS), dtype=bool)
        self._impact_v2_accum = 0.0
        self.last_impact_v2 = 0.0
        self._paw_lift_z0 = np.zeros(len(PAW_LINKS))
        self._paw_swing_h = np.zeros(len(PAW_LINKS))
        self._clearance_accum = 0.0
        self.last_swing_clearance = 0.0
        self._paw_last_peak = np.zeros(len(PAW_LINKS))
        self._paw_last_swing_step = [None] * len(PAW_LINKS)
        self._slip2_accum = 0.0
        self._slip2_substeps = 0
        self.last_stance_slip = 0.0
        self.last_hind_speed_excess = 0.0
        self.last_nonpaw_force = 0.0
        self.last_amp_deficit = 0.0
        self._amp_window = 0
        self._amp_buf = None
        self.last_paw_track_err = 0.0
        self.last_contact_track_err = 0.0
        self.last_yaw_rate_excess = 0.0
        self.last_front_mirror_err = 0.0
        self.last_front_stance_excess = 0.0
        self._pawh_table = None
        self._contact_table = None
        if self.cfg.paw_track_penalty > 0 or self.cfg.contact_track_penalty > 0:
            ppath = pathlib.Path(self.cfg.paw_track_ref_path)
            if not ppath.is_absolute():
                ppath = _HERE / ppath
            if not ppath.exists():
                raise FileNotFoundError(
                    f"paw height reference not found: {ppath}. Paths in "
                    "Sim2RealConfig are resolved relative to sim/; generate "
                    "one with extract_reference.py --mode paw-height.")
            raw = json.loads(ppath.read_text())
            self._pawh_table = np.asarray(raw["table_h_m"], dtype=float)
            if self.cfg.contact_track_penalty > 0:
                if "contact" not in raw:
                    raise ValueError(
                        f"{ppath} has no 'contact' table -- regenerate it "
                        "with extract_reference.py --mode paw-height")
                self._contact_table = np.asarray(raw["contact"], dtype=float)
        if (self.cfg.imitation_weight > 0 or self.cfg.phase_in_obs
                or self.cfg.rsi or self.cfg.amp_penalty > 0
                or self.cfg.paw_track_penalty > 0
                or self.cfg.contact_track_penalty > 0
                or self.cfg.yaw_rate_penalty > 0
                or self.cfg.front_mirror_penalty > 0):
            path = pathlib.Path(self.cfg.reference_gait_path)
            if not path.is_absolute():
                path = _HERE / path
            if not path.exists():
                raise FileNotFoundError(
                    f"reference gait not found: {path}. Paths in "
                    "Sim2RealConfig are resolved relative to sim/; generate "
                    "one with extract_reference.py --mode joints.")
            self._ref = ReferenceGait.load(path)
            if self.cfg.amp_penalty > 0:
                p2p = (self._ref.table_deg.max(axis=0)
                       - self._ref.table_deg.min(axis=0))
                if np.any(p2p <= 0):
                    raise ValueError(
                        "amp_penalty needs a reference with nonzero p2p on "
                        f"every joint, got {p2p}")
                self._amp_ref_p2p = p2p
                self._amp_window = max(2, round(self._ref.period_s
                                                / self.cfg.dt))
        extra = (1 if self.cfg.gyro_z_in_obs else 0) \
            + (2 if self.cfg.phase_in_obs else 0)
        if extra:
            n = self.observation_space.shape[0] + extra
            self.observation_space = gym.spaces.Box(
                np.array([-1.0] * n), np.array([1.0] * n),
                dtype=self.observation_space.dtype)

    # -- lifecycle and rendering -----------------------------------------

    def close(self):
        p.disconnect()

    def is_fallen(self) -> bool:
        """Fallen when roll or pitch exceeds 1.3 rad.

        Criterion adopted from ger01d/opencat-gym (MIT), opencat_gym_env.py:310.
        """
        _, orient = p.getBasePositionAndOrientation(self.robot_id)
        roll, pitch, _ = p.getEulerFromQuaternion(orient)
        return abs(roll) > 1.3 or abs(pitch) > 1.3

    def render(self, mode: str | None = None):
        """Render the current frame.

        `rgb_array` returns an (H, W, 3) uint8 array from `getCameraImage` with
        the CPU TinyRenderer, using a camera that tracks the robot's base so it
        stays in frame while walking. No display and no GPU needed; this is the
        mode `gait_stats.py --video` records.

        `human` is a deliberate no-op. With `gui=True` the frame is already on
        screen: PyBullet's GUI client owns its own window and render loop, so
        there is nothing for `render()` to push into it. `human` without a GUI
        connection warns once and returns None rather than fail silently.

        `mode` is accepted for callers written against the pre-0.26 Gym API;
        Gymnasium 1.x calls `render()` with no arguments and reads
        `self.render_mode`.
        """
        mode = mode or self.render_mode
        if mode is None:
            return None

        if mode == "human":
            if not self.gui and not self._warned_human_headless:
                self._warned_human_headless = True
                warnings.warn(
                    "render(mode='human') on an env built with gui=False does "
                    "nothing: the simulation is running under p.DIRECT and has "
                    "no window. Pass gui=True (needs a display), or use "
                    "render_mode='rgb_array' and save the frames.",
                    RuntimeWarning, stacklevel=2,
                )
            return None

        if mode != "rgb_array":
            raise ValueError(f"unsupported render mode {mode!r}")

        target = p.getBasePositionAndOrientation(self.robot_id)[0]
        view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=target, distance=self._camera["distance"],
            yaw=self._camera["yaw"], pitch=self._camera["pitch"],
            roll=0, upAxisIndex=2,
        )
        proj = p.computeProjectionMatrixFOV(
            fov=60, aspect=self._width / self._height, nearVal=0.05, farVal=10.0,
        )
        # ER_TINY_RENDERER is the CPU rasteriser: works under p.DIRECT, and does
        # not depend on the GUI client's OpenGL context.
        img = p.getCameraImage(self._width, self._height,
                               viewMatrix=view, projectionMatrix=proj,
                               renderer=p.ER_TINY_RENDERER)
        rgba = np.reshape(np.asarray(img[2], dtype=np.uint8),
                          (self._height, self._width, 4))
        return rgba[:, :, :3]

    def track_camera(self):
        """Point the GUI's interactive camera at the robot.

        Only meaningful with gui=True: the debug camera is set once in
        __init__ at a fixed target, so the robot walks out of frame.
        """
        if not self.gui:
            return
        target = p.getBasePositionAndOrientation(self.robot_id)[0]
        p.resetDebugVisualizerCamera(
            cameraDistance=self._camera["distance"],
            cameraYaw=self._camera["yaw"],
            cameraPitch=self._camera["pitch"],
            cameraTargetPosition=list(target),
        )

    # -- helpers ---------------------------------------------------------

    def _apply_motors(self, command_deg: np.ndarray) -> None:
        if self._series_k is not None:
            # Series-elastic mode: the command only moves the spring anchor;
            # the spring-PD torque is injected per substep in _substep().
            self._sea_target_rad = np.deg2rad(command_deg.astype(float))
            return
        kwargs = {}
        if self._position_gains is not None:
            kwargs["positionGains"] = list(self._position_gains)
        p.setJointMotorControlArray(
            self.robot_id, self.joint_id, p.POSITION_CONTROL,
            np.deg2rad(command_deg.astype(float)),
            forces=np.ones(8) * self.motor_force, **kwargs)

    def _substep(self) -> None:
        """One physics substep, with per-substep actuation re-applied first:
        the spring-PD torque (series-elastic mode) and the cable-like pull
        both last only a single stepSimulation."""
        if self._series_k is not None:
            states = p.getJointStates(self.robot_id, self.joint_id)
            theta = np.array([s[0] for s in states])
            # Passive spring: transmits k*delta regardless of the servo
            # stall torque, so only a wide numerical safety clip applies.
            # Damping lives in the solver's implicit jointDamping.
            tau = np.clip(self._series_k * (self._sea_target_rad - theta),
                          -5.0, 5.0)
            p.setJointMotorControlArray(
                self.robot_id, self.joint_id, p.TORQUE_CONTROL,
                forces=list(tau))
        if self._pull_force.any():
            pos, quat = p.getBasePositionAndOrientation(self.robot_id)
            rot = np.asarray(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
            attach = np.asarray(pos) + rot @ np.array([-0.04, -0.03, 0.02])
            p.applyExternalForce(self.robot_id, -1, self._pull_force,
                                 attach, p.WORLD_FRAME)
        if self._push_steps_left > 0:
            pos = p.getBasePositionAndOrientation(self.robot_id)[0]
            p.applyExternalForce(self.robot_id, -1, self._push_force,
                                 pos, p.WORLD_FRAME)
        if self._paw_mu is not None:
            for i, link in enumerate(PAW_LINKS):
                sliding = False
                if p.getContactPoints(bodyA=self.robot_id, linkIndexA=link):
                    v = p.getLinkState(self.robot_id, link,
                                       computeLinkVelocity=1)[6]
                    sliding = math.hypot(v[0], v[1]) > self.cfg.slip_v_th
                mu = self.cfg.slip_mu_k if sliding else self.cfg.slip_mu_s
                if mu != self._paw_mu[i]:
                    p.changeDynamics(self.robot_id, link, lateralFriction=mu)
                    self._paw_mu[i] = mu
        if (self.cfg.landing_penalty or self.cfg.swing_clearance_w
                or self.cfg.stance_slip_penalty):
            self._slip2_substeps += 1
            for i, link in enumerate(PAW_LINKS):
                touching = bool(p.getContactPoints(bodyA=self.robot_id,
                                                   linkIndexA=link))
                if touching and self.cfg.stance_slip_penalty:
                    v = p.getLinkState(self.robot_id, link,
                                       computeLinkVelocity=1)[6]
                    self._slip2_accum += v[0] ** 2 + v[1] ** 2
                if touching and not self._paw_in_contact[i]:
                    # Touchdown: charge the airborne downward speed we saw
                    # on the previous substep, and credit the swing's peak
                    # height above its liftoff point -- capped by
                    # swing_h_cap_m (jumping must not farm reward) AND by
                    # the mirror paw's last swing peak (one-sided lifting
                    # must not either).
                    impact = min(0.0, self._paw_airborne_vz[i]) ** 2
                    if self.cfg.landing_impact_cap > 0:
                        impact = min(impact, self.cfg.landing_impact_cap)
                    self._impact_v2_accum += impact
                    if self.cfg.swing_clearance_w and not (
                            self.cfg.swing_clearance_front_only and i >= 2):
                        m = MIRROR_PAW[i]
                        m_step = self._paw_last_swing_step[m]
                        if m_step is not None:
                            fresh = (self.step_counter - m_step
                                     <= SWING_PAIR_WINDOW_STEPS)
                            allow = self._paw_last_peak[m] if fresh else 0.0
                        elif self.step_counter <= SWING_PAIR_WINDOW_STEPS:
                            allow = self.cfg.swing_h_cap_m   # start-up grace
                        else:
                            allow = 0.0
                        allow = max(allow,
                                    self.cfg.swing_clearance_solo_floor
                                    * self.cfg.swing_h_cap_m)
                        self._clearance_accum += min(
                            self._paw_swing_h[i], allow,
                            self.cfg.swing_h_cap_m) / self.cfg.swing_h_cap_m
                        self._paw_last_peak[i] = min(
                            self._paw_swing_h[i], self.cfg.swing_h_cap_m)
                        self._paw_last_swing_step[i] = self.step_counter
                    self._paw_swing_h[i] = 0.0
                elif not touching:
                    state = p.getLinkState(self.robot_id, link,
                                           computeLinkVelocity=1)
                    self._paw_airborne_vz[i] = state[6][2]
                    if self._paw_in_contact[i]:
                        # Liftoff: clearance is measured from here.
                        self._paw_lift_z0[i] = state[0][2]
                        self._paw_swing_h[i] = 0.0
                    else:
                        self._paw_swing_h[i] = max(
                            self._paw_swing_h[i],
                            state[0][2] - self._paw_lift_z0[i])
                self._paw_in_contact[i] = touching
        p.stepSimulation()

    def _notch_gyro(self, gyro):
        """Mirror the robot player's --gyro-notch biquad (RBJ band-stop).

        Same coefficients, same state layout [x1, x2, y1, y2], same
        first-sample initialisation (unity output on sample one, no startup
        transient). Applied after telemetry noise/quantisation and before the
        ObservationBuilder -- the player's exact position in the chain.
        """
        if not self.cfg.gyro_notch_hz:
            return gyro
        xin = np.asarray(gyro, dtype=float)
        if self._notch_hist is None:
            w0 = 2 * np.pi * self.cfg.gyro_notch_hz * self.cfg.dt
            alpha = np.sin(w0) / (2 * self.cfg.gyro_notch_q)
            self._notch_ba = (
                np.array([1.0, -2 * np.cos(w0), 1.0]) / (1 + alpha),
                np.array([1.0, -2 * np.cos(w0) / (1 + alpha),
                          (1 - alpha) / (1 + alpha)]))
            self._notch_hist = [xin.copy(), xin.copy(), xin.copy(),
                                xin.copy()]
        b, a = self._notch_ba
        h = self._notch_hist
        yout = (b[0] * xin + b[1] * h[0] + b[2] * h[1]
                - a[1] * h[2] - a[2] * h[3])
        self._notch_hist = [xin, h[0], yout, h[2]]
        return tuple(yout)

    def _read_telemetry(self) -> dict:
        """Produce exactly what the firmware's V token would send.

        Joints are the command (integer degrees, hardware order). ypr and gyro
        pick up the configured sensor noise, then are quantised to 0.1-unit
        integers the way the firmware transmits them (x10 integer encoding).
        """
        _, quat = p.getBasePositionAndOrientation(self.robot_id)
        roll, pitch, yaw = p.getEulerFromQuaternion(quat)
        # Firmware sign convention (measured on the robot 2026-07-28/29): roll
        # is positive when the LEFT side dips and gy is a nose-UP rate -- both
        # opposite of the sim frame; pitch and yaw agree.
        # ObservationBuilder(flip_roll=True) negates roll, gx and gy back, so
        # telemetry must be emitted the way the firmware would send it or every
        # observation ends up mirrored against deployment.
        ypr = np.degrees([yaw, pitch, -roll])
        # The reported yaw drifts on hardware; the true pose does not.
        ypr[0] += self._yaw_bias

        omega_world = np.asarray(p.getBaseVelocity(self.robot_id)[1])
        rot = np.asarray(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        omega_body = np.degrees(rot.T @ omega_world)
        gyro = -omega_body[0:2]                         # fw convention gx, gy
        if self.cfg.gyro_z_in_obs:
            # gz is appended as raw omega_body[2], not negated like gx/gy:
            # ObservationBuilder(flip_roll=True) never flips gz (it relies
            # on the caller to hand it gz already sign-corrected -- see its
            # use_gz comment), and this function stands in for the firmware
            # telemetry that caller would otherwise correct, so it must
            # emit gz in that same already-corrected form. docs/04-firmware.md
            # change 5, V reply field 14.
            gyro = np.append(gyro, omega_body[2])

        if self.cfg.imu_noise_deg:
            ypr = ypr + self.np_random.uniform(
                -self.cfg.imu_noise_deg, self.cfg.imu_noise_deg, 3)
        if self.cfg.gyro_noise_dps:
            gyro = gyro + self.np_random.uniform(
                -self.cfg.gyro_noise_dps, self.cfg.gyro_noise_dps, len(gyro))

        return {
            "joints_hw_deg": [float(v) for v in self.command_deg[SIM_TO_HW]],
            "ypr_deg": list(np.round(ypr * 10) / 10),
            "gyro_dps": list(np.round(gyro * 10) / 10),
        }

    def _normalised_command(self) -> np.ndarray:
        return np.deg2rad(self.command_deg.astype(float)) / self.bound_ang

    def _ground_contact_count(self) -> int:
        """Non-paw links currently touching the ground plane."""
        return sum(
            1 for link in GROUND_PENALTY_LINKS
            if p.getContactPoints(bodyA=self.robot_id, bodyB=self.plane_id,
                                  linkIndexA=link))

    def _ground_contact_force(self) -> float:
        """Total normal force [N] non-paw links press into the ground."""
        total = 0.0
        for link in GROUND_PENALTY_LINKS:
            for c in p.getContactPoints(bodyA=self.robot_id,
                                        bodyB=self.plane_id, linkIndexA=link):
                total += c[9]
        return total

    def _phase(self) -> float:
        """Episode-clock phase the NEXT command will be judged at: step k
        commands at phase phi0 + k*dt/T, so this reads step_counter both for
        the reward (before the increment) and for the observation (after it).
        phi0 is 0 unless rsi picked a random start phase for this episode."""
        return (self._phase0
                + self.step_counter * self.cfg.dt / self._ref.period_s) % 1.0

    def _with_phase(self, obs: np.ndarray) -> np.ndarray:
        """Append [sin 2pi*phi, cos 2pi*phi] when phase_in_obs is on.
        Deployment mirror: the robot player appends the same two floats
        computed from its own step counter."""
        if not self.cfg.phase_in_obs:
            return obs
        a = 2.0 * math.pi * self._phase()
        return np.concatenate(
            [obs, [math.sin(a), math.cos(a)]]).astype(obs.dtype, copy=False)

    def _imitation_reward(self, command_deg, phase: float) -> float:
        """Tracking reward against the phase-interpolated reference gait."""
        err = np.asarray(command_deg, float) - self._ref.at_phase(phase)
        return self.cfg.imitation_weight * math.exp(
            -float(np.mean(err ** 2)) / self.cfg.imitation_sigma_deg ** 2)

    def _movement_reward(self, dx: float) -> float:
        """Forward-movement term. The cap makes speeds the real robot cannot
        reach (vibration propulsion hit 0.45 m/s in sim) worth no more than a
        kwkF-speed walk; backward motion always costs in full."""
        if self.cfg.forward_cap_mps > 0:
            dx = min(dx, self.cfg.forward_cap_mps * self.cfg.dt)
        return FAC_MOVEMENT * dx

    # -- gym API ---------------------------------------------------------

    def reset(self, seed=None, options=None):
        gym.Env.reset(self, seed=seed)      # seeds self.np_random only
        self.step_counter = 0
        self.arm_contact = 0

        p.resetSimulation()
        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
        p.setTimeStep(self._substep_dt)
        p.setGravity(0, 0, -9.81)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.plane_id = p.loadURDF("plane.urdf")
        flags = p.URDF_USE_SELF_COLLISION
        if self.cfg.use_file_inertia:
            flags |= p.URDF_USE_INERTIA_FROM_FILE
        # Upstream loaded "models/bittle_esp32.urdf" from the process working
        # directory, which forced a chdir into the clone. Resolve against this
        # file instead, so the env can be imported and run from anywhere.
        urdf = pathlib.Path(self.cfg.urdf_path)
        if not urdf.is_absolute():
            urdf = _HERE / urdf
        if not urdf.exists():
            raise FileNotFoundError(
                f"URDF not found: {urdf}. Paths in Sim2RealConfig.urdf_path are "
                f"resolved relative to sim/.")
        self.robot_id = p.loadURDF(str(urdf),
                                   [0, 0, 0.08],
                                   p.getQuaternionFromEuler([0, 0, 0]),
                                   flags=flags)

        self.joint_id = []
        for j in range(p.getNumJoints(self.robot_id)):
            if p.getJointInfo(self.robot_id, j)[2] in (
                    p.JOINT_PRISMATIC, p.JOINT_REVOLUTE):
                self.joint_id.append(j)
                p.changeDynamics(self.robot_id, j, maxJointVelocity=np.pi * 10)

        # Per-episode randomization: mass and actuator gain.
        self.nominal_base_mass = p.getDynamicsInfo(self.robot_id, -1)[0]
        if self.cfg.rand_mass:
            for link in [-1] + list(range(p.getNumJoints(self.robot_id))):
                nominal = p.getDynamicsInfo(self.robot_id, link)[0]
                p.changeDynamics(self.robot_id, link, mass=float(
                    nominal * (1 + self.np_random.uniform(
                        -self.cfg.rand_mass, self.cfg.rand_mass))))
        gain = 1.0 if not self.cfg.rand_gain else float(
            1 + self.np_random.uniform(-self.cfg.rand_gain, self.cfg.rand_gain))
        if self.cfg.rand_gain_asym:
            # Independent per-joint factor on top of the global one: covers
            # per-unit servo differences (the real left hind leg is weaker).
            gain = gain * (1 + self.np_random.uniform(
                -self.cfg.rand_gain_asym, self.cfg.rand_gain_asym, size=8))
        self.motor_force = MOTOR_FORCE * gain

        if self.cfg.rand_friction:
            mu = p.getDynamicsInfo(self.plane_id, -1)[1] * float(
                1 + self.np_random.uniform(-self.cfg.rand_friction,
                                           self.cfg.rand_friction))
            p.changeDynamics(self.plane_id, -1, lateralFriction=mu)

        self._yaw_bias = 0.0
        self._yaw_drift_dps = 0.0 if not self.cfg.rand_yaw_drift_dps else float(
            self.np_random.uniform(-self.cfg.rand_yaw_drift_dps,
                                   self.cfg.rand_yaw_drift_dps))

        self._position_gains = None
        if self.cfg.rand_stiffness:
            span = math.log(1 + self.cfg.rand_stiffness)
            self._position_gains = 0.1 * np.exp(
                self.np_random.uniform(-span, span, size=8))

        self._series_k = None
        if self.cfg.series_k_nm_rad > 0:
            k = np.full(8, float(self.cfg.series_k_nm_rad))
            if self.cfg.rand_series_k:
                k = k * (1 + self.np_random.uniform(
                    -self.cfg.rand_series_k, self.cfg.rand_series_k, size=8))
            self._series_k = k
            # Release the default velocity motors so our torques are the
            # only actuation, and hand the spring's damping to the solver's
            # IMPLICIT jointDamping -- an explicit -c*thetadot torque on the
            # tiny link inertias diverges for any useful c (lambda = c/I
            # far above the substep rate).
            p.setJointMotorControlArray(
                self.robot_id, self.joint_id, p.VELOCITY_CONTROL,
                forces=[0.0] * 8)
            for idx, j in enumerate(self.joint_id):
                c = float(self.cfg.series_c)
                if self.cfg.series_c_ref_k > 0:
                    c *= math.sqrt(k[idx] / self.cfg.series_c_ref_k)
                p.changeDynamics(self.robot_id, j, jointDamping=c)

        self._push_force = np.zeros(3)
        self._push_steps_left = 0
        self._paw_airborne_vz = np.zeros(len(PAW_LINKS))
        self._paw_in_contact = np.zeros(len(PAW_LINKS), dtype=bool)
        self._impact_v2_accum = 0.0
        self.last_impact_v2 = 0.0
        self.last_amp_deficit = 0.0
        if self.cfg.amp_penalty:
            self._amp_buf = collections.deque(maxlen=self._amp_window)
        self.last_yaw_rate_excess = 0.0
        if self.cfg.yaw_rate_penalty:
            self._yaw_rate_buf = collections.deque(
                maxlen=max(2, round(self._ref.period_s / self.cfg.dt)))
        self.last_front_mirror_err = 0.0
        if self.cfg.front_mirror_penalty:
            self._mirror_buf = collections.deque(
                maxlen=max(1, round(self._ref.period_s / self.cfg.dt / 2)))
        self._paw_lift_z0 = np.array([p.getLinkState(self.robot_id, link)[0][2]
                                      for link in PAW_LINKS])
        self._paw_swing_h = np.zeros(len(PAW_LINKS))
        self._clearance_accum = 0.0
        self.last_swing_clearance = 0.0
        self._paw_last_peak = np.zeros(len(PAW_LINKS))
        self._paw_last_swing_step = [None] * len(PAW_LINKS)
        self._slip2_accum = 0.0
        self._slip2_substeps = 0
        self.last_stance_slip = 0.0
        self.last_hind_speed_excess = 0.0

        self._paw_mu = None
        if self.cfg.slip_mu_s > 0:
            self._paw_mu = np.full(len(PAW_LINKS), self.cfg.slip_mu_s)
            for link in PAW_LINKS:
                p.changeDynamics(self.robot_id, link,
                                 lateralFriction=self.cfg.slip_mu_s)

        self._pull_force = np.zeros(3)
        if self.cfg.rand_pull_n:
            angle = self.np_random.uniform(0.0, 2 * math.pi)
            mag = self.cfg.rand_pull_n * self.np_random.uniform(0.25, 1.0)
            self._pull_force = np.array(
                [mag * math.cos(angle), mag * math.sin(angle), 0.0])

        start_pose = START_POSE_DEG.astype(float)
        self._phase0 = 0.0
        if self.cfg.rsi:
            self._phase0 = float(self.np_random.uniform(0.0, 1.0))
            start_pose = np.clip(np.round(self._ref.at_phase(self._phase0)),
                                 self._cmd_lo, self._cmd_hi)
        self.command_deg = start_pose.astype(int).copy()
        for jid, ang in zip(self.joint_id, np.deg2rad(start_pose)):
            p.resetJointState(self.robot_id, jid, ang)
        self._apply_motors(self.command_deg)

        # Smoothness buffer holds the last 3 normalised commands.
        self.recent_angles = np.tile(self._normalised_command(),
                                     LENGTH_RECENT_ANGLES)

        self.last_telemetry = self._read_telemetry()
        # Deployment contract (mirror this in the robot player): poll V once at
        # episode start, then builder.reset(joints, yaw) followed by one
        # builder.step() on that same telemetry to form the first observation.
        # Public calls only -- assembling the reset obs any other way would let
        # the every-2nd-step history parity diverge between sim and robot.
        self._builder = ObservationBuilder(yaw_mode=self.cfg.yaw_mode,
                                           use_gz=self.cfg.gyro_z_in_obs)
        self._builder.reset(self.last_telemetry["joints_hw_deg"],
                            yaw_deg=self.last_telemetry["ypr_deg"][0])
        self._notch_hist = None
        obs = self._builder.step(self.last_telemetry["joints_hw_deg"],
                                 self.last_telemetry["ypr_deg"],
                                 self._notch_gyro(
                                     self.last_telemetry["gyro_dps"]))

        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
        return self._with_phase(obs), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        if self.cfg.rand_push_n:
            if self._push_steps_left > 0:
                self._push_steps_left -= 1
                if self._push_steps_left == 0:
                    self._push_force = np.zeros(3)
            elif self.np_random.uniform() < self.cfg.dt / 2.0:
                angle = self.np_random.uniform(0.0, 2 * math.pi)
                mag = self.cfg.rand_push_n * self.np_random.uniform(0.3, 1.0)
                self._push_force = np.array(
                    [mag * math.cos(angle), mag * math.sin(angle), 0.0])
                self._push_steps_left = max(1, int(round(
                    self.np_random.uniform(0.1, 0.3) / self.cfg.dt)))
        new_command = np.clip(
            np.round(self.command_deg + action * STEP_ANGLE),
            self._cmd_lo, self._cmd_hi).astype(int)

        last_x = p.getBasePositionAndOrientation(self.robot_id)[0][0]

        # Control period, with optional per-step jitter.
        n_sub = self.n_substeps
        if self.cfg.rand_dt:
            n_sub = max(1, round(n_sub * (1 + self.np_random.uniform(
                -self.cfg.rand_dt, self.cfg.rand_dt))))

        # Serial round trip: the servos keep the previous command until
        # `latency` seconds into the period, then switch to the new one.
        latency = self.cfg.latency
        if self.cfg.rand_latency:
            latency += self.np_random.uniform(-self.cfg.rand_latency,
                                              self.cfg.rand_latency)
        lat_sub = int(np.clip(round(latency / self._substep_dt), 0, n_sub))

        for _ in range(lat_sub):
            self._substep()
        self._apply_motors(new_command)
        for _ in range(n_sub - lat_sub):
            self._substep()
        self._last_dcmd = np.abs(new_command - self.command_deg)
        hind_d = self._last_dcmd[list(HIND_JOINTS)]
        self.last_hind_speed_excess = float(np.sum(
            np.maximum(0.0, hind_d - HIND_SPEED_DEADBAND_DEG) ** 2)) \
            if self.cfg.hind_speed_penalty else 0.0
        self.command_deg = new_command

        # Reward, same shape and factors as upstream (the paw-slip and
        # clearance terms are omitted: FAC_SLIP = FAC_CLEARANCE = 0 upstream).
        cmd_norm = self._normalised_command()
        self.recent_angles = np.append(self.recent_angles, cmd_norm)[8:]
        prev, prev_prev = self.recent_angles[8:16], self.recent_angles[0:8]
        smooth = self.cfg.smooth_scale * np.sum(
            FAC_SMOOTH_1 * np.abs(cmd_norm - prev) ** 2
            + FAC_SMOOTH_2 * np.abs(cmd_norm - 2 * prev + prev_prev) ** 2)

        for idx in (1, 2, 4, 5):
            if p.getContactPoints(bodyA=self.robot_id, linkIndexA=idx):
                self.arm_contact += 1

        _, quat = p.getBasePositionAndOrientation(self.robot_id)
        omega_world = np.asarray(p.getBaseVelocity(self.robot_id)[1])
        rot = np.asarray(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        omega_body = rot.T @ omega_world
        vel_clip = np.clip(omega_body[0:2] * ANG_FACTOR, -1, 1)
        z_vel = p.getBaseVelocity(self.robot_id)[0][2]
        stability = (self.cfg.stability_scale
                     * FAC_STABILITY * float(np.sum(vel_clip ** 2))
                     + FAC_Z_VELOCITY * z_vel ** 2)

        current_x = p.getBasePositionAndOrientation(self.robot_id)[0][0]
        ramp = max(self.step_counter_session / PENALTY_STEPS,
                   self.cfg.penalty_floor)
        reward = (self._movement_reward(current_x - last_x)
                  - ramp * (smooth + stability
                            + FAC_ARM_CONTACT * self.arm_contact))
        r_imit = 0.0
        if self._ref is not None and self.cfg.imitation_weight > 0:
            # Phase 0 is the reset pose (the reference table is rotated to
            # start there); _phase() reads the pre-increment step counter here.
            r_imit = self._imitation_reward(self.command_deg, self._phase())
            reward += r_imit
        if self.cfg.contact_penalty:
            # Unramped: paws-only contact is a hard requirement, not a style
            # preference that phases in with training progress.
            reward -= self.cfg.contact_penalty * self._ground_contact_count()
        self.last_nonpaw_force = (self._ground_contact_force()
                                  if self.cfg.contact_force_penalty else 0.0)
        if self.cfg.contact_force_penalty:
            # Force-graded (unramped like the count): a graze costs ~nothing,
            # leaning body weight into a shin costs its Newtons.
            reward -= self.cfg.contact_force_penalty * self.last_nonpaw_force
        if self.cfg.heading_penalty or self.cfg.lateral_penalty:
            # Straightness, charged on the TRUE pose (not the drifting
            # telemetry): turning must cost even when the sensor lies.
            pos, quat = p.getBasePositionAndOrientation(self.robot_id)
            yaw_true = p.getEulerFromQuaternion(quat)[2]
            reward -= (self.cfg.heading_penalty * yaw_true ** 2
                       + self.cfg.lateral_penalty * pos[1] ** 2)
        if self.cfg.pitch_penalty:
            # The lean that eats front clearance, charged like heading.
            quat = p.getBasePositionAndOrientation(self.robot_id)[1]
            pitch_true = p.getEulerFromQuaternion(quat)[1]
            reward -= self.cfg.pitch_penalty * pitch_true ** 2
        self.last_impact_v2 = self._impact_v2_accum
        self._impact_v2_accum = 0.0
        if self.cfg.landing_penalty:
            reward -= self.cfg.landing_penalty * self.last_impact_v2
        self.last_swing_clearance = self._clearance_accum
        self._clearance_accum = 0.0
        if self.cfg.swing_clearance_w:
            reward += self.cfg.swing_clearance_w * self.last_swing_clearance
        self.last_stance_slip = (self._slip2_accum
                                 / max(self._slip2_substeps, 1))
        self._slip2_accum = 0.0
        self._slip2_substeps = 0
        if self.cfg.stance_slip_penalty:
            reward -= self.cfg.stance_slip_penalty * self.last_stance_slip
        if self.cfg.hind_speed_penalty:
            # RAMPED like smooth/stability: an unramped charge is paid on
            # every exploration step before the policy can walk, and PPO
            # learns 'freeze the hind legs' first (imitAL 1.5M: hind
            # |dcmd| 0.28 deg/step, fell in all four gate conditions) --
            # the same early-exploration trap as the landing penalty.
            reward -= (ramp * self.cfg.hind_speed_penalty
                       * self.last_hind_speed_excess)
        self.last_front_stance_excess = 0.0
        if self.cfg.front_stance_speed_penalty:
            excess = 0.0
            for k, joints in enumerate(FRONT_LEG_JOINTS):
                if p.getContactPoints(bodyA=self.robot_id,
                                      bodyB=self.plane_id,
                                      linkIndexA=PAW_LINKS[k]):
                    for j in joints:
                        excess += max(0.0, float(self._last_dcmd[j])
                                      - FRONT_STANCE_DEADBAND_DEG) ** 2
            self.last_front_stance_excess = excess
            # RAMPED (see hind_speed_penalty above).
            reward -= (ramp * self.cfg.front_stance_speed_penalty
                       * self.last_front_stance_excess)
        self.last_yaw_rate_excess = 0.0
        if self.cfg.yaw_rate_penalty:
            omega_z = math.degrees(p.getBaseVelocity(self.robot_id)[1][2])
            self._yaw_rate_buf.append(omega_z)
            if len(self._yaw_rate_buf) == self._yaw_rate_buf.maxlen:
                mean_dps = float(np.mean(self._yaw_rate_buf))
                self.last_yaw_rate_excess = max(
                    0.0, abs(mean_dps) - YAW_RATE_DEADBAND_DPS) ** 2
                # RAMPED (see hind_speed_penalty above).
                reward -= (ramp * self.cfg.yaw_rate_penalty
                           * self.last_yaw_rate_excess)
        self.last_front_mirror_err = 0.0
        if self.cfg.front_mirror_penalty:
            fr = (float(self.command_deg[2]), float(self.command_deg[3]))
            if len(self._mirror_buf) == self._mirror_buf.maxlen:
                fr_half_ago = self._mirror_buf[0]
                self.last_front_mirror_err = (
                    abs(float(self.command_deg[0]) - fr_half_ago[0])
                    + abs(float(self.command_deg[1]) - fr_half_ago[1])) / 10.0
                # RAMPED (see hind_speed_penalty above).
                reward -= (ramp * self.cfg.front_mirror_penalty
                           * self.last_front_mirror_err)
            self._mirror_buf.append(fr)
        self.last_contact_track_err = 0.0
        if self.cfg.contact_track_penalty:
            x = (self._phase() % 1.0) * len(self._contact_table)
            i = int(x) % len(self._contact_table)
            frac = x - int(x)
            ref_c = ((1 - frac) * self._contact_table[i]
                     + frac * self._contact_table[(i + 1)
                                                  % len(self._contact_table)])
            err = 0.0
            for k, link in enumerate(PAW_LINKS):
                touching = 1.0 if p.getContactPoints(
                    bodyA=self.robot_id, bodyB=self.plane_id,
                    linkIndexA=link) else 0.0
                err += abs(touching - ref_c[k])
            self.last_contact_track_err = float(err)
            # RAMPED (see hind_speed_penalty above).
            reward -= (ramp * self.cfg.contact_track_penalty
                       * self.last_contact_track_err)
        self.last_paw_track_err = 0.0
        if self.cfg.paw_track_penalty:
            x = (self._phase() % 1.0) * len(self._pawh_table)
            i = int(x) % len(self._pawh_table)
            frac = x - int(x)
            ref_h = ((1 - frac) * self._pawh_table[i]
                     + frac * self._pawh_table[(i + 1)
                                               % len(self._pawh_table)])
            err = 0.0
            for k in (0, 1):                       # front pair FL, FR
                aabb_min, _ = p.getAABB(self.robot_id, PAW_LINKS[k])
                h = max(0.0, aabb_min[2])
                d = (max(0.0, ref_h[k] - h)
                     if self.cfg.paw_track_below_only
                     else abs(h - ref_h[k]))
                err += d / self.cfg.swing_h_cap_m
            self.last_paw_track_err = float(err)
            # RAMPED (see hind_speed_penalty above).
            reward -= (ramp * self.cfg.paw_track_penalty
                       * self.last_paw_track_err)
        self.last_amp_deficit = 0.0
        if self.cfg.amp_penalty:
            self._amp_buf.append(self.command_deg.astype(float).copy())
            if len(self._amp_buf) == self._amp_window:
                arr = np.asarray(self._amp_buf)
                p2p = arr.max(axis=0) - arr.min(axis=0)
                self.last_amp_deficit = float(np.sum(
                    np.maximum(0.0, 1.0 - p2p / self._amp_ref_p2p)))
                # RAMPED (see hind_speed_penalty above): charged only once
                # the one-stride buffer is full, so a fresh episode is not
                # billed for history it does not have yet.
                reward -= (ramp * self.cfg.amp_penalty
                           * self.last_amp_deficit)

        terminated = False
        truncated = False
        self.step_counter += 1
        if self.step_counter > self.cfg.episode_length:
            self.step_counter_session += self.step_counter
            truncated = True
        elif self.is_fallen():
            self.step_counter_session += self.step_counter
            reward = 0.0
            terminated = True

        self._yaw_bias += self._yaw_drift_dps * self.cfg.dt
        self.last_telemetry = self._read_telemetry()
        obs = self._builder.step(self.last_telemetry["joints_hw_deg"],
                                 self.last_telemetry["ypr_deg"],
                                 self._notch_gyro(
                                     self.last_telemetry["gyro_dps"]))
        return (self._with_phase(obs), float(reward), terminated, truncated,
                {"imitation_reward": float(r_imit)})
