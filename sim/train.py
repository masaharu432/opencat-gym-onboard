#!/usr/bin/env python3
"""Train a PPO walking policy in the sim2real-matched environment.

Same driver shape as the upstream opencat-gym trainer (make_vec_env for the
Monitor wrapper, TensorBoard always on, upstream's PPO hyperparameters), but on
`BittleSim2RealEnv`: dt = 1/40 s control, commanded-angle observations built by
robot/observation.py, 8.1 ms actuation latency (V~ @921600), optional domain
randomization.

The saved model is a standard SB3 PPO .zip with the same 246-float observation
and 8-float action interface as the upstream policies, so gait_stats.py
--video loads it for a walk clip, and the robot-side player consumes it
through robot/observation.ObservationBuilder unchanged.

Usage:
    python sim/train.py --steps 20000                    # smoke test
    python sim/train.py                                  # full 2M-step run
    python sim/train.py --randomize                      # measured DR profile
    python sim/train.py --dt 0.04                       # 25 Hz variant

Then, in another shell:  tensorboard --logdir sim/runs --host 127.0.0.1 --port 6006
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import pathlib
import sys
import time


def build_config_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--dt", type=float, default=1 / 40,
                    help="control period in s (default 1/40; 20/25/30/40 Hz supported)")
    ap.add_argument("--latency", type=float, default=0.0081,
                    help="actuation latency in s (default 0.0081, measured V~ p50 @921600)")
    ap.add_argument("--yaw-mode", default="zero",
                    choices=["zero", "relative", "raw"])
    ap.add_argument("--episode-length", type=int, default=250)
    ap.add_argument("--rand-gain", type=float, default=0.0,
                    help="+- fraction on motor force per episode")
    ap.add_argument("--rand-mass", type=float, default=0.0,
                    help="+- fraction on link masses per episode")
    ap.add_argument("--rand-latency", type=float, default=0.0,
                    help="+- s jitter on latency per step")
    ap.add_argument("--rand-dt", type=float, default=0.0,
                    help="+- fraction jitter on control period per step")
    ap.add_argument("--imu-noise", type=float, default=0.0,
                    help="+- deg noise on ypr per step (measured 0.2)")
    ap.add_argument("--gyro-noise", type=float, default=0.0,
                    help="+- deg/s noise on gx/gy per step")
    ap.add_argument("--randomize", action="store_true",
                    help="enable the measured randomization profile: "
                    "gain 20%%, mass 10%%, latency +-2 ms, dt +-10%%, "
                    "IMU +-0.2 deg, gyro +-1 dps")
    ap.add_argument("--stability-scale", type=float, default=1.0,
                    help="multiplier on the roll/pitch-rate penalty; upstream's "
                         "0.1 charges ~0.01/step even at 4 rad/s body rates")
    ap.add_argument("--smooth-scale", type=float, default=1.0,
                    help="multiplier on the jerk penalty; counters "
                         "action-noise vibration propulsion")
    ap.add_argument("--forward-cap", type=float, default=0.0,
                    help="cap on rewarded forward speed in m/s (0 = off); "
                         "kwkF walks ~0.1-0.15")
    ap.add_argument("--imitation-weight", type=float, default=0.0,
                    help="weight of the kwkF reference-gait tracking reward "
                         "(0 = off; plan doc suggests 0.5 and 2.0)")
    ap.add_argument("--imitation-sigma", type=float, default=15.0,
                    help="tracking tolerance in deg for the imitation reward")
    ap.add_argument("--reference-gait", default="reference/gait_kwkF.json",
                    help="reference table (extract_reference.py output), "
                         "relative to sim/")
    ap.add_argument("--phase-obs", action="store_true",
                    help="append sin/cos of the reference-gait phase clock to "
                         "the observation (246 -> 248 floats; the robot player "
                         "must append the same two values, see README)")
    ap.add_argument("--rand-gain-asym", type=float, default=0.0,
                    help="+- fraction on motor force per JOINT per episode "
                         "(per-unit servo asymmetry, e.g. a weak left hind leg)")
    ap.add_argument("--rand-friction", type=float, default=0.0,
                    help="+- fraction on ground lateral friction per episode")
    ap.add_argument("--series-k", type=float, default=0.0,
                    help="series-elastic spring constant in N*m/rad "
                         "(0 = rigid position servo); joints sag under load "
                         "like the real linkage springs")
    ap.add_argument("--series-c", type=float, default=0.005,
                    help="series-elastic damping in N*m*s/rad (~critical at "
                         "k=1; larger values destabilize the substepping)")
    ap.add_argument("--rand-series-k", type=float, default=0.0,
                    help="+- fraction on the spring constant per JOINT per "
                         "episode (the real right hind measured stiffer)")
    ap.add_argument("--series-c-ref-k", type=float, default=0.0,
                    help="scale jointDamping by sqrt(k/ref) to hold the "
                         "damping ratio constant across k (enables k >= 8; "
                         "0 = legacy constant series_c)")
    ap.add_argument("--rand-stiffness", type=float, default=0.0,
                    help="per-joint servo position gain, log-uniform in "
                         "[0.1/(1+r), 0.1*(1+r)] per episode (linkage-spring "
                         "compliance; the real right hind measured stiffer)")
    ap.add_argument("--landing-penalty", type=float, default=0.0,
                    help="charge * paw impact v_z^2 at touchdown (soft "
                         "landings like the factory gait; 0 = off)")
    ap.add_argument("--hind-speed-penalty", type=float, default=0.0,
                    help="charge * sum max(0,|hind dcmd|-5deg)^2 per step "
                         "(anti hind-bounce; deadband = kwkF p95; 0 = off)")
    ap.add_argument("--gyro-z", action="store_true",
                    help="append the yaw rate gz as a third gyro channel "
                         "(obs 246->247; docs/04-firmware.md change 5 counterpart)")
    ap.add_argument("--gyro-notch", type=float, default=0.0, metavar="HZ",
                    help="run the robot player's RBJ biquad band-stop on the "
                         "observed gyro (train-side of the --gyro-notch "
                         "contract; robot standard 6.3; 0 = off)")
    ap.add_argument("--gyro-notch-q", type=float, default=1.6,
                    help="notch quality factor (player hardcodes 1.6)")
    ap.add_argument("--contact-force-penalty", type=float, default=0.0,
                    help="charge * total non-paw normal force [N] per step "
                         "(force-graded contact penalty; 0 = off)")
    ap.add_argument("--landing-impact-cap", type=float, default=0.0,
                    help="clip the charged v_z^2 per touchdown (prevents the "
                         "'never touch down' exploit on rigid plants; 0 = off)")
    ap.add_argument("--swing-clearance", type=float, default=0.0,
                    help="credit * min(swing max paw height / cap, 1) per "
                         "completed swing (anti scratch-walking; 0 = off)")
    ap.add_argument("--swing-h-cap", type=float, default=0.015,
                    help="clearance credit saturates at this height [m]")
    ap.add_argument("--swing-clearance-front", action="store_true",
                    help="restrict the clearance credit to the front paws "
                         "(all-paw credit leaks to the cheap hind legs: "
                         "imitAL3w2/w5 2026-07-31)")
    ap.add_argument("--swing-solo-floor", type=float, default=0.0,
                    help="fraction of the cap a paw earns without a recent "
                         "mirror swing (strict mirror cap starves the "
                         "gradient when a pair starts at zero: imitAL3f2)")
    ap.add_argument("--amp-penalty", type=float, default=0.0,
                    help="charge * sum_j max(0, 1 - p2p_j/ref_p2p_j) of the "
                         "last stride's command amplitudes vs the kwkF "
                         "reference (plan option B, anti amplitude-shrink; "
                         "ramped; 0 = off)")
    ap.add_argument("--paw-track-penalty", type=float, default=0.0,
                    help="charge * sum_front |paw h - ref h(phase)| / cap "
                         "against the kwkF replay's paw-height trajectory "
                         "(plan option E, task-space clearance imitation; "
                         "ramped; 0 = off)")
    ap.add_argument("--paw-track-below", action="store_true",
                    help="asymmetric paw track: charge only drops BELOW the "
                         "reference arc (anti mid-swing dip; flying higher "
                         "is free)")
    ap.add_argument("--yaw-rate-penalty", type=float, default=0.0,
                    help="charge * max(0, |STRIDE-MEAN body yaw dps| - 1)^2 "
                         "per step, once the one-stride buffer fills (active "
                         "straightness). The mean cancels the gait's own yaw "
                         "oscillation; charging the INSTANTANEOUS rate "
                         "collapses training to standing still. Body-frame "
                         "rate, NOT the closed heading route; ramped; "
                         "0 = off")
    ap.add_argument("--front-stance-speed-penalty", type=float, default=0.0,
                    help="charge * max(0, |front dcmd|-3deg)^2 per step while"
                         " that leg's paw touches the ground (anti front"
                         " stance vibration; swing stays free; ramped;"
                         " 0 = off)")
    ap.add_argument("--front-mirror-penalty", type=float, default=0.0,
                    help="charge * (|FLs(t)-FRs(t-T/2)| + |FLk(t)-FRk(t-T/2)|)"
                         " / 10deg per step (front trajectory mirror symmetry"
                         " under the trot half-period; anti one-sided"
                         " extended-knee landing; ramped; 0 = off)")
    ap.add_argument("--contact-track-penalty", type=float, default=0.0,
                    help="charge * sum_paws |touching - ref contact(phase)| "
                         "against the kwkF replay's contact schedule (anti "
                         "micro-swing/stutter; gait anatomy 2026-07-31; "
                         "ramped; 0 = off)")
    ap.add_argument("--pitch-penalty", type=float, default=0.0,
                    help="charge * pitch_rad^2 per step on the true pose "
                         "(anti forward-lean; 0 = off)")
    ap.add_argument("--stance-slip-penalty", type=float, default=0.0,
                    help="charge * mean stance paw tangential v^2 per step "
                         "(anti kick-off/scratch; 0 = off; calibrate vs the "
                         "reference's own slip first)")
    ap.add_argument("--rand-push", type=float, default=0.0,
                    help="transient shove peak force in N (mean one per ~2 s, "
                         "0.1-0.3 s bursts; teaches stepping over vibration)")
    ap.add_argument("--slip-mu-s", type=float, default=0.0,
                    help="stick-slip paw friction: static-side mu (0 = off)")
    ap.add_argument("--slip-mu-k", type=float, default=0.3,
                    help="stick-slip kinetic-side mu (grip once sliding)")
    ap.add_argument("--slip-v-th", type=float, default=0.02,
                    help="stick-slip tangential speed threshold [m/s]")
    ap.add_argument("--rand-pull", type=float, default=0.0,
                    help="cable-like constant horizontal pull in N "
                         "(U(0.25,1)*value, random direction per episode)")
    ap.add_argument("--yaw-drift", type=float, default=0.0,
                    help="+- deg/s constant drift rate on the reported yaw "
                         "(measured ~3.4 on hardware); use with --yaw-mode relative")
    ap.add_argument("--heading-penalty", type=float, default=0.0,
                    help="per-step charge * true yaw^2 [rad^2] (straight walking)")
    ap.add_argument("--lateral-penalty", type=float, default=0.0,
                    help="per-step charge * true y^2 [m^2] (no sideways drift)")
    ap.add_argument("--rsi", action="store_true",
                    help="Reference State Initialization: start each episode "
                         "at a random reference phase (training only; eval "
                         "and deployment always start at phase 0)")
    ap.add_argument("--contact-penalty", type=float, default=0.0,
                    help="per-step charge per non-paw link touching the ground "
                         "(knee/belly dragging); 0 = off")
    ap.add_argument("--penalty-floor", type=float, default=0.0,
                    help="minimum penalty coefficient; upstream's ramp reaches "
                         "only ~0.125 over 2M steps / 8 envs, which lets the "
                         "policy thrash the full command range")
    ap.add_argument("--shoulder-bound", type=float, nargs=2, default=[-110, 110],
                    metavar=("MIN", "MAX"),
                    help="command clamp for shoulders, deg (kwkF walks 14..75)")
    ap.add_argument("--knee-bound", type=float, nargs=2, default=[-110, 110],
                    metavar=("MIN", "MAX"),
                    help="command clamp for knees, deg (kwkF walks -13..33)")
    ap.add_argument("--urdf", default="models/bittle_esp32.urdf",
                    help="robot URDF, relative to sim/ "
                         "(A/B: models/bittle_esp32_v2inertia.urdf)")
    ap.add_argument("--file-inertia", action="store_true",
                    help="load inertia tensors from the URDF instead of "
                         "PyBullet's shape-derived values (required with "
                         "bittle_esp32_v2inertia.urdf)")


def config_from_args(args) -> dict:
    shaping = dict(penalty_floor=args.penalty_floor,
                   stability_scale=args.stability_scale,
                   smooth_scale=args.smooth_scale,
                   forward_cap_mps=args.forward_cap,
                   contact_penalty=args.contact_penalty,
                   imitation_weight=args.imitation_weight,
                   imitation_sigma_deg=args.imitation_sigma,
                   reference_gait_path=args.reference_gait,
                   phase_in_obs=args.phase_obs,
                   rsi=args.rsi,
                   rand_gain_asym=args.rand_gain_asym,
                   rand_friction=args.rand_friction,
                   rand_stiffness=args.rand_stiffness,
                   series_k_nm_rad=args.series_k,
                   series_c=args.series_c,
                   rand_series_k=args.rand_series_k,
                   series_c_ref_k=args.series_c_ref_k,
                   slip_mu_s=args.slip_mu_s,
                   slip_mu_k=args.slip_mu_k,
                   slip_v_th=args.slip_v_th,
                   rand_push_n=args.rand_push,
                   landing_penalty=args.landing_penalty,
                   landing_impact_cap=args.landing_impact_cap,
                   contact_force_penalty=args.contact_force_penalty,
                   gyro_z_in_obs=args.gyro_z,
                   hind_speed_penalty=args.hind_speed_penalty,
                   swing_clearance_w=args.swing_clearance,
                   swing_clearance_front_only=args.swing_clearance_front,
                   swing_clearance_solo_floor=args.swing_solo_floor,
                   amp_penalty=args.amp_penalty,
                   paw_track_penalty=args.paw_track_penalty,
                   paw_track_below_only=args.paw_track_below,
                   contact_track_penalty=args.contact_track_penalty,
                   yaw_rate_penalty=args.yaw_rate_penalty,
                   front_mirror_penalty=args.front_mirror_penalty,
                   front_stance_speed_penalty=args.front_stance_speed_penalty,
                   swing_h_cap_m=args.swing_h_cap,
                   pitch_penalty=args.pitch_penalty,
                   stance_slip_penalty=args.stance_slip_penalty,
                   rand_pull_n=args.rand_pull,
                   rand_yaw_drift_dps=args.yaw_drift,
                   heading_penalty=args.heading_penalty,
                   lateral_penalty=args.lateral_penalty,
                   shoulder_bound_deg=tuple(args.shoulder_bound),
                   knee_bound_deg=tuple(args.knee_bound),
                   gyro_notch_hz=args.gyro_notch,
                   gyro_notch_q=args.gyro_notch_q,
                   urdf_path=args.urdf,
                   use_file_inertia=args.file_inertia)
    if args.randomize:
        return dict(dt=args.dt, latency=args.latency, yaw_mode=args.yaw_mode,
                    episode_length=args.episode_length,
                    rand_gain=0.2, rand_mass=0.1, rand_latency=0.002,
                    rand_dt=0.1, imu_noise_deg=0.2, gyro_noise_dps=1.0,
                    **shaping)
    return dict(dt=args.dt, latency=args.latency, yaw_mode=args.yaw_mode,
                episode_length=args.episode_length,
                rand_gain=args.rand_gain, rand_mass=args.rand_mass,
                rand_latency=args.rand_latency, rand_dt=args.rand_dt,
                imu_noise_deg=args.imu_noise, gyro_noise_dps=args.gyro_noise,
                **shaping)


# The inverse of config_from_args, for --config. Most config keys already have
# the name of the argparse dest that produced them; these are the ones that do
# not. sim/tests/test_train_config.py round-trips every bundled config.json
# through --config and asserts config_from_args reproduces it exactly, so this
# table cannot silently drift away from the one above.
CONFIG_KEY_TO_ARG = {
    "forward_cap_mps": "forward_cap",
    "gyro_noise_dps": "gyro_noise",
    "gyro_notch_hz": "gyro_notch",
    "gyro_z_in_obs": "gyro_z",
    "imitation_sigma_deg": "imitation_sigma",
    "imu_noise_deg": "imu_noise",
    "knee_bound_deg": "knee_bound",
    "paw_track_below_only": "paw_track_below",
    "phase_in_obs": "phase_obs",
    "rand_pull_n": "rand_pull",
    "rand_push_n": "rand_push",
    "rand_yaw_drift_dps": "yaw_drift",
    "reference_gait_path": "reference_gait",
    "series_k_nm_rad": "series_k",
    "shoulder_bound_deg": "shoulder_bound",
    "swing_clearance_front_only": "swing_clearance_front",
    "swing_clearance_solo_floor": "swing_solo_floor",
    "swing_clearance_w": "swing_clearance",
    "swing_h_cap_m": "swing_h_cap",
    "urdf_path": "urdf",
    "use_file_inertia": "file_inertia",
}


def defaults_from_config(path, known_dests: set) -> dict:
    """Read a config.json written by a previous run and turn it into argparse
    defaults, so `--config policies/02-straight/config.json` reproduces that
    recipe without spelling out thirty flags.

    Applied with set_defaults *before* parse_args, so anything also given on
    the command line still wins -- `--config <recipe> --steps 20000` is a short
    smoke run of that recipe.
    """
    cfg = json.loads(pathlib.Path(path).expanduser().read_text())
    out, unknown = {}, []
    for key, value in cfg.items():
        if key.startswith("_"):
            continue          # provenance, not a setting -- see the writer
        dest = CONFIG_KEY_TO_ARG.get(key, key)
        if dest not in known_dests:
            unknown.append(key)
            continue
        if dest == "net_arch" and isinstance(value, list):
            value = ",".join(str(v) for v in value)   # [256, 256] -> "256,256"
        out[dest] = value
    if unknown:
        raise SystemExit(
            f"{path}: no such setting: {', '.join(sorted(unknown))}\n"
            f"A config.json from a newer version of this script can carry keys "
            f"this one does not know. Refusing rather than training with a "
            f"silently different recipe.")
    return out


def _sha8(path) -> str | None:
    """First 8 hex of a file's sha256, or None if it is not there.

    Paths get moved and overwritten; a content hash still identifies the thing.
    The same 8 characters name checkpoints elsewhere in this project, so a
    provenance record can be matched against a video or a hardware run.
    """
    if path is None:
        return None
    p = pathlib.Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:8]


def _git_commit(cwd) -> str | None:
    """The commit this was trained from, if the tree is a git checkout.

    A penalty can change meaning without changing its name or its weight --
    `yaw_rate_penalty` was switched from the instantaneous rate to the stride
    mean partway through this project, so the same 0.1 means two different
    things either side of that commit. The config alone cannot express that;
    the commit can.
    """
    try:
        import subprocess
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             cwd=str(cwd), capture_output=True, text=True,
                             timeout=5)
        if out.returncode != 0:
            return None
        rev = out.stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "-uno"],
                               cwd=str(cwd), capture_output=True, text=True,
                               timeout=5).stdout.strip()
        return f"{rev}-dirty" if dirty else rev
    except Exception:
        return None


def _preparse_config():
    """Find --config before the real parser runs, so its contents can become
    the defaults the real parse then overrides."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    return pre.parse_known_args()[0].config


def main() -> int:
    here = pathlib.Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=float, default=2e6)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--logdir", default=str(here / "runs"))
    ap.add_argument("--name", default="s2r")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--net-arch", default="256,256",
                    help="hidden layers (default 256,256; try 64,64 for Phase 3)")
    ap.add_argument("--checkpoint-freq", type=int, default=0)
    ap.add_argument("--resume", default=None,
                    help="path to a .zip to continue training from "
                         "(--net-arch must match the saved model)")
    ap.add_argument("--config", default=None, metavar="PATH",
                    help="a config.json from a previous run (every run writes "
                         "one; policies/*/config.json are the bundled recipes). "
                         "Loads it as the defaults, so flags given as well as "
                         "--config still override it")
    build_config_args(ap)

    if args_config := _preparse_config():
        ap.set_defaults(**defaults_from_config(
            args_config, {a.dest for a in ap._actions}))
    args = ap.parse_args()

    # Resolve output paths now: importing the env chdirs into the repo.
    logdir = pathlib.Path(args.logdir).expanduser().resolve()
    resume = pathlib.Path(args.resume).expanduser().resolve() if args.resume else None
    logdir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(here))
    try:
        from env import BittleSim2RealEnv, Sim2RealConfig
    except ImportError as exc:
        sys.exit(f"\n{exc}\n")

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.utils import get_latest_run_id
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    cfg_dict = config_from_args(args)
    cfg = Sim2RealConfig(**cfg_dict)

    # One PyBullet connection per process: SubprocVecEnv unless single env.
    vec_cls = DummyVecEnv if args.n_envs == 1 else SubprocVecEnv
    env = make_vec_env(BittleSim2RealEnv, n_envs=args.n_envs,
                       env_kwargs=dict(config=cfg), vec_env_cls=vec_cls,
                       seed=args.seed)

    net_arch = [int(x) for x in args.net_arch.split(",") if x.strip()]
    n_steps = max(1, int(2048 * 8 / args.n_envs))
    run_dir = logdir / f"{args.name}_{get_latest_run_id(str(logdir), args.name) + 1}"

    common = dict(policy_kwargs=dict(net_arch=net_arch), n_steps=n_steps,
                  verbose=1, tensorboard_log=str(logdir))
    if resume:
        print(f"resuming from {resume}")
        model = PPO.load(str(resume), env=env, device="cpu", **common)
    else:
        model = PPO("MlpPolicy", env, seed=args.seed, device="cpu", **common)

    callback = None
    if args.checkpoint_freq > 0:
        callback = CheckpointCallback(
            save_freq=max(1, args.checkpoint_freq // args.n_envs),
            save_path=str(run_dir), name_prefix="checkpoint")

    print()
    print(f"repo      : {here}")
    print(f"steps     : {int(args.steps):,}   envs: {args.n_envs}   "
          f"n_steps: {n_steps}")
    print(f"config    : {cfg}")
    print(f"net_arch  : {net_arch}   seed: {args.seed}")
    print(f"run dir   : {run_dir}")
    print(f"tensorboard --logdir {logdir} --host 127.0.0.1 --port 6006")
    print()

    started = time.monotonic()
    model.learn(total_timesteps=int(args.steps), tb_log_name=args.name,
                callback=callback, reset_num_timesteps=resume is None)
    elapsed = time.monotonic() - started

    actual = pathlib.Path(model.logger.dir) if model.logger.dir else run_dir
    if actual != run_dir:
        print(f"note: SB3 logged to {actual}, not the predicted {run_dir}")
    actual.mkdir(parents=True, exist_ok=True)

    out = actual / "model.zip"
    model.save(str(out))
    # Record what this policy was trained with; the deployment side needs dt
    # and yaw_mode to drive it the way it was trained.
    # Everything above is a *setting* --config can feed back in. The block
    # below is provenance: what this particular run actually was. It is
    # deliberately under a key starting with "_" so defaults_from_config skips
    # it -- pointing --config at a recipe should not silently resume from
    # whatever checkpoint that recipe happened to start from.
    #
    # `resume` is the one that matters. A warm-started run records only the
    # steps it added, so "steps: 1000000" on a resumed run does not mean the
    # policy saw a million steps. Without this field the config alone cannot
    # tell you which, and the two are not the same recipe.
    import platform
    provenance = {
        # Two counters, not one. SB3's num_timesteps keeps counting across a
        # resume, so a warm-started run's "steps" is what it *added* while
        # cumulative_timesteps is what the weights have actually seen. Telling
        # those apart after the fact was what made the lineage of the bundled
        # policies hard to establish at all.
        "steps_added_this_run": int(args.steps),
        "cumulative_timesteps": int(model.num_timesteps),
        "resume": str(resume) if resume else None,
        "resume_sha8": _sha8(resume),           # paths move; content hashes do not
        "reference_gait_sha8": _sha8(here / cfg.reference_gait_path),
        "paw_track_ref_sha8": _sha8(here / cfg.paw_track_ref_path),
        "git_commit": _git_commit(here),
        "ppo_n_steps": n_steps,
        "python": platform.python_version(),
    }
    for mod in ("stable_baselines3", "torch", "numpy", "gymnasium", "pybullet"):
        try:
            provenance[mod] = importlib.metadata.version(mod.replace("_", "-"))
        except Exception:                       # not installed, or no metadata
            pass

    (actual / "config.json").write_text(json.dumps(
        dict(cfg_dict, net_arch=net_arch, seed=args.seed,
             steps=int(args.steps), n_envs=args.n_envs,
             _provenance=provenance), indent=2) + "\n")
    env.close()

    done = model.num_timesteps
    fps = done / elapsed if elapsed else 0
    print()
    print(f"elapsed   : {elapsed:.1f}s for {done:,} steps "
          f"({fps:.0f} steps/s with {args.n_envs} envs)")
    print(f"model     : {out}")
    print(f"config    : {actual / 'config.json'}")
    print()
    print("evaluate the gait against the real kwkF baseline:")
    print(f"  ./gait_stats.py --model {out} --dt {cfg.dt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
