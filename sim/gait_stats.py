#!/usr/bin/env python3
"""Compare a policy's simulated gait against the real kwkF walking baseline.

The reference numbers were measured on the robot walking its factory `kwkF`
gait (7 s capture, commanded angles -- the same quantity the V token reports
and this project's envs observe). A learned gait whose statistics land far
outside them is unlikely to walk on hardware.

Library part (pure, tested in tests/test_gait_stats.py):
    stride_period(signal, dt)        oscillation period via rising zero crossings
    gait_statistics(cmd, roll, dt)   ranges, stride, roll p2p from a rollout
    compare_to_baseline(stats)       pass/fail rows against kwkF with tolerances

CLI part: roll a trained PPO policy in BittleSim2RealEnv and print the table.

    python sim/gait_stats.py --model runs/s2r_1/model.zip
    python sim/gait_stats.py --model ... --video walk.mp4
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys

import numpy as np

# Commanded angles during factory kwkF walking, degrees; stride in seconds.
# Source: a 7 s measurement of the real robot walking its factory gait.
KWKF_BASELINE = {
    "shoulder_min": 14, "shoulder_max": 75,
    "knee_min": -13, "knee_max": 33,
    "stride_s": 1.46, "roll_p2p": 14.5,
}

# How far a learned gait may sit from the baseline before it is flagged.
# Deliberately generous: the baseline is a plausibility check, not a target.
TOLERANCES = {"range_deg": 20.0, "stride_s": 0.5, "roll_p2p": 10.0}

# In simulation joint order, even indices are shoulders, odd are knees
# (HW_TO_SIM maps firmware 8..11 -> 0,2,4,6 and 12..15 -> 1,3,5,7).
SHOULDER_COLS = [0, 2, 4, 6]
KNEE_COLS = [1, 3, 5, 7]


def load_run_config(model_path: pathlib.Path) -> dict:
    """Sim2RealConfig kwargs from the config.json beside a trained model.

    A policy must be evaluated under the loop it was trained with, so the
    control-loop and gait-shaping keys are picked up; training-only keys
    (net_arch, steps, n_envs) and the randomization amplitudes are not --
    evaluation runs deterministic -- and episode_length is the CLI's call.
    JSON has no tuples, so the bound pairs are converted back.
    Returns {} when there is no sidecar.
    """
    sidecar = pathlib.Path(model_path).parent / "config.json"
    if not sidecar.exists():
        return {}
    import json
    raw = json.loads(sidecar.read_text())
    keep = ("dt", "latency", "yaw_mode", "penalty_floor", "stability_scale",
            "smooth_scale", "forward_cap_mps", "contact_penalty",
            "imitation_weight", "imitation_sigma_deg", "reference_gait_path",
            "phase_in_obs", "gyro_z_in_obs",
            "heading_penalty", "lateral_penalty", "landing_penalty",
            "landing_impact_cap", "contact_force_penalty", "hind_speed_penalty",
            "swing_clearance_w", "swing_h_cap_m", "swing_clearance_front_only",
            "swing_clearance_solo_floor", "amp_penalty",
            "paw_track_penalty", "paw_track_ref_path",
            "paw_track_below_only", "contact_track_penalty", "yaw_rate_penalty",
            "front_mirror_penalty", "front_stance_speed_penalty",
            "gyro_notch_hz", "gyro_notch_q", "pitch_penalty",
            "stance_slip_penalty",
            "series_k_nm_rad", "series_c", "series_c_ref_k",
            "shoulder_bound_deg", "knee_bound_deg")
    out = {k: raw[k] for k in keep if k in raw}
    for k in ("shoulder_bound_deg", "knee_bound_deg"):
        if k in out:
            out[k] = tuple(out[k])
    return out


def model_sha8(model_path) -> str:
    """First 8 hex of SHA-256 of the model file -- the identity the robot
    session stamps into its run names (model-b207e941...)."""
    import hashlib
    return hashlib.sha256(
        pathlib.Path(model_path).read_bytes()).hexdigest()[:8]


def auto_video_path(model_path) -> pathlib.Path:
    """walk_<run>_<sha8>.mp4 next to the model: videos travel standalone in
    human reports, so the filename itself must say which policy ran."""
    model = pathlib.Path(model_path)
    return model.parent / f"walk_{model.parent.name}_{model_sha8(model)}.mp4"


def stride_period(signal, dt: float) -> float:
    """Period of an oscillation, from rising zero crossings of the mean-removed
    signal. Returns nan when the signal does not oscillate."""
    sig = np.asarray(signal, dtype=float)
    if len(sig) < 4 or np.ptp(sig) < 1e-6:
        return float("nan")
    # Light smoothing so sensor-level noise cannot double-count a crossing.
    kernel = np.ones(5) / 5
    sig = np.convolve(sig - sig.mean(), kernel, mode="valid")
    sign = np.sign(sig)
    rising = np.where((sign[:-1] <= 0) & (sign[1:] > 0))[0]
    if len(rising) < 2:
        return float("nan")
    # Sub-sample interpolation of each crossing time.
    t = rising + sig[rising] / (sig[rising] - sig[rising + 1])
    intervals = np.diff(t) * dt
    return float(np.median(intervals))


def gait_statistics(cmd_deg, roll_deg, dt: float) -> dict:
    """Gait numbers from a rollout: commanded angles [T, 8] (sim order, deg),
    roll telemetry [T] (deg), control period dt."""
    cmd = np.asarray(cmd_deg, dtype=float)
    roll = np.asarray(roll_deg, dtype=float)
    if cmd.ndim != 2 or cmd.shape[1] != 8:
        raise ValueError(f"expected [T, 8] commands, got {cmd.shape}")
    shoulders, knees = cmd[:, SHOULDER_COLS], cmd[:, KNEE_COLS]
    periods = [stride_period(shoulders[:, i], dt) for i in range(4)]
    periods = [x for x in periods if not math.isnan(x)]
    return {
        "shoulder_min": float(shoulders.min()),
        "shoulder_max": float(shoulders.max()),
        "knee_min": float(knees.min()),
        "knee_max": float(knees.max()),
        "stride_s": float(np.median(periods)) if periods else float("nan"),
        "roll_p2p": float(np.ptp(roll)),
    }


def compare_to_baseline(stats: dict) -> list[dict]:
    """Rows of {name, sim, baseline, tol, ok} against KWKF_BASELINE."""
    b, tol = KWKF_BASELINE, TOLERANCES

    def row(name, sim, base, t):
        ok = (not any(math.isnan(v) for v in np.atleast_1d(sim))
              and all(abs(s - r) <= t
                      for s, r in zip(np.atleast_1d(sim), np.atleast_1d(base))))
        return {"name": name, "sim": sim, "baseline": base, "tol": t, "ok": ok}

    return [
        row("shoulder range", (stats["shoulder_min"], stats["shoulder_max"]),
            (b["shoulder_min"], b["shoulder_max"]), tol["range_deg"]),
        row("knee range", (stats["knee_min"], stats["knee_max"]),
            (b["knee_min"], b["knee_max"]), tol["range_deg"]),
        row("stride period", stats["stride_s"], b["stride_s"], tol["stride_s"]),
        row("roll p2p", stats["roll_p2p"], b["roll_p2p"], tol["roll_p2p"]),
    ]


def format_table(rows: list[dict]) -> str:
    def fmt(v):
        if isinstance(v, tuple):
            return " .. ".join(f"{x:.1f}" for x in v)
        return f"{v:.2f}"

    lines = [f"  {'metric':<15} {'policy':>14} {'kwkF':>14} {'tol':>6}  verdict"]
    for r in rows:
        lines.append(f"  {r['name']:<15} {fmt(r['sim']):>14} "
                     f"{fmt(r['baseline']):>14} {r['tol']:>6.1f}  "
                     f"{'ok' if r['ok'] else 'OUT OF RANGE'}")
    return "\n".join(lines)


# ----------------------------------------------------------------------
def main() -> int:
    here = pathlib.Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="PPO .zip to evaluate")
    ap.add_argument("--steps", type=int, default=500,
                    help="max control steps to roll (default 500 = 12.5 s at 40 Hz)")
    ap.add_argument("--skip", type=int, default=25,
                    help="warm-up steps excluded from statistics (default 25)")
    ap.add_argument("--dt", type=float, default=1 / 40)
    ap.add_argument("--latency", type=float, default=0.0081)
    ap.add_argument("--yaw-mode", default="zero", choices=["zero", "relative", "raw"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--video", default=None,
                    help="also render an .mp4/.gif here; 'auto' names it "
                         "walk_<run>_<sha8>.mp4 beside the model")
    args = ap.parse_args()

    # Resolve paths before the env import chdirs into the opencat-gym repo.
    model_path = pathlib.Path(args.model).expanduser().resolve()
    if not model_path.exists() and not model_path.with_suffix(".zip").exists():
        sys.exit(f"model not found: {model_path}")
    sha8 = model_sha8(model_path if model_path.exists()
                      else model_path.with_suffix(".zip"))
    if args.video == "auto":
        video = auto_video_path(model_path if model_path.exists()
                                else model_path.with_suffix(".zip"))
    else:
        video = pathlib.Path(args.video).expanduser().resolve() if args.video else None

    sys.path.insert(0, str(here))
    from env import BittleSim2RealEnv, Sim2RealConfig
    from stable_baselines3 import PPO

    # Evaluate under the loop the model was trained with: the config.json
    # sidecar wins over CLI defaults, an explicitly passed flag wins over both.
    # episode_length follows --steps: without this the env would truncate at
    # its default 250 and silently cap the measurement window.
    kwargs = load_run_config(model_path)
    if kwargs:
        print(f"config   : {model_path.parent / 'config.json'} -> {kwargs}")
    for key in ("dt", "latency", "yaw_mode"):
        value = getattr(args, key)
        if value != ap.get_default(key):
            kwargs[key] = value          # explicit flag
        else:
            kwargs.setdefault(key, value)
    kwargs["episode_length"] = args.steps
    cfg = Sim2RealConfig(**kwargs)
    env = BittleSim2RealEnv(config=cfg,
                            render_mode="rgb_array" if video else None)
    model = PPO.load(str(model_path), device="cpu")
    if model.observation_space.shape != env.observation_space.shape:
        sys.exit(f"policy expects {model.observation_space.shape}, "
                 f"env provides {env.observation_space.shape}")

    obs, _ = env.reset(seed=args.seed)
    cmds, rolls, frames = [], [], []
    reward_total, falls, steps_done = 0.0, 0, 0
    import pybullet as p
    x0 = p.getBasePositionAndOrientation(env.robot_id)[0][0]
    for _ in range(args.steps):
        action, _ = model.predict(obs, deterministic=not args.stochastic)
        obs, reward, terminated, truncated, _ = env.step(action)
        reward_total += reward
        steps_done += 1
        cmds.append(env.command_deg.copy())
        rolls.append(env.last_telemetry["ypr_deg"][2])
        if video:
            frames.append(env.render("rgb_array"))
        if terminated:
            falls += 1
            break
        if truncated:
            break
    x1 = p.getBasePositionAndOrientation(env.robot_id)[0][0]
    env.close()

    cmds, rolls = np.asarray(cmds), np.asarray(rolls)
    skip = min(args.skip, max(0, len(cmds) - 8))
    stats = gait_statistics(cmds[skip:], rolls[skip:], cfg.dt)
    rows = compare_to_baseline(stats)

    print(f"model    : {model_path} (sha256 {sha8})")
    print(f"steps    : {steps_done} at {1/cfg.dt:.0f} Hz "
          f"({steps_done*cfg.dt:.1f} s), falls: {falls}")
    print(f"reward   : {reward_total:.1f}   forward: {x1 - x0:.2f} m "
          f"({(x1 - x0) / (steps_done*cfg.dt):.3f} m/s)")
    print()
    print(format_table(rows))
    print()

    if video and frames:
        import imageio.v2 as imageio
        video.parent.mkdir(parents=True, exist_ok=True)
        fps = round(1 / cfg.dt)
        if video.suffix.lower() == ".gif":
            imageio.mimsave(video, frames, duration=1.0 / fps, loop=0)
        else:
            imageio.mimsave(video, frames, fps=fps, quality=8)
        print(f"video    : {video} ({len(frames)} frames @ {fps} fps)")

    bad = [r["name"] for r in rows if not r["ok"]]
    if bad:
        print(f"verdict  : OUT OF RANGE on {', '.join(bad)} -- "
              "this gait may not walk on hardware")
        return 2
    print("verdict  : within kwkF envelope")
    return 0


if __name__ == "__main__":
    sys.exit(main())
