#!/usr/bin/env python3
"""Extract a phase-averaged reference gait from a raw kwkF serial capture.

The capture (data/kwkF-baseline-7s.tsv) is a log of `t_ms \t TAG \t chunk`
rows where chunks carry the firmware's `j` replies with literal \r\n escapes,
possibly fragmented across rows. A `j` reply is:

    =\r\n <16 indices tab-separated> \r\n <16 angles as "v,\t"...> \r\n j\r\n

Legs are firmware indices 8..15; HW_TO_SIM maps them to simulation order.
The extractor reassembles the stream, estimates the stride period from the
shoulder oscillation and folds all samples into one phase-averaged cycle.
Two tables come out of that same cycle, chosen with `--mode`:

- joints:     (n_phase x 8) commanded joint angles, sim order. This is the
              capture's own signal, phase-averaged directly.
- paw-height: (n_phase x 4) paw height above the floor, plus a contact duty
              table. The joint table above is replayed through the rigid
              v2inertia plant (deterministic, no DR/noise) and each paw's
              AABB-min height and ground contact are phase-averaged the same
              way. This is the task-space counterpart of the joint-space
              table: it says how HIGH each paw should be at each phase,
              which is what the swing-clearance goal actually cares about.

Both tables are consumed through `env.ReferenceGait.at_phase()` (joints) or
loaded directly as JSON (paw-height) by the imitation, phase, RSI, amplitude,
mirror and paw/contact-tracking terms in `env.py`.

CLI:
    extract_reference.py --mode joints      --out reference/gait_kwkF.json
    extract_reference.py --mode paw-height  --out reference/pawh_kwkF.json

Library: parse_j_capture, estimate_period, phase_average, paw_heights,
replay_paw_heights, env.ReferenceGait.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pybullet as p

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from env import (               # noqa: E402
    PAW_LINKS, STEP_ANGLE, BittleSim2RealEnv, ReferenceGait, Sim2RealConfig,
)
from gait_stats import stride_period  # noqa: E402

HW_TO_SIM = [0, 4, 1, 5, 2, 6, 3, 7]
SHOULDER_COLS = [0, 2, 4, 6]
DEFAULT_CAPTURE = "../data/kwkF-baseline-7s.tsv"    # resolved relative to sim/


def parse_j_capture(text: str):
    """Raw capture text -> (t_s [N], cmd_sim_deg [N, 8]).

    Chunks are concatenated in file order (a value row may be split across
    rows); each completed 16-angle value row is stamped with the timestamp of
    the chunk that completed it.
    """
    times, cmds = [], []
    buf = ""
    for line in text.splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        t_ms_str, _tag, chunk = parts
        if _tag == "TX":
            continue
        try:
            t_ms = float(t_ms_str)
        except ValueError:
            continue
        # chunk text escapes \r \n and \t. Accumulate RAW text and split on
        # the escaped row terminator: a fragment boundary can fall inside an
        # escape token, so per-chunk unescaping would corrupt that row.
        buf += chunk
        *complete, buf = buf.split("\\r\\n")
        for row in complete:
            row = row.replace("\\t", "\t")
            fields = [f.strip() for f in row.split(",\t") if f.strip()]
            if len(fields) != 16:
                continue
            try:
                hw = [float(f) for f in fields]
            except ValueError:
                continue
            times.append(t_ms / 1000.0)
            cmds.append(np.asarray(hw[8:16])[HW_TO_SIM])
    return np.asarray(times), np.asarray(cmds)


def estimate_period(t_s, cmd_sim) -> float:
    """Stride period from the shoulder columns, tolerant of uneven sampling."""
    t_s = np.asarray(t_s, dtype=float)
    dt = float(np.median(np.diff(t_s)))
    grid = np.arange(t_s[0], t_s[-1], dt)
    periods = []
    for c in SHOULDER_COLS:
        resampled = np.interp(grid, t_s, cmd_sim[:, c])
        p_ = stride_period(resampled, dt)
        if np.isfinite(p_):
            periods.append(p_)
    if not periods:
        raise ValueError("no shoulder oscillation found in the capture")
    return float(np.median(periods))


def phase_average(t_s, cmd_sim, period: float, n_phase: int = 64) -> np.ndarray:
    """Fold every sample into one cycle: (n_phase x 8) mean table.

    Empty bins (possible with few samples) are filled by neighbour
    interpolation around the circle. The table is rotated so that phase 0 is
    the bin closest to the training reset pose (shoulders 50, knees 0),
    minimising the initial tracking transient.
    """
    t_s = np.asarray(t_s, dtype=float)
    phase = ((t_s - t_s[0]) / period) % 1.0
    bins = np.minimum((phase * n_phase).astype(int), n_phase - 1)
    table = np.full((n_phase, 8), np.nan)
    for b in range(n_phase):
        m = bins == b
        if m.any():
            table[b] = cmd_sim[m].mean(axis=0)
    # fill empty bins by circular interpolation
    for j in range(8):
        col = table[:, j]
        nans = np.isnan(col)
        if nans.any():
            idx = np.arange(n_phase)
            table[:, j] = np.interp(idx, idx[~nans], col[~nans], period=n_phase)
    start = np.array([50.0, 0.0] * 4)
    origin = int(np.argmin(np.sum((table - start) ** 2, axis=1)))
    return np.roll(table, -origin, axis=0)


def paw_heights(env: BittleSim2RealEnv) -> list[float]:
    """Height of each paw's lowest point above the floor plane (z=0)."""
    out = []
    for link in PAW_LINKS:
        aabb_min, _ = p.getAABB(env.robot_id, link)
        out.append(max(0.0, aabb_min[2]))
    return out


def replay_paw_heights(ref: ReferenceGait, n_phase: int, strides: int):
    """Replay `ref` in the rigid v2inertia plant, phase-average paw heights.

    Returns (table_h_m, contact), each (n_phase x len(PAW_LINKS)), or None
    on failure (message printed to stderr) -- either the replay fell, or
    `strides` was too low to fill every phase bin.
    """
    # The exact training plant, no DR/noise: heights must be deterministic.
    env = BittleSim2RealEnv(config=Sim2RealConfig(
        urdf_path="models/bittle_esp32_v2inertia.urdf",
        use_file_inertia=True,
        imu_noise_deg=0.0, gyro_noise_dps=0.0))
    env.reset(seed=0)

    steps_per_stride = ref.period_s / env.cfg.dt
    warmup = int(round(2 * steps_per_stride))
    capture = int(round(strides * steps_per_stride))
    bins = [[[] for _ in PAW_LINKS] for _ in range(n_phase)]
    cbins = [[[] for _ in PAW_LINKS] for _ in range(n_phase)]
    for t in range(warmup + capture):
        phase = (t * env.cfg.dt / ref.period_s) % 1.0
        desired = ref.at_phase(phase)
        action = np.clip((desired - env.command_deg) / STEP_ANGLE, -1, 1)
        _, _, terminated, _, _ = env.step(action)
        if terminated:
            env.close()
            print("replay fell -- plant/table mismatch", file=sys.stderr)
            return None
        if t >= warmup:
            # Heights answer to the command issued THIS step; file them
            # under its phase so the env-side lookup (same phase formula,
            # same actuation latency) compares like with like.
            b = int(phase * n_phase) % n_phase
            for i, (link, h) in enumerate(zip(PAW_LINKS, paw_heights(env))):
                bins[b][i].append(h)
                cbins[b][i].append(bool(p.getContactPoints(
                    bodyA=env.robot_id, bodyB=env.plane_id,
                    linkIndexA=link)))
    env.close()

    table = np.zeros((n_phase, len(PAW_LINKS)))
    contact = np.zeros((n_phase, len(PAW_LINKS)))
    for b in range(n_phase):
        for i in range(len(PAW_LINKS)):
            if not bins[b][i]:
                print(f"empty phase bin {b} -- raise --strides", file=sys.stderr)
                return None
            table[b, i] = float(np.median(bins[b][i]))
            contact[b, i] = float(np.mean(cbins[b][i]))
    return table, contact


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", default=DEFAULT_CAPTURE,
                    help="TSV captured from the real robot")
    ap.add_argument("--mode", choices=["joints", "paw-height"], default="joints",
                    help="joints: commanded joint angles; paw-height: paw z")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-phase", type=int, default=64)
    ap.add_argument("--strides", type=int, default=8,
                    help="paw-height only: captured strides (after 2 warm-up strides)")
    args = ap.parse_args()

    capture_path = pathlib.Path(args.capture)
    if not capture_path.is_absolute():
        capture_path = HERE / capture_path

    text = capture_path.read_text()
    t_s, cmd_sim = parse_j_capture(text)
    if len(t_s) < 20:
        sys.exit(f"only {len(t_s)} joint samples parsed -- wrong file?")
    period = estimate_period(t_s, cmd_sim)
    table = phase_average(t_s, cmd_sim, period, args.n_phase)
    ref = ReferenceGait(period_s=period, table_deg=table)

    if args.mode == "joints":
        ref.save(args.out)
        sh, kn = table[:, SHOULDER_COLS], table[:, [1, 3, 5, 7]]
        print(f"capture : {capture_path}")
        print(f"samples : {len(t_s)} over {t_s[-1] - t_s[0]:.1f} s")
        print(f"period  : {period:.3f} s")
        print(f"table   : {args.n_phase} x 8, shoulders {sh.min():.0f}..{sh.max():.0f} deg, "
              f"knees {kn.min():.0f}..{kn.max():.0f} deg")
        print(f"phase 0 : {np.round(table[0], 1)} (nearest to the reset pose)")
        print(f"wrote   : {args.out}")
        return 0

    # paw-height: replay the just-computed joint reference in the rigid plant
    result = replay_paw_heights(ref, args.n_phase, args.strides)
    if result is None:
        return 1
    table_h, contact = result

    pathlib.Path(args.out).write_text(json.dumps({
        "period_s": ref.period_s,
        "n_phase": args.n_phase,
        "paw_order": "FL FR BL BR (PAW_LINKS 3 6 9 12)",
        "table_h_m": table_h.round(6).tolist(),
        "contact": contact.round(3).tolist(),
        "source": ("kwkF replay on rigid v2inertia, per-phase median of "
                   f"{args.strides} strides, AABB-min height + contact "
                   "fraction"),
    }, indent=1) + "\n")
    front = table_h[:, :2]
    print(f"capture : {capture_path}")
    print(f"wrote   : {args.out}")
    print(f"front paw height: max {front.max()*1000:.1f}mm  "
          f"median {np.median(front)*1000:.1f}mm")
    print(f"duty per paw: {contact.mean(axis=0).round(2).tolist()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
