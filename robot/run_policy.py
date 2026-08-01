#!/usr/bin/env python3
"""Run a trained opencat-gym policy on the real Bittle, closed loop.

Transport: TCP to the COM<->TCP bridge (scripts/bittle_bridge.ps1 on the
Windows side), so this runs from WSL without usbipd. Observation: the V token
(send "V~"!), built into a vector by observation.ObservationBuilder -- 246-dim
in the base contract, 249 for both bundled policies (246 + gyro_z_in_obs +
phase_in_obs).
Command: the 'L' binary token, exactly like ger01d's control_servos() -- 8
zeros for the head row plus the 8 leg angles in hardware order, int8 degrees,
'~' terminated.

Action integration mirrors sim/env.py's BittleSim2RealEnv.step():
    target += action * deg2rad(STEP_ANGLE * SPEED_FACTOR)   # max ~2 deg/step
    clip to +-BOUND_ANGLE, round to whole degrees
The integration base is the commanded angle reported back by V (currentAng),
matching ger01d's read-before-integrate.

Modes:
    --observe   no motor commands; stream pitch/roll/gyro/quat so the IMU sign
                conventions can be checked by tilting the robot by hand
    --dry-run   full pipeline including inference, but 'L' is not sent
    (default)   closed loop; starts from kbalance, rests on exit

The COM port / bridge host and port below are only ever sensible for the
author's bench; --serial, --host and --port all need to be pointed at your
own setup (see their --help text).

Usage (suspended test):
    run_policy.py --model policies/<name>/model.zip --steps 400 --log /tmp/policy-run.tsv
"""

from __future__ import annotations

import argparse
import pathlib
import re
import socket
import struct
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent   # robot/, this file's own dir
ROOT = HERE.parent                               # repo root
sys.path.insert(0, str(HERE))
from observation import (ObservationBuilder, parse_rl_state, parse_rl_state_gz,
                        HW_TO_SIM)

SIM_TO_HW = [0, 2, 4, 6, 1, 3, 5, 7]

# Mirrors sim/env.py's BittleSim2RealEnv -- do not tune independently of training.
BOUND_ANGLE = 110
STEP_ANGLE = 11.0
SPEED_FACTOR = 0.18
DS_RAD = np.deg2rad(STEP_ANGLE * SPEED_FACTOR)


class TcpTransport:
    """WSL path: talk to bittle_bridge.ps1 which owns the COM port."""

    def __init__(self, host: str, port: int):
        self.sock = socket.create_connection((host, port), timeout=5)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(0.02)

    def send(self, data: bytes) -> None:
        self.sock.sendall(data)

    def recv_some(self) -> bytes:
        try:
            return self.sock.recv(4096) or b""
        except socket.timeout:
            return b""

    def close(self) -> None:
        self.sock.close()


class SerialTransport:
    """Windows-native path: pyserial straight on the COM port (no bridge).

    DTR/RTS are forced low BEFORE opening -- toggling them on open would
    reset the ESP32 (same reason every PowerShell tool here sets
    DtrEnable/RtsEnable false).
    """

    def __init__(self, port: str, baud: int = 921600):
        import serial
        s = serial.Serial()
        s.port, s.baudrate, s.timeout = port, baud, 0.02
        s.dtr = False
        s.rts = False
        s.open()
        self.ser = s

    def send(self, data: bytes) -> None:
        self.ser.write(data)

    def recv_some(self) -> bytes:
        n = self.ser.in_waiting
        return self.ser.read(n) if n else self.ser.read(1)

    def close(self) -> None:
        self.ser.close()


class Robot:
    """Request/response protocol over either transport."""

    def __init__(self, transport):
        self.t = transport
        self.buf = b""

    def send_raw(self, data: bytes) -> None:
        self.t.send(data)

    def drain(self, seconds: float = 0.3) -> None:
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            self.t.recv_some()
        self.buf = b""

    def _read_until(self, marker: bytes, timeout: float):
        deadline = time.perf_counter() + timeout
        while marker not in self.buf and time.perf_counter() < deadline:
            self.buf += self.t.recv_some()
        if marker not in self.buf:
            return None
        head, self.buf = self.buf.split(marker, 1)
        return head + marker

    def query_state(self, targets_deg_hw=None, timeout: float = 0.25):
        """One V round trip -> (joints_deg_hw8, ypr_deg, gyro_dps) or None.

        With targets_deg_hw (8 leg angles, hw order), they ride along in the
        same frame ("V" + 8 int8 + seq + '~'): the firmware snapshots the
        state, applies the targets immediately (no interpolation), and replies
        with the PRE-command state plus the echoed sequence tag -- one round
        trip per control step. The tag is encoded 128..191 so it can never
        alias the '~' terminator; a reply whose tag does not match the command
        just sent is a stale straggler and is rejected (returns None), so a
        single timeout can no longer slip the reply<->command pairing.
        """
        self.buf = b""
        if targets_deg_hw is None:
            self.send_raw(b"V~")
            expect_seq = None
        else:
            self.seq = 128 + ((getattr(self, "seq", 127) - 127) % 64)
            expect_seq = self.seq
            self.send_raw(
                b"V" + struct.pack("8b", *(int(a) for a in targets_deg_hw))
                + bytes([self.seq]) + b"~")
        reply = self._read_until(b"V\r\n", timeout)
        if reply is None:
            return None
        # Firmware generation is auto-detected: an untagged query that comes
        # back with a 14th field can only be gz-capable firmware
        # (docs/04-firmware.md change 5). Once seen, tagged replies are
        # parsed as 15-field (gz + seq). Pre-gz tagged replies (14 = seq
        # last) keep the legacy path. gz rides on
        # self.last_gz for logging; the observation contract stays (gx, gy).
        if expect_seq is None:
            parsed = parse_rl_state_gz(reply)
            if parsed is None:
                return None
            joints, ypr, gyro, gz, _ = parsed
            if gz is not None:
                self.fw_gz = True
            self.last_gz = gz
            return joints, ypr, gyro
        if getattr(self, "fw_gz", False):
            parsed = parse_rl_state_gz(reply)
            if parsed is None:
                return None
            joints, ypr, gyro, gz, seq = parsed
            self.last_gz = gz
        else:
            parsed = parse_rl_state(reply, with_seq=True)
            if parsed is None:
                return None
            joints, ypr, gyro, seq = parsed
            self.last_gz = None
        if seq != expect_seq:
            return None  # stale reply from an earlier cycle
        return joints, ypr, gyro

    def send_legs(self, leg_deg_hw, timeout: float = 0.25) -> bool:
        """'L' binary frame: 16 int8 angles (head row zeroed) + '~'.

        Waits for the 'L' echo before returning. Necessary: read_serial()
        greedily consumes every buffered byte while parsing a binary command,
        so a V~ sent while the L frame is still queued gets swallowed as part
        of the L payload and the state query never answers.
        """
        vals = [0] * 8 + [int(a) for a in leg_deg_hw]
        self.buf = b""
        self.send_raw(b"L" + struct.pack("16b", *vals) + b"~")
        return self._read_until(b"L\r\n", timeout) is not None

    def send_ascii(self, cmd: str) -> None:
        self.send_raw(cmd.encode() + b"\n")

    def query_voltage(self, timeout: float = 1.0):
        """'P' token -> battery voltage in volts, or None on no reply."""
        self.buf = b""
        self.send_raw(b"P\n")
        reply = self._read_until(b"P\r\n", timeout)
        if reply is None:
            return None
        m = re.search(rb"Voltage:\s*([0-9.]+)", reply)
        return float(m.group(1)) if m else None

    def close(self) -> None:
        self.t.close()


def observe_loop(robot: Robot, builder: ObservationBuilder, hz: float) -> None:
    print("tilt the robot by hand; ^C to stop")
    print("convention to verify: nose DOWN -> pitch ?, LEFT side down -> roll ?")
    while True:
        state = robot.query_state()
        if state is None:
            continue
        joints, ypr, gyro = state
        obs = builder.step(joints, ypr, gyro)
        print(f"yaw {ypr[0]:7.1f}  pitch {ypr[1]:6.1f}  roll {ypr[2]:6.1f} | "
              f"gx {gyro[0]:6.1f} gy {gyro[1]:6.1f} dps | "
              f"quat {np.array2string(obs[0:4], precision=3, floatmode='fixed')}",
              flush=True)
        time.sleep(1.0 / hz)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1",
                    help="TCP host of the COM<->TCP bridge (scripts/"
                         "bittle_bridge.ps1); default assumes the bridge runs "
                         "on this same machine -- point this at your own "
                         "bridge host if it runs elsewhere")
    ap.add_argument("--port", type=int, default=4160,
                    help="TCP port of the COM<->TCP bridge; must match the "
                         "-TcpPort the bridge was started with on your setup "
                         "(default 4160 on both sides)")
    ap.add_argument("--serial", default=None, metavar="COMx",
                    help="open this COM port directly with pyserial (run on "
                         "Windows; stop bittle_bridge.ps1 first -- one owner "
                         "per port) instead of the TCP bridge. Pass your own "
                         "port, e.g. COM4 or /dev/ttyUSB0 -- there is no "
                         "correct default for someone else's machine")
    ap.add_argument("--baud", type=int, default=921600,
                    help="serial baud rate for --serial; must match the "
                         "flashed firmware (921600 for the V-token build "
                         "this tool targets)")
    ap.add_argument("--model", required=True, metavar="PATH",
                    help="trained policy: a model.zip, or a directory "
                         "containing one (e.g. policies/<name>/). No default "
                         "on purpose -- point this at a policy of your own")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--hz", type=float, default=40.0)
    ap.add_argument("--max-deg", type=float, default=85.0,
                    help="extra safety clamp on commanded leg angles (deg)")
    ap.add_argument("--observe", action="store_true",
                    help="stream IMU/obs only, never move")
    ap.add_argument("--dry-run", action="store_true",
                    help="run inference but do not send joint commands")
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--combined", action="store_true",
                    help="EXPERIMENTAL: piggyback targets on V (one round trip"
                         "/step). On 2026-07-28 this desynced under walking "
                         "load (one-cycle reply slip -> violent oscillation); "
                         "default is the proven V~ + L two-step at ~28 Hz")
    ap.add_argument("--gyro-lpf", type=float, default=0.0, metavar="HZ",
                    help="first-order low-pass on the gyro observation (gx/gy) "
                         "with this cutoff in Hz; 0 = off. A/B tool for the "
                         "vibration input-loop hypothesis (sim msg 7aece1).")
    ap.add_argument("--gyro-notch", type=float, default=0.0, metavar="HZ",
                    help="biquad notch (Q=1.6) on the gyro observation centered "
                         "here; 0 = off. Low-lag alternative to --gyro-lpf: the "
                         "walking-vibration resonance sits at 5-8 Hz while the "
                         "gait fundamental is 0.7 Hz, so a notch removes the "
                         "loop with ~5 ms passband delay instead of 60 ms.")
    ap.add_argument("--fast2", action="store_true",
                    help="EXPERIMENTAL: fresh observation (V~) then a SILENT "
                         "fire-and-forget command (V+8 bytes, no reply) -- "
                         "one round trip per step WITHOUT the one-cycle "
                         "observation lag of --combined")
    ap.add_argument("--log", default=None, help="TSV log path")
    ap.add_argument("--run", default=None, metavar="LABEL",
                    help="record into robot/runs/<date>-<NN>_<modelid>_<LABEL>/ "
                         "(auto-numbered; writes log.tsv + meta.md)")
    args = ap.parse_args()

    # A model trained by sim/env.py's BittleSim2RealEnv ships a config.json
    # next to model.zip and uses different action semantics than ger01d's:
    # cmd += action * 11 deg integrated on the COMMAND itself (not the
    # measured joints), per-joint bounds, and a 50/0 deg start pose.
    model_path = pathlib.Path(args.model).expanduser()
    if model_path.is_dir():
        model_path = model_path / "model.zip"
        args.model = str(model_path)
    train_cfg = None
    cfg_file = model_path.parent / "config.json"
    if cfg_file.exists():
        import json
        train_cfg = json.loads(cfg_file.read_text())
        print(f"training config: {cfg_file}")

    # phase_in_obs models (imitG_1 onward) see two extra floats
    # [sin 2*pi*phi, cos 2*pi*phi] after the builder's 246: the same episode
    # clock the imitation reward used, phi = (policy steps * dt / period_s) % 1,
    # phi = 0 at reset. Host-side counter only -- no extra telemetry.
    phase_in_obs = bool(train_cfg and train_cfg.get("phase_in_obs"))
    phase_period = None
    if phase_in_obs:
        ref_name = train_cfg.get("reference_gait_path",
                                 "reference/gait_kwkF.json")
        for cand in (model_path.parent / ref_name,
                     ROOT / "sim" / ref_name):
            if cand.exists():
                phase_period = json.loads(cand.read_text())["period_s"]
                break
        if phase_period is None:
            sys.exit(f"phase_in_obs=true but {ref_name} not found")
        print(f"phase obs: period_s={phase_period:.4f}  dt={train_cfg['dt']}")

    run_dir = None
    if args.run:
        import datetime, hashlib
        model_file = pathlib.Path(args.model)
        digest = hashlib.sha256(model_file.read_bytes()).hexdigest()[:8]
        model_id = f"{model_file.stem.replace('_', '-').lower()}-{digest}"
        runs_root = HERE / "runs"
        today = datetime.date.today().strftime("%Y%m%d")
        nn = 1 + sum(1 for p in runs_root.glob(f"{today}-*") if p.is_dir())
        run_dir = runs_root / f"{today}-{nn:02d}_{model_id}_{args.run}"
        run_dir.mkdir(parents=True)
        args.log = str(run_dir / "log.tsv")
        print(f"run dir: {run_dir}")

    if args.serial:
        transport = SerialTransport(args.serial, args.baud)
        print(f"transport: pyserial {args.serial} @ {args.baud}")
    else:
        transport = TcpTransport(args.host, args.port)
        print(f"transport: TCP bridge {args.host}:{args.port}")
    robot = Robot(transport)
    robot.drain()
    # yaw_mode follows the model's training config (imitM_1 onward trains with
    # "relative": yaw reported against the episode-start heading, drift and
    # all). Models without a config keep the historical "zero".
    yaw_mode = train_cfg.get("yaw_mode", "zero") if train_cfg else "zero"
    use_gz = bool(train_cfg.get("gyro_z_in_obs", False)) if train_cfg else False
    builder = ObservationBuilder(yaw_mode=yaw_mode, use_gz=use_gz)
    if use_gz:
        print("gyro-z in obs: on (fw gz sign flipped to match reported yaw)")
    print(f"yaw_mode: {yaw_mode}")

    if args.observe:
        try:
            observe_loop(robot, builder, args.hz)
        except KeyboardInterrupt:
            print("\nbye")
        finally:
            robot.close()
        return 0

    import torch
    torch.set_num_threads(1)  # measured: multi-thread dispatch made a tiny
                              # MLP forward take ~30 ms; single-thread ~1 ms
    from stable_baselines3 import PPO
    model = PPO.load(args.model, device="cpu",
                     custom_objects={"clip_range": 0.0, "lr_schedule": lambda _: 0.0})
    obs_dim = 246 + (1 if use_gz else 0) + (2 if phase_in_obs else 0)
    assert model.observation_space.shape == (obs_dim,), \
        (model.observation_space, f"expected {obs_dim} (phase_in_obs={phase_in_obs})")
    print(f"model: {args.model}")

    # Battery preflight: USB alone keeps the ESP32 and IMU alive but not the
    # servos, and a battery-off run looks almost normal in the log (currentAng
    # echoes the command; only the frozen attitude gives it away). 6.8 V is
    # the firmware's own NO_BATTERY_VOLTAGE threshold for the 2S pack.
    volts = robot.query_voltage()
    if volts is None:
        sys.exit("no reply to voltage query 'P' -- is the robot connected?")
    if volts < 6.8:
        sys.exit(f"battery check failed: {volts:.2f} V < 6.8 V -- "
                 "turn on the battery switch and retry")
    print(f"battery: {volts:.2f} V")

    # Stand, settle, prime the history with the standing pose.
    print("kbalance...")
    robot.send_ascii("kbalance")
    time.sleep(2.5)
    # Disable the firmware's own gyro balancing: it adds its own roll/pitch
    # joint corrections on top of every command, which the training sim never
    # had -- the policy must own the joints alone.
    robot.send_ascii("gb")
    time.sleep(0.5)
    robot.drain()
    state = None
    for _ in range(4):
        state = robot.query_state(timeout=0.5)
        if state is not None:
            break
        robot.drain(0.2)
    if state is None:
        sys.exit("no V reply after kbalance -- is the bridge up and the robot on?")
    joints0, ypr0, _ = state

    cmd_sim = None
    if train_cfg is not None:
        # Per-joint command bounds in sim order (even = shoulders, odd = knees)
        sh_lo, sh_hi = train_cfg["shoulder_bound_deg"]
        kn_lo, kn_hi = train_cfg["knee_bound_deg"]
        cmd_lo = np.array([sh_lo, kn_lo] * 4)
        cmd_hi = np.array([sh_hi, kn_hi] * 4)
        step_angle = 11.0  # env: cmd += action * STEP_ANGLE, no speed factor
        start_sim = np.array([50, 0] * 4, dtype=float)   # env START_POSE_DEG
        # Ramp gently from the current pose to the start pose (<= 2 deg/step).
        print("ramping to start pose (sim 50/0)...")
        cur_hw = np.asarray(joints0, dtype=float)
        goal_hw = start_sim[SIM_TO_HW]
        n_ramp = int(np.ceil(np.abs(goal_hw - cur_hw).max() / 2.0)) + 1
        for k in range(1, n_ramp + 1):
            pose = np.round(cur_hw + (goal_hw - cur_hw) * k / n_ramp)
            robot.send_legs(pose)
            time.sleep(0.03)
        time.sleep(0.5)
        robot.drain()
        state = robot.query_state()
        if state is None:
            sys.exit("no V reply after ramp")
        joints0, ypr0, _ = state
        cmd_sim = np.asarray(joints0, dtype=float)[HW_TO_SIM]
        print(f"start pose reached (hw deg): {joints0}")

    builder.reset(joints0, yaw_deg=ypr0[0])
    print(f"start pose (hw deg): {joints0}")

    # Integration state in sim order, radians, like the env.
    bound = np.deg2rad(BOUND_ANGLE)
    safety = min(args.max_deg, BOUND_ANGLE)
    dt = 1.0 / args.hz
    log_rows = []
    t_start = time.perf_counter()
    misses = 0
    lat_ms = []
    rt_ms = []   # transport-only time (command+query) within each cycle
    inf_ms = []  # model.predict time

    state = robot.query_state()  # baseline state before the first command
    n_pred = 0        # policy steps taken: drives the phase clock (phi=0 first)
    train_dt = train_cfg["dt"] if train_cfg else dt
    # IMU spike gate: the firmware Euler output occasionally emits a single-
    # sample +-50..90 deg pitch/roll excursion under walking vibration (8/400
    # steps in run 20260729-08; neighbours are normal). Attitude cannot move
    # 30 deg in one 25 ms step (a real fall is ~7 deg/step), so feed the
    # previous sample to the policy instead. log.tsv keeps the raw telemetry.
    # The streak cap re-accepts after 3 gated samples in case of a genuine jump.
    prev_imu = None
    imu_gated = 0
    gate_streak = 0
    # Optional gyro low-pass (A/B for the vibration input-loop hypothesis):
    # y += alpha*(x - y) with alpha = w*dt/(1 + w*dt), the backward-Euler
    # discretization of a first-order lag (2.5 Hz @ 40 Hz -> alpha 0.282).
    # Applied to the policy's gyro observation only; log.tsv keeps raw gyro.
    gyro_lpf_alpha = None
    gyro_lpf_state = None
    if args.gyro_lpf > 0:
        w = 2 * np.pi * args.gyro_lpf
        gyro_lpf_alpha = w * dt / (1 + w * dt)
        print(f"gyro LPF: {args.gyro_lpf:.2f} Hz (alpha {gyro_lpf_alpha:.3f})")
    # Optional gyro notch (RBJ biquad band-stop, Q=1.6): kills the 5-8 Hz
    # walking-vibration resonance with only a few ms of passband delay at the
    # 0.7 Hz gait band. Unity gain at DC; state initialized to the first
    # sample so there is no startup transient. log.tsv keeps raw gyro.
    notch_ba = None
    notch_hist = None
    if args.gyro_notch > 0:
        w0 = 2 * np.pi * args.gyro_notch * dt
        q = 1.6
        alpha = np.sin(w0) / (2 * q)
        b = np.array([1.0, -2 * np.cos(w0), 1.0]) / (1 + alpha)
        a = np.array([1.0, -2 * np.cos(w0) / (1 + alpha),
                      (1 - alpha) / (1 + alpha)])
        notch_ba = (b, a)
        print(f"gyro notch: {args.gyro_notch:.2f} Hz (Q {q})")
    t_loop_end = None
    try:
        for step in range(args.steps):
            t0 = time.perf_counter()
            if state is None:
                state = robot.query_state(timeout=0.35)
                if state is None:
                    misses += 1
                    if misses > 40:
                        print("too many missed replies, aborting")
                        break
                    continue
            joints, ypr, gyro = state
            if use_gz:
                gz = robot.last_gz
                if gz is None:
                    sys.exit("model expects gyro-z but the firmware reply "
                             "carries no gz -- flash firmware with "
                             "docs/04-firmware.md change 5 first")
                # Firmware gz is opposite the reported yaw sign (hand-rotation
                # capture 2026-07-30, corr -0.97): yaw is negated on-board, gz
                # is raw. Flip so positive gz = positive d(yaw)/dt = right
                # turn, the frame the sim trains in. log.tsv keeps raw gz.
                gyro = [gyro[0], gyro[1], -gz]
            if prev_imu is not None and gate_streak < 3 and (
                    abs(ypr[1] - prev_imu[0][1]) > 30
                    or abs(ypr[2] - prev_imu[0][2]) > 30):
                ypr_obs, gyro_obs = prev_imu
                imu_gated += 1
                gate_streak += 1
            else:
                ypr_obs, gyro_obs = ypr, gyro
                prev_imu = (ypr, gyro)
                gate_streak = 0
            if gyro_lpf_alpha is not None:
                if gyro_lpf_state is None:
                    gyro_lpf_state = np.array(gyro_obs, dtype=float)
                else:
                    gyro_lpf_state += gyro_lpf_alpha * (
                        np.array(gyro_obs, dtype=float) - gyro_lpf_state)
                gyro_obs = tuple(gyro_lpf_state)
            if notch_ba is not None:
                xin = np.array(gyro_obs, dtype=float)
                if notch_hist is None:  # x[n-1], x[n-2], y[n-1], y[n-2]
                    notch_hist = [xin.copy(), xin.copy(), xin.copy(), xin.copy()]
                b, a = notch_ba
                yout = (b[0] * xin + b[1] * notch_hist[0] + b[2] * notch_hist[1]
                        - a[1] * notch_hist[2] - a[2] * notch_hist[3])
                notch_hist = [xin, notch_hist[0], yout, notch_hist[2]]
                gyro_obs = tuple(yout)
            obs = builder.step(joints, ypr_obs, gyro_obs)
            if phase_in_obs:
                ph = 2 * np.pi * ((n_pred * train_dt / phase_period) % 1.0)
                obs = np.concatenate([obs, [np.sin(ph), np.cos(ph)]])
            t_inf = time.perf_counter()
            action, _ = model.predict(obs, deterministic=not args.stochastic)
            inf_ms.append((time.perf_counter() - t_inf) * 1000)
            n_pred += 1

            if train_cfg is not None:
                # training env semantics: integrate on the previous command,
                # round to whole degrees, per-joint clip -- the bounds ARE the
                # safety envelope
                cmd_sim = np.clip(np.round(cmd_sim + action * step_angle),
                                  cmd_lo, cmd_hi)
                target_deg_hw = cmd_sim[SIM_TO_HW]
            else:
                target = np.deg2rad(np.asarray(joints, dtype=float))[HW_TO_SIM]
                target = np.clip(target + action * DS_RAD, -bound, bound)
                target_deg_hw = np.clip(
                    np.round(np.rad2deg(target))[SIM_TO_HW], -safety, safety)

            t_rt = time.perf_counter()
            if args.fast2:
                # Silent fire-and-forget command; the end-of-cycle sleep then
                # separates it from the fresh V~ query at the top of the next
                # cycle (sending both back-to-back would let read_serial's
                # greedy parse swallow the query into the command payload).
                if not args.dry_run:
                    robot.send_raw(
                        b"V" + struct.pack(
                            "8b", *(int(a) for a in target_deg_hw)) + b"~")
                state = None  # re-queried fresh at the top of the next cycle
            elif args.combined:
                # Single round trip: command rides along, pre-command state
                # comes back and feeds the NEXT step.
                state = robot.query_state(
                    None if args.dry_run else target_deg_hw, timeout=0.35)
            else:
                # Proven two-step: send 'L' (awaiting its echo), then query.
                if not args.dry_run:
                    robot.send_legs(target_deg_hw)
                state = robot.query_state(timeout=0.35)
            rt_ms.append((time.perf_counter() - t_rt) * 1000)
            # fast2 leaves state=None on purpose (fresh query at next top);
            # only the reply-carrying modes can miss here
            if state is None and not args.fast2:
                # flush any late reply so the next cycle pairs correctly --
                # without this, a single timeout desyncs reply<->command by
                # one cycle permanently (observed as violent oscillation)
                robot.drain(0.05)
                misses += 1
                if misses > 40:
                    print("too many missed replies, aborting")
                    break

            lat_ms.append((time.perf_counter() - t0) * 1000)
            if args.log:
                log_rows.append(
                    f"{(t0 - t_start)*1000:.1f}\t"
                    + "\t".join(str(int(j)) for j in joints) + "\t"
                    + f"{ypr[0]:.1f}\t{ypr[1]:.1f}\t{ypr[2]:.1f}\t"
                    + f"{gyro[0]:.1f}\t{gyro[1]:.1f}\t"
                    + (f"{robot.last_gz:.1f}\t"
                       if getattr(robot, "last_gz", None) is not None else "")
                    + "\t".join(f"{a:.3f}" for a in action) + "\t"
                    + "\t".join(str(int(a)) for a in target_deg_hw))
            if step % 40 == 0:
                print(f"step {step:4d}  pitch {ypr[1]:6.1f} roll {ypr[2]:6.1f}  "
                      f"cycle {lat_ms[-1]:.1f} ms", flush=True)

            deadline = t0 + dt
            if args.fast2:
                # never let the next V~ chase the silent command into the
                # firmware's greedy binary parse: keep >= 8 ms of air (4 ms
                # was enough at rest but not with the servos running)
                deadline = max(deadline, time.perf_counter() + 0.008)
            # hybrid pacing: coarse sleep, then spin the last 2 ms --
            # time.sleep alone overshoots ~0.6 ms/step (39.1 Hz instead of 40)
            remaining = deadline - time.perf_counter()
            if remaining > 0.002:
                time.sleep(remaining - 0.002)
            while time.perf_counter() < deadline:
                pass
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        t_loop_end = time.perf_counter()
        print("rest...")
        robot.send_ascii("d")
        time.sleep(1.0)
        robot.close()

    lat = np.array(lat_ms)
    n = len(lat)
    if n:
        # wall clock of the control loop itself -- the old version measured
        # after the rest/close cleanup and under-reported the rate by ~4 Hz
        wall = (t_loop_end or time.perf_counter()) - t_start
        print(f"\nsteps {n}  misses {misses}  actual {n/wall:.1f} Hz")
        if imu_gated:
            print(f"imu spike gate: {imu_gated} samples replaced with previous")
        print(f"cycle (obs+infer+cmd): p50 {np.percentile(lat, 50):.1f}  "
              f"p95 {np.percentile(lat, 95):.1f} ms")
        if rt_ms:
            rt = np.array(rt_ms)
            print(f"transport only       : p50 {np.percentile(rt, 50):.1f}  "
                  f"p95 {np.percentile(rt, 95):.1f} ms")
        if inf_ms:
            inf = np.array(inf_ms)
            print(f"inference only       : p50 {np.percentile(inf, 50):.1f}  "
                  f"p95 {np.percentile(inf, 95):.1f} ms")
    if args.log and log_rows:
        hdr = ("t_ms\t" + "\t".join(f"j{i}" for i in range(8))
               + "\tyaw\tpitch\troll\tgx\tgy\t"
               + ("gz\t" if getattr(robot, "fw_gz", False) else "")
               + "\t".join(f"a{i}" for i in range(8)) + "\t"
               + "\t".join(f"cmd{i}" for i in range(8)))
        pathlib.Path(args.log).write_text(hdr + "\n" + "\n".join(log_rows) + "\n")
        print(f"log: {args.log}")

    if run_dir is not None and n:
        import datetime
        (run_dir / "meta.md").write_text(f"""# {run_dir.name}

- date       : {datetime.datetime.now().isoformat(timespec='seconds')}
- model      : {args.model}
- model sha  : (first 8 of sha256 in the folder name)
- firmware   : factory-era (1a01f09, B10_250717) + this repo's firmware
  changes (see docs/04-firmware.md), 921600 baud
- params     : steps={args.steps} hz={args.hz} max_deg={args.max_deg} \
stochastic={args.stochastic} dry_run={args.dry_run} gyro_lpf={args.gyro_lpf} \
gyro_notch={args.gyro_notch}
- result     : {n} steps, {misses} misses, {n/wall:.1f} Hz actual, \
cycle p50 {np.percentile(lat, 50):.1f} ms / p95 {np.percentile(lat, 95):.1f} ms, \
imu spikes gated: {imu_gated}
- video      : put the phone recording here, named `{run_dir.name}.mp4`
- notes      : (fill in what it looked like)
""")
        print(f"meta: {run_dir / 'meta.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
