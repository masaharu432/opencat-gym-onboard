#!/usr/bin/env python3
"""Read-only probe for a Bittle running the stock Petoi OpenCatEsp32 firmware.

Purpose (Phase A of the sim2real roadmap):
  1. Back up the servo calibration offsets to a file before any firmware reflash.
  2. Capture the EXACT serial framing of the tokens the RL loop will depend on,
     so the PC-side parser can be fitted to reality instead of to assumptions.

This script never writes to the robot's non-volatile storage. It deliberately
avoids two destructive commands:
  's'    -> saves servoCalib to NVS
  'c 16' -> runs autoCalibrate(), overwriting hand-tuned offsets

Sending a bare 'c' DOES make the robot move into the calibration posture
(reaction.h calls loadBySkillName("calib")). Support the robot before running.

Usage:
    python3 probe.py --list
    python3 probe.py --port /dev/ttyUSB0
    python3 probe.py --port COM5 --outdir ../captures
"""

from __future__ import annotations

import argparse
import datetime as dt
import pathlib
import re
import sys
import time

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    sys.exit("pyserial is required:  pip install pyserial")

BAUD = 115200  # matches ardSerial.py: Communication(p, 115200, 0.5)
DOF = 16
LEG_JOINTS = slice(8, 16)  # currentAng[8..15] are the four legs

# Joint index -> name, from the hardware/simulation mapping table in
# opencat_gym_env_sim2real.py plus the standard Petoi DOF layout.
JOINT_NAMES = {
    0: "head_pan", 1: "(unused)", 2: "(unused)", 3: "(unused)",
    4: "(unused)", 5: "(unused)", 6: "(unused)", 7: "(unused)",
    8: "shoulder_FL", 9: "shoulder_FR", 10: "shoulder_BR", 11: "shoulder_BL",
    12: "elbow_FL", 13: "elbow_FR", 14: "knee_BR", 15: "knee_BL",
}

# Each probe: (label, bytes to send, seconds to collect, note)
# Ordered so the robot ends up resting with servos off.
PROBES = [
    ("query_model", b"?", 1.5,
     "Model / firmware identification"),
    ("power", b"P", 1.5,
     "Battery voltage"),
    ("joints_all", b"j", 1.5,
     "All 16 joint angles -- the token read_robot_joints() uses"),
    ("joints_single", b"j8", 1.5,
     "Single joint form, to confirm the '=' prefix behaviour"),
    ("calibration", b"c", 3.0,
     "MOVES THE ROBOT to calibration posture, then prints servoCalib[16]"),
    ("calibration_exit", b"a", 2.0,
     "Abort: reloads servoCalib from NVS, discarding nothing since we never "
     "changed it. This is the safe way out of calibration mode."),
    # Bare 'f' is a MODE, not a query: it calls setServoP(P_SOFT) so the robot
    # goes limp (that is deliberate -- 'fl' teaches poses by hand), sets
    # readFeedbackQ and then streams measured angles continuously. Nine values
    # per line on a 9-DOF Bittle: joint 0 plus 8..15, since servoFeedback()
    # skips 4..7 and joints 1..3 have no servo. 'f8' only selects which pin to
    # measure -- it prints no angle. Kept last so ':' and 'd' can restore.
    ("servo_feedback_stream", b"f", 4.0,
     "MEASURED angles, streamed. SOFTENS THE SERVOS -- the robot will sag"),
    ("stiffness_restore", b":", 1.5,
     "Restore P_HARD stiffness that bare 'f' softened"),
    ("rest", b"d", 2.0,
     "Rest posture and shut servos down"),
]


def pick_port(explicit: str | None) -> str:
    ports = list(list_ports.comports())
    if explicit:
        return explicit
    if not ports:
        sys.exit(
            "No serial ports found.\n"
            "On WSL2 the robot's COM port is NOT visible by default. Either\n"
            "  (a) attach the USB device with usbipd-win, or\n"
            "  (b) run this script from Windows Python."
        )
    # A real USB-UART bridge always reports a vid:pid. Ports without one are
    # legacy/virtual (on WSL2, /dev/ttyS* are a WSL1 leftover not wired to any
    # COM port) and are never the robot -- refuse to guess into them.
    likely = [p for p in ports if p.vid is not None]
    if not likely:
        sys.exit(
            "Found only ports with no vid:pid, so no USB serial device is "
            "attached:\n  " + "\n  ".join(p.device for p in ports) + "\n\n"
            "On WSL2 the robot is not visible until you attach it with "
            "usbipd-win.\n"
            "Pass --port explicitly to override this check."
        )
    chosen = likely[0]
    print(f"Auto-selected {chosen.device}  ({chosen.description})")
    return chosen.device


def show_ports() -> None:
    ports = list(list_ports.comports())
    if not ports:
        print("No serial ports found.")
        return
    for p in ports:
        vid = f"{p.vid:04x}" if p.vid is not None else "----"
        pid = f"{p.pid:04x}" if p.pid is not None else "----"
        print(f"{p.device:20s} vid:pid={vid}:{pid}  {p.description}")


def collect(ser: serial.Serial, seconds: float) -> bytes:
    """Read everything that arrives within a fixed window."""
    deadline = time.monotonic() + seconds
    chunks = []
    while time.monotonic() < deadline:
        n = ser.in_waiting
        if n:
            chunks.append(ser.read(n))
        else:
            time.sleep(0.02)
    return b"".join(chunks)


def parse_int_list(raw: bytes) -> list[int] | None:
    """Pull the trailing comma/tab separated integer list out of a reply.

    The firmware emits list2String() with a ",\\t" separator, preceded by a
    range2String() index row that is tab separated only. The values row is
    therefore the last line that contains commas.
    """
    text = raw.decode("utf-8", errors="replace")
    candidates = []
    for line in text.splitlines():
        tokens = [t.strip().rstrip(",") for t in line.replace(",", "\t").split("\t")]
        nums = []
        for t in tokens:
            if not t:
                continue
            try:
                nums.append(int(t))
            except ValueError:
                nums = []
                break
        if len(nums) == DOF:
            candidates.append((line, nums))
    if not candidates:
        return None
    # The index row is exactly 0..DOF-1; the values row is anything else.
    for _, nums in reversed(candidates):
        if nums != list(range(DOF)):
            return nums
    return None


def restore_commands(calib: list[int], pairs_per_cmd: int = 4) -> list[str]:
    """Build 'c' commands that write the offsets back.

    reaction.h notes the combined-command limit: fewer than four pairs and
    <= 30 characters per command string, so this must be split.
    """
    cmds = []
    # Write every joint, not just the non-zero ones, so a restore is exact
    # even if the target board currently holds different offsets.
    for start in range(0, DOF, pairs_per_cmd):
        chunk = list(enumerate(calib))[start:start + pairs_per_cmd]
        body = " ".join(f"{i} {v}" for i, v in chunk)
        cmd = f"c{body}"
        if len(cmd) > 30:
            # Fall back to two pairs per command for wide values.
            for s2 in range(0, len(chunk), 2):
                sub = chunk[s2:s2 + 2]
                cmds.append("c" + " ".join(f"{i} {v}" for i, v in sub))
        else:
            cmds.append(cmd)
    return cmds


def read_until_quiet(ser: serial.Serial, quiet_ms: float, timeout_s: float) -> bytes:
    """Read until the line goes quiet for quiet_ms, or timeout_s elapses.

    Used by the benchmark: a fixed sleep would measure the sleep, not the robot.
    """
    chunks = []
    start = time.monotonic()
    last_rx = None
    while time.monotonic() - start < timeout_s:
        n = ser.in_waiting
        if n:
            chunks.append(ser.read(n))
            last_rx = time.monotonic()
        elif last_rx is not None and (time.monotonic() - last_rx) * 1000 >= quiet_ms:
            break
        else:
            time.sleep(0.0005)
    return b"".join(chunks)


def benchmark(port: str, token: bytes, count: int) -> int:
    """Measure round-trip latency for one token.

    The RL control loop budget is 25 ms per step and the reference
    implementation spends three round trips inside it, so per-round-trip
    latency is the number that decides whether a transport is viable.
    Run this on each candidate setup (WSL+usbipd vs native Windows COM) and
    compare -- the arithmetic floor from baud rate alone is not the answer.
    """
    print(f"Benchmarking {token!r} x{count} on {port} @ {BAUD} baud")
    print("(robot stays still: a bare 'j' only reports angles)\n")
    samples: list[float] = []
    sizes: list[int] = []
    with serial.Serial(port, BAUD, timeout=0.5) as ser:
        collect(ser, 4.0)  # boot banner
        ser.reset_input_buffer()
        # Warm up: the first exchange after idle is not representative.
        for _ in range(3):
            ser.write(token + b"\n")
            ser.flush()
            read_until_quiet(ser, quiet_ms=6, timeout_s=0.5)
        for _ in range(count):
            ser.reset_input_buffer()
            t0 = time.perf_counter()
            ser.write(token + b"\n")
            ser.flush()
            raw = read_until_quiet(ser, quiet_ms=6, timeout_s=0.5)
            dt_ms = (time.perf_counter() - t0) * 1000
            if raw:
                samples.append(dt_ms)
                sizes.append(len(raw))

    if not samples:
        print("No replies. Wrong port, or the firmware did not answer.")
        return 2

    samples.sort()
    def pct(p: float) -> float:
        return samples[min(len(samples) - 1, int(len(samples) * p))]

    wire_ms = (sum(sizes) / len(sizes)) * 10 / BAUD * 1000
    print(f"replies:      {len(samples)}/{count}")
    print(f"reply size:   {sum(sizes)/len(sizes):.0f} bytes avg")
    print(f"  wire time:  {wire_ms:.1f} ms  (size x 10 bits / {BAUD} baud)")
    print(f"  overhead:   {pct(0.5) - wire_ms:.1f} ms  (median minus wire time)")
    print(f"round trip:   p50 {pct(0.5):.1f}   p95 {pct(0.95):.1f}   "
          f"max {samples[-1]:.1f}  ms")
    print()
    budget = 25.0
    print(f"Against the {budget:.0f} ms step budget:")
    print(f"  1 round trip  -> {pct(0.5)/budget*100:.0f}% of budget")
    print(f"  3 round trips -> {pct(0.5)*3/budget*100:.0f}% of budget"
          f"{'  -- DOES NOT FIT' if pct(0.5)*3 > budget else ''}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial device, e.g. /dev/ttyUSB0 or COM5")
    ap.add_argument("--list", action="store_true", help="list serial ports and exit")
    ap.add_argument("--outdir", default="../captures", help="where to write logs")
    ap.add_argument("--yes", action="store_true",
                    help="skip the confirmation prompt (the robot will move)")
    ap.add_argument("--bench", metavar="N", type=int, nargs="?", const=200,
                    help="measure round-trip latency instead of probing "
                         "(default 200 samples). Does not move the robot.")
    ap.add_argument("--bench-token", default="j",
                    help="token to benchmark (default: j)")
    args = ap.parse_args()

    if args.list:
        show_ports()
        return 0

    port = pick_port(args.port)

    if args.bench:
        return benchmark(port, args.bench_token.encode(), args.bench)

    print()
    print("=" * 68)
    print("The 'c' probe MOVES THE ROBOT into the calibration posture.")
    print("Put it on its stand or hold it before continuing.")
    print("This script never sends 's' (save) or 'c 16' (auto-calibrate),")
    print("so your hand-tuned offsets cannot be overwritten.")
    print("=" * 68)
    if not args.yes:
        if input("Continue? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Aborted.")
            return 1

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    raw_path = outdir / f"probe-{stamp}.log"
    calib_path = outdir / f"calibration-{stamp}.md"

    log_lines: list[str] = [
        f"# Bittle stock-firmware probe {stamp}",
        f"port={port} baud={BAUD}",
        "",
    ]
    calib: list[int] | None = None
    joints: list[int] | None = None
    feedback_raw = b""

    with serial.Serial(port, BAUD, timeout=0.5) as ser:
        # The ESP32 resets when the port opens and its boot output runs for
        # ~20 s (I2C scan, servo driver, BLE, SSP, skill list, module init,
        # voice). Sending before it finishes interleaves replies with boot
        # chatter and every reading comes out misaligned. Waiting for the line
        # to fall quiet covers both "still booting" and "already up".
        print("\nWaiting for the board to stop talking (boot takes ~20s)...")
        banner = read_until_quiet(ser, quiet_ms=2500, timeout_s=60)
        if b"Ready!" in banner:
            print("  saw 'Ready!' -- fresh boot completed")
        elif not banner.strip():
            print("  line was already quiet -- board was up")
        else:
            print(f"  drained {len(banner)} bytes of chatter")
        log_lines += ["## boot banner", repr(banner), ""]
        ser.reset_input_buffer()

        for label, payload, window, note in PROBES:
            print(f"  -> {label:22s} send={payload!r}")
            ser.write(payload + b"\n")
            ser.flush()
            raw = collect(ser, window)
            log_lines += [
                f"## {label}",
                f"note: {note}",
                f"sent: {payload!r}",
                f"raw:  {raw!r}",
                "decoded:",
                raw.decode("utf-8", errors="replace"),
                "",
            ]
            if label == "calibration":
                calib = parse_int_list(raw)
            elif label == "joints_all":
                joints = parse_int_list(raw)
            elif label == "servo_feedback_stream":
                feedback_raw = raw

    raw_path.write_text("\n".join(log_lines), encoding="utf-8")
    print(f"\nRaw capture -> {raw_path}")

    # ---- report -----------------------------------------------------------
    print()
    if joints is not None:
        print(f"Parsed 'j' as {DOF} joint angles: {joints}")
        print(f"  legs (index 8..15): {joints[LEG_JOINTS]}")
    else:
        print("Could NOT parse 'j' into 16 integers -- inspect the raw log.")

    # servoFeedback() prints angles via PTD(angle, 1), so real readings always
    # carry a decimal point. Counting those avoids mistaking the token echo for
    # data -- which is what an "is the reply non-empty?" check would do.
    n_decimal = len(re.findall(rb"-?\d+\.\d", feedback_raw))
    if n_decimal:
        print(f"'f' streamed {n_decimal} decimal values -> feedback servos "
              "WORK (measured angles usable as observations).")
    else:
        print("'f' produced no decimal values -> no feedback data.")
        print("  NOTE: connectedFeedbackServo[] (espServo.h:29) is initialised "
              "only at boot,\n  and a joint that fails three reads is skipped "
              "until the next boot. If any\n  earlier probe already failed, "
              "this result is meaningless -- power-cycle and retry.")

    if calib is None:
        print("\nCould NOT parse the calibration offsets. Inspect the raw log "
              "and back the values up manually from the desktop app instead.")
        return 2

    lines = [
        f"# Bittle servo calibration backup",
        "",
        f"- captured: {dt.datetime.now().isoformat(timespec='seconds')}",
        f"- port: `{port}` @ {BAUD} baud",
        f"- firmware: stock Petoi OpenCatEsp32 (see the `?` reply in the raw log)",
        f"- raw capture: `{raw_path.name}`",
        "",
        "## Offsets (servoCalib[16])",
        "",
        "| index | joint | offset |",
        "|------:|-------|-------:|",
    ]
    for i, v in enumerate(calib):
        lines.append(f"| {i} | {JOINT_NAMES.get(i, '?')} | {v} |")
    lines += [
        "",
        f"Flat list: `{calib}`",
        "",
        "## Restore procedure",
        "",
        "Send these over serial in order, then `s` to commit to NVS.",
        "Split into short commands because reaction.h limits a combined",
        "command to under four pairs and 30 characters.",
        "",
        "```",
    ]
    lines += restore_commands(calib)
    lines += [
        "s",
        "```",
        "",
        "Verify by sending `c` again and diffing against the table above.",
        "Exit calibration mode with `a` if you do NOT want to save.",
        "",
        "## Warning",
        "",
        "Never send `c 16` before this backup exists: it triggers",
        "autoCalibrate() and overwrites these offsets.",
    ]
    calib_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"\nCalibration backup -> {calib_path}")
    print(f"Offsets: {calib}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
