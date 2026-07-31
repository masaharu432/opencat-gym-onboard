#!/usr/bin/env python3
"""Tests for extract_reference: kwkF capture -> phase-averaged reference.

    python sim/tests/test_extract_reference.py

The capture is a raw serial log (t_ms \t TAG \t chunk with literal \r\n
escapes); `j` replies carry 16 joint angles of which fw 8..15 are the legs.
The extractor reassembles the stream, pulls the leg angles in sim order,
estimates the stride period and phase-averages one cycle into a table the
imitation reward can interpolate (`--mode joints`), or replays that table
through the rigid v2inertia plant to get a paw-height table
(`--mode paw-height`).
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent          # sim/tests
sys.path.insert(0, str(HERE.parent))                     # sim/

import numpy as np  # noqa: E402

from extract_reference import (  # noqa: E402
    ReferenceGait, estimate_period, parse_j_capture, phase_average,
    replay_paw_heights,
)
from gait_stats import KWKF_BASELINE  # noqa: E402

HW_TO_SIM = [0, 4, 1, 5, 2, 6, 3, 7]
REAL_CAPTURE = HERE.parent.parent / "data" / "kwkF-baseline-7s.tsv"
SHIPPED_PAWH = HERE.parent / "reference" / "pawh_kwkF.json"


def _synthetic_capture(period=1.46, seconds=7.0, hz=14.0, fragment=False):
    """Raw-capture text whose j replies follow a kwkF-like gait."""
    lines, t = [], 500.0
    truth = []
    for k in range(int(seconds * hz)):
        tt = k / hz
        shoulder = 44.5 + 30.5 * math.sin(2 * math.pi * tt / period)
        knee = 10.0 + 23.0 * math.sin(2 * math.pi * 2 * tt / period)
        hw = [0] * 16
        for i in range(8, 12):
            hw[i] = round(shoulder)
        for i in range(12, 16):
            hw[i] = round(knee)
        truth.append((tt, hw[8:16]))
        # the real capture escapes \r \n and \t inside chunks
        idx_row = "\\t".join(str(i) for i in range(16)) + "\\t\\r\\n"
        val_row = "".join(f"{v},\\t" for v in hw) + "\\r\\n"
        reply = "=\\r\\n" + idx_row + val_row + "j\\r\\n"
        if fragment and k % 3 == 1:
            # split mid-value-row across two chunks, as real captures do
            cut = len(reply) // 2
            lines.append(f"{t:.1f}\tPOLL\t{reply[:cut]}")
            lines.append(f"{t + 8:.1f}\tPOLL\t{reply[cut:]}")
        else:
            lines.append(f"{t:.1f}\tPOLL\t{reply}")
        t += 1000.0 / hz
    # interleave the chatter a real capture has
    lines.insert(0, "100.0\tTX\tkwkF")
    lines.insert(1, "110.0\tWALK\twkF\\r\\n")
    return "\n".join(lines) + "\n", truth


def test_parse_j_capture_values_and_order() -> None:
    text, truth = _synthetic_capture(fragment=True)
    t_s, cmd_sim = parse_j_capture(text)
    assert len(t_s) == len(truth), (len(t_s), len(truth))
    assert cmd_sim.shape == (len(truth), 8)
    for k in (0, 3, 7, len(truth) - 1):
        hw_legs = np.asarray(truth[k][1], dtype=float)
        assert np.array_equal(cmd_sim[k], hw_legs[HW_TO_SIM]), k
    # timestamps increase and are in seconds
    assert np.all(np.diff(t_s) > 0)
    assert t_s[-1] - t_s[0] < 10.0
    print("  fragments reassembled; hw->sim order; monotonic seconds")


def test_estimate_period() -> None:
    text, _ = _synthetic_capture(period=1.46)
    t_s, cmd_sim = parse_j_capture(text)
    T = estimate_period(t_s, cmd_sim)
    assert abs(T - 1.46) < 0.08, T
    print(f"  period {T:.3f} s from irregular 14 Hz samples")


def test_phase_average_table() -> None:
    text, _ = _synthetic_capture(period=1.46, seconds=7.0)
    t_s, cmd_sim = parse_j_capture(text)
    table = phase_average(t_s, cmd_sim, period=1.46, n_phase=64)
    assert table.shape == (64, 8)
    # shoulders swing ~14..75, knees ~-13..33 like the input
    sh, kn = table[:, [0, 2, 4, 6]], table[:, [1, 3, 5, 7]]
    assert 10 < sh.min() < 20 and 70 < sh.max() < 80, (sh.min(), sh.max())
    assert -16 < kn.min() < -8 and 28 < kn.max() < 38, (kn.min(), kn.max())
    # continuous across the wrap: last bin close to first
    assert np.all(np.abs(table[0] - table[-1]) < 12), np.abs(table[0] - table[-1]).max()
    print("  64x8 table, kwkF-like ranges, wraps continuously")


def test_reference_gait_roundtrip_and_interp() -> None:
    text, _ = _synthetic_capture()
    t_s, cmd_sim = parse_j_capture(text)
    T = estimate_period(t_s, cmd_sim)
    ref = ReferenceGait(period_s=T, table_deg=phase_average(t_s, cmd_sim, T))
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "ref.json"
        ref.save(p)
        loaded = ReferenceGait.load(p)
        assert abs(loaded.period_s - ref.period_s) < 1e-9
        assert np.allclose(loaded.table_deg, ref.table_deg)
        raw = json.loads(p.read_text())
        assert raw["n_phase"] == 64 and len(raw["table_deg"]) == 64
    # interpolation: exact at bin centres, wraps at phi=1
    assert np.allclose(ref.at_phase(0.0), ref.table_deg[0])
    assert np.allclose(ref.at_phase(1.0), ref.table_deg[0])
    mid = ref.at_phase(0.5 / 64)
    assert np.allclose(mid, (ref.table_deg[0] + ref.table_deg[1]) / 2)
    print("  JSON roundtrip; linear interpolation wraps at phi=1")


def test_end_to_end_joints_on_the_real_capture() -> None:
    if not REAL_CAPTURE.exists():
        print("  SKIP: real capture not found")
        return
    t_s, cmd_sim = parse_j_capture(REAL_CAPTURE.read_text())
    assert len(t_s) > 60, f"expected ~14 Hz over ~7 s, got {len(t_s)}"
    T = estimate_period(t_s, cmd_sim)
    assert abs(T - KWKF_BASELINE["stride_s"]) < 0.15, T
    table = phase_average(t_s, cmd_sim, T)
    b = KWKF_BASELINE
    sh, kn = table[:, [0, 2, 4, 6]], table[:, [1, 3, 5, 7]]
    # phase-averaged table must stay inside the measured envelope (averaging
    # can only shrink the range, never grow it)
    assert sh.min() >= b["shoulder_min"] - 2 and sh.max() <= b["shoulder_max"] + 2
    assert kn.min() >= b["knee_min"] - 2 and kn.max() <= b["knee_max"] + 2
    print(f"  real capture: {len(t_s)} samples, period {T:.2f} s, "
          f"shoulders {sh.min():.0f}..{sh.max():.0f}, knees {kn.min():.0f}..{kn.max():.0f}")


def test_end_to_end_paw_height_matches_shipped_reference() -> None:
    """--mode paw-height, replayed from the real capture, matches what's
    committed at sim/reference/pawh_kwkF.json byte-for-byte after rounding
    (the CLI does the identical replay+round+save)."""
    if not (REAL_CAPTURE.exists() and SHIPPED_PAWH.exists()):
        print("  SKIP: real capture or shipped reference not found")
        return
    t_s, cmd_sim = parse_j_capture(REAL_CAPTURE.read_text())
    T = estimate_period(t_s, cmd_sim)
    ref = ReferenceGait(period_s=T, table_deg=phase_average(t_s, cmd_sim, T))
    result = replay_paw_heights(ref, n_phase=64, strides=8)
    assert result is not None, "replay fell or left an empty phase bin"
    table_h, contact = result
    assert table_h.shape == (64, 4) and contact.shape == (64, 4)
    assert table_h.min() >= 0.0
    assert 0.0 <= contact.min() and contact.max() <= 1.0

    shipped = json.loads(SHIPPED_PAWH.read_text())
    assert np.allclose(table_h.round(6), np.asarray(shipped["table_h_m"]))
    assert np.allclose(contact.round(3), np.asarray(shipped["contact"]))
    assert abs(ref.period_s - shipped["period_s"]) < 1e-9

    front = table_h[:, :2]
    print(f"  real capture replay: front paw max {front.max()*1000:.1f}mm, "
          f"matches sim/reference/pawh_kwkF.json exactly after rounding")


if __name__ == "__main__":
    tests = [
        test_parse_j_capture_values_and_order,
        test_estimate_period,
        test_phase_average_table,
        test_reference_gait_roundtrip_and_interp,
        test_end_to_end_joints_on_the_real_capture,
        test_end_to_end_paw_height_matches_shipped_reference,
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
