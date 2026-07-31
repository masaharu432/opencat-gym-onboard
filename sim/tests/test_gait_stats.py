#!/usr/bin/env python3
"""Tests for gait_stats: the sim-gait vs kwkF-baseline comparison.

    python sim/tests/test_gait_stats.py

Pure-function tests on synthetic trajectories -- no simulator involved. The
reference numbers come from a 7 s measurement of the real robot's factory
kwkF gait: shoulder command range ~14..75 deg, knee ~-13..33 deg, stride
~1.46 s, roll p2p ~14.5 deg.
"""

from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent          # sim/tests
sys.path.insert(0, str(HERE.parent))                     # sim/

import numpy as np  # noqa: E402

from gait_stats import (  # noqa: E402
    KWKF_BASELINE, auto_video_path, compare_to_baseline, gait_statistics,
    load_run_config, model_sha8, stride_period,
)


def _synthetic_walk(dt=0.04, seconds=10.0, stride_s=1.46):
    """Commanded angles shaped like the kwkF measurement, plus a roll trace.

    Shoulders (sim indices 0,2,4,6) swing 14..75 deg at the stride frequency,
    knees (1,3,5,7) swing -13..33 deg at twice that, roll oscillates 14.5 p2p.
    """
    t = np.arange(0.0, seconds, dt)
    shoulder = 44.5 + 30.5 * np.sin(2 * np.pi * t / stride_s)
    knee = 10.0 + 23.0 * np.sin(2 * np.pi * 2 * t / stride_s)
    cmd = np.empty((len(t), 8))
    for k, i in enumerate([0, 2, 4, 6]):
        cmd[:, i] = np.roll(shoulder, k * 5)
        cmd[:, i + 1] = np.roll(knee, k * 5)
    roll = 7.25 * np.sin(2 * np.pi * t / stride_s) - 1.65
    return cmd, roll


def test_stride_period_recovers_a_sine() -> None:
    t = np.arange(0.0, 10.0, 0.04)
    sig = np.sin(2 * np.pi * t / 1.46)
    period = stride_period(sig, dt=0.04)
    assert abs(period - 1.46) < 0.05, period
    print(f"  1.46 s sine at 25 Hz -> period {period:.3f} s")


def test_stride_period_handles_offset_and_noise() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(0.0, 10.0, 0.04)
    sig = 44.5 + 30.0 * np.sin(2 * np.pi * t / 1.46) + rng.normal(0, 1.0, len(t))
    period = stride_period(sig, dt=0.04)
    assert abs(period - 1.46) < 0.1, period
    print(f"  offset+noise -> period {period:.3f} s")


def test_stride_period_returns_nan_without_oscillation() -> None:
    assert np.isnan(stride_period(np.full(100, 42.0), dt=0.04))
    print("  flat signal -> nan, not a bogus period")


def test_gait_statistics_on_synthetic_walk() -> None:
    cmd, roll = _synthetic_walk()
    s = gait_statistics(cmd, roll, dt=0.04)
    assert abs(s["shoulder_min"] - 14.0) < 1.0, s
    assert abs(s["shoulder_max"] - 75.0) < 1.0, s
    assert abs(s["knee_min"] - (-13.0)) < 1.0, s
    assert abs(s["knee_max"] - 33.0) < 1.0, s
    assert abs(s["stride_s"] - 1.46) < 0.06, s
    assert abs(s["roll_p2p"] - 14.5) < 0.5, s
    print("  synthetic kwkF-like walk reproduces the baseline numbers")


def test_compare_flags_in_and_out_of_range() -> None:
    cmd, roll = _synthetic_walk()
    good = gait_statistics(cmd, roll, dt=0.04)
    rows = compare_to_baseline(good)
    assert all(r["ok"] for r in rows), rows

    # A crawling gait: tiny shoulder motion, no real stride.
    bad = dict(good, shoulder_min=40, shoulder_max=48, stride_s=0.3)
    rows = {r["name"]: r["ok"] for r in compare_to_baseline(bad)}
    assert not rows["shoulder range"], "must flag a collapsed shoulder swing"
    assert not rows["stride period"], "must flag a wrong stride period"
    print("  baseline comparison passes the good gait, flags the crawl")


def test_load_run_config_reads_the_training_sidecar() -> None:
    """A model must be evaluated under the config it was trained with.
    load_run_config picks the Sim2RealConfig-relevant keys out of the
    config.json train.py writes next to model.zip, converting JSON
    lists back to the tuples the config expects, and ignores training-only
    keys (net_arch, steps...). Missing sidecar -> empty dict."""
    import json
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        run = pathlib.Path(td)
        (run / "config.json").write_text(json.dumps({
            "dt": 0.025, "latency": 0.0081, "yaw_mode": "zero",
            "episode_length": 250, "rand_gain": 0.2,
            "penalty_floor": 0.5, "stability_scale": 20.0,
            "imitation_weight": 2.0, "reference_gait_path": "reference_gait_kwkF.json",
            "phase_in_obs": True,
            "heading_penalty": 1.5, "lateral_penalty": 0.5,
            "swing_clearance_w": 2.0, "swing_h_cap_m": 0.015,
            "pitch_penalty": 20.0,
            "series_k_nm_rad": 1.0, "series_c": 0.01,
            "rand_gain_asym": 0.3, "rand_pull_n": 0.5, "rand_series_k": 0.5,
            "shoulder_bound_deg": [0, 90], "knee_bound_deg": [-30, 50],
            "net_arch": [256, 256], "steps": 2000000, "n_envs": 8,
        }))
        got = load_run_config(run / "model.zip")
        assert got["dt"] == 0.025
        assert got["penalty_floor"] == 0.5
        assert got["stability_scale"] == 20.0
        assert got["imitation_weight"] == 2.0
        assert got["reference_gait_path"] == "reference_gait_kwkF.json"
        assert got["phase_in_obs"] is True, "248-dim models need the phase flag"
        assert got["heading_penalty"] == 1.5 and got["lateral_penalty"] == 0.5, \
            "reward-shaping keys must survive into evaluation"
        assert "rand_gain_asym" not in got and "rand_pull_n" not in got, \
            "randomization amplitudes stay out of deterministic evaluation"
        assert got["series_k_nm_rad"] == 1.0 and got["series_c"] == 0.01, \
            "the spring is part of the plant -- evaluation must keep it"
        assert (got["swing_clearance_w"] == 2.0
                and got["swing_h_cap_m"] == 0.015
                and got["pitch_penalty"] == 20.0), \
            "clearance/pitch shaping keys must survive into evaluation"
        assert "rand_series_k" not in got
        assert got["shoulder_bound_deg"] == (0, 90)
        assert got["knee_bound_deg"] == (-30, 50)
        assert "net_arch" not in got and "steps" not in got
        assert "episode_length" not in got, "eval sets its own episode length"
        assert "rand_gain" not in got, "eval runs without randomization"
        assert load_run_config(run / "nope" / "model.zip") == {}
    print("  sidecar config loaded, tuples restored, training-only keys dropped")


def test_video_names_identify_the_policy() -> None:
    """A walk video gets shared standalone in human reports, so its filename
    must say which policy produced it: walk_<run>_<sha8>.mp4, where sha8 is
    the first 8 hex of SHA-256 of model.zip -- the same convention the robot
    session uses in its run directories (model-b207e941...)."""
    import hashlib
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        run = pathlib.Path(td) / "imitG_1"
        run.mkdir()
        model = run / "model.zip"
        model.write_bytes(b"fake model bytes")
        want = hashlib.sha256(b"fake model bytes").hexdigest()[:8]
        assert model_sha8(model) == want
        assert auto_video_path(model) == run / f"walk_imitG_1_{want}.mp4"
    print("  auto video name: walk_<run>_<sha8>.mp4, sha8 = sha256(model.zip)[:8]")


def test_baseline_numbers_match_the_measurement_doc() -> None:
    b = KWKF_BASELINE
    assert b["shoulder_min"] == 14 and b["shoulder_max"] == 75
    assert b["knee_min"] == -13 and b["knee_max"] == 33
    assert b["stride_s"] == 1.46 and b["roll_p2p"] == 14.5
    print("  baseline constants match the kwkF gait measurement")


if __name__ == "__main__":
    tests = [
        test_stride_period_recovers_a_sine,
        test_stride_period_handles_offset_and_noise,
        test_stride_period_returns_nan_without_oscillation,
        test_gait_statistics_on_synthetic_walk,
        test_compare_flags_in_and_out_of_range,
        test_load_run_config_reads_the_training_sidecar,
        test_video_names_identify_the_policy,
        test_baseline_numbers_match_the_measurement_doc,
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
