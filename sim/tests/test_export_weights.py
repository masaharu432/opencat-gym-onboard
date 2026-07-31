#!/usr/bin/env python3
"""Tests for export_weights.py.

export_weights.py only cares about network *structure* (2x Linear+Tanh,
dims driven by config.json) and about the file's own weight tensors -- not
about whether the policy can walk. So instead of shipping a pre-trained
model fixture, this test builds throwaway PPO actors directly (construction
only, no model.learn()) for the three observation shapes export_weights.py
must support: plain (246), phase-only (248) and gyro-z+phase (249). That
keeps the suite self-contained and fast while still exercising the exact
SB3 save/load path export_weights.py reads.

    python sim/tests/test_export_weights.py
"""
from __future__ import annotations

import atexit
import json
import pathlib
import re
import shutil
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent          # sim/tests
sys.path.insert(0, str(HERE.parent))                     # sim/

from export_weights import (  # noqa: E402
    golden_vectors, load_actor, main, model_id_of, np_forward,
)

_TMP = pathlib.Path(tempfile.mkdtemp(prefix="export_weights_test_"))
atexit.register(shutil.rmtree, _TMP, ignore_errors=True)


def _build_fixture(name: str, *, phase: bool = False, gz: bool = False,
                    net_arch=(256, 256)) -> pathlib.Path:
    """Construct (not train) a PPO actor with the requested observation
    shape and write model.zip + config.json next to it, exactly like
    train.py's own output layout."""
    from env import BittleSim2RealEnv, Sim2RealConfig
    from stable_baselines3 import PPO

    run_dir = _TMP / name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = Sim2RealConfig(phase_in_obs=phase, gyro_z_in_obs=gz)
    env = BittleSim2RealEnv(cfg)
    try:
        model = PPO("MlpPolicy", env, policy_kwargs=dict(net_arch=list(net_arch)),
                     seed=20260731, device="cpu")
    finally:
        env.close()
    model.save(str(run_dir / "model.zip"))
    (run_dir / "config.json").write_text(json.dumps(dict(
        dt=cfg.dt, phase_in_obs=cfg.phase_in_obs, gyro_z_in_obs=cfg.gyro_z_in_obs,
        reference_gait_path=cfg.reference_gait_path,
        shoulder_bound_deg=list(cfg.shoulder_bound_deg),
        knee_bound_deg=list(cfg.knee_bound_deg),
    ), indent=2) + "\n")
    return run_dir / "model.zip"


MODEL = _build_fixture("plain")
MODEL_PHASE = _build_fixture("phase", phase=True)
MODEL_GZ = _build_fixture("gz_phase", phase=True, gz=True)


def _header(model=MODEL, tmp_name="policyWeights_test.h"):
    out = _TMP / tmp_name
    main([str(model), "--out", str(out)])
    return out.read_text()


def test_actor_extraction_matches_predict() -> None:
    """np_forward on the extracted layers == model.predict, incl. the clip."""
    model, layers = load_actor(MODEL)
    (w1, b1), (w2, b2), (w3, b3) = layers
    assert w1.shape == (256, 246) and w2.shape == (256, 256) and w3.shape == (8, 256)
    rng = np.random.default_rng(20260729)
    worst = 0.0
    for _ in range(64):
        obs = rng.uniform(-1, 1, 246).astype(np.float32)
        want, _ = model.predict(obs, deterministic=True)
        got = np_forward(layers, obs)
        worst = max(worst, float(np.abs(got - want).max()))
    assert worst < 1e-6, worst
    print(f"  np_forward vs model.predict: max abs diff {worst:.2e}")


def test_header_content() -> None:
    txt = _header()
    assert f'#define POLICY_MODEL_ID "{model_id_of(MODEL)}"' in txt
    for frag in ["#define POLICY_IN 246", "#define POLICY_H1 256",
                 "#define POLICY_H2 256", "#define POLICY_OUT 8",
                 "#define POLICY_DT_US 25000",
                 "POLICY_STEP_ANGLE_DEG 11.0f",
                 "#define POLICY_N_GOLDEN 8",
                 "#ifdef POLICY_F16", "uint16_t POLICY_W1", "float POLICY_W1"]:
        assert frag in txt, frag
    # bounds & start pose, sim order (shoulder, knee alternating)
    assert re.search(r"POLICY_CMD_LO_SIM\[POLICY_OUT\] = \{\s*-110\.0f, -110\.0f", txt)
    assert re.search(r"POLICY_CMD_HI_SIM\[POLICY_OUT\] = \{\s*110\.0f, 110\.0f", txt)
    assert re.search(r"POLICY_START_POSE_SIM\[POLICY_OUT\] = \{\s*50\.0f, 0\.0f", txt)
    print("  header carries id, dims, dt, bounds, start pose, both weight forms")


def test_first_weights_roundtrip() -> None:
    """The f32 text of W1 must literally encode the torch weights."""
    _, layers = load_actor(MODEL)
    w1 = layers[0][0].ravel()
    txt = _header()
    f32_block = txt.split("#else")[1]          # f32 arm of the #ifdef
    m = re.search(r"POLICY_W1\[[^\]]*\] = \{\s*([^}]+)\}", f32_block)
    got = [float(x.rstrip("f")) for x in m.group(1).replace("\n", " ").split(",")
           if x.strip()][:8]
    assert np.allclose(got, w1[:8], rtol=0, atol=1e-7), (got, w1[:8])
    print("  emitted f32 numbers round-trip to the torch weights")


def test_golden_vectors_are_predicts() -> None:
    model, _ = load_actor(MODEL)
    obs, act = golden_vectors(model)
    assert obs.shape == (8, 246) and act.shape == (8, 8)
    for o, a in zip(obs, act):
        want, _ = model.predict(o, deterministic=True)
        assert np.allclose(a, want, atol=1e-7)
    assert np.abs(act).max() <= 1.0
    print("  golden actions are deterministic predicts, clipped to [-1,1]")


def test_phase_model_header() -> None:
    txt = _header(MODEL_PHASE, "policyWeights_test248.h")
    assert "#define POLICY_IN 248" in txt
    assert "#define POLICY_PHASE 1" in txt
    assert "#define POLICY_GZ 0" in txt
    period = json.loads((HERE.parent / "reference" / "gait_kwkF.json")
                         .read_text())["period_s"]
    assert f"#define POLICY_PHASE_PERIOD_S {period:.8e}f" in txt
    print("  a phase_in_obs fixture exports as 248-dim with full-precision "
          "period, POLICY_GZ 0")


def test_non_phase_model_still_246() -> None:
    txt = _header()
    assert "#define POLICY_IN 246" in txt
    assert "#define POLICY_PHASE 0" in txt
    assert "#define POLICY_GZ 0" in txt
    print("  the plain fixture stays 246-dim, POLICY_PHASE 0, POLICY_GZ 0")


def test_gz_phase_model_header() -> None:
    """gyro_z_in_obs + phase_in_obs -> 249-dim."""
    txt = _header(MODEL_GZ, "policyWeights_test_gz.h")
    assert f'#define POLICY_MODEL_ID "{model_id_of(MODEL_GZ)}"' in txt
    assert "#define POLICY_IN 249" in txt
    assert "#define POLICY_GZ 1" in txt
    assert "#define POLICY_PHASE 1" in txt
    print("  a gyro_z_in_obs+phase_in_obs fixture exports as 249-dim, "
          "POLICY_GZ 1, POLICY_PHASE 1")


def test_notch_defines() -> None:
    out = _TMP / "policyWeights_test_notch.h"
    main([str(MODEL_PHASE), "--out", str(out)])
    txt = out.read_text()
    assert "#define POLICY_NOTCH 1" in txt
    assert "#define POLICY_NOTCH_HZ 6.30000000e+00f" in txt
    assert "#define POLICY_NOTCH_Q 1.60000000e+00f" in txt
    main([str(MODEL_PHASE), "--out", str(out), "--gyro-notch", "0"])
    assert "#define POLICY_NOTCH 0" in out.read_text()
    print("  notch defines emitted, --gyro-notch 0 disables")


def test_missing_output_dir_is_created() -> None:
    """--out under a directory that does not exist yet must not traceback."""
    out = _TMP / "nested" / "does" / "not" / "exist" / "policyWeights.h"
    assert not out.parent.exists()
    main([str(MODEL), "--out", str(out)])
    assert out.exists()
    print("  --out creates missing parent directories")


if __name__ == "__main__":
    tests = [
        test_actor_extraction_matches_predict,
        test_header_content,
        test_first_weights_roundtrip,
        test_golden_vectors_are_predicts,
        test_phase_model_header,
        test_non_phase_model_still_246,
        test_gz_phase_model_header,
        test_notch_defines,
        test_missing_output_dir_is_created,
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
