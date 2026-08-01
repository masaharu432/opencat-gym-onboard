#!/usr/bin/env python3
"""Export an SB3 PPO actor as a C header for on-board inference.

Reads model.zip and the config.json beside it; writes policyWeights.h
(default: firmware/OpenCatEsp32/src/policyWeights.h -- generated, not
committed there: the firmware build in this repo expects it to exist before
it will compile).

The header carries BOTH float32 and float16 weight images; -DPOLICY_F16
selects at compile time (biases are always f32). It also embeds:
  - dims 246|247|248|249/256/256/8, asserted against the loaded model
    (246 base; +1 for gyro_z_in_obs -- POLICY_GZ marks it; +2 for
    phase_in_obs -- POLICY_PHASE marks it; a model can have either, both,
    or neither)
  - integration constants: STEP_ANGLE 11.0 deg (the robot player's
    command-integration path), per-joint bounds and start pose in sim
    order, dt
  - POLICY_MODEL_ID, a short content hash of the model file
  - 8 golden (obs, action) pairs from model.predict(deterministic=True),
    for the host-side test AND the on-device self-test ('yt')

Usage:
    export_weights.py sim/runs/smoke_1/model.zip
    export_weights.py sim/runs/smoke_1/model.zip --out /tmp/policyWeights.h
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_OUT = ROOT / "firmware" / "OpenCatEsp32" / "src" / "policyWeights.h"
N_GOLDEN = 8
SIZE_OBSERVATION = 246
STEP_ANGLE_DEG = 11.0   # the robot player's command-integration path
START_POSE_SIM = [50.0, 0.0] * 4


def model_id_of(model_path: pathlib.Path) -> str:
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()[:8]
    return f"{model_path.stem.replace('_', '-').lower()}-{digest}"


def load_actor(model_path, expect_in=SIZE_OBSERVATION):
    """-> (sb3 model, [(W1,b1),(W2,b2),(W3,b3)]) with every assumption asserted."""
    import torch  # noqa: F401  (SB3 needs it loaded)
    from stable_baselines3 import PPO
    model = PPO.load(str(model_path), device="cpu",
                     custom_objects={"clip_range": 0.0, "lr_schedule": lambda _: 0.0})
    assert model.observation_space.shape == (expect_in,), model.observation_space
    assert np.allclose(model.action_space.low, -1.0) and \
        np.allclose(model.action_space.high, 1.0), "forward pass clips to [-1,1]"
    p = model.policy
    assert type(p.features_extractor).__name__ == "FlattenExtractor", \
        "unexpected preprocessing before the MLP"
    net = p.mlp_extractor.policy_net
    assert len(net) == 4 and type(net[1]).__name__ == "Tanh" \
        and type(net[3]).__name__ == "Tanh", "firmware assumes 2x Linear+Tanh"
    layers = [(lin.weight.detach().numpy().astype(np.float32),
               lin.bias.detach().numpy().astype(np.float32))
              for lin in (net[0], net[2], p.action_net)]
    assert layers[0][0].shape[1] == expect_in, layers[0][0].shape
    for w, _ in layers:
        assert np.abs(w).max() < 65504, "weight overflows float16"
    return model, layers


def np_forward(layers, obs):
    """Reference forward pass; must equal model.predict(deterministic=True)."""
    h = np.asarray(obs, dtype=np.float32)
    for i, (w, b) in enumerate(layers):
        h = w @ h + b
        if i < 2:
            h = np.tanh(h)
    return np.clip(h, -1.0, 1.0)


def golden_vectors(model, expect_in=SIZE_OBSERVATION):
    rng = np.random.default_rng(20260729)
    obs = rng.uniform(-1, 1, (N_GOLDEN, expect_in)).astype(np.float32)
    act = np.stack([model.predict(o, deterministic=True)[0] for o in obs])
    return obs, act.astype(np.float32)


def _f32(a, per_line=8):
    a = np.asarray(a, dtype=np.float32).ravel()
    return "\n  ".join(
        ", ".join(f"{v:.8e}f" for v in a[i:i + per_line]) + ","
        for i in range(0, len(a), per_line))


def _f16(a, per_line=12):
    h = np.asarray(a, dtype=np.float32).ravel().astype(np.float16).view(np.uint16)
    return "\n  ".join(
        ", ".join(f"0x{v:04x}" for v in h[i:i + per_line]) + ","
        for i in range(0, len(h), per_line))


def build_header(model_path: pathlib.Path, notch_hz: float = 6.3,
                  notch_q: float = 1.6) -> str:
    cfg = json.loads((model_path.parent / "config.json").read_text())
    phase = bool(cfg.get("phase_in_obs"))
    gz = bool(cfg.get("gyro_z_in_obs"))
    period = None
    if phase:
        ref_name = cfg.get("reference_gait_path", "reference/gait_kwkF.json")
        for cand in (model_path.parent / ref_name, HERE / ref_name):
            if cand.exists():
                period = json.loads(cand.read_text())["period_s"]
                break
        assert period is not None, f"phase_in_obs but {ref_name} not found"
    expect_in = 246 + (1 if gz else 0) + (2 if phase else 0)
    model, layers = load_actor(model_path, expect_in)
    sh_lo, sh_hi = cfg["shoulder_bound_deg"]
    kn_lo, kn_hi = cfg["knee_bound_deg"]
    lo, hi = [sh_lo, kn_lo] * 4, [sh_hi, kn_hi] * 4
    dt_us = round(float(cfg["dt"]) * 1e6)
    (w1, b1), (w2, b2), (w3, b3) = layers
    g_obs, g_act = golden_vectors(model, expect_in)
    dims = dict(IN=w1.shape[1], H1=w1.shape[0], H2=w2.shape[0], OUT=w3.shape[0])

    def carr(ctype, name, dims_txt, body, attr=""):
        attr_txt = f" {attr}" if attr else ""
        return f"static const {ctype} {name}{dims_txt}{attr_txt} = {{\n  {body}\n}};\n"

    parts = [
        "// generated by sim/export_weights.py -- DO NOT EDIT BY HAND (regenerate instead)",
        # basename only -- model_path may be an absolute path on the
        # exporting machine (e.g. outside this repo); POLICY_MODEL_ID's
        # content hash (below) is the real provenance. No export timestamp
        # here on purpose: the header must be a pure function of model.zip
        # so a committed model.zip and a committed policyWeights.h can be
        # checked against each other byte-for-byte (see
        # sim/tests/test_export_weights.py and the reproducibility check in
        # the policies/ bundling task).
        f"// source: {model_path.name}",
        "#pragma once", "#include <stdint.h>", "",
        f'#define POLICY_MODEL_ID "{model_id_of(model_path)}"',
        *[f"#define POLICY_{k} {v}" for k, v in dims.items()],
        f"#define POLICY_STEP_ANGLE_DEG 11.0f  // the robot player's command-integration path",
        f"#define POLICY_DT_US {dt_us}",
        f"#define POLICY_NOTCH {1 if notch_hz > 0 else 0}",
        f"#define POLICY_NOTCH_HZ {notch_hz:.8e}f",
        f"#define POLICY_NOTCH_Q {notch_q:.8e}f",
        f"#define POLICY_N_GOLDEN {N_GOLDEN}",
        f"#define POLICY_GZ {1 if gz else 0}",
        f"#define POLICY_PHASE {1 if phase else 0}",
        *([f"#define POLICY_PHASE_PERIOD_S {period:.8e}f"] if phase else []),
        "",
        carr("float", "POLICY_CMD_LO_SIM", "[POLICY_OUT]",
             ", ".join(f"{v:.1f}f" for v in lo)),
        carr("float", "POLICY_CMD_HI_SIM", "[POLICY_OUT]",
             ", ".join(f"{v:.1f}f" for v in hi)),
        carr("float", "POLICY_START_POSE_SIM", "[POLICY_OUT]",
             ", ".join(f"{v:.1f}f" for v in START_POSE_SIM)),
        carr("float", "POLICY_B1", "[POLICY_H1]", _f32(b1)),
        carr("float", "POLICY_B2", "[POLICY_H2]", _f32(b2)),
        carr("float", "POLICY_B3", "[POLICY_OUT]", _f32(b3)),
        "#ifdef POLICY_F16",
        # aligned(4): policyInfer.h's f16 fast path reinterprets each row as
        # uint32_t pairs via __builtin_assume_aligned(row, 4) -- that
        # assumption is only true if the array itself starts 4-byte aligned
        # (every row offset is then a multiple of 4 bytes because
        # POLICY_IN/H1/H2 are even). f32 arrays need no attribute: 4-byte
        # float elements are always naturally 4-aligned.
        carr("uint16_t", "POLICY_W1", "[POLICY_H1 * POLICY_IN]", _f16(w1),
             attr="__attribute__((aligned(4)))"),
        carr("uint16_t", "POLICY_W2", "[POLICY_H2 * POLICY_H1]", _f16(w2),
             attr="__attribute__((aligned(4)))"),
        carr("uint16_t", "POLICY_W3", "[POLICY_OUT * POLICY_H2]", _f16(w3),
             attr="__attribute__((aligned(4)))"),
        "#else",
        carr("float", "POLICY_W1", "[POLICY_H1 * POLICY_IN]", _f32(w1)),
        carr("float", "POLICY_W2", "[POLICY_H2 * POLICY_H1]", _f32(w2)),
        carr("float", "POLICY_W3", "[POLICY_OUT * POLICY_H2]", _f32(w3)),
        "#endif  // POLICY_F16",
        carr("float", "POLICY_GOLDEN_OBS", "[POLICY_N_GOLDEN][POLICY_IN]",
             "},\n  {".join(_f32(o).rstrip(",") for o in g_obs).join(("{", "}"))),
        carr("float", "POLICY_GOLDEN_ACT", "[POLICY_N_GOLDEN][POLICY_OUT]",
             "},\n  {".join(_f32(a).rstrip(",") for a in g_act).join(("{", "}"))),
    ]
    return "\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--gyro-notch", type=float, default=6.3,
                     help="RBJ band-stop center on the gyro observation, Hz "
                          "(real-side default; 0 = off)")
    ap.add_argument("--gyro-notch-q", type=float, default=1.6)
    args = ap.parse_args(argv)
    model_path = pathlib.Path(args.model).resolve()
    header = build_header(model_path, args.gyro_notch, args.gyro_notch_q)
    out = pathlib.Path(args.out)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(header)
    except OSError as exc:
        sys.exit(f"could not write {out}: {exc}")
    print(f"wrote {out}  ({len(header):,} chars, model {model_id_of(model_path)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
