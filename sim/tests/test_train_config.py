#!/usr/bin/env python3
"""`sim/train.py --config` must reproduce the recipe it is handed.

train.py writes a config.json at the end of every run and can read one back
with --config. Those are two hand-written tables facing each other
(config_from_args and CONFIG_KEY_TO_ARG), and nothing about a mistake in them
is loud: training would simply run a slightly different recipe and still
finish. So the test is the strict one -- feed each bundled config.json back
through the parser and require config_from_args to return it *exactly*.

Self-executing, like every other test file here: python sim/tests/test_train_config.py
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))          # sim/

import train as T                              # noqa: E402


def parse_with(argv: list[str]) -> argparse.Namespace:
    """Rebuild train.py's parser the way main() does, including --config."""
    here = REPO / "sim"
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=float, default=2e6)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--logdir", default=str(here / "runs"))
    ap.add_argument("--name", default="s2r")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--net-arch", default="256,256")
    ap.add_argument("--checkpoint-freq", type=int, default=0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--config", default=None)
    T.build_config_args(ap)

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    cfg_path = pre.parse_known_args(argv)[0].config
    if cfg_path:
        ap.set_defaults(**T.defaults_from_config(
            cfg_path, {a.dest for a in ap._actions}))
    return ap.parse_args(argv)


def bundled_configs() -> list[pathlib.Path]:
    found = sorted(REPO.glob("policies/*/config.json"))
    assert found, "no policies/*/config.json to test against"
    return found


def test_bundled_configs_round_trip() -> None:
    """--config <recipe> must reproduce every value in <recipe>."""
    for path in bundled_configs():
        want = json.loads(path.read_text())
        args = parse_with(["--config", str(path)])
        got = T.config_from_args(args)

        for key, expected in want.items():
            if key in ("net_arch", "seed", "steps", "n_envs"):
                continue                       # not part of the env config
            assert key in got, f"{path.name}: {key} missing from config_from_args"
            actual = list(got[key]) if isinstance(expected, list) else got[key]
            assert actual == expected, (
                f"{path.name}: {key} came back as {actual!r}, want {expected!r}")

        # the four that live outside the env config
        assert [int(x) for x in args.net_arch.split(",")] == want["net_arch"]
        assert args.seed == want["seed"]
        assert int(args.steps) == want["steps"]
        assert args.n_envs == want["n_envs"]
        print(f"  {path.parent.name}: {len(want)} settings reproduced exactly")


def test_command_line_overrides_config() -> None:
    """--config sets defaults; a flag given as well still wins."""
    path = bundled_configs()[0]
    want = json.loads(path.read_text())
    args = parse_with(["--config", str(path), "--steps", "20000",
                       "--n-envs", "2", "--yaw-rate-penalty", "0.75"])
    assert int(args.steps) == 20000, args.steps
    assert args.n_envs == 2, args.n_envs
    assert T.config_from_args(args)["yaw_rate_penalty"] == 0.75
    # ...and everything not overridden still comes from the file
    assert T.config_from_args(args)["imitation_weight"] == want["imitation_weight"]
    print("  overrides win over --config, the rest of the recipe survives")


def test_unknown_key_is_refused(tmp: pathlib.Path) -> None:
    """A config carrying a setting this script does not have must not be
    silently ignored -- that would train a different recipe than the file says."""
    bad = tmp / "bad.json"
    bad.write_text(json.dumps({"dt": 0.025, "no_such_setting": 1.0}))
    try:
        parse_with(["--config", str(bad)])
    except SystemExit as exc:
        assert "no_such_setting" in str(exc), exc
        print("  unknown key refused, and named in the error")
        return
    raise AssertionError("an unknown config key was accepted")


def test_provenance_is_ignored_by_config(tmp: pathlib.Path) -> None:
    """A config's _provenance block records what a run was, not what to do.

    It must not feed back in as settings -- in particular, --config on a
    warm-started recipe must not silently resume from that recipe's parent
    checkpoint. And because provenance keys are new, an older config without
    them must still load.
    """
    src = json.loads(bundled_configs()[0].read_text())
    src["_provenance"] = {
        "resume": "/some/parent/model.zip",
        "completed_timesteps": 4_030_292,
        "python": "3.12.3",
    }
    path = tmp / "with_provenance.json"
    path.write_text(json.dumps(src))

    args = parse_with(["--config", str(path)])
    assert args.resume is None, (
        f"--config resumed from {args.resume!r}: provenance leaked into settings")
    assert int(args.steps) == src["steps"], args.steps
    print("  _provenance ignored as input, and does not trip the unknown-key check")


def test_stage_configs() -> None:
    """The stage files under policies/02-straight/stages/ must stay true.

    02-straight is reproduced in three stages, each shipped as its own
    complete config. That only stays correct while (a) each stage differs
    from the next by exactly one penalty, (b) stage 3 equals the policy's own
    config.json, and (c) stage 1 is the 01-imitation recipe plus only the
    yaw-rate penalty (and its 2M budget). Assert all three rather than
    trusting the prose in docs/02-training.md §8.
    """
    stages = REPO / "policies/02-straight/stages"

    def load(path):
        cfg = json.loads(pathlib.Path(path).read_text())
        return {k: v for k, v in cfg.items() if not k.startswith("_")}

    s1, s2, s3 = (load(stages / f"stage{i}.json") for i in (1, 2, 3))
    policy = load(REPO / "policies/02-straight/config.json")
    imitation = load(REPO / "policies/01-imitation/config.json")

    def only_difference(a: dict, b: dict) -> set:
        norm = lambda v: list(v) if isinstance(v, (list, tuple)) else v
        return {k for k in set(a) | set(b) if norm(a.get(k)) != norm(b.get(k))}

    assert only_difference(s1, s2) == {"front_mirror_penalty", "steps"}, \
        only_difference(s1, s2)
    assert s2["front_mirror_penalty"] == 0.5 and s1["front_mirror_penalty"] == 0.0
    assert only_difference(s2, s3) == {"front_stance_speed_penalty"}, \
        only_difference(s2, s3)
    assert s3["front_stance_speed_penalty"] == 0.5
    assert s3 == policy, "stage3.json must equal the policy's own config.json"

    # 01-imitation's config predates the three penalty keys, so they are
    # absent there rather than 0.0 -- and absent means the argparse default,
    # which is 0.0. Compare with that equivalence.
    zero_if_missing = ("yaw_rate_penalty", "front_mirror_penalty",
                       "front_stance_speed_penalty")
    imitation_filled = dict(imitation)
    for k in zero_if_missing:
        imitation_filled.setdefault(k, 0.0)
    assert only_difference(imitation_filled, s1) == {"yaw_rate_penalty"}, \
        only_difference(imitation_filled, s1)
    assert s1["yaw_rate_penalty"] == 0.1 and s1["steps"] == 2_000_000

    # each stage file must load through --config (the _stage key must be
    # ignored, not rejected as an unknown setting)
    for i in (1, 2, 3):
        args = parse_with(["--config", str(stages / f"stage{i}.json")])
        assert T.config_from_args(args)["imitation_weight"] == 10.0
    print("  stage configs: one knob apart, stage3 == the policy, all loadable")


def test_no_config_is_unchanged() -> None:
    """Without --config, the defaults must be exactly what they always were."""
    args = parse_with([])
    cfg = T.config_from_args(args)
    assert cfg["dt"] == 1 / 40, cfg["dt"]
    assert cfg["imitation_weight"] == 0.0, cfg["imitation_weight"]
    assert cfg["yaw_rate_penalty"] == 0.0, cfg["yaw_rate_penalty"]
    assert int(args.steps) == 2_000_000, args.steps
    print("  plain defaults untouched by the --config machinery")


def main() -> int:
    import tempfile
    print("test_train_config:")
    test_bundled_configs_round_trip()
    test_command_line_overrides_config()
    test_stage_configs()
    with tempfile.TemporaryDirectory() as d:
        test_unknown_key_is_refused(pathlib.Path(d))
        test_provenance_is_ignored_by_config(pathlib.Path(d))
    test_no_config_is_unchanged()
    print("\nall passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
