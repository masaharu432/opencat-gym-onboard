# 09 — Tests

[日本語](ja/09-tests.md)

Neither suite needs the robot.

```bash
make test                        # Python: 91 tests across five files
make -C firmware/hosttest check  # C: the on-board math, against Python goldens
```

## The Python side — `make test`

Runs five self-executing files — there is no pytest dependency — and ends with
`all passed` five times.

`sim/tests/test_env.py` is 58 of the 91, four of which replay a golden rollout
and require *exact* agreement rather than a tolerance, so a behaviour change in
the environment cannot pass quietly.

`sim/tests/test_train_config.py` pins the `--config` round trip: reading a
bundled `config.json` back must reproduce every setting exactly, command-line
overrides must win, and the three stages of
[02-training.md](02-training.md) §8 must stay one-knob-apart differences of the
shipped configs.

The last file (`robot/observation.py`'s self-test) loads both bundled policies
and pushes a freshly built observation through them, which is what proves the
checkpoints in `policies/` still match the observation builder.

## The C side — `make -C firmware/hosttest check`

Compiles the **very headers the firmware compiles**, on the host, and runs them
against goldens exported from Python. Not a reimplementation, not a copy.

```
policy_forward PASS: max abs err 1.192e-07 (tol 5.0e-04) over 8 vectors
policy_forward PASS: max abs err 1.409e-04 (tol 5.0e-02) over 8 vectors
obs port (gz) PASS: max abs err 5.960e-08 (tol 1.0e-05) over 10 steps
notch PASS: max abs err 5.722e-06 (tol 1e-4)
obs port PASS: max abs err 4.899e-06 (tol 1.0e-05) over 10 steps
```

The first two lines are the same forward pass built twice, float32 and float16.
This is the check that makes "the robot computes the same numbers as training"
a testable claim rather than a hope — and on the robot, `yt` re-runs those same
goldens on the ESP32 and must report the float16 line's error. What each
tolerance means is in [06-onboard-inference.md](06-onboard-inference.md) under
"The host-side goldens".

## Where to go next

- [06-onboard-inference.md](06-onboard-inference.md) — how the goldens are
  designed, and the on-robot `yt` self-test
- [03-simulation-check.md](03-simulation-check.md) — checking the gait itself,
  as opposed to the code
