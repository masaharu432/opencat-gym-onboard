PY ?= python

.PHONY: test check all
all: test check

test:                     ## simulation-side tests (no display, no hardware)
	$(PY) sim/tests/test_env.py
	$(PY) sim/tests/test_gait_stats.py
	$(PY) sim/tests/test_extract_reference.py
	$(PY) sim/tests/test_export_weights.py
	$(PY) sim/tests/test_train_config.py
	$(PY) robot/observation.py

check:                    ## on-board inference, host-side numerical goldens
	$(MAKE) -C firmware/hosttest check
