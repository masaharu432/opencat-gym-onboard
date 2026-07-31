# Host-side verification of the on-board policy code (WSL g++).
# The SAME headers the firmware compiles are included from the sketch tree.
SRC := ../OpenCatEsp32/src
CXXFLAGS := -O2 -Wall -Wextra -I$(SRC) -I.

all: test_infer test_infer_f16 test_obs

test_infer: test_infer.cpp $(SRC)/policyInfer.h $(SRC)/policyWeights.h
	$(CXX) $(CXXFLAGS) -DTOL=5e-4f -o $@ test_infer.cpp

test_infer_f16: test_infer.cpp $(SRC)/policyInfer.h $(SRC)/policyWeights.h
	$(CXX) $(CXXFLAGS) -DPOLICY_F16 -DTOL=5e-2f -o $@ test_infer.cpp

test_obs: test_obs.cpp $(SRC)/policyObs.h obs_golden.h
	$(CXX) $(CXXFLAGS) -DTOL=1e-5f -o $@ test_obs.cpp

check: all
	./test_infer && ./test_infer_f16 && ./test_obs

clean:
	rm -f test_infer test_infer_f16 test_obs
.PHONY: all check clean
