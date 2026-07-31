// Golden-vector check of the C forward pass against SB3 outputs baked by
// the exporter. TOL comes from the Makefile: 5e-4 for f32 (numeric noise
// only), 5e-2 for f16 (weight quantisation; the gait-level gate is the
// real acceptance test for f16).
#include <cmath>
#include <cstdio>
#include "policyWeights.h"
#include "policyInfer.h"

#ifndef TOL
#error "compile with -DTOL=..."
#endif

int main() {
  float act[POLICY_OUT];
  float worst = 0.f;
  for (int k = 0; k < POLICY_N_GOLDEN; k++) {
    policy_forward(POLICY_GOLDEN_OBS[k], act);
    for (int i = 0; i < POLICY_OUT; i++) {
      float e = std::fabs(act[i] - POLICY_GOLDEN_ACT[k][i]);
      if (e > worst) worst = e;
    }
  }
  std::printf("policy_forward %s: max abs err %.3e (tol %.1e) over %d vectors\n",
              worst < (TOL) ? "PASS" : "FAIL", worst, (double)(TOL),
              (int)POLICY_N_GOLDEN);
  return worst < (TOL) ? 0 : 1;
}
