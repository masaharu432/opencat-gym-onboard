// The C observation port must reproduce robot/observation.py to float32
// precision on a scenario that exercises reset tiling, the every-2nd-step
// history cadence, sign flips, yaw discarding and the gyro clip.
#include <cmath>
#include <cstdio>
#include "policyObs.h"
#include "obs_golden.h"

#ifndef TOL
#error "compile with -DTOL=..."
#endif

int main() {
  ObsState st;
  obs_reset(&st, OBS_GOLDEN_RESET);
  float obs[246];
  float worst = 0.f;
  for (int k = 0; k < OBS_GOLDEN_STEPS; k++) {
    obs_step(&st, OBS_GOLDEN_JOINTS[k], OBS_GOLDEN_PR[k][0], OBS_GOLDEN_PR[k][1],
             OBS_GOLDEN_GYRO[k][0], OBS_GOLDEN_GYRO[k][1], obs);
    for (int i = 0; i < 246; i++) {
      float e = std::fabs(obs[i] - OBS_GOLDEN_EXPECTED[k][i]);
      if (e > worst) worst = e;
    }
  }

  // obs_step_gz (247-wide, gyro_z_in_obs models): same builder, use_gz=True.
  // GYRO3's gz element already carries the player-side -gz flip (see
  // export_obs_golden.py scenario_gz), matching what policyLoop passes.
  ObsState stGz;
  obs_reset(&stGz, OBS_GOLDEN_RESET);
  float obsGz[247];
  float worstGz = 0.f;
  for (int k = 0; k < OBS_GZ_GOLDEN_STEPS; k++) {
    obs_step_gz(&stGz, OBS_GZ_GOLDEN_JOINTS[k], OBS_GZ_GOLDEN_PR[k][0],
               OBS_GZ_GOLDEN_PR[k][1], OBS_GZ_GOLDEN_GYRO3[k][0],
               OBS_GZ_GOLDEN_GYRO3[k][1], OBS_GZ_GOLDEN_GYRO3[k][2], obsGz);
    for (int i = 0; i < 247; i++) {
      float e = std::fabs(obsGz[i] - OBS_GZ_GOLDEN_EXPECTED[k][i]);
      if (e > worstGz) worstGz = e;
    }
  }
  std::printf("obs port (gz) %s: max abs err %.3e (tol %.1e) over %d steps\n",
              worstGz < (TOL) ? "PASS" : "FAIL", worstGz, (double)(TOL),
              (int)OBS_GZ_GOLDEN_STEPS);
  if (!(worstGz < (TOL))) return 1;

  for (int k = 0; k < PHASE_GOLDEN_STEPS; k++) {
    float sc[2];
    obs_append_phase(sc, PHASE_GOLDEN_N[k], PHASE_GOLDEN_DT,
                     PHASE_GOLDEN_PERIOD);
    for (int i = 0; i < 2; i++) {
      float e = std::fabs(sc[i] - PHASE_GOLDEN_SC[k][i]);
      if (e > worst) worst = e;
    }
  }
  NotchCoef nc;
  NotchState ns = {0, 0, 0, 0, 0};
  notch_design(&nc, NOTCH_GOLDEN_F0, NOTCH_GOLDEN_Q, 0.025f);
  float worstN = 0.f;
  for (int k = 0; k < NOTCH_GOLDEN_N; k++) {
    float y = notch_step(&nc, &ns, NOTCH_GOLDEN_X[k]);
    float e = std::fabs(y - NOTCH_GOLDEN_Y[k]);
    if (e > worstN) worstN = e;
  }
  std::printf("notch %s: max abs err %.3e (tol 1e-4)\n",
              worstN < 1e-4f ? "PASS" : "FAIL", worstN);
  if (worstN >= 1e-4f) return 1;

  std::printf("obs port %s: max abs err %.3e (tol %.1e) over %d steps\n",
              worst < (TOL) ? "PASS" : "FAIL", worst, (double)(TOL),
              (int)OBS_GOLDEN_STEPS);
  return worst < (TOL) ? 0 : 1;
}
