// On-board policy walking. A state machine driven from loop(); reproduces
// the PC-side driver's path (robot/run_policy.py, the one every deployed
// self-trained model uses): kbalance -> gyro balance off -> ramp to the
// training start pose -> settle -> reset obs history -> 40 Hz
// observe/infer/integrate/calibratedPWM. Stop: token again, or |pitch| or
// |roll| > 60 deg (the sim's fall termination), always -> rest via tQueue
// (T_REST also clears rlActiveQ and hands the joints back).
#pragma once
#include "policyObs.h"
#include "policyInfer.h"

enum PolicyStage { POLICY_IDLE, POLICY_STAND, POLICY_RAMP,
                   POLICY_SETTLE, POLICY_RUN };
PolicyStage policyStage = POLICY_IDLE;
ObsState policyObsState;
float policyCmdSim[POLICY_OUT];       // integration state, sim order, deg
unsigned long policyStageMs = 0;      // millis() at stage entry
unsigned long policyRampStartMs = 0;  // millis() at POLICY_RAMP entry (fixed;
                                       // policyStageMs is re-used inside RAMP
                                       // as the 30 ms step pacer, so a ramp
                                       // timeout needs its own clock)
unsigned long policyNextTickUs = 0;
int policyStep = 0;
bool policyTelemetryQ = true;
bool policyPrevGyroBalanceQ = true;
float policyRampGoalHw[OBS_JOINTS];
NotchCoef policyNotchCoef;
// gz channel (models trained with gyro_z_in_obs): third state, only stepped
// when POLICY_GZ; unused (but harmlessly allocated) otherwise.
NotchState policyNotchGx, policyNotchGy, policyNotchGz;
// Attitude gate, ported from robot/run_policy.py: a single-sample
// pitch/roll jump > 30 deg is an IMU glitch (the firmware's median-3
// attitude filter does not catch >3-sample transients); hold the previous
// sample,
// re-accept after 3 consecutive gated steps (a real fall is ~7 deg/step).
// policyPrevG is sized for (gx, gy, gz) unconditionally -- the gz slot is
// simply unused when POLICY_GZ is 0.
float policyPrevPR[2], policyPrevG[3];
int policyGatePrimed = 0, policyGateStreak = 0, policyGatedCount = 0;

void policyStop(const char *why) {
  if (policyStage == POLICY_IDLE)
    return;
  policyStage = POLICY_IDLE;
  gyroBalanceQ = policyPrevGyroBalanceQ;
  // Front of queue: a stop during STAND/RAMP must preempt the still-pending
  // "k balance" task, not queue up behind it (reviewer finding I1).
  tQueue->addTaskToFront(T_REST, "");  // rest clears rlActiveQ (reaction.h:565)
  PT("policy stop: ");
  PTL(why);
}

void policyStart() {
  PT("policy start: model ");
  PTL(POLICY_MODEL_ID);
  policyPrevGyroBalanceQ = gyroBalanceQ;
  gyroBalanceQ = false;               // the policy must own the joints alone
  rlActiveQ = true;                   // suppress fall-recovery reactions
  tQueue->addTask(T_SKILL, "balance");
  policyStage = POLICY_STAND;
  policyStageMs = millis();
}

void policySelfTest() {
  float act[POLICY_OUT];
  float worst = 0.f;
  unsigned long t0 = micros();
  for (int k = 0; k < POLICY_N_GOLDEN; k++) {
    policy_forward(POLICY_GOLDEN_OBS[k], act);
    for (int i = 0; i < POLICY_OUT; i++) {
      float e = fabsf(act[i] - POLICY_GOLDEN_ACT[k][i]);
      if (e > worst) worst = e;
    }
  }
  unsigned long usPer = (micros() - t0) / POLICY_N_GOLDEN;
#ifdef POLICY_F16
  float tol = 5e-2f;
#else
  float tol = 5e-4f;
#endif
  char buf[96];
  snprintf(buf, sizeof(buf), "policy selftest %s: model %s err %.2e infer %lu us",
           worst < tol ? "PASS" : "FAIL", POLICY_MODEL_ID, worst, usPer);
  PTL(buf);
}

void policyToken(char arg) {
  if (arg == 't')
    policySelfTest();
  else if (arg == 'q') {
    policyTelemetryQ = !policyTelemetryQ;
    PTL(policyTelemetryQ ? "policy telemetry on" : "policy telemetry off");
  } else if (policyStage == POLICY_IDLE)
    policyStart();
  else
    policyStop("token");
}

void policyLoop() {
  if (policyStage == POLICY_IDLE)
    return;
  // Safety tilt-stop reads the RAW ypr, not the gated pr[] below: gating the
  // safety check on a held (possibly stale) sample would blind it to a real
  // fall. This check runs before the attitude gate is even computed.
  if (fabsf(ypr[1]) > 60 || fabsf(ypr[2]) > 60) {
    policyStop("tilt");
    return;
  }
  unsigned long nowMs = millis();
  switch (policyStage) {
    case POLICY_STAND:
      if (nowMs - policyStageMs < 2500)   // same settle as the wired runner
        return;
      for (int h = 0; h < OBS_JOINTS; h++)
        policyRampGoalHw[h] = POLICY_START_POSE_SIM[OBS_SIM_TO_HW[h]];
      // resetCmd() (tools.h) preserves token=='k' across loop() iterations,
      // so reaction.h keeps calling skill->perform() on the queued "balance"
      // posture every pass and would re-stamp currentAng[8..15] back to the
      // balance pose, starving the ramp's convergence check (reviewer
      // finding C1). Clear it now; lastCmd stays "balance" and the T_REST
      // queued later is unaffected.
      token = '\0';
      policyStage = POLICY_RAMP;
      policyStageMs = nowMs;
      policyRampStartMs = nowMs;
      return;
    case POLICY_RAMP: {                   // <=2 deg per 30 ms, like the runner
      if (nowMs - policyRampStartMs > 10000) {  // reviewer finding I2
        policyStop("ramp timeout");
        return;
      }
      if (nowMs - policyStageMs < 30)
        return;
      policyStageMs = nowMs;
      bool done = true;
      for (int h = 0; h < OBS_JOINTS; h++) {
        float cur = currentAng[8 + h];
        float d = policyRampGoalHw[h] - cur;
        if (fabsf(d) > 0.5f) {
          done = false;
          float stepd = d > 2.f ? 2.f : (d < -2.f ? -2.f : d);
          calibratedPWM(8 + h, roundf(cur + stepd), 0);
        }
      }
      if (done) {
        policyStage = POLICY_SETTLE;
        policyStageMs = nowMs;
      }
      return;
    }
    case POLICY_SETTLE: {
      if (nowMs - policyStageMs < 500)
        return;
      float joints[OBS_JOINTS];
      for (int h = 0; h < OBS_JOINTS; h++)
        joints[h] = currentAng[8 + h];
      obs_reset(&policyObsState, joints);
      for (int s = 0; s < POLICY_OUT; s++)
        policyCmdSim[s] = currentAng[8 + OBS_HW_TO_SIM[s]];
      policyStep = 0;
#if POLICY_NOTCH
      notch_design(&policyNotchCoef, POLICY_NOTCH_HZ, POLICY_NOTCH_Q,
                   (float)POLICY_DT_US * 1e-6f);
      policyNotchGx.primed = policyNotchGy.primed = 0;
#if POLICY_GZ
      policyNotchGz.primed = 0;
#endif
#endif
      policyGatePrimed = policyGateStreak = policyGatedCount = 0;
      policyNextTickUs = micros() + POLICY_DT_US;
      policyStage = POLICY_RUN;
      PTL("policy run");
      return;
    }
    case POLICY_RUN:
      break;
    default:
      return;
  }
  unsigned long nowUs = micros();
  if ((long)(nowUs - policyNextTickUs) < 0)
    return;
  policyNextTickUs += POLICY_DT_US;
  if ((long)(nowUs - policyNextTickUs) > 0)      // fell behind; do not burst
    policyNextTickUs = nowUs + POLICY_DT_US;

  // Observe (pre-command state: currentAng not yet updated this tick).
  float joints[OBS_JOINTS];
  for (int h = 0; h < OBS_JOINTS; h++)
    joints[h] = currentAng[8 + h];
  static float obs[POLICY_IN];
  static_assert(POLICY_IN == OBS_N + (POLICY_GZ ? 1 : 0)
                                    + (POLICY_PHASE ? 2 : 0),
                "POLICY_IN must equal OBS_N + gz (0/1) + phase (0/2)");
  static float act[POLICY_OUT];
#ifdef IMU_ICM42670
  float gx = icm.gx_real, gy = icm.gy_real;
#if POLICY_GZ
  // Deployment sign flip (hand-verified corr -0.97 vs reported yaw), same
  // convention as robot/run_policy.py: `gyro = [gyro[0], gyro[1], -gz]`.
  float gzv = -icm.gz_real;
#endif
#else
  float gx = 0, gy = 0;
#if POLICY_GZ
  float gzv = 0;
#endif
#endif
  float pr[2] = { ypr[1], ypr[2] };
  float g[3] = { gx, gy, 0.0f };
#if POLICY_GZ
  g[2] = gzv;
#endif
  if (policyGatePrimed && policyGateStreak < 3
      && (fabsf(pr[0] - policyPrevPR[0]) > 30.0f
          || fabsf(pr[1] - policyPrevPR[1]) > 30.0f)) {
    pr[0] = policyPrevPR[0]; pr[1] = policyPrevPR[1];
    g[0] = policyPrevG[0];   g[1] = policyPrevG[1];   g[2] = policyPrevG[2];
    policyGateStreak++; policyGatedCount++;
  } else {
    policyPrevPR[0] = pr[0]; policyPrevPR[1] = pr[1];
    policyPrevG[0] = g[0];   policyPrevG[1] = g[1];   policyPrevG[2] = g[2];
    policyGatePrimed = 1; policyGateStreak = 0;
  }
#if POLICY_NOTCH
  g[0] = notch_step(&policyNotchCoef, &policyNotchGx, g[0]);
  g[1] = notch_step(&policyNotchCoef, &policyNotchGy, g[1]);
#if POLICY_GZ
  g[2] = notch_step(&policyNotchCoef, &policyNotchGz, g[2]);
#endif
#endif
#if POLICY_GZ
  obs_step_gz(&policyObsState, joints, pr[0], pr[1], g[0], g[1], g[2], obs);
#else
  obs_step(&policyObsState, joints, pr[0], pr[1], g[0], g[1], obs);
#endif
#if POLICY_PHASE
  obs_append_phase(&obs[POLICY_IN - 2], policyStep,
                   (float)POLICY_DT_US * 1e-6f, POLICY_PHASE_PERIOD_S);
#endif

  unsigned long t0 = micros();
  policy_forward(obs, act);
  unsigned long infUs = micros() - t0;

  // Integrate on the previous command (train_cfg semantics: the bounds ARE
  // the safety envelope; round to whole degrees like the env).
  for (int s = 0; s < POLICY_OUT; s++) {
    float c = roundf(policyCmdSim[s] + act[s] * POLICY_STEP_ANGLE_DEG);
    if (c < POLICY_CMD_LO_SIM[s]) c = POLICY_CMD_LO_SIM[s];
    if (c > POLICY_CMD_HI_SIM[s]) c = POLICY_CMD_HI_SIM[s];
    policyCmdSim[s] = c;
  }
  for (int h = 0; h < OBS_JOINTS; h++)
    calibratedPWM(8 + h, policyCmdSim[OBS_SIM_TO_HW[h]], 0);

  if (policyTelemetryQ) {
    // One line per step; ints only (floats *10) to keep snprintf cheap.
    // Columns: P step 8xjoint(pre) pitch*10 roll*10 gx*10 gy*10 [gz*10 if
    // POLICY_GZ] 8xtarget infUs gatedCount (raw ypr/gx/gy/gz logged, not the
    // gated+notched values fed to obs_step[_gz] -- like the player's
    // log.tsv; gz is the value entering the pipeline, i.e. -icm.gz_real,
    // same convention as pitch/roll/gx/gy being raw pre-gate values).
    char buf[176];
    // `off` is clamped to sizeof(buf) after every accumulation below.
    // snprintf's return value is how many bytes it WOULD have written,
    // uncapped by the buffer -- if off is ever left to exceed sizeof(buf),
    // the next call's `sizeof(buf) - off` (size_t - int) underflows to
    // ~2^64 and tells snprintf it may write far past buf: a stack smash,
    // not a truncation. This telemetry line only needs to be complete when
    // it fits; once it doesn't, further fields are silently dropped and
    // buf stays a valid (truncated) C string, which is the safe outcome.
    int off = snprintf(buf, sizeof(buf), "P\t%d", policyStep);
    if (off > (int)sizeof(buf)) off = sizeof(buf);
    for (int h = 0; h < OBS_JOINTS; h++) {
      off += snprintf(buf + off, sizeof(buf) - off, "\t%d", (int)joints[h]);
      if (off > (int)sizeof(buf)) off = sizeof(buf);
    }
    off += snprintf(buf + off, sizeof(buf) - off, "\t%d\t%d\t%d\t%d",
                    (int)roundf(ypr[1] * 10), (int)roundf(ypr[2] * 10),
                    (int)roundf(gx * 10), (int)roundf(gy * 10));
    if (off > (int)sizeof(buf)) off = sizeof(buf);
#if POLICY_GZ
    off += snprintf(buf + off, sizeof(buf) - off, "\t%d", (int)roundf(gzv * 10));
    if (off > (int)sizeof(buf)) off = sizeof(buf);
#endif
    for (int h = 0; h < OBS_JOINTS; h++) {
      off += snprintf(buf + off, sizeof(buf) - off, "\t%d",
                      (int)policyCmdSim[OBS_SIM_TO_HW[h]]);
      if (off > (int)sizeof(buf)) off = sizeof(buf);
    }
    off += snprintf(buf + off, sizeof(buf) - off, "\t%lu", infUs);
    if (off > (int)sizeof(buf)) off = sizeof(buf);
    snprintf(buf + off, sizeof(buf) - off, "\t%d", policyGatedCount);
    PTL(buf);
  }
  policyStep++;
}
