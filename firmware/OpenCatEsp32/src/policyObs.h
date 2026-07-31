// C port of robot/observation.py (ObservationBuilder), fixed to the ONLY
// deployed configuration: yaw_mode="zero", flip_roll=true, gyro in deg/s.
// Verified to float32 precision against the Python original by
// hosttest/test_obs.cpp; every constant below mirrors observation.py and
// must not drift from it.
//
// Layout, no-gz (246 floats, obs_step):
//   [0:4]  quaternion x,y,z,w -- pybullet getQuaternionFromEuler order,
//          built at yaw=0 (training never saw nonzero yaw; 6-axis yaw drifts)
//   [4:6]  angular rate about x,y: deg/s -> sim sign -> rad/s -> *0.1 -> clip +-1
//   [6:246] 30 blocks of 8 normalised joint angles, oldest first
//
// Layout, with-gz (247 floats, obs_step_gz -- models trained with
// gyro_z_in_obs=true):
//   [0:4]  quaternion, as above
//   [4:7]  angular rate x,y,z: gx/gy sim-sign-flipped as above; gz is written
//          UN-FLIPPED (the ObservationBuilder itself never flips gz -- the
//          player already negated firmware gz before calling it, see
//          robot/run_policy.py: `gyro = [gyro[0], gyro[1], -gz]`, hand-
//          verified corr -0.97 vs reported yaw). The caller here (policyLoop)
//          must apply that same `-icm.gz_real` flip before calling
//          obs_step_gz; this file only scales/clips whatever it is given.
//   [7:247] 30 blocks of 8 normalised joint angles, oldest first
//
// Sign convention (measured on the robot 2026-07-28/29; the correlations
// are quoted in docs/02-changes-from-opencat-gym.md):
// firmware roll, gx, gy are ALL inverted vs the training sim -> negate.
// gz is NOT inverted here -- see the with-gz layout note above.
#pragma once
#include <math.h>
#include <string.h>

#define OBS_N 246
#define OBS_N_GZ 247
#define OBS_HIST 240
#define OBS_JOINTS 8
#define OBS_DEG2RAD 0.017453292519943295f

// Hardware leg order (firmware joints 8..15) <-> simulation order.
static const int OBS_HW_TO_SIM[OBS_JOINTS] = { 0, 4, 1, 5, 2, 6, 3, 7 };
static const int OBS_SIM_TO_HW[OBS_JOINTS] = { 0, 2, 4, 6, 1, 3, 5, 7 };

typedef struct {
  float hist[OBS_HIST];
  int stepCounter;
} ObsState;

// deg2rad(a)[HW_TO_SIM] / deg2rad(110) == a[HW_TO_SIM] / 110.
static void obsNormJoints(const float joints_hw_deg[OBS_JOINTS],
                          float out_sim[OBS_JOINTS]) {
  for (int s = 0; s < OBS_JOINTS; s++)
    out_sim[s] = joints_hw_deg[OBS_HW_TO_SIM[s]] / 110.0f;
}

// Prime the history the way the reference does: tile the current pose.
static void obs_reset(ObsState *st, const float joints_hw_deg[OBS_JOINTS]) {
  float j[OBS_JOINTS];
  obsNormJoints(joints_hw_deg, j);
  for (int k = 0; k < OBS_HIST / OBS_JOINTS; k++)
    memcpy(&st->hist[k * OBS_JOINTS], j, sizeof j);
  st->stepCounter = 0;
}

// Shared core: nGz selects 246 (0) vs 247-with-gz (1) layout. gz_dps is
// ignored when nGz==0. gz is written un-flipped (see the with-gz layout note
// above) -- the caller is responsible for any sign flip before this call.
static void obs_step_core(ObsState *st, const float joints_hw_deg[OBS_JOINTS],
                          float pitch_deg, float roll_deg,
                          float gx_dps, float gy_dps, float gz_dps,
                          int nGz, float *out) {
  float j[OBS_JOINTS];
  obsNormJoints(joints_hw_deg, j);
  // The simulator appends on every 2nd step: 30 entries span 60 steps = 1.5 s.
  st->stepCounter++;
  if ((st->stepCounter & 1) == 0) {
    memmove(st->hist, st->hist + OBS_JOINTS,
            (OBS_HIST - OBS_JOINTS) * sizeof(float));
    memcpy(&st->hist[OBS_HIST - OBS_JOINTS], j, sizeof j);
  }
  // flip_roll: negate roll, gx, gy into the sim convention; discard yaw.
  float r = -roll_deg * OBS_DEG2RAD;
  float p = pitch_deg * OBS_DEG2RAD;
  float cr = cosf(r * 0.5f), sr = sinf(r * 0.5f);
  float cp = cosf(p * 0.5f), sp = sinf(p * 0.5f);
  // ypr_to_quat with yaw=0 (cy=1, sy=0)
  out[0] = sr * cp;
  out[1] = cr * sp;
  out[2] = -sr * sp;
  out[3] = cr * cp;
  float g[2] = { -gx_dps, -gy_dps };
  for (int i = 0; i < 2; i++) {
    float v = g[i] * OBS_DEG2RAD * 0.1f;
    out[4 + i] = v > 1.f ? 1.f : (v < -1.f ? -1.f : v);
  }
  int histOff = 6;
  if (nGz) {
    float v = gz_dps * OBS_DEG2RAD * 0.1f;   // NOT flipped -- see layout note
    out[6] = v > 1.f ? 1.f : (v < -1.f ? -1.f : v);
    histOff = 7;
  }
  memcpy(&out[histOff], st->hist, sizeof st->hist);
}

static void obs_step(ObsState *st, const float joints_hw_deg[OBS_JOINTS],
                     float pitch_deg, float roll_deg,
                     float gx_dps, float gy_dps, float out[OBS_N]) {
  obs_step_core(st, joints_hw_deg, pitch_deg, roll_deg, gx_dps, gy_dps,
                0.0f, 0, out);
}

// 247-float layout with gz (imitAL2_1 onward). gz_dps must already carry
// whatever sign flip the deployment needs applied (policyLoop passes
// -icm.gz_real); this function does not flip it.
static void obs_step_gz(ObsState *st, const float joints_hw_deg[OBS_JOINTS],
                        float pitch_deg, float roll_deg,
                        float gx_dps, float gy_dps, float gz_dps,
                        float out[OBS_N_GZ]) {
  obs_step_core(st, joints_hw_deg, pitch_deg, roll_deg, gx_dps, gy_dps,
                gz_dps, 1, out);
}

// Phase-clock append for models trained with phase_in_obs. Mirrors
// robot/run_policy.py: phi = (n_pred * dt / period) % 1, phi=0 on the FIRST
// observation (pass the pre-increment step counter). Pure function, host-
// tested against float64 references to 1e-5.
static void obs_append_phase(float *tail2, int n_pred, float dt_s,
                             float period_s) {
  float phi = fmodf((float)n_pred * dt_s / period_s, 1.0f);
  float a = 2.0f * (float)M_PI * phi;
  tail2[0] = sinf(a);
  tail2[1] = cosf(a);
}

// RBJ biquad band-stop on the gyro observation (real-side standard: 6.3 Hz,
// Q 1.6 -- kills the 5-8 Hz walking-vibration self-excitation loop). Port of
// robot/run_policy.py's --gyro-notch; state primed to the first sample so
// there is no startup transient.
typedef struct { float b0, b1, b2, a1, a2; } NotchCoef;
typedef struct { float x1, x2, y1, y2; int primed; } NotchState;

static void notch_design(NotchCoef *c, float f0_hz, float q, float dt_s) {
  float w0 = 2.0f * (float)M_PI * f0_hz * dt_s;
  float al = sinf(w0) / (2.0f * q);
  float k = 1.0f / (1.0f + al);
  c->b0 = k;
  c->b1 = -2.0f * cosf(w0) * k;
  c->b2 = k;
  c->a1 = -2.0f * cosf(w0) * k;
  c->a2 = (1.0f - al) * k;
}

static float notch_step(const NotchCoef *c, NotchState *s, float x) {
  if (!s->primed) {
    s->x1 = s->x2 = s->y1 = s->y2 = x;
    s->primed = 1;
  }
  float y = c->b0 * x + c->b1 * s->x1 + c->b2 * s->x2
            - c->a1 * s->y1 - c->a2 * s->y2;
  s->x2 = s->x1; s->x1 = x;
  s->y2 = s->y1; s->y1 = y;
  return y;
}
