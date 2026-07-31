// On-board actor inference for patch 0003. Pure C++ -- no Arduino types --
// so the identical file compiles in the WSL host test (hosttest/) and on
// the ESP32. Weights live in policyWeights.h as const arrays: on ESP32
// const globals stay in flash (memory-mapped), costing no RAM; each call
// streams them once, which is the dominant cost (~13 ms f32 / ~7 ms f16
// estimated -- measured on-device by the 'yt' self-test).
//
// Task 9 perf note: on-device 'yt' measured 30.4 ms (f16) / 29.1 ms (f32)
// against a 25 ms control tick -- compute-bound (the naive -Os loop plus
// per-element f16 decode), not flash-bandwidth-bound. The block below is
// wrapped in its own optimize("O3") region (Arduino otherwise builds this
// whole sketch at -Os). policyDense uses eight independent accumulators
// (breaks the in-order Xtensa FPU's madd.s dependency chain) and, for f16,
// a branchless half->float decode plus real 32-bit row loads (see round 2
// below) to cut per-element decode/load overhead. Math is unchanged in
// value: the branchless decode is bit-identical to the old branchy decode
// over the whole finite-half domain (NaN/Inf cannot occur -- the exporter
// asserts |weight| < 65504), tanhf is untouched, only summation order
// changes -- host golden tests (tol 5e-4 f32 / 5e-2 f16) are the
// correctness gate for the reassociation.
//
// Round 2 (same task, reviewer-verified further wins, folded in before
// first reflash):
//   - branchless f16 decode (removes a per-element branch+shift-loop)
//   - real uint32_t row loads via __builtin_assume_aligned instead of
//     memcpy pairs (removes the memcpy call and the compiler's fallback to
//     two 16-bit loads + shift/or, since it could not otherwise prove the
//     row was 4-byte aligned); requires POLICY_W1/2/3 to be 4-byte aligned
//     in flash, which export_policy_header.py now emits explicitly
//   - 4 -> 8 accumulators (4 is exactly break-even against the ~4-cycle
//     madd.s latency once loads/decodes are interleaved in the same loop
//     body; 8 gives the scheduler slack)
//
// Task 10 re-review fix: round 2's "real uint32_t row loads" above read the
// aligned pointer through a `const uint32_t *` lvalue over uint16_t storage,
// which is a strict-aliasing violation (undefined behaviour) even though it
// happened to codegen correctly. Replaced with memcpy into a uint32_t from a
// pointer still carrying __builtin_assume_aligned(row, 4) -- GCC recognizes
// this pattern and still emits a real l32i, so the codegen (and performance)
// is unchanged; only the C++ conformance improved. See policyDense below.
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "policyWeights.h"

#pragma GCC push_options
#pragma GCC optimize("O3")

#ifdef POLICY_F16
typedef uint16_t policy_w_t;

// IEEE half -> float, branchless. Verified bit-identical to the previous
// branchy decode (sign/exponent/mantissa split + subnormal renormalization
// loop) for ALL 63,488 finite half-precision bit patterns; NaN/Inf cannot
// occur here because the exporter asserts |weight| < 65504 before
// quantizing to f16, so this domain is exhaustive for every value this
// function ever sees.
//
// How it works: shift the 10-bit mantissa into the f32 mantissa position
// (bit 13), leaving the biased-by-15 exponent sitting where garbage bits
// would go in a normal f32 -- reinterpreting those bits as a float treats
// every possible input (zero, subnormal, or normal half) as a valid,
// far-too-small f32 value. Multiplying by 2^112 is then exact for values
// that came from a normal half (it just fixes up the exponent bias, 127 -
// 15 = 112) and, for values that came from a half subnormal, correctly
// renormalizes them into a normal (or still-subnormal, for the smallest
// inputs) f32 -- multiplication naturally renormalizes subnormal operands,
// which is what replaces the old explicit shift-and-count loop. The sign
// bit is reattached last since the initial shift only ever carries
// magnitude bits. Host golden tests (f16 tol 5e-2) remain the acceptance
// gate for this file regardless of the derivation above.
static inline float policyHalfToFloat(uint16_t h) {
  uint32_t f = (uint32_t)(h & 0x7fffu) << 13;
  float r;
  memcpy(&r, &f, 4);
  r *= 0x1p112f;
  uint32_t o;
  memcpy(&o, &r, 4);
  o |= (uint32_t)(h & 0x8000u) << 16;
  memcpy(&r, &o, 4);
  return r;
}

static inline float policyW(const policy_w_t *w, int i) {
  return policyHalfToFloat(w[i]);
}

// The fast path below reinterprets a row as uint32_t pairs, which is only
// valid where the read actually starts 4-byte aligned. The array base is
// aligned(4) (export_policy_header.py) and each row is i*nIn elements in --
// when nIn is even that offset is even for every i, so every row lands on a
// 4-byte boundary and the fast path always applies unshifted (this was true
// for every model before Task 10: POLICY_IN/H1/H2 were 246|248/256/256, all
// even). Task 10 (imitAL2_1) adds gyro-z, an odd +1 to the observation
// width -- POLICY_IN becomes 247/249, and i*nIn then alternates even/odd
// with i, so only every other row of the first layer starts 4-byte aligned.
// Every row is still at least 2-byte aligned (uint16_t element type off an
// aligned(4) base), so a misaligned row is exactly ONE element short of
// 4-byte alignment: consuming that one element scalar and pair-loading the
// REST of the row (from row+1) regains the fast path for the whole
// remainder, instead of falling all the way back to a whole-row scalar
// decode (Task 10 controller re-review: the first cut of this fix did fall
// back whole-row, estimated +0.4-1.4 ms against an already ~2 ms-thin
// budget -- this offset-by-one version costs one scalar multiply-add per
// row and nothing else, on every row, aligned or not).
#else
typedef float policy_w_t;
static inline float policyW(const policy_w_t *w, int i) { return w[i]; }
#endif

static void policyDense(const policy_w_t *W, const float *b, const float *x,
                        int nOut, int nIn, bool useTanh, float *out) {
  for (int i = 0; i < nOut; i++) {
    const policy_w_t *row = W + (long)i * nIn;
    // Eight independent accumulators break the FP dependency chain on the
    // in-order Xtensa FPU. Four accumulators are exactly break-even
    // against the ~4-cycle madd.s latency in isolation, but once a load
    // (and, for f16, a decode) is interleaved into the same loop body
    // there is no slack left for the scheduler to hide that latency;
    // eight leaves room. Reassociating the sum this way changes the last
    // few ULPs, covered by the existing f32/f16 tolerances.
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    float s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
    int j = 0;
#ifdef POLICY_F16
    // Real 4-byte pair loads, offset by one scalar element when the row
    // itself isn't 4-byte aligned (see the comment above policyW). `off` is
    // only ever 0 or 1: row is always at least 2-byte aligned, so
    // `row & 3` is 0 or 2, never 1 or 3. __builtin_assume_aligned(row+off,4)
    // tells the compiler the (possibly shifted) read start is aligned; the
    // memcpy into a uint32_t (Task 10 re-review fix, replacing a
    // `const uint32_t *row32` lvalue read of the underlying uint16_t
    // storage -- technically a strict-aliasing violation even though it
    // worked in practice) is the conformant way to read those 4 bytes while
    // keeping the alignment fact attached to the pointer, so GCC still
    // emits a real l32i instead of falling back to two l16ui loads plus
    // shift/or. Low half = element j, high half = element j+1, on both x86
    // (host) and Xtensa (both little-endian).
    int off = (((uintptr_t)row & 3u) != 0) ? 1 : 0;
    if (off)
      s0 += policyW(row, 0) * x[0];
    const uint16_t *rowa =
        (const uint16_t *)__builtin_assume_aligned(row + off, 4);
    for (j = off; j + 8 <= nIn; j += 8) {
      uint32_t p0, p1, p2, p3;
      memcpy(&p0, rowa + (j - off) + 0, 4);
      memcpy(&p1, rowa + (j - off) + 2, 4);
      memcpy(&p2, rowa + (j - off) + 4, 4);
      memcpy(&p3, rowa + (j - off) + 6, 4);
      s0 += policyHalfToFloat((uint16_t)(p0 & 0xffffu)) * x[j + 0];
      s1 += policyHalfToFloat((uint16_t)(p0 >> 16)) * x[j + 1];
      s2 += policyHalfToFloat((uint16_t)(p1 & 0xffffu)) * x[j + 2];
      s3 += policyHalfToFloat((uint16_t)(p1 >> 16)) * x[j + 3];
      s4 += policyHalfToFloat((uint16_t)(p2 & 0xffffu)) * x[j + 4];
      s5 += policyHalfToFloat((uint16_t)(p2 >> 16)) * x[j + 5];
      s6 += policyHalfToFloat((uint16_t)(p3 & 0xffffu)) * x[j + 6];
      s7 += policyHalfToFloat((uint16_t)(p3 >> 16)) * x[j + 7];
    }
#else
    for (; j + 8 <= nIn; j += 8) {
      s0 += row[j + 0] * x[j + 0];
      s1 += row[j + 1] * x[j + 1];
      s2 += row[j + 2] * x[j + 2];
      s3 += row[j + 3] * x[j + 3];
      s4 += row[j + 4] * x[j + 4];
      s5 += row[j + 5] * x[j + 5];
      s6 += row[j + 6] * x[j + 6];
      s7 += row[j + 7] * x[j + 7];
    }
#endif
    float s = b[i] + ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    // Scalar tail: covers whatever the block loop above left unconsumed
    // after `off` (0 or 1, f16 only) and the 8-wide blocks starting at it.
    // For H1/H2 (always even, still multiples of 8 for every live model)
    // and any 4-byte-aligned f16 row (off==0), j == nIn already and this
    // loop does not execute. Otherwise it is at most a handful of leftover
    // elements (nIn - off, mod 8) -- never a whole row, since the offset-by-
    // one trick above (Task 10 controller re-review) keeps the 8-wide fast
    // path running for the rest of a misaligned row too.
    for (; j < nIn; j++)
      s += policyW(row, j) * x[j];
    out[i] = useTanh ? tanhf(s) : s;
  }
}

// obs (POLICY_IN floats) -> deterministic action, clipped to [-1,1]. SB3
// headers (no POLICY_TANH_OUT) leave the output dense linear, matching
// SB3 predict()'s own [-1,1] box clip.
//
// patch 0007 (mjx migration): brax/mjx headers define POLICY_TANH_OUT 1
// (policyWeights.h) because the trained policy's deterministic action is
// tanh(loc) -- brax's NormalTanhDistribution squashes the output dense
// through tanh before use (see mjx/export_mjx_policy_header.py). The clip
// below is then a no-op (tanh already bounds to (-1,1)) but stays
// unconditional since it is harmless either way. SB3 headers (no
// POLICY_TANH_OUT define) keep hitting the #else branch unchanged.
static void policy_forward(const float obs[POLICY_IN], float act[POLICY_OUT]) {
  static float h1[POLICY_H1], h2[POLICY_H2];
  policyDense(POLICY_W1, POLICY_B1, obs, POLICY_H1, POLICY_IN, true, h1);
  policyDense(POLICY_W2, POLICY_B2, h1, POLICY_H2, POLICY_H1, true, h2);
  policyDense(POLICY_W3, POLICY_B3, h2, POLICY_OUT, POLICY_H2,
#ifdef POLICY_TANH_OUT
              true,
#else
              false,
#endif
              act);
  for (int i = 0; i < POLICY_OUT; i++)
    act[i] = act[i] > 1.f ? 1.f : (act[i] < -1.f ? -1.f : act[i]);
}

#pragma GCC pop_options
