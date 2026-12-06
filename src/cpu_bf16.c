//===- cpu_bf16.c - AVX-512 BF16 Q4_0 GEMM accelerator for Qwen4 ------*- C -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// High-throughput AVX-512 BF16 (`vdpbf16ps`) Q4_0 x BF16 GEMM microkernel for CPU-offloaded
// MoE prefill on Zen 4 / Sapphire Rapids+. Unpacks each 4-row block of Q4_0 weights to BF16
// once into L1-resident scratch and reuses it across all tokens assigned to the expert.
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

// Fast AVX-512 expf(x) accurate to < 2e-7 relative error (clamped to [-88, 88]).
static inline __m512 fast_exp512(__m512 x) {
  const __m512 lo = _mm512_set1_ps(-88.3762626647949f);
  const __m512 hi = _mm512_set1_ps(88.3762626647949f);
  x = _mm512_min_ps(_mm512_max_ps(x, lo), hi);
  const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
  const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
  const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
  __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 r = _mm512_fnmadd_ps(fx, ln2_hi, x);
  r = _mm512_fnmadd_ps(fx, ln2_lo, r);
  __m512 p = _mm512_set1_ps(1.9875691500e-4f);
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
  p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), r);
  p = _mm512_add_ps(p, _mm512_set1_ps(1.0f));
  __m512i ki = _mm512_add_epi32(_mm512_cvtps_epi32(fx), _mm512_set1_epi32(127));
  __m512 pow2n = _mm512_castsi512_ps(_mm512_slli_epi32(ki, 23));
  return _mm512_mul_ps(p, pow2n);
}

// Fused AVX-512 SwiGLU + deinterleaved BF16 pack over `mb` rows of `gu[t][0..2*inter]`:
// dst_hb[t] = bf16_deinterleaved(silu(gu[t][0..inter]) * gu[t][inter..2*inter]).
void vx_cpu_swiglu_to_bf16_deinterleaved(uint16_t * __restrict__ dst_hb,
                                         const float * __restrict__ src_gu,
                                         int mb, int inter) {
  const __m512i idx_ev = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
  const __m512i idx_od = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 zero = _mm512_setzero_ps();
  int groups = inter >> 5;
  for (int t = 0; t < mb; t++) {
    const float *gptr = src_gu + (size_t)t * (2 * inter);
    const float *uptr = gptr + inter;
    uint16_t *dptr = dst_hb + (size_t)t * inter;
    for (int g = 0; g < groups; g++) {
      int off = g * 32;
      __m512 g0 = _mm512_loadu_ps(gptr + off);
      __m512 u0 = _mm512_loadu_ps(uptr + off);
      __m512 v0 = _mm512_mul_ps(_mm512_div_ps(g0, _mm512_add_ps(one, fast_exp512(_mm512_sub_ps(zero, g0)))), u0);

      __m512 g1 = _mm512_loadu_ps(gptr + off + 16);
      __m512 u1 = _mm512_loadu_ps(uptr + off + 16);
      __m512 v1 = _mm512_mul_ps(_mm512_div_ps(g1, _mm512_add_ps(one, fast_exp512(_mm512_sub_ps(zero, g1)))), u1);

      __m512 ev = _mm512_permutex2var_ps(v0, idx_ev, v1);
      __m512 od = _mm512_permutex2var_ps(v0, idx_od, v1);
      __m512bh bh = _mm512_cvtne2ps_pbh(od, ev);
      _mm512_storeu_si512((__m512i *)(dptr + off), (__m512i)bh);
    }
  }
}

// Converts `src[0..cols]` (cols % 32 == 0) into BF16 ordered to match Q4_0 nibble unpack:
// per 32-element group: [evens 0..15, odds 0..15].
void vx_cpu_f32_to_bf16_deinterleaved(uint16_t * __restrict__ dst,
                                      const float * __restrict__ src,
                                      int cols) {
  const __m512i idx_ev = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
  const __m512i idx_od = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
  int groups = cols >> 5;
  for (int g = 0; g < groups; g++) {
    const float *s = src + (size_t)g * 32;
    uint16_t *d = dst + (size_t)g * 32;
    __m512 v0 = _mm512_loadu_ps(s);
    __m512 v1 = _mm512_loadu_ps(s + 16);
    __m512 ev = _mm512_permutex2var_ps(v0, idx_ev, v1);
    __m512 od = _mm512_permutex2var_ps(v0, idx_od, v1);
    __m512bh bh = _mm512_cvtne2ps_pbh(od, ev);
    _mm512_storeu_si512((__m512i *)d, (__m512i)bh);
  }
}

static inline __m512bh unpack_32_q4_to_bf16(const uint8_t *p, float sc) {
  const __m128i m15 = _mm_set1_epi8(15);
  const __m128i m8 = _mm_set1_epi8(8);
  __m128i raw = _mm_loadu_si128((const __m128i *)p);
  __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, m15), m8);
  __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m15), m8);
  __m512 sv = _mm512_set1_ps(sc);
  __m512 flo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), sv);
  __m512 fhi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), sv);
  // _mm512_cvtne2ps_pbh(a, b) puts b in lower 16 bf16 lanes and a in upper 16 bf16 lanes.
  return _mm512_cvtne2ps_pbh(fhi, flo);
}

// Evaluates out[t][r] = W_q4[r] . X_bf16[t] for t in [0, m), r in [0, rows).
// Requires cols % 32 == 0. Tiles K in 64-group (2048-element) blocks so the 4-row unpacked
// BF16 weight cache stays 16 KB (L1D-resident and small stack frame) for any hidden size.
void vx_cpu_q4_bf16_gemm(float * __restrict__ out,
                         const uint8_t * __restrict__ codes,
                         const uint16_t * __restrict__ scales,
                         const uint16_t * __restrict__ xb,
                         int m, int rows, int cols) {
  int groups = cols >> 5;
  int row_bytes = cols >> 1;
  __m512bh wbuf[4][64];

  for (int g0 = 0; g0 < groups; g0 += 64) {
    int gn = groups - g0;
    if (gn > 64) gn = 64;
    int first_pass = (g0 == 0);

    int r = 0;
    for (; r + 4 <= rows; r += 4) {
      for (int j = 0; j < 4; j++) {
        const uint8_t *cp = codes + (size_t)(r + j) * row_bytes + (size_t)g0 * 16;
        const uint16_t *sp = scales + (size_t)(r + j) * groups + g0;
        for (int g = 0; g < gn; g++) {
          wbuf[j][g] = unpack_32_q4_to_bf16(cp + (size_t)g * 16, _cvtsh_ss(sp[g]));
        }
      }
      int t0 = 0;
      for (; t0 + 6 <= m; t0 += 6) {
        __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps(), a04 = _mm512_setzero_ps(), a05 = _mm512_setzero_ps();
        __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps(), a14 = _mm512_setzero_ps(), a15 = _mm512_setzero_ps();
        __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps(), a24 = _mm512_setzero_ps(), a25 = _mm512_setzero_ps();
        __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps(), a34 = _mm512_setzero_ps(), a35 = _mm512_setzero_ps();
        const uint16_t *x0 = xb + (size_t)(t0 + 0) * cols + (size_t)g0 * 32;
        const uint16_t *x1 = xb + (size_t)(t0 + 1) * cols + (size_t)g0 * 32;
        const uint16_t *x2 = xb + (size_t)(t0 + 2) * cols + (size_t)g0 * 32;
        const uint16_t *x3 = xb + (size_t)(t0 + 3) * cols + (size_t)g0 * 32;
        const uint16_t *x4 = xb + (size_t)(t0 + 4) * cols + (size_t)g0 * 32;
        const uint16_t *x5 = xb + (size_t)(t0 + 5) * cols + (size_t)g0 * 32;
        for (int g = 0; g < gn; g++) {
          __m512bh w0 = wbuf[0][g], w1 = wbuf[1][g], w2 = wbuf[2][g], w3 = wbuf[3][g];
          __m512bh xv0 = (__m512bh)_mm512_loadu_si512(x0 + (size_t)g * 32);
          a00 = _mm512_dpbf16_ps(a00, w0, xv0); a10 = _mm512_dpbf16_ps(a10, w1, xv0);
          a20 = _mm512_dpbf16_ps(a20, w2, xv0); a30 = _mm512_dpbf16_ps(a30, w3, xv0);

          __m512bh xv1 = (__m512bh)_mm512_loadu_si512(x1 + (size_t)g * 32);
          a01 = _mm512_dpbf16_ps(a01, w0, xv1); a11 = _mm512_dpbf16_ps(a11, w1, xv1);
          a21 = _mm512_dpbf16_ps(a21, w2, xv1); a31 = _mm512_dpbf16_ps(a31, w3, xv1);

          __m512bh xv2 = (__m512bh)_mm512_loadu_si512(x2 + (size_t)g * 32);
          a02 = _mm512_dpbf16_ps(a02, w0, xv2); a12 = _mm512_dpbf16_ps(a12, w1, xv2);
          a22 = _mm512_dpbf16_ps(a22, w2, xv2); a32 = _mm512_dpbf16_ps(a32, w3, xv2);

          __m512bh xv3 = (__m512bh)_mm512_loadu_si512(x3 + (size_t)g * 32);
          a03 = _mm512_dpbf16_ps(a03, w0, xv3); a13 = _mm512_dpbf16_ps(a13, w1, xv3);
          a23 = _mm512_dpbf16_ps(a23, w2, xv3); a33 = _mm512_dpbf16_ps(a33, w3, xv3);

          __m512bh xv4 = (__m512bh)_mm512_loadu_si512(x4 + (size_t)g * 32);
          a04 = _mm512_dpbf16_ps(a04, w0, xv4); a14 = _mm512_dpbf16_ps(a14, w1, xv4);
          a24 = _mm512_dpbf16_ps(a24, w2, xv4); a34 = _mm512_dpbf16_ps(a34, w3, xv4);

          __m512bh xv5 = (__m512bh)_mm512_loadu_si512(x5 + (size_t)g * 32);
          a05 = _mm512_dpbf16_ps(a05, w0, xv5); a15 = _mm512_dpbf16_ps(a15, w1, xv5);
          a25 = _mm512_dpbf16_ps(a25, w2, xv5); a35 = _mm512_dpbf16_ps(a35, w3, xv5);
        }
        float v00 = _mm512_reduce_add_ps(a00), v10 = _mm512_reduce_add_ps(a10), v20 = _mm512_reduce_add_ps(a20), v30 = _mm512_reduce_add_ps(a30);
        float v01 = _mm512_reduce_add_ps(a01), v11 = _mm512_reduce_add_ps(a11), v21 = _mm512_reduce_add_ps(a21), v31 = _mm512_reduce_add_ps(a31);
        float v02 = _mm512_reduce_add_ps(a02), v12 = _mm512_reduce_add_ps(a12), v22 = _mm512_reduce_add_ps(a22), v32 = _mm512_reduce_add_ps(a32);
        float v03 = _mm512_reduce_add_ps(a03), v13 = _mm512_reduce_add_ps(a13), v23 = _mm512_reduce_add_ps(a23), v33 = _mm512_reduce_add_ps(a33);
        float v04 = _mm512_reduce_add_ps(a04), v14 = _mm512_reduce_add_ps(a14), v24 = _mm512_reduce_add_ps(a24), v34 = _mm512_reduce_add_ps(a34);
        float v05 = _mm512_reduce_add_ps(a05), v15 = _mm512_reduce_add_ps(a15), v25 = _mm512_reduce_add_ps(a25), v35 = _mm512_reduce_add_ps(a35);
        if (first_pass) {
          out[(size_t)(t0 + 0) * rows + r + 0] = v00; out[(size_t)(t0 + 0) * rows + r + 1] = v10; out[(size_t)(t0 + 0) * rows + r + 2] = v20; out[(size_t)(t0 + 0) * rows + r + 3] = v30;
          out[(size_t)(t0 + 1) * rows + r + 0] = v01; out[(size_t)(t0 + 1) * rows + r + 1] = v11; out[(size_t)(t0 + 1) * rows + r + 2] = v21; out[(size_t)(t0 + 1) * rows + r + 3] = v31;
          out[(size_t)(t0 + 2) * rows + r + 0] = v02; out[(size_t)(t0 + 2) * rows + r + 1] = v12; out[(size_t)(t0 + 2) * rows + r + 2] = v22; out[(size_t)(t0 + 2) * rows + r + 3] = v32;
          out[(size_t)(t0 + 3) * rows + r + 0] = v03; out[(size_t)(t0 + 3) * rows + r + 1] = v13; out[(size_t)(t0 + 3) * rows + r + 2] = v23; out[(size_t)(t0 + 3) * rows + r + 3] = v33;
          out[(size_t)(t0 + 4) * rows + r + 0] = v04; out[(size_t)(t0 + 4) * rows + r + 1] = v14; out[(size_t)(t0 + 4) * rows + r + 2] = v24; out[(size_t)(t0 + 4) * rows + r + 3] = v34;
          out[(size_t)(t0 + 5) * rows + r + 0] = v05; out[(size_t)(t0 + 5) * rows + r + 1] = v15; out[(size_t)(t0 + 5) * rows + r + 2] = v25; out[(size_t)(t0 + 5) * rows + r + 3] = v35;
        } else {
          out[(size_t)(t0 + 0) * rows + r + 0] += v00; out[(size_t)(t0 + 0) * rows + r + 1] += v10; out[(size_t)(t0 + 0) * rows + r + 2] += v20; out[(size_t)(t0 + 0) * rows + r + 3] += v30;
          out[(size_t)(t0 + 1) * rows + r + 0] += v01; out[(size_t)(t0 + 1) * rows + r + 1] += v11; out[(size_t)(t0 + 1) * rows + r + 2] += v21; out[(size_t)(t0 + 1) * rows + r + 3] += v31;
          out[(size_t)(t0 + 2) * rows + r + 0] += v02; out[(size_t)(t0 + 2) * rows + r + 1] += v12; out[(size_t)(t0 + 2) * rows + r + 2] += v22; out[(size_t)(t0 + 2) * rows + r + 3] += v32;
          out[(size_t)(t0 + 3) * rows + r + 0] += v03; out[(size_t)(t0 + 3) * rows + r + 1] += v13; out[(size_t)(t0 + 3) * rows + r + 2] += v23; out[(size_t)(t0 + 3) * rows + r + 3] += v33;
          out[(size_t)(t0 + 4) * rows + r + 0] += v04; out[(size_t)(t0 + 4) * rows + r + 1] += v14; out[(size_t)(t0 + 4) * rows + r + 2] += v24; out[(size_t)(t0 + 4) * rows + r + 3] += v34;
          out[(size_t)(t0 + 5) * rows + r + 0] += v05; out[(size_t)(t0 + 5) * rows + r + 1] += v15; out[(size_t)(t0 + 5) * rows + r + 2] += v25; out[(size_t)(t0 + 5) * rows + r + 3] += v35;
        }
      }
      for (; t0 + 4 <= m; t0 += 4) {
        __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
        __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
        __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
        __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();
        const uint16_t *x0 = xb + (size_t)(t0 + 0) * cols + (size_t)g0 * 32;
        const uint16_t *x1 = xb + (size_t)(t0 + 1) * cols + (size_t)g0 * 32;
        const uint16_t *x2 = xb + (size_t)(t0 + 2) * cols + (size_t)g0 * 32;
        const uint16_t *x3 = xb + (size_t)(t0 + 3) * cols + (size_t)g0 * 32;
        for (int g = 0; g < gn; g++) {
          __m512bh w0 = wbuf[0][g], w1 = wbuf[1][g], w2 = wbuf[2][g], w3 = wbuf[3][g];
          __m512bh xv0 = (__m512bh)_mm512_loadu_si512(x0 + (size_t)g * 32);
          a00 = _mm512_dpbf16_ps(a00, w0, xv0);
          a10 = _mm512_dpbf16_ps(a10, w1, xv0);
          a20 = _mm512_dpbf16_ps(a20, w2, xv0);
          a30 = _mm512_dpbf16_ps(a30, w3, xv0);

          __m512bh xv1 = (__m512bh)_mm512_loadu_si512(x1 + (size_t)g * 32);
          a01 = _mm512_dpbf16_ps(a01, w0, xv1);
          a11 = _mm512_dpbf16_ps(a11, w1, xv1);
          a21 = _mm512_dpbf16_ps(a21, w2, xv1);
          a31 = _mm512_dpbf16_ps(a31, w3, xv1);

          __m512bh xv2 = (__m512bh)_mm512_loadu_si512(x2 + (size_t)g * 32);
          a02 = _mm512_dpbf16_ps(a02, w0, xv2);
          a12 = _mm512_dpbf16_ps(a12, w1, xv2);
          a22 = _mm512_dpbf16_ps(a22, w2, xv2);
          a32 = _mm512_dpbf16_ps(a32, w3, xv2);

          __m512bh xv3 = (__m512bh)_mm512_loadu_si512(x3 + (size_t)g * 32);
          a03 = _mm512_dpbf16_ps(a03, w0, xv3);
          a13 = _mm512_dpbf16_ps(a13, w1, xv3);
          a23 = _mm512_dpbf16_ps(a23, w2, xv3);
          a33 = _mm512_dpbf16_ps(a33, w3, xv3);
        }
        float v00 = _mm512_reduce_add_ps(a00), v10 = _mm512_reduce_add_ps(a10), v20 = _mm512_reduce_add_ps(a20), v30 = _mm512_reduce_add_ps(a30);
        float v01 = _mm512_reduce_add_ps(a01), v11 = _mm512_reduce_add_ps(a11), v21 = _mm512_reduce_add_ps(a21), v31 = _mm512_reduce_add_ps(a31);
        float v02 = _mm512_reduce_add_ps(a02), v12 = _mm512_reduce_add_ps(a12), v22 = _mm512_reduce_add_ps(a22), v32 = _mm512_reduce_add_ps(a32);
        float v03 = _mm512_reduce_add_ps(a03), v13 = _mm512_reduce_add_ps(a13), v23 = _mm512_reduce_add_ps(a23), v33 = _mm512_reduce_add_ps(a33);
        if (first_pass) {
          out[(size_t)(t0 + 0) * rows + r + 0] = v00; out[(size_t)(t0 + 0) * rows + r + 1] = v10; out[(size_t)(t0 + 0) * rows + r + 2] = v20; out[(size_t)(t0 + 0) * rows + r + 3] = v30;
          out[(size_t)(t0 + 1) * rows + r + 0] = v01; out[(size_t)(t0 + 1) * rows + r + 1] = v11; out[(size_t)(t0 + 1) * rows + r + 2] = v21; out[(size_t)(t0 + 1) * rows + r + 3] = v31;
          out[(size_t)(t0 + 2) * rows + r + 0] = v02; out[(size_t)(t0 + 2) * rows + r + 1] = v12; out[(size_t)(t0 + 2) * rows + r + 2] = v22; out[(size_t)(t0 + 2) * rows + r + 3] = v32;
          out[(size_t)(t0 + 3) * rows + r + 0] = v03; out[(size_t)(t0 + 3) * rows + r + 1] = v13; out[(size_t)(t0 + 3) * rows + r + 2] = v23; out[(size_t)(t0 + 3) * rows + r + 3] = v33;
        } else {
          out[(size_t)(t0 + 0) * rows + r + 0] += v00; out[(size_t)(t0 + 0) * rows + r + 1] += v10; out[(size_t)(t0 + 0) * rows + r + 2] += v20; out[(size_t)(t0 + 0) * rows + r + 3] += v30;
          out[(size_t)(t0 + 1) * rows + r + 0] += v01; out[(size_t)(t0 + 1) * rows + r + 1] += v11; out[(size_t)(t0 + 1) * rows + r + 2] += v21; out[(size_t)(t0 + 1) * rows + r + 3] += v31;
          out[(size_t)(t0 + 2) * rows + r + 0] += v02; out[(size_t)(t0 + 2) * rows + r + 1] += v12; out[(size_t)(t0 + 2) * rows + r + 2] += v22; out[(size_t)(t0 + 2) * rows + r + 3] += v32;
          out[(size_t)(t0 + 3) * rows + r + 0] += v03; out[(size_t)(t0 + 3) * rows + r + 1] += v13; out[(size_t)(t0 + 3) * rows + r + 2] += v23; out[(size_t)(t0 + 3) * rows + r + 3] += v33;
        }
      }
      for (; t0 + 2 <= m; t0 += 2) {
        __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
        __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
        __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps();
        __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps();
        const uint16_t *x0 = xb + (size_t)(t0 + 0) * cols + (size_t)g0 * 32;
        const uint16_t *x1 = xb + (size_t)(t0 + 1) * cols + (size_t)g0 * 32;
        for (int g = 0; g < gn; g++) {
          __m512bh w0 = wbuf[0][g], w1 = wbuf[1][g], w2 = wbuf[2][g], w3 = wbuf[3][g];
          __m512bh xv0 = (__m512bh)_mm512_loadu_si512(x0 + (size_t)g * 32);
          a00 = _mm512_dpbf16_ps(a00, w0, xv0); a10 = _mm512_dpbf16_ps(a10, w1, xv0);
          a20 = _mm512_dpbf16_ps(a20, w2, xv0); a30 = _mm512_dpbf16_ps(a30, w3, xv0);
          __m512bh xv1 = (__m512bh)_mm512_loadu_si512(x1 + (size_t)g * 32);
          a01 = _mm512_dpbf16_ps(a01, w0, xv1); a11 = _mm512_dpbf16_ps(a11, w1, xv1);
          a21 = _mm512_dpbf16_ps(a21, w2, xv1); a31 = _mm512_dpbf16_ps(a31, w3, xv1);
        }
        float v00 = _mm512_reduce_add_ps(a00), v10 = _mm512_reduce_add_ps(a10), v20 = _mm512_reduce_add_ps(a20), v30 = _mm512_reduce_add_ps(a30);
        float v01 = _mm512_reduce_add_ps(a01), v11 = _mm512_reduce_add_ps(a11), v21 = _mm512_reduce_add_ps(a21), v31 = _mm512_reduce_add_ps(a31);
        if (first_pass) {
          out[(size_t)(t0 + 0) * rows + r + 0] = v00; out[(size_t)(t0 + 0) * rows + r + 1] = v10; out[(size_t)(t0 + 0) * rows + r + 2] = v20; out[(size_t)(t0 + 0) * rows + r + 3] = v30;
          out[(size_t)(t0 + 1) * rows + r + 0] = v01; out[(size_t)(t0 + 1) * rows + r + 1] = v11; out[(size_t)(t0 + 1) * rows + r + 2] = v21; out[(size_t)(t0 + 1) * rows + r + 3] = v31;
        } else {
          out[(size_t)(t0 + 0) * rows + r + 0] += v00; out[(size_t)(t0 + 0) * rows + r + 1] += v10; out[(size_t)(t0 + 0) * rows + r + 2] += v20; out[(size_t)(t0 + 0) * rows + r + 3] += v30;
          out[(size_t)(t0 + 1) * rows + r + 0] += v01; out[(size_t)(t0 + 1) * rows + r + 1] += v11; out[(size_t)(t0 + 1) * rows + r + 2] += v21; out[(size_t)(t0 + 1) * rows + r + 3] += v31;
        }
      }
      for (; t0 < m; t0++) {
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        const uint16_t *x0 = xb + (size_t)t0 * cols + (size_t)g0 * 32;
        for (int g = 0; g < gn; g++) {
          __m512bh xv0 = (__m512bh)_mm512_loadu_si512(x0 + (size_t)g * 32);
          a0 = _mm512_dpbf16_ps(a0, wbuf[0][g], xv0);
          a1 = _mm512_dpbf16_ps(a1, wbuf[1][g], xv0);
          a2 = _mm512_dpbf16_ps(a2, wbuf[2][g], xv0);
          a3 = _mm512_dpbf16_ps(a3, wbuf[3][g], xv0);
        }
        float v0 = _mm512_reduce_add_ps(a0), v1 = _mm512_reduce_add_ps(a1);
        float v2 = _mm512_reduce_add_ps(a2), v3 = _mm512_reduce_add_ps(a3);
        if (first_pass) {
          out[(size_t)t0 * rows + r + 0] = v0; out[(size_t)t0 * rows + r + 1] = v1;
          out[(size_t)t0 * rows + r + 2] = v2; out[(size_t)t0 * rows + r + 3] = v3;
        } else {
          out[(size_t)t0 * rows + r + 0] += v0; out[(size_t)t0 * rows + r + 1] += v1;
          out[(size_t)t0 * rows + r + 2] += v2; out[(size_t)t0 * rows + r + 3] += v3;
        }
      }
    }
    for (; r < rows; r++) {
      const uint8_t *cp = codes + (size_t)r * row_bytes + (size_t)g0 * 16;
      const uint16_t *sp = scales + (size_t)r * groups + g0;
      for (int g = 0; g < gn; g++) {
        wbuf[0][g] = unpack_32_q4_to_bf16(cp + (size_t)g * 16, _cvtsh_ss(sp[g]));
      }
      for (int t0 = 0; t0 < m; t0++) {
        __m512 a0 = _mm512_setzero_ps();
        const uint16_t *x0 = xb + (size_t)t0 * cols + (size_t)g0 * 32;
        for (int g = 0; g < gn; g++) {
          __m512bh xv0 = (__m512bh)_mm512_loadu_si512(x0 + (size_t)g * 32);
          a0 = _mm512_dpbf16_ps(a0, wbuf[0][g], xv0);
        }
        float v0 = _mm512_reduce_add_ps(a0);
        if (first_pass) out[(size_t)t0 * rows + r] = v0;
        else out[(size_t)t0 * rows + r] += v0;
      }
    }
  }
}

// ------------------------------------------------ Exact FP32 AVX-512 Small-M Q4_0 MoE ---
// For small batch sizes (m = 1..6 in speculative verification rounds), CPU MoE is strictly DDR5
// bandwidth-bound. Reading each active expert's Q4_0 weights ONCE and accumulating in exact FP32
// avoids BF16 rounding drift (guaranteeing lossless greedy parity with single-token decode) while
// skipping BF16 weight-unpack staging and input gather copies.

void vx_cpu_deinterleave_f32(float * __restrict__ xe,
                             float * __restrict__ xo,
                             const float * __restrict__ src,
                             int cols) {
  const __m512i idx_ev = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
  const __m512i idx_od = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
  int groups = cols >> 5;
  for (int g = 0; g < groups; g++) {
    __m512 v0 = _mm512_loadu_ps(src + (size_t)g * 32);
    __m512 v1 = _mm512_loadu_ps(src + (size_t)g * 32 + 16);
    _mm512_storeu_ps(xe + (size_t)g * 16, _mm512_permutex2var_ps(v0, idx_ev, v1));
    _mm512_storeu_ps(xo + (size_t)g * 16, _mm512_permutex2var_ps(v0, idx_od, v1));
  }
}

static inline void q4_unpack_f32(const uint8_t *p, __m512 *wlo, __m512 *whi) {
  const __m128i m15 = _mm_set1_epi8(15);
  const __m128i m8 = _mm_set1_epi8(8);
  __m128i raw = _mm_loadu_si128((const __m128i *)p);
  __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, m15), m8);
  __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m15), m8);
  *wlo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo));
  *whi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi));
}

static void q4_fp32_matvec_m_slice(
    float * __restrict__ dst_buf,
    int accum_weighted,
    int dst_row_off,
    int dst_stride,
    const uint8_t * __restrict__ codes,
    const uint16_t * __restrict__ scales,
    const float * __restrict__ xe_ptrs[6],
    const float * __restrict__ xo_ptrs[6],
    const int * __restrict__ toks,
    const float * __restrict__ wts,
    int m, int rows, int total_cols, int col_g0, int n_groups) {
  const size_t row_bytes = (size_t)(total_cols >> 1);
  const size_t gr = (size_t)(total_cols >> 5);
  const size_t boff0 = (size_t)col_g0 * 16;

  int r = 0;
  if (m == 1) {
    const float *xe0 = xe_ptrs[0], *xo0 = xo_ptrs[0];
    float *d0 = (accum_weighted ? (dst_buf + (size_t)toks[0] * dst_stride) : dst_buf) + dst_row_off;
    float w0 = accum_weighted ? wts[0] : 1.0f;
    for (; r + 4 <= rows; r += 4) {
      const uint8_t *c0 = codes + (size_t)(r + 0) * row_bytes + boff0;
      const uint8_t *c1 = codes + (size_t)(r + 1) * row_bytes + boff0;
      const uint8_t *c2 = codes + (size_t)(r + 2) * row_bytes + boff0;
      const uint8_t *c3 = codes + (size_t)(r + 3) * row_bytes + boff0;
      const uint16_t *s0 = scales + (size_t)(r + 0) * gr + col_g0;
      const uint16_t *s1 = scales + (size_t)(r + 1) * gr + col_g0;
      const uint16_t *s2 = scales + (size_t)(r + 2) * gr + col_g0;
      const uint16_t *s3 = scales + (size_t)(r + 3) * gr + col_g0;
      __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
      __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
      for (int g = 0; g < n_groups; g++) {
        __m512 xe = _mm512_loadu_ps(xe0 + (size_t)g * 16);
        __m512 xo = _mm512_loadu_ps(xo0 + (size_t)g * 16);
        __m512 wl, wh;
        q4_unpack_f32(c0 + (size_t)g * 16, &wl, &wh);
        a0 = _mm512_fmadd_ps(_mm512_set1_ps(_cvtsh_ss(s0[g])), _mm512_fmadd_ps(wh, xo, _mm512_mul_ps(wl, xe)), a0);
        q4_unpack_f32(c1 + (size_t)g * 16, &wl, &wh);
        a1 = _mm512_fmadd_ps(_mm512_set1_ps(_cvtsh_ss(s1[g])), _mm512_fmadd_ps(wh, xo, _mm512_mul_ps(wl, xe)), a1);
        q4_unpack_f32(c2 + (size_t)g * 16, &wl, &wh);
        a2 = _mm512_fmadd_ps(_mm512_set1_ps(_cvtsh_ss(s2[g])), _mm512_fmadd_ps(wh, xo, _mm512_mul_ps(wl, xe)), a2);
        q4_unpack_f32(c3 + (size_t)g * 16, &wl, &wh);
        a3 = _mm512_fmadd_ps(_mm512_set1_ps(_cvtsh_ss(s3[g])), _mm512_fmadd_ps(wh, xo, _mm512_mul_ps(wl, xe)), a3);
      }
      float v0 = _mm512_reduce_add_ps(a0), v1 = _mm512_reduce_add_ps(a1);
      float v2 = _mm512_reduce_add_ps(a2), v3 = _mm512_reduce_add_ps(a3);
      if (accum_weighted) {
        d0[r + 0] += w0 * v0; d0[r + 1] += w0 * v1; d0[r + 2] += w0 * v2; d0[r + 3] += w0 * v3;
      } else {
        d0[r + 0] = v0; d0[r + 1] = v1; d0[r + 2] = v2; d0[r + 3] = v3;
      }
    }
  } else if (m == 2) {
    const float *xe0 = xe_ptrs[0], *xo0 = xo_ptrs[0];
    const float *xe1 = xe_ptrs[1], *xo1 = xo_ptrs[1];
    float *d0 = (accum_weighted ? (dst_buf + (size_t)toks[0] * dst_stride) : dst_buf) + dst_row_off;
    float *d1 = (accum_weighted ? (dst_buf + (size_t)toks[1] * dst_stride) : (dst_buf + (size_t)dst_stride)) + dst_row_off;
    float w0 = accum_weighted ? wts[0] : 1.0f;
    float w1 = accum_weighted ? wts[1] : 1.0f;
    for (; r + 4 <= rows; r += 4) {
      const uint8_t *c0 = codes + (size_t)(r + 0) * row_bytes + boff0;
      const uint8_t *c1 = codes + (size_t)(r + 1) * row_bytes + boff0;
      const uint8_t *c2 = codes + (size_t)(r + 2) * row_bytes + boff0;
      const uint8_t *c3 = codes + (size_t)(r + 3) * row_bytes + boff0;
      const uint16_t *s0 = scales + (size_t)(r + 0) * gr + col_g0;
      const uint16_t *s1 = scales + (size_t)(r + 1) * gr + col_g0;
      const uint16_t *s2 = scales + (size_t)(r + 2) * gr + col_g0;
      const uint16_t *s3 = scales + (size_t)(r + 3) * gr + col_g0;
      __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
      __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
      __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps();
      __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps();
      for (int g = 0; g < n_groups; g++) {
        __m512 e0 = _mm512_loadu_ps(xe0 + (size_t)g * 16), o0 = _mm512_loadu_ps(xo0 + (size_t)g * 16);
        __m512 e1 = _mm512_loadu_ps(xe1 + (size_t)g * 16), o1 = _mm512_loadu_ps(xo1 + (size_t)g * 16);
        __m512 wl, wh, sv;
        q4_unpack_f32(c0 + (size_t)g * 16, &wl, &wh); sv = _mm512_set1_ps(_cvtsh_ss(s0[g]));
        a00 = _mm512_fmadd_ps(sv, _mm512_fmadd_ps(wh, o0, _mm512_mul_ps(wl, e0)), a00);
        a01 = _mm512_fmadd_ps(sv, _mm512_fmadd_ps(wh, o1, _mm512_mul_ps(wl, e1)), a01);
        q4_unpack_f32(c1 + (size_t)g * 16, &wl, &wh); sv = _mm512_set1_ps(_cvtsh_ss(s1[g]));
        a10 = _mm512_fmadd_ps(sv, _mm512_fmadd_ps(wh, o0, _mm512_mul_ps(wl, e0)), a10);
        a11 = _mm512_fmadd_ps(sv, _mm512_fmadd_ps(wh, o1, _mm512_mul_ps(wl, e1)), a11);
        q4_unpack_f32(c2 + (size_t)g * 16, &wl, &wh); sv = _mm512_set1_ps(_cvtsh_ss(s2[g]));
        a20 = _mm512_fmadd_ps(sv, _mm512_fmadd_ps(wh, o0, _mm512_mul_ps(wl, e0)), a20);
        a21 = _mm512_fmadd_ps(sv, _mm512_fmadd_ps(wh, o1, _mm512_mul_ps(wl, e1)), a21);
        q4_unpack_f32(c3 + (size_t)g * 16, &wl, &wh); sv = _mm512_set1_ps(_cvtsh_ss(s3[g]));
        a30 = _mm512_fmadd_ps(sv, _mm512_fmadd_ps(wh, o0, _mm512_mul_ps(wl, e0)), a30);
        a31 = _mm512_fmadd_ps(sv, _mm512_fmadd_ps(wh, o1, _mm512_mul_ps(wl, e1)), a31);
      }
      float v00 = _mm512_reduce_add_ps(a00), v10 = _mm512_reduce_add_ps(a10), v20 = _mm512_reduce_add_ps(a20), v30 = _mm512_reduce_add_ps(a30);
      float v01 = _mm512_reduce_add_ps(a01), v11 = _mm512_reduce_add_ps(a11), v21 = _mm512_reduce_add_ps(a21), v31 = _mm512_reduce_add_ps(a31);
      if (accum_weighted) {
        d0[r + 0] += w0 * v00; d0[r + 1] += w0 * v10; d0[r + 2] += w0 * v20; d0[r + 3] += w0 * v30;
        d1[r + 0] += w1 * v01; d1[r + 1] += w1 * v11; d1[r + 2] += w1 * v21; d1[r + 3] += w1 * v31;
      } else {
        d0[r + 0] = v00; d0[r + 1] = v10; d0[r + 2] = v20; d0[r + 3] = v30;
        d1[r + 0] = v01; d1[r + 1] = v11; d1[r + 2] = v21; d1[r + 3] = v31;
      }
    }
  } else if (m == 3) {
    const float *xe0 = xe_ptrs[0], *xo0 = xo_ptrs[0];
    const float *xe1 = xe_ptrs[1], *xo1 = xo_ptrs[1];
    const float *xe2 = xe_ptrs[2], *xo2 = xo_ptrs[2];
    float *d0 = (accum_weighted ? (dst_buf + (size_t)toks[0] * dst_stride) : dst_buf) + dst_row_off;
    float *d1 = (accum_weighted ? (dst_buf + (size_t)toks[1] * dst_stride) : (dst_buf + (size_t)dst_stride)) + dst_row_off;
    float *d2 = (accum_weighted ? (dst_buf + (size_t)toks[2] * dst_stride) : (dst_buf + (size_t)2 * dst_stride)) + dst_row_off;
    float w0 = accum_weighted ? wts[0] : 1.0f;
    float w1 = accum_weighted ? wts[1] : 1.0f;
    float w2 = accum_weighted ? wts[2] : 1.0f;
    for (; r + 4 <= rows; r += 4) {
      const uint8_t *c0 = codes + (size_t)(r + 0) * row_bytes + boff0;
      const uint8_t *c1 = codes + (size_t)(r + 1) * row_bytes + boff0;
      const uint8_t *c2 = codes + (size_t)(r + 2) * row_bytes + boff0;
      const uint8_t *c3 = codes + (size_t)(r + 3) * row_bytes + boff0;
      const uint16_t *s0 = scales + (size_t)(r + 0) * gr + col_g0;
      const uint16_t *s1 = scales + (size_t)(r + 1) * gr + col_g0;
      const uint16_t *s2 = scales + (size_t)(r + 2) * gr + col_g0;
      const uint16_t *s3 = scales + (size_t)(r + 3) * gr + col_g0;
      __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps();
      __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps();
      __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps();
      __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps();
      for (int g = 0; g < n_groups; g++) {
        __m512 e0 = _mm512_loadu_ps(xe0 + (size_t)g * 16), o0 = _mm512_loadu_ps(xo0 + (size_t)g * 16);
        __m512 e1 = _mm512_loadu_ps(xe1 + (size_t)g * 16), o1 = _mm512_loadu_ps(xo1 + (size_t)g * 16);
        __m512 e2 = _mm512_loadu_ps(xe2 + (size_t)g * 16), o2 = _mm512_loadu_ps(xo2 + (size_t)g * 16);
        __m512 wl, wh, sv;
        q4_unpack_f32(c0 + (size_t)g * 16, &wl, &wh); sv = _mm512_set1_ps(_cvtsh_ss(s0[g]));
        wl = _mm512_mul_ps(wl, sv); wh = _mm512_mul_ps(wh, sv);
        a00 = _mm512_fmadd_ps(wh, o0, _mm512_fmadd_ps(wl, e0, a00));
        a01 = _mm512_fmadd_ps(wh, o1, _mm512_fmadd_ps(wl, e1, a01));
        a02 = _mm512_fmadd_ps(wh, o2, _mm512_fmadd_ps(wl, e2, a02));
        q4_unpack_f32(c1 + (size_t)g * 16, &wl, &wh); sv = _mm512_set1_ps(_cvtsh_ss(s1[g]));
        wl = _mm512_mul_ps(wl, sv); wh = _mm512_mul_ps(wh, sv);
        a10 = _mm512_fmadd_ps(wh, o0, _mm512_fmadd_ps(wl, e0, a10));
        a11 = _mm512_fmadd_ps(wh, o1, _mm512_fmadd_ps(wl, e1, a11));
        a12 = _mm512_fmadd_ps(wh, o2, _mm512_fmadd_ps(wl, e2, a12));
        q4_unpack_f32(c2 + (size_t)g * 16, &wl, &wh); sv = _mm512_set1_ps(_cvtsh_ss(s2[g]));
        wl = _mm512_mul_ps(wl, sv); wh = _mm512_mul_ps(wh, sv);
        a20 = _mm512_fmadd_ps(wh, o0, _mm512_fmadd_ps(wl, e0, a20));
        a21 = _mm512_fmadd_ps(wh, o1, _mm512_fmadd_ps(wl, e1, a21));
        a22 = _mm512_fmadd_ps(wh, o2, _mm512_fmadd_ps(wl, e2, a22));
        q4_unpack_f32(c3 + (size_t)g * 16, &wl, &wh); sv = _mm512_set1_ps(_cvtsh_ss(s3[g]));
        wl = _mm512_mul_ps(wl, sv); wh = _mm512_mul_ps(wh, sv);
        a30 = _mm512_fmadd_ps(wh, o0, _mm512_fmadd_ps(wl, e0, a30));
        a31 = _mm512_fmadd_ps(wh, o1, _mm512_fmadd_ps(wl, e1, a31));
        a32 = _mm512_fmadd_ps(wh, o2, _mm512_fmadd_ps(wl, e2, a32));
      }
      float v00 = _mm512_reduce_add_ps(a00), v10 = _mm512_reduce_add_ps(a10), v20 = _mm512_reduce_add_ps(a20), v30 = _mm512_reduce_add_ps(a30);
      float v01 = _mm512_reduce_add_ps(a01), v11 = _mm512_reduce_add_ps(a11), v21 = _mm512_reduce_add_ps(a21), v31 = _mm512_reduce_add_ps(a31);
      float v02 = _mm512_reduce_add_ps(a02), v12 = _mm512_reduce_add_ps(a12), v22 = _mm512_reduce_add_ps(a22), v32 = _mm512_reduce_add_ps(a32);
      if (accum_weighted) {
        d0[r + 0] += w0 * v00; d0[r + 1] += w0 * v10; d0[r + 2] += w0 * v20; d0[r + 3] += w0 * v30;
        d1[r + 0] += w1 * v01; d1[r + 1] += w1 * v11; d1[r + 2] += w1 * v21; d1[r + 3] += w1 * v31;
        d2[r + 0] += w2 * v02; d2[r + 1] += w2 * v12; d2[r + 2] += w2 * v22; d2[r + 3] += w2 * v32;
      } else {
        d0[r + 0] = v00; d0[r + 1] = v10; d0[r + 2] = v20; d0[r + 3] = v30;
        d1[r + 0] = v01; d1[r + 1] = v11; d1[r + 2] = v21; d1[r + 3] = v31;
        d2[r + 0] = v02; d2[r + 1] = v12; d2[r + 2] = v22; d2[r + 3] = v32;
      }
    }
  } else {
    // m = 4..6: 2 rows per pass fits cleanly in AVX-512 registers (12 accumulators + inputs).
    for (; r + 2 <= rows; r += 2) {
      const uint8_t *c0 = codes + (size_t)(r + 0) * row_bytes + boff0;
      const uint8_t *c1 = codes + (size_t)(r + 1) * row_bytes + boff0;
      const uint16_t *s0 = scales + (size_t)(r + 0) * gr + col_g0;
      const uint16_t *s1 = scales + (size_t)(r + 1) * gr + col_g0;
      __m512 a0[6], a1[6];
      for (int i = 0; i < m; i++) { a0[i] = _mm512_setzero_ps(); a1[i] = _mm512_setzero_ps(); }
      for (int g = 0; g < n_groups; g++) {
        __m512 wl0, wh0, wl1, wh1, sv0, sv1;
        q4_unpack_f32(c0 + (size_t)g * 16, &wl0, &wh0); sv0 = _mm512_set1_ps(_cvtsh_ss(s0[g]));
        wl0 = _mm512_mul_ps(wl0, sv0); wh0 = _mm512_mul_ps(wh0, sv0);
        q4_unpack_f32(c1 + (size_t)g * 16, &wl1, &wh1); sv1 = _mm512_set1_ps(_cvtsh_ss(s1[g]));
        wl1 = _mm512_mul_ps(wl1, sv1); wh1 = _mm512_mul_ps(wh1, sv1);
        for (int i = 0; i < m; i++) {
          __m512 e = _mm512_loadu_ps(xe_ptrs[i] + (size_t)g * 16);
          __m512 o = _mm512_loadu_ps(xo_ptrs[i] + (size_t)g * 16);
          a0[i] = _mm512_fmadd_ps(wh0, o, _mm512_fmadd_ps(wl0, e, a0[i]));
          a1[i] = _mm512_fmadd_ps(wh1, o, _mm512_fmadd_ps(wl1, e, a1[i]));
        }
      }
      for (int i = 0; i < m; i++) {
        float v0 = _mm512_reduce_add_ps(a0[i]), v1 = _mm512_reduce_add_ps(a1[i]);
        if (accum_weighted) {
          float *di = dst_buf + (size_t)toks[i] * dst_stride + dst_row_off;
          di[r + 0] += wts[i] * v0;
          di[r + 1] += wts[i] * v1;
        } else {
          float *di = dst_buf + (size_t)i * dst_stride + dst_row_off;
          di[r + 0] = v0;
          di[r + 1] = v1;
        }
      }
    }
  }
  for (; r < rows; r++) {
    const uint8_t *cp = codes + (size_t)r * row_bytes + boff0;
    const uint16_t *sp = scales + (size_t)r * gr + col_g0;
    __m512 acc[6];
    for (int i = 0; i < m; i++) acc[i] = _mm512_setzero_ps();
    for (int g = 0; g < n_groups; g++) {
      __m512 wl, wh, sv;
      q4_unpack_f32(cp + (size_t)g * 16, &wl, &wh); sv = _mm512_set1_ps(_cvtsh_ss(sp[g]));
      wl = _mm512_mul_ps(wl, sv); wh = _mm512_mul_ps(wh, sv);
      for (int i = 0; i < m; i++) {
        __m512 e = _mm512_loadu_ps(xe_ptrs[i] + (size_t)g * 16);
        __m512 o = _mm512_loadu_ps(xo_ptrs[i] + (size_t)g * 16);
        acc[i] = _mm512_fmadd_ps(wh, o, _mm512_fmadd_ps(wl, e, acc[i]));
      }
    }
    for (int i = 0; i < m; i++) {
      float v = _mm512_reduce_add_ps(acc[i]);
      if (accum_weighted) dst_buf[(size_t)toks[i] * dst_stride + dst_row_off + r] += wts[i] * v;
      else dst_buf[(size_t)i * dst_stride + dst_row_off + r] = v;
    }
  }
}

void vx_cpu_q4_fp32_eval_expert_slice(
    float * __restrict__ w_out,
    const uint8_t * __restrict__ gu_codes,
    const uint16_t * __restrict__ gu_scales,
    const uint8_t * __restrict__ dn_codes,
    const uint16_t * __restrict__ dn_scales,
    const float * __restrict__ xe_all,
    const float * __restrict__ xo_all,
    const int * __restrict__ toks,
    const float * __restrict__ wts,
    int m, int hidden, int inter, int i0, int islice,
    float * __restrict__ s_gu,
    float * __restrict__ s_me,
    float * __restrict__ s_mo) {
  const float *xe_p[6], *xo_p[6];
  size_t half_h = (size_t)(hidden >> 1);
  for (int i = 0; i < m; i++) {
    size_t t = (size_t)toks[i];
    xe_p[i] = xe_all + t * half_h;
    xo_p[i] = xo_all + t * half_h;
  }
  size_t gu_rb = (size_t)(hidden >> 1);
  size_t gu_gr = (size_t)(hidden >> 5);
  int h_groups = hidden >> 5;
  int s_stride = 2 * islice;
  // Gate rows [i0 .. i0 + islice) into s_gu[i * 2*islice + 0 .. islice)
  q4_fp32_matvec_m_slice(
      s_gu, 0, 0, s_stride,
      gu_codes + (size_t)i0 * gu_rb, gu_scales + (size_t)i0 * gu_gr,
      xe_p, xo_p, toks, wts, m, islice, hidden, 0, h_groups);
  // Up rows [inter + i0 .. inter + i0 + islice) into s_gu[i * 2*islice + islice .. 2*islice)
  q4_fp32_matvec_m_slice(
      s_gu, 0, islice, s_stride,
      gu_codes + (size_t)(inter + i0) * gu_rb, gu_scales + (size_t)(inter + i0) * gu_gr,
      xe_p, xo_p, toks, wts, m, islice, hidden, 0, h_groups);

  // Exact FP32 AVX-512 SwiGLU + deinterleave into s_me[i], s_mo[i].
  const __m512i idx_ev = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
  const __m512i idx_od = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 zero = _mm512_setzero_ps();
  int groups_s = islice >> 5;
  size_t half_s = (size_t)(islice >> 1);
  const float *me_p[6], *mo_p[6];
  for (int i = 0; i < m; i++) {
    const float *gp = s_gu + (size_t)i * s_stride;
    const float *up = gp + islice;
    float *me = s_me + (size_t)i * half_s;
    float *mo = s_mo + (size_t)i * half_s;
    me_p[i] = me;
    mo_p[i] = mo;
    for (int g = 0; g < groups_s; g++) {
      int off = g * 32;
      __m512 g0 = _mm512_loadu_ps(gp + off);
      __m512 u0 = _mm512_loadu_ps(up + off);
      __m512 v0 = _mm512_mul_ps(_mm512_div_ps(g0, _mm512_add_ps(one, fast_exp512(_mm512_sub_ps(zero, g0)))), u0);
      __m512 g1 = _mm512_loadu_ps(gp + off + 16);
      __m512 u1 = _mm512_loadu_ps(up + off + 16);
      __m512 v1 = _mm512_mul_ps(_mm512_div_ps(g1, _mm512_add_ps(one, fast_exp512(_mm512_sub_ps(zero, g1)))), u1);
      _mm512_storeu_ps(me + (size_t)g * 16, _mm512_permutex2var_ps(v0, idx_ev, v1));
      _mm512_storeu_ps(mo + (size_t)g * 16, _mm512_permutex2var_ps(v0, idx_od, v1));
    }
  }
  q4_fp32_matvec_m_slice(
      w_out, 1, 0, hidden,
      dn_codes, dn_scales,
      me_p, mo_p, toks, wts, m, hidden, inter, i0 >> 5, groups_s);
}

void vx_cpu_q4_fp32_eval_expert_small(
    float * __restrict__ w_out,
    const uint8_t * __restrict__ gu_codes,
    const uint16_t * __restrict__ gu_scales,
    const uint8_t * __restrict__ dn_codes,
    const uint16_t * __restrict__ dn_scales,
    const float * __restrict__ xe_all,
    const float * __restrict__ xo_all,
    const int * __restrict__ toks,
    const float * __restrict__ wts,
    int m, int hidden, int inter,
    float * __restrict__ s_gu,
    float * __restrict__ s_me,
    float * __restrict__ s_mo) {
  vx_cpu_q4_fp32_eval_expert_slice(
      w_out, gu_codes, gu_scales, dn_codes, dn_scales,
      xe_all, xo_all, toks, wts, m, hidden, inter, 0, inter, s_gu, s_me, s_mo);
}
