//===- tc_prefill.cu - Blackwell Tensor-Core Q4/BF16 GEMM for Qwen4 ---*- CUDA -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Fused Q4_0 x FP16 and BF16 x BF16 `mma.sync.aligned.m16n8k16` Tensor-Core GEMM kernels
// for Qwen4 batched prefill, requiring zero extra intermediate weight buffers in VRAM.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

__device__ __forceinline__ void mma_f16_m16n8k16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t unpack_pair_h2(uint32_t word, int shift, float sc, float n8) {
  float v0 = (float)((word >> shift) & 15u) * sc + n8;
  float v1 = (float)((word >> (shift + 4)) & 15u) * sc + n8;
  __half2 h2 = __floats2half2_rn(v0, v1);
  return *reinterpret_cast<uint32_t *>(&h2);
}

// ------------------------------------------------------------ 1. Dense Q4_0 (32 tokens/block) ---
// Computes y[t, r] = W_q4[r, :] . x[t, :] for t in [0, n), r in [0, rows).
// 4 warps = 128 threads, 64 rows x 32 tokens per block -> halves Q4 weight unpack traffic vs 16-tok.
__global__ void q4_mma_dense32_kernel(
    float * __restrict__ y,
    const uint32_t * __restrict__ w,
    const __half * __restrict__ scales,
    const float * __restrict__ x,
    int n, int rows, int cols, int x_stride, int y_stride) {
  int rb = blockIdx.x;
  int tb = blockIdx.y;
  int t_base = tb * 32;
  if (t_base >= n) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int r_in_warp = lane >> 2; // 0..7
  int k_pair = lane & 3;     // 0..3

  int row0 = rb * 64 + warp * 16 + r_in_warp;
  int row1 = row0 + 8;
  int words = cols >> 3;
  int groups = cols >> 5;
  bool v0 = (row0 < rows);
  bool v1 = (row1 < rows);

  __shared__ __half sx[32][36]; // 2.3 KB SMEM

  float c00 = 0.f, c01 = 0.f, c02 = 0.f, c03 = 0.f; // tokens 0..7
  float c10 = 0.f, c11 = 0.f, c12 = 0.f, c13 = 0.f; // tokens 8..15
  float c20 = 0.f, c21 = 0.f, c22 = 0.f, c23 = 0.f; // tokens 16..23
  float c30 = 0.f, c31 = 0.f, c32 = 0.f, c33 = 0.f; // tokens 24..31

  int tok_sub = tid >> 3;     // 0..15
  int col_q = (tid & 7) << 2; // 0..28
  int t_lo = t_base + tok_sub;
  int t_hi = t_base + tok_sub + 16;
  const float *x_lo = (t_lo < n) ? (x + (size_t)t_lo * x_stride) : nullptr;
  const float *x_hi = (t_hi < n) ? (x + (size_t)t_hi * x_stride) : nullptr;
  int shift = k_pair << 3;
  int k0 = k_pair * 2;

  for (int g = 0; g < groups; g++) {
    if (x_lo) {
      float4 fv = *reinterpret_cast<const float4 *>(x_lo + g * 32 + col_q);
      sx[tok_sub][col_q + 0] = __float2half_rn(fv.x);
      sx[tok_sub][col_q + 1] = __float2half_rn(fv.y);
      sx[tok_sub][col_q + 2] = __float2half_rn(fv.z);
      sx[tok_sub][col_q + 3] = __float2half_rn(fv.w);
    } else {
      sx[tok_sub][col_q + 0] = __float2half_rn(0.f);
      sx[tok_sub][col_q + 1] = __float2half_rn(0.f);
      sx[tok_sub][col_q + 2] = __float2half_rn(0.f);
      sx[tok_sub][col_q + 3] = __float2half_rn(0.f);
    }
    if (x_hi) {
      float4 fv = *reinterpret_cast<const float4 *>(x_hi + g * 32 + col_q);
      sx[tok_sub + 16][col_q + 0] = __float2half_rn(fv.x);
      sx[tok_sub + 16][col_q + 1] = __float2half_rn(fv.y);
      sx[tok_sub + 16][col_q + 2] = __float2half_rn(fv.z);
      sx[tok_sub + 16][col_q + 3] = __float2half_rn(fv.w);
    } else {
      sx[tok_sub + 16][col_q + 0] = __float2half_rn(0.f);
      sx[tok_sub + 16][col_q + 1] = __float2half_rn(0.f);
      sx[tok_sub + 16][col_q + 2] = __float2half_rn(0.f);
      sx[tok_sub + 16][col_q + 3] = __float2half_rn(0.f);
    }
    __syncthreads();

    uint32_t a0_lo = 0, a1_lo = 0, a2_lo = 0, a3_lo = 0;
    uint32_t a0_hi = 0, a1_hi = 0, a2_hi = 0, a3_hi = 0;
    if (v0) {
      float sc0 = __half2float(scales[(size_t)row0 * groups + g]);
      float n8 = -8.0f * sc0;
      uint4 wv0 = *reinterpret_cast<const uint4 *>(w + (size_t)row0 * words + g * 4);
      a0_lo = unpack_pair_h2(wv0.x, shift, sc0, n8);
      a2_lo = unpack_pair_h2(wv0.y, shift, sc0, n8);
      a0_hi = unpack_pair_h2(wv0.z, shift, sc0, n8);
      a2_hi = unpack_pair_h2(wv0.w, shift, sc0, n8);
    }
    if (v1) {
      float sc1 = __half2float(scales[(size_t)row1 * groups + g]);
      float n8 = -8.0f * sc1;
      uint4 wv1 = *reinterpret_cast<const uint4 *>(w + (size_t)row1 * words + g * 4);
      a1_lo = unpack_pair_h2(wv1.x, shift, sc1, n8);
      a3_lo = unpack_pair_h2(wv1.y, shift, sc1, n8);
      a1_hi = unpack_pair_h2(wv1.z, shift, sc1, n8);
      a3_hi = unpack_pair_h2(wv1.w, shift, sc1, n8);
    }

    #define DO_TILE8(BASE_T, C0, C1, C2, C3) do { \
      uint32_t b0l = *reinterpret_cast<const uint32_t *>(&sx[(BASE_T) + r_in_warp][k0]); \
      uint32_t b1l = *reinterpret_cast<const uint32_t *>(&sx[(BASE_T) + r_in_warp][k0 + 8]); \
      uint32_t b0h = *reinterpret_cast<const uint32_t *>(&sx[(BASE_T) + r_in_warp][k0 + 16]); \
      uint32_t b1h = *reinterpret_cast<const uint32_t *>(&sx[(BASE_T) + r_in_warp][k0 + 24]); \
      mma_f16_m16n8k16(C0, C1, C2, C3, a0_lo, a1_lo, a2_lo, a3_lo, b0l, b1l); \
      mma_f16_m16n8k16(C0, C1, C2, C3, a0_hi, a1_hi, a2_hi, a3_hi, b0h, b1h); \
    } while (0)
    DO_TILE8(0, c00, c01, c02, c03);
    DO_TILE8(8, c10, c11, c12, c13);
    DO_TILE8(16, c20, c21, c22, c23);
    DO_TILE8(24, c30, c31, c32, c33);
    #undef DO_TILE8
    __syncthreads();
  }

  int n0 = k_pair * 2;
  #define STORE_PAIR(OFF, R, VAL0, VAL1) do { \
    int tt0 = t_base + (OFF) + n0; \
    if (tt0 < n) y[(size_t)tt0 * y_stride + (R)] = (VAL0); \
    if (tt0 + 1 < n) y[(size_t)(tt0 + 1) * y_stride + (R)] = (VAL1); \
  } while (0)
  if (v0) {
    STORE_PAIR(0, row0, c00, c01);
    STORE_PAIR(8, row0, c10, c11);
    STORE_PAIR(16, row0, c20, c21);
    STORE_PAIR(24, row0, c30, c31);
  }
  if (v1) {
    STORE_PAIR(0, row1, c02, c03);
    STORE_PAIR(8, row1, c12, c13);
    STORE_PAIR(16, row1, c22, c23);
    STORE_PAIR(24, row1, c32, c33);
  }
  #undef STORE_PAIR
}

// ------------------------------------------------------------ 2. Indexed Q4_0 MoE (16 tok/block) ---
// Used for expert-sorted gate_up (accum_mode=0) and fused down+atomicAdd (accum_mode=1).
template <int ACCUM_MODE>
__global__ void q4_mma_moe16_kernel(
    float * __restrict__ y,
    const uint32_t * __restrict__ w,
    const __half * __restrict__ scales,
    const float * __restrict__ x,
    const int * __restrict__ list,
    const int * __restrict__ bases,
    const int * __restrict__ out_toks,
    const float * __restrict__ out_wts,
    int stride, int rows, int cols, int x_stride, int y_stride) {
  int rb = blockIdx.x;
  int tb = blockIdx.y;
  int base = bases[tb];
  if (base < 0) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int r_in_warp = lane >> 2;
  int k_pair = lane & 3;

  int row0 = rb * 64 + warp * 16 + r_in_warp;
  int row1 = row0 + 8;
  int words = cols >> 3;
  int groups = cols >> 5;
  bool v0 = (row0 < rows);
  bool v1 = (row1 < rows);
  int g_row0 = base * stride + row0;
  int g_row1 = base * stride + row1;

  __shared__ __half sx[16][36];
  __shared__ int tok_ids[16];
  __shared__ int dst_ids[16];
  __shared__ float dst_wts[16];
  if (tid < 16) {
    tok_ids[tid] = list[tb * 16 + tid];
    if (ACCUM_MODE) {
      dst_ids[tid] = out_toks[tb * 16 + tid];
      dst_wts[tid] = out_wts[tb * 16 + tid];
    }
  }
  __syncthreads();

  float c00 = 0.f, c01 = 0.f, c02 = 0.f, c03 = 0.f;
  float c10 = 0.f, c11 = 0.f, c12 = 0.f, c13 = 0.f;

  int tok_t = tid >> 3;
  int col_q = (tid & 7) << 2;
  int my_tok = tok_ids[tok_t];
  const float *x_src = (my_tok >= 0) ? (x + (size_t)my_tok * x_stride) : nullptr;
  int shift = k_pair << 3;
  int k0 = k_pair * 2;

  for (int g = 0; g < groups; g++) {
    if (x_src) {
      float4 fv = *reinterpret_cast<const float4 *>(x_src + g * 32 + col_q);
      sx[tok_t][col_q + 0] = __float2half_rn(fv.x);
      sx[tok_t][col_q + 1] = __float2half_rn(fv.y);
      sx[tok_t][col_q + 2] = __float2half_rn(fv.z);
      sx[tok_t][col_q + 3] = __float2half_rn(fv.w);
    } else {
      sx[tok_t][col_q + 0] = __float2half_rn(0.f);
      sx[tok_t][col_q + 1] = __float2half_rn(0.f);
      sx[tok_t][col_q + 2] = __float2half_rn(0.f);
      sx[tok_t][col_q + 3] = __float2half_rn(0.f);
    }
    __syncthreads();

    uint32_t a0_lo = 0, a1_lo = 0, a2_lo = 0, a3_lo = 0;
    uint32_t a0_hi = 0, a1_hi = 0, a2_hi = 0, a3_hi = 0;
    if (v0) {
      float sc0 = __half2float(scales[(size_t)g_row0 * groups + g]);
      float n8 = -8.0f * sc0;
      uint4 wv0 = *reinterpret_cast<const uint4 *>(w + (size_t)g_row0 * words + g * 4);
      a0_lo = unpack_pair_h2(wv0.x, shift, sc0, n8);
      a2_lo = unpack_pair_h2(wv0.y, shift, sc0, n8);
      a0_hi = unpack_pair_h2(wv0.z, shift, sc0, n8);
      a2_hi = unpack_pair_h2(wv0.w, shift, sc0, n8);
    }
    if (v1) {
      float sc1 = __half2float(scales[(size_t)g_row1 * groups + g]);
      float n8 = -8.0f * sc1;
      uint4 wv1 = *reinterpret_cast<const uint4 *>(w + (size_t)g_row1 * words + g * 4);
      a1_lo = unpack_pair_h2(wv1.x, shift, sc1, n8);
      a3_lo = unpack_pair_h2(wv1.y, shift, sc1, n8);
      a1_hi = unpack_pair_h2(wv1.z, shift, sc1, n8);
      a3_hi = unpack_pair_h2(wv1.w, shift, sc1, n8);
    }

    uint32_t b0l = *reinterpret_cast<const uint32_t *>(&sx[r_in_warp][k0]);
    uint32_t b1l = *reinterpret_cast<const uint32_t *>(&sx[r_in_warp][k0 + 8]);
    uint32_t b0h = *reinterpret_cast<const uint32_t *>(&sx[r_in_warp][k0 + 16]);
    uint32_t b1h = *reinterpret_cast<const uint32_t *>(&sx[r_in_warp][k0 + 24]);
    mma_f16_m16n8k16(c00, c01, c02, c03, a0_lo, a1_lo, a2_lo, a3_lo, b0l, b1l);
    mma_f16_m16n8k16(c00, c01, c02, c03, a0_hi, a1_hi, a2_hi, a3_hi, b0h, b1h);

    uint32_t b2l = *reinterpret_cast<const uint32_t *>(&sx[r_in_warp + 8][k0]);
    uint32_t b3l = *reinterpret_cast<const uint32_t *>(&sx[r_in_warp + 8][k0 + 8]);
    uint32_t b2h = *reinterpret_cast<const uint32_t *>(&sx[r_in_warp + 8][k0 + 16]);
    uint32_t b3h = *reinterpret_cast<const uint32_t *>(&sx[r_in_warp + 8][k0 + 24]);
    mma_f16_m16n8k16(c10, c11, c12, c13, a0_lo, a1_lo, a2_lo, a3_lo, b2l, b3l);
    mma_f16_m16n8k16(c10, c11, c12, c13, a0_hi, a1_hi, a2_hi, a3_hi, b2h, b3h);
    __syncthreads();
  }

  int n0 = k_pair * 2;
  if (!ACCUM_MODE) {
    int out_base = tb * 16;
    if (v0) {
      y[(size_t)(out_base + n0 + 0) * y_stride + row0] = c00;
      y[(size_t)(out_base + n0 + 1) * y_stride + row0] = c01;
      y[(size_t)(out_base + 8 + n0 + 0) * y_stride + row0] = c10;
      y[(size_t)(out_base + 8 + n0 + 1) * y_stride + row0] = c11;
    }
    if (v1) {
      y[(size_t)(out_base + n0 + 0) * y_stride + row1] = c02;
      y[(size_t)(out_base + n0 + 1) * y_stride + row1] = c03;
      y[(size_t)(out_base + 8 + n0 + 0) * y_stride + row1] = c12;
      y[(size_t)(out_base + 8 + n0 + 1) * y_stride + row1] = c13;
    }
  } else {
    int t0 = dst_ids[n0 + 0], t1 = dst_ids[n0 + 1];
    int t2 = dst_ids[8 + n0 + 0], t3 = dst_ids[8 + n0 + 1];
    float w0 = dst_wts[n0 + 0], w1 = dst_wts[n0 + 1];
    float w2 = dst_wts[8 + n0 + 0], w3 = dst_wts[8 + n0 + 1];
    if (v0) {
      if (t0 >= 0) atomicAdd(&y[(size_t)t0 * y_stride + row0], w0 * c00);
      if (t1 >= 0) atomicAdd(&y[(size_t)t1 * y_stride + row0], w1 * c01);
      if (t2 >= 0) atomicAdd(&y[(size_t)t2 * y_stride + row0], w2 * c10);
      if (t3 >= 0) atomicAdd(&y[(size_t)t3 * y_stride + row0], w3 * c11);
    }
    if (v1) {
      if (t0 >= 0) atomicAdd(&y[(size_t)t0 * y_stride + row1], w0 * c02);
      if (t1 >= 0) atomicAdd(&y[(size_t)t1 * y_stride + row1], w1 * c03);
      if (t2 >= 0) atomicAdd(&y[(size_t)t2 * y_stride + row1], w2 * c12);
      if (t3 >= 0) atomicAdd(&y[(size_t)t3 * y_stride + row1], w3 * c13);
    }
  }
}

// ------------------------------------------------------------ 3. Dense BF16 (hc_inject / router) ---
// Fast warp-cooperative BF16 x FP32 GEMM for small-row dense matrices like hc_inject (4 x 8192)
// and Tensor-Core mma_bf16_m16n8k16 for larger dense BF16 matrices like router (257 x 2048).
__global__ void bf16_small_rows_kernel(
    float * __restrict__ y,
    const __nv_bfloat16 * __restrict__ w,
    const float * __restrict__ x,
    int n, int rows, int cols, int x_stride, int y_stride) {
  int t = blockIdx.x;
  int r = blockIdx.y;
  if (t >= n || r >= rows) return;
  int tid = threadIdx.x;
  const __nv_bfloat16 *wr = w + (size_t)r * cols;
  const float *xt = x + (size_t)t * x_stride;
  float acc = 0.f;
  for (int c = tid * 4; c < cols; c += 256 * 4) {
    float4 xv = *reinterpret_cast<const float4 *>(xt + c);
    uint2 wv = *reinterpret_cast<const uint2 *>(wr + c);
    __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162 *>(&wv.x);
    __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162 *>(&wv.y);
    float2 f0 = __bfloat1622float2(b0);
    float2 f1 = __bfloat1622float2(b1);
    acc += f0.x * xv.x + f0.y * xv.y + f1.x * xv.z + f1.y * xv.w;
  }
  __shared__ float smem[256];
  smem[tid] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) smem[tid] += smem[tid + s];
    __syncthreads();
  }
  if (tid == 0) y[(size_t)t * y_stride + r] = smem[0];
}

__global__ void bf16_mma_dense32_kernel(
    float * __restrict__ y,
    const __nv_bfloat16 * __restrict__ w,
    const float * __restrict__ x,
    int n, int rows, int cols, int x_stride, int y_stride) {
  int rb = blockIdx.x;
  int tb = blockIdx.y;
  int t_base = tb * 32;
  if (t_base >= n) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int r_in_warp = lane >> 2;
  int k_pair = lane & 3;

  int row0 = rb * 64 + warp * 16 + r_in_warp;
  int row1 = row0 + 8;
  bool v0 = (row0 < rows);
  bool v1 = (row1 < rows);

  __shared__ __nv_bfloat16 sx[32][36];

  float c00 = 0.f, c01 = 0.f, c02 = 0.f, c03 = 0.f;
  float c10 = 0.f, c11 = 0.f, c12 = 0.f, c13 = 0.f;
  float c20 = 0.f, c21 = 0.f, c22 = 0.f, c23 = 0.f;
  float c30 = 0.f, c31 = 0.f, c32 = 0.f, c33 = 0.f;

  int tok_sub = tid >> 3;
  int col_q = (tid & 7) << 2;
  int t_lo = t_base + tok_sub;
  int t_hi = t_base + tok_sub + 16;
  const float *x_lo = (t_lo < n) ? (x + (size_t)t_lo * x_stride) : nullptr;
  const float *x_hi = (t_hi < n) ? (x + (size_t)t_hi * x_stride) : nullptr;
  int k0 = k_pair * 2;
  int groups = cols >> 5;

  for (int g = 0; g < groups; g++) {
    if (x_lo) {
      float4 fv = *reinterpret_cast<const float4 *>(x_lo + g * 32 + col_q);
      sx[tok_sub][col_q + 0] = __float2bfloat16_rn(fv.x);
      sx[tok_sub][col_q + 1] = __float2bfloat16_rn(fv.y);
      sx[tok_sub][col_q + 2] = __float2bfloat16_rn(fv.z);
      sx[tok_sub][col_q + 3] = __float2bfloat16_rn(fv.w);
    } else {
      sx[tok_sub][col_q + 0] = __float2bfloat16_rn(0.f);
      sx[tok_sub][col_q + 1] = __float2bfloat16_rn(0.f);
      sx[tok_sub][col_q + 2] = __float2bfloat16_rn(0.f);
      sx[tok_sub][col_q + 3] = __float2bfloat16_rn(0.f);
    }
    if (x_hi) {
      float4 fv = *reinterpret_cast<const float4 *>(x_hi + g * 32 + col_q);
      sx[tok_sub + 16][col_q + 0] = __float2bfloat16_rn(fv.x);
      sx[tok_sub + 16][col_q + 1] = __float2bfloat16_rn(fv.y);
      sx[tok_sub + 16][col_q + 2] = __float2bfloat16_rn(fv.z);
      sx[tok_sub + 16][col_q + 3] = __float2bfloat16_rn(fv.w);
    } else {
      sx[tok_sub + 16][col_q + 0] = __float2bfloat16_rn(0.f);
      sx[tok_sub + 16][col_q + 1] = __float2bfloat16_rn(0.f);
      sx[tok_sub + 16][col_q + 2] = __float2bfloat16_rn(0.f);
      sx[tok_sub + 16][col_q + 3] = __float2bfloat16_rn(0.f);
    }
    __syncthreads();

    uint32_t a0_lo = 0, a1_lo = 0, a2_lo = 0, a3_lo = 0;
    uint32_t a0_hi = 0, a1_hi = 0, a2_hi = 0, a3_hi = 0;
    if (v0) {
      const __nv_bfloat16 *wr0 = w + (size_t)row0 * cols + g * 32;
      a0_lo = *reinterpret_cast<const uint32_t *>(wr0 + k0);
      a2_lo = *reinterpret_cast<const uint32_t *>(wr0 + k0 + 8);
      a0_hi = *reinterpret_cast<const uint32_t *>(wr0 + k0 + 16);
      a2_hi = *reinterpret_cast<const uint32_t *>(wr0 + k0 + 24);
    }
    if (v1) {
      const __nv_bfloat16 *wr1 = w + (size_t)row1 * cols + g * 32;
      a1_lo = *reinterpret_cast<const uint32_t *>(wr1 + k0);
      a3_lo = *reinterpret_cast<const uint32_t *>(wr1 + k0 + 8);
      a1_hi = *reinterpret_cast<const uint32_t *>(wr1 + k0 + 16);
      a3_hi = *reinterpret_cast<const uint32_t *>(wr1 + k0 + 24);
    }

    #define DO_BTILE8(BASE_T, C0, C1, C2, C3) do { \
      uint32_t b0l = *reinterpret_cast<const uint32_t *>(&sx[(BASE_T) + r_in_warp][k0]); \
      uint32_t b1l = *reinterpret_cast<const uint32_t *>(&sx[(BASE_T) + r_in_warp][k0 + 8]); \
      uint32_t b0h = *reinterpret_cast<const uint32_t *>(&sx[(BASE_T) + r_in_warp][k0 + 16]); \
      uint32_t b1h = *reinterpret_cast<const uint32_t *>(&sx[(BASE_T) + r_in_warp][k0 + 24]); \
      mma_bf16_m16n8k16(C0, C1, C2, C3, a0_lo, a1_lo, a2_lo, a3_lo, b0l, b1l); \
      mma_bf16_m16n8k16(C0, C1, C2, C3, a0_hi, a1_hi, a2_hi, a3_hi, b0h, b1h); \
    } while (0)
    DO_BTILE8(0, c00, c01, c02, c03);
    DO_BTILE8(8, c10, c11, c12, c13);
    DO_BTILE8(16, c20, c21, c22, c23);
    DO_BTILE8(24, c30, c31, c32, c33);
    #undef DO_BTILE8
    __syncthreads();
  }

  int n0 = k_pair * 2;
  #define STORE_BPAIR(OFF, R, VAL0, VAL1) do { \
    int tt0 = t_base + (OFF) + n0; \
    if (tt0 < n) y[(size_t)tt0 * y_stride + (R)] = (VAL0); \
    if (tt0 + 1 < n) y[(size_t)(tt0 + 1) * y_stride + (R)] = (VAL1); \
  } while (0)
  if (v0) {
    STORE_BPAIR(0, row0, c00, c01);
    STORE_BPAIR(8, row0, c10, c11);
    STORE_BPAIR(16, row0, c20, c21);
    STORE_BPAIR(24, row0, c30, c31);
  }
  if (v1) {
    STORE_BPAIR(0, row1, c02, c03);
    STORE_BPAIR(8, row1, c12, c13);
    STORE_BPAIR(16, row1, c22, c23);
    STORE_BPAIR(24, row1, c32, c33);
  }
  #undef STORE_BPAIR
}

// ------------------------------------------------------------ 4. Double-Buffered MoE Streamer ---
__global__ void silu_mul_live_kernel(
    float *h,
    const float *gu,
    const int * __restrict__ ident,
    int positions, int inter, int gu_stride, int h_stride) {
  int pos = blockIdx.x;
  if (pos >= positions) return;
  if (ident[pos] < 0) return;
  const float *g = gu + (size_t)pos * gu_stride;
  const float *u = g + inter;
  float *dst = h + (size_t)pos * h_stride;
  for (int i = threadIdx.x; i < inter; i += blockDim.x) {
    float gv = g[i];
    dst[i] = (gv / (1.0f + __expf(-gv))) * u[i];
  }
}

namespace {

inline size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }

struct MoeStreamRing {
  bool inited = false;
  int num_slots = 2;
  int batch_e = 4;
  cudaStream_t h2d_stream = nullptr;
  cudaEvent_t h2d_done[2] = {nullptr, nullptr};
  cudaEvent_t comp_done[2] = {nullptr, nullptr};
  bool used[2] = {false, false};
  uint8_t *h_pin[2] = {nullptr, nullptr};
  uint8_t *d_buf[2] = {nullptr, nullptr};
  size_t cap_bytes = 0;

  void release_buffers() {
    for (int i = 0; i < 2; i++) {
      if (used[i]) {
        cudaEventSynchronize(h2d_done[i]);
        cudaEventSynchronize(comp_done[i]);
        used[i] = false;
      }
      if (h_pin[i]) { cudaFreeHost(h_pin[i]); h_pin[i] = nullptr; }
      if (d_buf[i]) { cudaFree(d_buf[i]); d_buf[i] = nullptr; }
    }
    cap_bytes = 0;
  }

  void ensure(size_t per_exp_bytes, size_t max_idx_bytes) {
    if (!inited) {
      cudaStreamCreateWithFlags(&h2d_stream, cudaStreamNonBlocking);
      for (int i = 0; i < 2; i++) {
        cudaEventCreateWithFlags(&h2d_done[i], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&comp_done[i], cudaEventDisableTiming);
      }
      size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        if (free_b < 12ULL * 1024 * 1024) {
          batch_e = 1;
          num_slots = 1;
        } else if (free_b < 28ULL * 1024 * 1024) {
          batch_e = 2;
          num_slots = 2;
        } else {
          batch_e = 4;
          num_slots = 2;
        }
      }
      inited = true;
    }
    size_t need = align256((size_t)batch_e * per_exp_bytes + max_idx_bytes + 4096u);
    if (need <= cap_bytes) return;
    release_buffers();
    // Try configured (batch_e, num_slots), degrading gracefully under tight VRAM.
    int tries_b[3] = {batch_e, 2, 1};
    int tries_s[3] = {num_slots, 2, 1};
    for (int t = 0; t < 3; t++) {
      int be = tries_b[t];
      int ns = tries_s[t];
      size_t alloc = align256((size_t)be * per_exp_bytes + max_idx_bytes + 4096u);
      bool ok = true;
      for (int i = 0; i < ns; i++) {
        if (cudaMalloc(&d_buf[i], alloc) != cudaSuccess) { ok = false; break; }
        if (cudaHostAlloc(&h_pin[i], alloc, cudaHostAllocDefault) != cudaSuccess) { ok = false; break; }
      }
      if (ok) {
        batch_e = be;
        num_slots = ns;
        cap_bytes = alloc;
        return;
      }
      release_buffers();
    }
  }
};

MoeStreamRing g_moe_ring;

} // namespace

// ------------------------------------------------------------ 5. Q4_0 KV Cache Attention ---
// Symmetric per-32-element Q4_0 KV cache for head_dim = 256 (8 groups of 32 per head = 144 bytes/head,
// 3.56x smaller than f16 -> 262K context across Qwen4's 10 full-attention layers fits in ~1.41 GiB VRAM).
// Layout: codes [rows, kv_heads, 32] uint32 (lane l owns elements 8*l..8*l+7),
//         scales [rows, kv_heads, 8] __half (group g = l >> 2).

__device__ __forceinline__ void q4kv_warp_quantize_store(
    float val, uint32_t *codes_row, __half *scales_row, int g, int lane) {
  float best_v = val;
  float best_a = fabsf(val);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
    float oa = __shfl_xor_sync(0xffffffffu, best_a, off);
    if (oa > best_a || (oa == best_a && ov > best_v)) { best_a = oa; best_v = ov; }
  }
  float d = __shfl_sync(0xffffffffu, best_v, 0) * -0.125f;
  float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
  int q = (int)rintf(val * id) + 8;
  if (q < 0) q = 0;
  if (q > 15) q = 15;
  uint32_t nib = ((uint32_t)q) << ((lane & 7) * 4);
  nib |= __shfl_xor_sync(0xffffffffu, nib, 1);
  nib |= __shfl_xor_sync(0xffffffffu, nib, 2);
  nib |= __shfl_xor_sync(0xffffffffu, nib, 4);
  if ((lane & 7) == 0) codes_row[g * 4 + (lane >> 3)] = nib;
  if (lane == 0) scales_row[g] = __float2half_rn(d);
}

__global__ void q4kv_norm_rope_store_kernel(
    float * __restrict__ q_out,
    uint32_t * __restrict__ k_codes,
    __half * __restrict__ k_scales,
    uint32_t * __restrict__ v_codes,
    __half * __restrict__ v_scales,
    const float * __restrict__ qkvg,
    const float * __restrict__ q_norm,
    const float * __restrict__ k_norm,
    const float * __restrict__ cos_tab,
    const float * __restrict__ sin_tab,
    const int * __restrict__ pos_buf,
    int start, int q_heads, int kv_heads, int rot,
    int cos_stride, int qkvg_stride, float eps) {
  int h = blockIdx.x;
  int t = blockIdx.y;
  int i = threadIdx.x; // 0..255
  int pos = pos_buf ? pos_buf[0] : (start + t);
  const float *row_qkvg = qkvg + (size_t)t * qkvg_stride;

  __shared__ float sx[256];
  __shared__ float sm[256];
  float a = row_qkvg[h * 256 + i];
  sx[i] = a;
  sm[i] = a * a;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (i < s) sm[i] += sm[i + s];
    __syncthreads();
  }
  float inv = rsqrtf(sm[0] * (1.0f / 256.0f) + eps);
  const float *nw = (h < q_heads) ? q_norm : k_norm;
  float an = a * inv * nw[i];
  float r = an;
  int half = rot >> 1;
  if (i < rot) {
    int j = (i < half) ? i : (i - half);
    float sign = (i < half) ? -1.0f : 1.0f;
    int partner = (i < half) ? (i + half) : (i - half);
    float bn = sx[partner] * inv * nw[partner];
    float c = cos_tab[(size_t)pos * cos_stride + j];
    float sn = sin_tab[(size_t)pos * cos_stride + j];
    r = an * c + sign * bn * sn;
  }

  if (h < q_heads) {
    q_out[((size_t)t * q_heads + h) * 256 + i] = r;
  } else {
    int kv_h = h - q_heads;
    int g = i >> 5;
    int lane = i & 31;
    size_t head_idx = (size_t)pos * kv_heads + kv_h;
    q4kv_warp_quantize_store(r, k_codes + head_idx * 32, k_scales + head_idx * 8, g, lane);
    float vv = row_qkvg[(kv_heads + h) * 256 + i];
    q4kv_warp_quantize_store(vv, v_codes + head_idx * 32, v_scales + head_idx * 8, g, lane);
  }
}

__device__ __forceinline__ float warp_sum32(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float warp_max32(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}

__device__ __forceinline__ float q4kv_dot8(
    uint32_t w, float sc,
    float q0, float q1, float q2, float q3,
    float q4, float q5, float q6, float q7) {
  float s = ((float)((w >>  0) & 15u) - 8.0f) * q0
          + ((float)((w >>  4) & 15u) - 8.0f) * q1
          + ((float)((w >>  8) & 15u) - 8.0f) * q2
          + ((float)((w >> 12) & 15u) - 8.0f) * q3
          + ((float)((w >> 16) & 15u) - 8.0f) * q4
          + ((float)((w >> 20) & 15u) - 8.0f) * q5
          + ((float)((w >> 24) & 15u) - 8.0f) * q6
          + ((float)((w >> 28) & 15u) - 8.0f) * q7;
  return s * sc;
}

__global__ void q4kv_decode_parts_kernel(
    float * __restrict__ part,
    const float * __restrict__ q,
    const uint32_t * __restrict__ k_codes,
    const __half * __restrict__ k_scales,
    const uint32_t * __restrict__ v_codes,
    const __half * __restrict__ v_scales,
    const int * __restrict__ pos_buf,
    const int * __restrict__ indices,
    int pos_or_nsel, int kv_heads, int group, int nwg, float scale) {
  int h = blockIdx.x;
  int w = blockIdx.y;
  int l = threadIdx.x; // 0..31
  int kv_h = h / group;
  int sc_g = l >> 2;
  int d = l * 8;

  const float *qh = q + (size_t)h * 256 + d;
  float q0 = qh[0] * scale, q1 = qh[1] * scale, q2 = qh[2] * scale, q3 = qh[3] * scale;
  float q4 = qh[4] * scale, q5 = qh[5] * scale, q6 = qh[6] * scale, q7 = qh[7] * scale;

  int last = indices ? (pos_or_nsel - 1) : (pos_buf ? pos_buf[0] : pos_or_nsel);
  int chunks = (last + 32) / 32;

  float big = -3.0e38f;
  float total = 0.0f;
  float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f, o4 = 0.f, o5 = 0.f, o6 = 0.f, o7 = 0.f;

  for (int c = w; c < chunks; c += nwg) {
    int r0 = c * 32;
    float mine = -3.0e38f;
    for (int r = 0; r < 32; r++) {
      int idx_i = r0 + r;
      int kept = (idx_i <= last) ? idx_i : last;
      int kv_row = indices ? indices[kept] : kept;
      size_t hi = (size_t)kv_row * kv_heads + kv_h;
      uint32_t kw = k_codes[hi * 32 + l];
      float ksc = __half2float(k_scales[hi * 8 + sc_g]);
      float score = warp_sum32(q4kv_dot8(kw, ksc, q0, q1, q2, q3, q4, q5, q6, q7));
      if (idx_i > last) score = -3.0e38f;
      if (r == l) mine = score;
    }
    float top = fmaxf(big, warp_max32(mine));
    float shrink = __expf(big - top);
    float p = __expf(mine - top);
    total = total * shrink + warp_sum32(p);
    o0 *= shrink; o1 *= shrink; o2 *= shrink; o3 *= shrink;
    o4 *= shrink; o5 *= shrink; o6 *= shrink; o7 *= shrink;
    for (int r = 0; r < 32; r++) {
      int idx_i = r0 + r;
      int kept = (idx_i <= last) ? idx_i : last;
      int kv_row = indices ? indices[kept] : kept;
      float pr = __shfl_sync(0xffffffffu, p, r);
      size_t hi = (size_t)kv_row * kv_heads + kv_h;
      uint32_t vw = v_codes[hi * 32 + l];
      float s = pr * __half2float(v_scales[hi * 8 + sc_g]);
      o0 += ((float)((vw >>  0) & 15u) - 8.0f) * s;
      o1 += ((float)((vw >>  4) & 15u) - 8.0f) * s;
      o2 += ((float)((vw >>  8) & 15u) - 8.0f) * s;
      o3 += ((float)((vw >> 12) & 15u) - 8.0f) * s;
      o4 += ((float)((vw >> 16) & 15u) - 8.0f) * s;
      o5 += ((float)((vw >> 20) & 15u) - 8.0f) * s;
      o6 += ((float)((vw >> 24) & 15u) - 8.0f) * s;
      o7 += ((float)((vw >> 28) & 15u) - 8.0f) * s;
    }
    big = top;
  }

  float *dst = part + ((size_t)h * 64 + w) * 260;
  dst[d + 0] = o0; dst[d + 1] = o1; dst[d + 2] = o2; dst[d + 3] = o3;
  dst[d + 4] = o4; dst[d + 5] = o5; dst[d + 6] = o6; dst[d + 7] = o7;
  if (l == 0) dst[256] = big;
  if (l == 1) dst[257] = total;
}

__global__ void q4kv_decode_merge_kernel(
    float * __restrict__ y,
    const float * __restrict__ part,
    const float * __restrict__ qkvg,
    int nwg, int gate_at) {
  int h = blockIdx.x;
  int d = threadIdx.x; // 0..255
  const float *ph = part + (size_t)h * 64 * 260;
  float top = -3.0e38f;
  for (int w = 0; w < nwg; w++) {
    float bw = ph[w * 260 + 256];
    if (bw > top) top = bw;
  }
  float total = 0.0f;
  float acc = 0.0f;
  for (int w = 0; w < nwg; w++) {
    float tw = ph[w * 260 + 257];
    if (tw > 0.0f) {
      float scale_w = __expf(ph[w * 260 + 256] - top);
      total += tw * scale_w;
      acc += ph[w * 260 + d] * scale_w;
    }
  }
  float g = qkvg[gate_at + h * 256 + d];
  y[h * 256 + d] = (acc / total) / (1.0f + __expf(-g));
}

// ------------------------------------------------------------ 6. Batched QSA Sparse Prefill ---
// Replaces per-token sparse prefill loops (thousands of serial launches) with two batched kernels:
//   (1) qsa_batch_select_kernel: 1 block (256 threads) per sparse token scores all complete groups
//       [0..cg) using SMEM-cached idx_q, maintains exact top-K via thresholded Batcher bitonic
//       merge in SMEM (zero score-matrix VRAM even at 262K), and expands selected token indices.
//   (2) q4kv_prefill_attn_gqa_kernel<SPARSE> & f16kv_sparse_prefill_attn_gqa_kernel:
//       GQA-shared FlashAttention where all `group` Q heads sharing a KV head cooperatively stage
//       32 K/V tokens once into SMEM (8x lower KV traffic on Qwen4's 16:2 GQA).

__device__ __forceinline__ bool qsa_better(float av, int ai, float bv, int bi) {
  return (av > bv) || (av == bv && ai < bi);
}

__device__ __forceinline__ void qsa_merge_top512(
    float *top_v, int *top_i, float *cand_v, int *cand_i, int cand_n, int tid) {
  for (int idx = tid; idx < 512; idx += 256) {
    if (idx >= cand_n) {
      cand_v[idx] = -3.0e38f;
      cand_i[idx] = 0x7fffffff;
    }
  }
  __syncthreads();

  // Bitonic sort cand[0..511] ASCENDING (worst at 0, best at 511).
  for (int k = 2; k <= 512; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      int p0 = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
      int p1 = p0 | j;
      bool p0_better = qsa_better(cand_v[p0], cand_i[p0], cand_v[p1], cand_i[p1]);
      bool asc = ((p0 & k) == 0);
      if (asc ? p0_better : !p0_better) {
        float tv = cand_v[p0]; cand_v[p0] = cand_v[p1]; cand_v[p1] = tv;
        int ti = cand_i[p0]; cand_i[p0] = cand_i[p1]; cand_i[p1] = ti;
      }
      __syncthreads();
    }
  }

  // Element-wise max of top (descending) and cand (ascending) yields bitonic top-512.
  for (int idx = tid; idx < 512; idx += 256) {
    if (qsa_better(cand_v[idx], cand_i[idx], top_v[idx], top_i[idx])) {
      top_v[idx] = cand_v[idx];
      top_i[idx] = cand_i[idx];
    }
  }
  __syncthreads();

  // Bitonic merge top[0..511] back into DESCENDING (best at 0, worst at 511).
  for (int j = 256; j > 0; j >>= 1) {
    int p0 = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
    int p1 = p0 | j;
    if (qsa_better(top_v[p1], top_i[p1], top_v[p0], top_i[p0])) {
      float tv = top_v[p0]; top_v[p0] = top_v[p1]; top_v[p1] = tv;
      int ti = top_i[p0]; top_i[p0] = top_i[p1]; top_i[p1] = ti;
    }
    __syncthreads();
  }
}

__global__ void qsa_batch_select_kernel(
    int * __restrict__ sel_tokens,
    const float * __restrict__ idx_q,
    const float * __restrict__ pooled_k,
    int start, int dense_n, int idx_q_heads,
    int cr, int group_budget, int sel_stride) {
  int ti = blockIdx.x;
  int tid = threadIdx.x; // 0..255 (8 warps)
  int warp = tid >> 5;
  int lane = tid & 31;
  int g_id = lane >> 2;  // 0..7
  int t_id = lane & 3;   // 0..3
  int t = dense_n + ti;
  int pos = start + t;
  int cg = (pos + 1) / cr;

  __shared__ __half sq[16][136]; // 16 heads x 128 dims (padded to 136 for bank-conflict-free loads)
  __shared__ float top_v[512];
  __shared__ int top_i[512];
  __shared__ float cand_v[512];
  __shared__ int cand_i[512];
  __shared__ int cand_n;

  const float *qt = idx_q + (size_t)t * idx_q_heads * 128;
  for (int i = tid; i < 16 * 128; i += 256) {
    int h = i >> 7;
    int d = i & 127;
    sq[h][d] = (h < idx_q_heads) ? __float2half_rn(qt[i]) : __float2half_rn(0.0f);
  }
  for (int i = tid; i < 512; i += 256) {
    top_v[i] = -3.0e38f;
    top_i[i] = 0x7fffffff;
  }
  if (tid == 0) cand_n = 0;
  __syncthreads();

  int thresh_slot = group_budget - 1;
  // Each of the 8 warps scores 8 groups in parallel via FP16 mma.m16n8k16 -> 64 groups/step!
  for (int g_blk = 0; g_blk < cg; g_blk += 64) {
    float thresh_v = top_v[thresh_slot];
    int thresh_i = top_i[thresh_slot];
    int g0 = g_blk + warp * 8;
    if (g0 < cg) {
      int g_row = g0 + g_id;
      const float *kp = (g_row < cg) ? (pooled_k + (size_t)g_row * 128) : nullptr;
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      #pragma unroll
      for (int k0 = 0; k0 < 128; k0 += 16) {
        uint32_t a0 = *reinterpret_cast<const uint32_t *>(&sq[g_id    ][k0 + t_id * 2]);
        uint32_t a1 = *reinterpret_cast<const uint32_t *>(&sq[g_id + 8][k0 + t_id * 2]);
        uint32_t a2 = *reinterpret_cast<const uint32_t *>(&sq[g_id    ][k0 + t_id * 2 + 8]);
        uint32_t a3 = *reinterpret_cast<const uint32_t *>(&sq[g_id + 8][k0 + t_id * 2 + 8]);
        uint32_t b0 = 0u, b1 = 0u;
        if (kp) {
          float2 f0 = *reinterpret_cast<const float2 *>(kp + k0 + t_id * 2);
          float2 f1 = *reinterpret_cast<const float2 *>(kp + k0 + t_id * 2 + 8);
          __half2 h0 = __floats2half2_rn(f0.x, f0.y);
          __half2 h1 = __floats2half2_rn(f1.x, f1.y);
          b0 = *reinterpret_cast<uint32_t *>(&h0);
          b1 = *reinterpret_cast<uint32_t *>(&h1);
        }
        mma_f16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
      }
      // ReLU + sum across all 16 head rows (g_id = 0..7, g_id+8 = 8..15) for groups t_id*2 and t_id*2+1
      float s_even = (c0 > 0.0f ? c0 : 0.0f) + (c2 > 0.0f ? c2 : 0.0f);
      float s_odd  = (c1 > 0.0f ? c1 : 0.0f) + (c3 > 0.0f ? c3 : 0.0f);
      s_even += __shfl_xor_sync(0xffffffffu, s_even, 4);
      s_even += __shfl_xor_sync(0xffffffffu, s_even, 8);
      s_even += __shfl_xor_sync(0xffffffffu, s_even, 16);
      s_odd  += __shfl_xor_sync(0xffffffffu, s_odd, 4);
      s_odd  += __shfl_xor_sync(0xffffffffu, s_odd, 8);
      s_odd  += __shfl_xor_sync(0xffffffffu, s_odd, 16);
      if (g_id == 0) {
        int ge = g0 + t_id * 2;
        if (ge < cg) {
          float sc = s_even * 0.08838834764831845f;
          if (qsa_better(sc, ge, thresh_v, thresh_i)) {
            int slot = atomicAdd(&cand_n, 1);
            cand_v[slot] = sc;
            cand_i[slot] = ge;
          }
        }
        int go = ge + 1;
        if (go < cg) {
          float sc = s_odd * 0.08838834764831845f;
          if (qsa_better(sc, go, thresh_v, thresh_i)) {
            int slot = atomicAdd(&cand_n, 1);
            cand_v[slot] = sc;
            cand_i[slot] = go;
          }
        }
      }
    }
    __syncthreads();
    if (cand_n >= 448) {
      qsa_merge_top512(top_v, top_i, cand_v, cand_i, cand_n, tid);
      if (tid == 0) cand_n = 0;
      __syncthreads();
    }
  }
  if (cand_n > 0) {
    qsa_merge_top512(top_v, top_i, cand_v, cand_i, cand_n, tid);
  }

  int budget_toks = group_budget * cr;
  int tail_start = cg * cr;
  int total_sel = budget_toks + (pos + 1 - tail_start);
  int *dst = sel_tokens + (size_t)ti * sel_stride;
  for (int i = tid; i < total_sel; i += 256) {
    if (i < budget_toks) {
      int g = i / cr;
      int o = i - g * cr;
      dst[i] = top_i[g] * cr + o;
    } else {
      dst[i] = tail_start + (i - budget_toks);
    }
  }
}

// Tensor-Core GQA FlashAttention for Q4_0 KV cache (group == 8, head_dim == 256).
// 4 warps (128 threads) per (token, kv_head):
//   - Dequantizes 32 K rows once into BF16 SMEM, computes S = K * Q^T [32 x 8] via mma_bf16_m16n8k16
//   - Online softmax across all 8 Q heads in parallel (2 Q heads per warp)
//   - Dequantizes 32 V rows once transposed into BF16 SMEM, computes O += V^T * P^T [256 x 8] via mma
template <bool SPARSE>
__global__ void q4kv_tc_prefill_attn_g8_kernel(
    float * __restrict__ y,
    const float * __restrict__ q,
    const uint32_t * __restrict__ k_codes,
    const __half * __restrict__ k_scales,
    const uint32_t * __restrict__ v_codes,
    const __half * __restrict__ v_scales,
    const float * __restrict__ qkvg,
    const int * __restrict__ sel_tokens,
    int start, int t_offset, int q_heads, int kv_heads,
    int cr, int group_budget, int sel_stride,
    int gate_at, int y_stride, int qkvg_stride, float scale) {
  int ti = blockIdx.x;
  int kv_h = blockIdx.y;
  int tid = threadIdx.x; // 0..127 (4 warps)
  int warp = tid >> 5;   // 0..3
  int lane = tid & 31;   // 0..31
  int g_id = lane >> 2;  // 0..7
  int t_id = lane & 3;   // 0..3
  int t = t_offset + ti;
  int pos = start + t;
  int last;
  if (SPARSE) {
    int cg = (pos + 1) / cr;
    last = group_budget * cr + (pos + 1 - cg * cr) - 1;
  } else {
    last = pos;
  }

  __shared__ __nv_bfloat16 sq[8][264];
  __shared__ union {
    __nv_bfloat16 sk[32][264];
    __nv_bfloat16 svt[256][32];
  } sm_kv;
  __shared__ float s_sc0[8][32];
  __shared__ float s_sc1[8][32];
  __shared__ __nv_bfloat16 sp[8][36];
  __shared__ float s_shrink[8];
  __shared__ float s_total[8];
  __shared__ int sm_rows[32];

  // Load all 8 Q heads (scaled) into BF16 SMEM once.
  const float *qb = q + ((size_t)t * q_heads + kv_h * 8) * 256;
  for (int i = tid; i < 8 * 256; i += 128) {
    int h = i >> 8;
    int d = i & 255;
    sq[h][d] = __float2bfloat16_rn(qb[i] * scale);
  }
  __syncthreads();

  // Softmax state for the 2 Q heads owned by this warp (h = warp*2 and warp*2+1).
  float big0 = -3.0e38f, tot0 = 0.0f;
  float big1 = -3.0e38f, tot1 = 0.0f;
  // Output accumulators for 4 tiles of 16 output dims owned by this warp (d_base = warp*64).
  float o00 = 0.f, o01 = 0.f, o02 = 0.f, o03 = 0.f;
  float o10 = 0.f, o11 = 0.f, o12 = 0.f, o13 = 0.f;
  float o20 = 0.f, o21 = 0.f, o22 = 0.f, o23 = 0.f;
  float o30 = 0.f, o31 = 0.f, o32 = 0.f, o33 = 0.f;

  int chunks = (last + 32) / 32;
  int sc_g = lane >> 2;
  int w_m = warp & 1;   // 0 -> rows 0..15, 1 -> rows 16..31
  int w_k = warp >> 1;  // 0 -> dims 0..127, 1 -> dims 128..255
  int r_base = w_m * 16;
  int k_start = w_k * 128;

  for (int c = 0; c < chunks; c++) {
    int r0 = c * 32;
    if (SPARSE) {
      if (tid < 32) {
        int idx_i = r0 + tid;
        int kept = (idx_i <= last) ? idx_i : last;
        sm_rows[tid] = sel_tokens[(size_t)ti * sel_stride + kept];
      }
      __syncthreads();
    }

    // 1. Cooperatively load & dequantize 32 K rows into sm_kv.sk[32][264] using vectorized 128-bit STS.
    for (int r = warp; r < 32; r += 4) {
      int kv_row = SPARSE ? sm_rows[r] : ((r0 + r <= last) ? (r0 + r) : last);
      size_t hi = (size_t)kv_row * kv_heads + kv_h;
      uint32_t kw = k_codes[hi * 32 + lane];
      float ksc = __half2float(k_scales[hi * 8 + sc_g]);
      float n8 = -8.0f * ksc;
      __nv_bfloat162 p0 = __floats2bfloat162_rn((float)((kw >>  0) & 15u) * ksc + n8, (float)((kw >>  4) & 15u) * ksc + n8);
      __nv_bfloat162 p1 = __floats2bfloat162_rn((float)((kw >>  8) & 15u) * ksc + n8, (float)((kw >> 12) & 15u) * ksc + n8);
      __nv_bfloat162 p2 = __floats2bfloat162_rn((float)((kw >> 16) & 15u) * ksc + n8, (float)((kw >> 20) & 15u) * ksc + n8);
      __nv_bfloat162 p3 = __floats2bfloat162_rn((float)((kw >> 24) & 15u) * ksc + n8, (float)((kw >> 28) & 15u) * ksc + n8);
      uint4 pack;
      pack.x = *reinterpret_cast<uint32_t *>(&p0);
      pack.y = *reinterpret_cast<uint32_t *>(&p1);
      pack.z = *reinterpret_cast<uint32_t *>(&p2);
      pack.w = *reinterpret_cast<uint32_t *>(&p3);
      *reinterpret_cast<uint4 *>(&sm_kv.sk[r][lane * 8]) = pack;
    }
    __syncthreads();

    // 2. Tensor-Core S = K * Q^T [32 x 8] split across 2 row-halves x 2 K-halves.
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    #pragma unroll
    for (int k0 = k_start; k0 < k_start + 128; k0 += 16) {
      uint32_t a0 = *reinterpret_cast<const uint32_t *>(&sm_kv.sk[r_base + g_id    ][k0 + t_id * 2]);
      uint32_t a1 = *reinterpret_cast<const uint32_t *>(&sm_kv.sk[r_base + g_id + 8][k0 + t_id * 2]);
      uint32_t a2 = *reinterpret_cast<const uint32_t *>(&sm_kv.sk[r_base + g_id    ][k0 + t_id * 2 + 8]);
      uint32_t a3 = *reinterpret_cast<const uint32_t *>(&sm_kv.sk[r_base + g_id + 8][k0 + t_id * 2 + 8]);
      uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sq[g_id][k0 + t_id * 2]);
      uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sq[g_id][k0 + t_id * 2 + 8]);
      mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
    }
    if (w_k == 0) {
      s_sc0[t_id * 2    ][r_base + g_id    ] = c0;
      s_sc0[t_id * 2 + 1][r_base + g_id    ] = c1;
      s_sc0[t_id * 2    ][r_base + g_id + 8] = c2;
      s_sc0[t_id * 2 + 1][r_base + g_id + 8] = c3;
    } else {
      s_sc1[t_id * 2    ][r_base + g_id    ] = c0;
      s_sc1[t_id * 2 + 1][r_base + g_id    ] = c1;
      s_sc1[t_id * 2    ][r_base + g_id + 8] = c2;
      s_sc1[t_id * 2 + 1][r_base + g_id + 8] = c3;
    }
    __syncthreads();

    // 3. Online softmax for all 8 Q heads (each warp updates 2 Q heads).
    int qh0 = warp * 2;
    int qh1 = qh0 + 1;
    {
      float sc = (r0 + lane <= last) ? (s_sc0[qh0][lane] + s_sc1[qh0][lane]) : -3.0e38f;
      float top = fmaxf(big0, warp_max32(sc));
      float shrink = __expf(big0 - top);
      float pv = __expf(sc - top);
      tot0 = tot0 * shrink + warp_sum32(pv);
      big0 = top;
      sp[qh0][lane] = __float2bfloat16_rn(pv);
      if (lane == 0) { s_shrink[qh0] = shrink; s_total[qh0] = tot0; }
    }
    {
      float sc = (r0 + lane <= last) ? (s_sc0[qh1][lane] + s_sc1[qh1][lane]) : -3.0e38f;
      float top = fmaxf(big1, warp_max32(sc));
      float shrink = __expf(big1 - top);
      float pv = __expf(sc - top);
      tot1 = tot1 * shrink + warp_sum32(pv);
      big1 = top;
      sp[qh1][lane] = __float2bfloat16_rn(pv);
      if (lane == 0) { s_shrink[qh1] = shrink; s_total[qh1] = tot1; }
    }

    // 4. Cooperatively load & dequantize 32 V rows transposed into XOR-swizzled sm_kv.svt[256][32].
    int swz_w = (lane & 15) << 1;
    for (int r = warp; r < 32; r += 4) {
      int kv_row = SPARSE ? sm_rows[r] : ((r0 + r <= last) ? (r0 + r) : last);
      size_t hi = (size_t)kv_row * kv_heads + kv_h;
      uint32_t vw = v_codes[hi * 32 + lane];
      float vsc = __half2float(v_scales[hi * 8 + sc_g]);
      float n8 = -8.0f * vsc;
      int d0 = lane * 8;
      int rc = r ^ swz_w;
      sm_kv.svt[d0 + 0][rc] = __float2bfloat16_rn((float)((vw >>  0) & 15u) * vsc + n8);
      sm_kv.svt[d0 + 1][rc] = __float2bfloat16_rn((float)((vw >>  4) & 15u) * vsc + n8);
      sm_kv.svt[d0 + 2][rc] = __float2bfloat16_rn((float)((vw >>  8) & 15u) * vsc + n8);
      sm_kv.svt[d0 + 3][rc] = __float2bfloat16_rn((float)((vw >> 12) & 15u) * vsc + n8);
      sm_kv.svt[d0 + 4][rc] = __float2bfloat16_rn((float)((vw >> 16) & 15u) * vsc + n8);
      sm_kv.svt[d0 + 5][rc] = __float2bfloat16_rn((float)((vw >> 20) & 15u) * vsc + n8);
      sm_kv.svt[d0 + 6][rc] = __float2bfloat16_rn((float)((vw >> 24) & 15u) * vsc + n8);
      sm_kv.svt[d0 + 7][rc] = __float2bfloat16_rn((float)((vw >> 28) & 15u) * vsc + n8);
    }
    __syncthreads();

    // 5. Rescale running O accumulators and Tensor-Core O += V^T * P^T [256 x 8].
    float sh_e = s_shrink[t_id * 2];
    float sh_o = s_shrink[t_id * 2 + 1];
    o00 *= sh_e; o01 *= sh_o; o02 *= sh_e; o03 *= sh_o;
    o10 *= sh_e; o11 *= sh_o; o12 *= sh_e; o13 *= sh_o;
    o20 *= sh_e; o21 *= sh_o; o22 *= sh_e; o23 *= sh_o;
    o30 *= sh_e; o31 *= sh_o; o32 *= sh_e; o33 *= sh_o;

    int d_base = warp * 64;
    #pragma unroll
    for (int k0 = 0; k0 < 32; k0 += 16) {
      uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sp[g_id][k0 + t_id * 2]);
      uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sp[g_id][k0 + t_id * 2 + 8]);
      auto run_tile = [&](int db, float &c0, float &c1, float &c2, float &c3) {
        int s0 = ((db >> 3) & 15) << 1;
        int s1 = (((db >> 3) + 1) & 15) << 1;
        uint32_t a0 = *reinterpret_cast<const uint32_t *>(&sm_kv.svt[db + g_id    ][(k0 + t_id * 2) ^ s0]);
        uint32_t a1 = *reinterpret_cast<const uint32_t *>(&sm_kv.svt[db + g_id + 8][(k0 + t_id * 2) ^ s1]);
        uint32_t a2 = *reinterpret_cast<const uint32_t *>(&sm_kv.svt[db + g_id    ][(k0 + t_id * 2 + 8) ^ s0]);
        uint32_t a3 = *reinterpret_cast<const uint32_t *>(&sm_kv.svt[db + g_id + 8][(k0 + t_id * 2 + 8) ^ s1]);
        mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
      };
      run_tile(d_base,      o00, o01, o02, o03);
      run_tile(d_base + 16, o10, o11, o12, o13);
      run_tile(d_base + 32, o20, o21, o22, o23);
      run_tile(d_base + 48, o30, o31, o32, o33);
    }
    __syncthreads();
  }

  // 6. Normalize by total and apply fused output gate sigmoid.
  int qe = kv_h * 8 + t_id * 2;
  int qo = qe + 1;
  float inv_e = 1.0f / s_total[t_id * 2];
  float inv_o = 1.0f / s_total[t_id * 2 + 1];
  const float *gbase = qkvg + (size_t)t * qkvg_stride + gate_at;
  float *ybase = y + (size_t)t * y_stride;
  int d_base = warp * 64;

  auto write_tile = [&](int db, float v0, float v1, float v2, float v3) {
    int d0 = db + g_id;
    int d1 = d0 + 8;
    ybase[qe * 256 + d0] = (v0 * inv_e) / (1.0f + __expf(-gbase[qe * 256 + d0]));
    ybase[qo * 256 + d0] = (v1 * inv_o) / (1.0f + __expf(-gbase[qo * 256 + d0]));
    ybase[qe * 256 + d1] = (v2 * inv_e) / (1.0f + __expf(-gbase[qe * 256 + d1]));
    ybase[qo * 256 + d1] = (v3 * inv_o) / (1.0f + __expf(-gbase[qo * 256 + d1]));
  };
  write_tile(d_base,      o00, o01, o02, o03);
  write_tile(d_base + 16, o10, o11, o12, o13);
  write_tile(d_base + 32, o20, o21, o22, o23);
  write_tile(d_base + 48, o30, o31, o32, o33);
}

template <bool SPARSE>
__global__ void q4kv_prefill_attn_gqa_kernel(
    float * __restrict__ y,
    const float * __restrict__ q,
    const uint32_t * __restrict__ k_codes,
    const __half * __restrict__ k_scales,
    const uint32_t * __restrict__ v_codes,
    const __half * __restrict__ v_scales,
    const float * __restrict__ qkvg,
    const int * __restrict__ sel_tokens,
    int start, int t_offset, int q_heads, int kv_heads, int group,
    int cr, int group_budget, int sel_stride,
    int gate_at, int y_stride, int qkvg_stride, float scale) {
  int ti = blockIdx.x;
  int kv_h = blockIdx.y;
  int tid = threadIdx.x;
  int warp = tid >> 5;   // 0..group-1
  int l = tid & 31;      // 0..31
  int h = kv_h * group + warp;
  int sc_g = l >> 2;
  int d = l * 8;
  int t = t_offset + ti;
  int pos = start + t;
  int last;
  if (SPARSE) {
    int cg = (pos + 1) / cr;
    last = group_budget * cr + (pos + 1 - cg * cr) - 1;
  } else {
    last = pos;
  }

  const float *qh = q + ((size_t)t * q_heads + h) * 256 + d;
  float q0 = qh[0] * scale, q1 = qh[1] * scale, q2 = qh[2] * scale, q3 = qh[3] * scale;
  float q4 = qh[4] * scale, q5 = qh[5] * scale, q6 = qh[6] * scale, q7 = qh[7] * scale;

  __shared__ uint32_t sm_codes[32][32];
  __shared__ float sm_scales[32][8];
  __shared__ int sm_rows[32];

  float big = -3.0e38f;
  float total = 0.0f;
  float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f, o4 = 0.f, o5 = 0.f, o6 = 0.f, o7 = 0.f;
  int chunks = (last + 32) / 32;

  for (int c = 0; c < chunks; c++) {
    int r0 = c * 32;
    if (SPARSE) {
      if (tid < 32) {
        int idx_i = r0 + tid;
        int kept = (idx_i <= last) ? idx_i : last;
        sm_rows[tid] = sel_tokens[(size_t)ti * sel_stride + kept];
      }
      __syncthreads();
    }
    for (int r = warp; r < 32; r += group) {
      int kv_row = SPARSE ? sm_rows[r] : ((r0 + r <= last) ? (r0 + r) : last);
      size_t hi = (size_t)kv_row * kv_heads + kv_h;
      sm_codes[r][l] = k_codes[hi * 32 + l];
      if (l < 8) sm_scales[r][l] = __half2float(k_scales[hi * 8 + l]);
    }
    __syncthreads();

    float mine = -3.0e38f;
    for (int r = 0; r < 32; r++) {
      uint32_t kw = sm_codes[r][l];
      float ksc = sm_scales[r][sc_g];
      float score = warp_sum32(q4kv_dot8(kw, ksc, q0, q1, q2, q3, q4, q5, q6, q7));
      if (r0 + r > last) score = -3.0e38f;
      if (r == l) mine = score;
    }
    float top = fmaxf(big, warp_max32(mine));
    float shrink = __expf(big - top);
    float p = __expf(mine - top);
    total = total * shrink + warp_sum32(p);
    o0 *= shrink; o1 *= shrink; o2 *= shrink; o3 *= shrink;
    o4 *= shrink; o5 *= shrink; o6 *= shrink; o7 *= shrink;

    __syncthreads();
    for (int r = warp; r < 32; r += group) {
      int kv_row = SPARSE ? sm_rows[r] : ((r0 + r <= last) ? (r0 + r) : last);
      size_t hi = (size_t)kv_row * kv_heads + kv_h;
      sm_codes[r][l] = v_codes[hi * 32 + l];
      if (l < 8) sm_scales[r][l] = __half2float(v_scales[hi * 8 + l]);
    }
    __syncthreads();

    for (int r = 0; r < 32; r++) {
      float pr = __shfl_sync(0xffffffffu, p, r);
      uint32_t vw = sm_codes[r][l];
      float s = pr * sm_scales[r][sc_g];
      o0 += ((float)((vw >>  0) & 15u) - 8.0f) * s;
      o1 += ((float)((vw >>  4) & 15u) - 8.0f) * s;
      o2 += ((float)((vw >>  8) & 15u) - 8.0f) * s;
      o3 += ((float)((vw >> 12) & 15u) - 8.0f) * s;
      o4 += ((float)((vw >> 16) & 15u) - 8.0f) * s;
      o5 += ((float)((vw >> 20) & 15u) - 8.0f) * s;
      o6 += ((float)((vw >> 24) & 15u) - 8.0f) * s;
      o7 += ((float)((vw >> 28) & 15u) - 8.0f) * s;
    }
    __syncthreads();
    big = top;
  }

  float inv = 1.0f / total;
  const float *gp = qkvg + (size_t)t * qkvg_stride + gate_at + h * 256 + d;
  float *yp = y + (size_t)t * y_stride + h * 256 + d;
  yp[0] = (o0 * inv) / (1.0f + __expf(-gp[0]));
  yp[1] = (o1 * inv) / (1.0f + __expf(-gp[1]));
  yp[2] = (o2 * inv) / (1.0f + __expf(-gp[2]));
  yp[3] = (o3 * inv) / (1.0f + __expf(-gp[3]));
  yp[4] = (o4 * inv) / (1.0f + __expf(-gp[4]));
  yp[5] = (o5 * inv) / (1.0f + __expf(-gp[5]));
  yp[6] = (o6 * inv) / (1.0f + __expf(-gp[6]));
  yp[7] = (o7 * inv) / (1.0f + __expf(-gp[7]));
}

__global__ void f16kv_sparse_prefill_attn_gqa_kernel(
    float * __restrict__ y,
    const float * __restrict__ q,
    const __half * __restrict__ k_cache,
    const __half * __restrict__ v_cache,
    const float * __restrict__ qkvg,
    const int * __restrict__ sel_tokens,
    int start, int t_offset, int q_heads, int kv_heads, int group,
    int cr, int group_budget, int sel_stride,
    int gate_at, int y_stride, int qkvg_stride, float scale) {
  int ti = blockIdx.x;
  int kv_h = blockIdx.y;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int l = tid & 31;
  int h = kv_h * group + warp;
  int d = l * 8;
  int t = t_offset + ti;
  int pos = start + t;
  int cg = (pos + 1) / cr;
  int last = group_budget * cr + (pos + 1 - cg * cr) - 1;

  const float *qh = q + ((size_t)t * q_heads + h) * 256 + d;
  float q0 = qh[0] * scale, q1 = qh[1] * scale, q2 = qh[2] * scale, q3 = qh[3] * scale;
  float q4 = qh[4] * scale, q5 = qh[5] * scale, q6 = qh[6] * scale, q7 = qh[7] * scale;

  __shared__ uint4 sm_kv[32][32]; // 32 rows x 256 half = 16 KB
  __shared__ int sm_rows[32];

  float big = -3.0e38f;
  float total = 0.0f;
  float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f, o4 = 0.f, o5 = 0.f, o6 = 0.f, o7 = 0.f;
  int chunks = (last + 32) / 32;

  for (int c = 0; c < chunks; c++) {
    int r0 = c * 32;
    if (tid < 32) {
      int idx_i = r0 + tid;
      int kept = (idx_i <= last) ? idx_i : last;
      sm_rows[tid] = sel_tokens[(size_t)ti * sel_stride + kept];
    }
    __syncthreads();
    for (int r = warp; r < 32; r += group) {
      size_t hi = (size_t)sm_rows[r] * kv_heads + kv_h;
      const uint4 *kp = reinterpret_cast<const uint4 *>(k_cache + hi * 256);
      sm_kv[r][l] = kp[l];
    }
    __syncthreads();

    float mine = -3.0e38f;
    for (int r = 0; r < 32; r++) {
      uint4 kv = sm_kv[r][l];
      const __half2 *h2 = reinterpret_cast<const __half2 *>(&kv);
      float2 f0 = __half22float2(h2[0]);
      float2 f1 = __half22float2(h2[1]);
      float2 f2 = __half22float2(h2[2]);
      float2 f3 = __half22float2(h2[3]);
      float part_dot = f0.x * q0 + f0.y * q1 + f1.x * q2 + f1.y * q3
                     + f2.x * q4 + f2.y * q5 + f3.x * q6 + f3.y * q7;
      float score = warp_sum32(part_dot);
      if (r0 + r > last) score = -3.0e38f;
      if (r == l) mine = score;
    }
    float top = fmaxf(big, warp_max32(mine));
    float shrink = __expf(big - top);
    float p = __expf(mine - top);
    total = total * shrink + warp_sum32(p);
    o0 *= shrink; o1 *= shrink; o2 *= shrink; o3 *= shrink;
    o4 *= shrink; o5 *= shrink; o6 *= shrink; o7 *= shrink;

    __syncthreads();
    for (int r = warp; r < 32; r += group) {
      size_t hi = (size_t)sm_rows[r] * kv_heads + kv_h;
      const uint4 *vp = reinterpret_cast<const uint4 *>(v_cache + hi * 256);
      sm_kv[r][l] = vp[l];
    }
    __syncthreads();

    for (int r = 0; r < 32; r++) {
      float pr = __shfl_sync(0xffffffffu, p, r);
      uint4 vv = sm_kv[r][l];
      const __half2 *h2 = reinterpret_cast<const __half2 *>(&vv);
      float2 f0 = __half22float2(h2[0]);
      float2 f1 = __half22float2(h2[1]);
      float2 f2 = __half22float2(h2[2]);
      float2 f3 = __half22float2(h2[3]);
      o0 += pr * f0.x; o1 += pr * f0.y; o2 += pr * f1.x; o3 += pr * f1.y;
      o4 += pr * f2.x; o5 += pr * f2.y; o6 += pr * f3.x; o7 += pr * f3.y;
    }
    __syncthreads();
    big = top;
  }

  float inv = 1.0f / total;
  const float *gp = qkvg + (size_t)t * qkvg_stride + gate_at + h * 256 + d;
  float *yp = y + (size_t)t * y_stride + h * 256 + d;
  yp[0] = (o0 * inv) / (1.0f + __expf(-gp[0]));
  yp[1] = (o1 * inv) / (1.0f + __expf(-gp[1]));
  yp[2] = (o2 * inv) / (1.0f + __expf(-gp[2]));
  yp[3] = (o3 * inv) / (1.0f + __expf(-gp[3]));
  yp[4] = (o4 * inv) / (1.0f + __expf(-gp[4]));
  yp[5] = (o5 * inv) / (1.0f + __expf(-gp[5]));
  yp[6] = (o6 * inv) / (1.0f + __expf(-gp[6]));
  yp[7] = (o7 * inv) / (1.0f + __expf(-gp[7]));
}

// ----------------------------------------------------- Small-N Bandwidth-Optimal Kernels ---
// Dedicated kernels for speculative verification & MTP drafting (n = 1..6): each warp reads a
// weight row ONCE from GDDR7 and accumulates all n tokens in registers without 16/32-tok padding.

__device__ __forceinline__ float q4_dot16_x(uint32_t w0, uint32_t w1, float sc,
                                            float4 a0, float4 a1, float4 a2, float4 a3, float sum8) {
  float d = (float)((w0 >>  0) & 15u) * a0.x + (float)((w0 >>  4) & 15u) * a0.y
          + (float)((w0 >>  8) & 15u) * a0.z + (float)((w0 >> 12) & 15u) * a0.w
          + (float)((w0 >> 16) & 15u) * a1.x + (float)((w0 >> 20) & 15u) * a1.y
          + (float)((w0 >> 24) & 15u) * a1.z + (float)((w0 >> 28) & 15u) * a1.w
          + (float)((w1 >>  0) & 15u) * a2.x + (float)((w1 >>  4) & 15u) * a2.y
          + (float)((w1 >>  8) & 15u) * a2.z + (float)((w1 >> 12) & 15u) * a2.w
          + (float)((w1 >> 16) & 15u) * a3.x + (float)((w1 >> 20) & 15u) * a3.y
          + (float)((w1 >> 24) & 15u) * a3.z + (float)((w1 >> 28) & 15u) * a3.w;
  return (d - sum8) * sc;
}

template <int N>
__global__ void q4_gemv_small_n_kernel(
    float * __restrict__ y,
    const uint32_t * __restrict__ w_codes,
    const __half * __restrict__ w_scales,
    const float * __restrict__ x,
    int rows, int cols, int x_stride, int y_stride) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int r0 = (blockIdx.x * 4 + warp) * 4;
  if (r0 >= rows) return;

  int words = cols >> 3;
  int groups = cols >> 5;
  int r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
  int r2 = (r0 + 2 < rows) ? (r0 + 2) : r0;
  int r3 = (r0 + 3 < rows) ? (r0 + 3) : r0;

  const uint32_t *wr0 = w_codes + (size_t)r0 * words;
  const uint32_t *wr1 = w_codes + (size_t)r1 * words;
  const uint32_t *wr2 = w_codes + (size_t)r2 * words;
  const uint32_t *wr3 = w_codes + (size_t)r3 * words;
  const __half *sr0 = w_scales + (size_t)r0 * groups;
  const __half *sr1 = w_scales + (size_t)r1 * groups;
  const __half *sr2 = w_scales + (size_t)r2 * groups;
  const __half *sr3 = w_scales + (size_t)r3 * groups;

  float acc0[N], acc1[N], acc2[N], acc3[N];
  #pragma unroll
  for (int t = 0; t < N; t++) { acc0[t] = 0.0f; acc1[t] = 0.0f; acc2[t] = 0.0f; acc3[t] = 0.0f; }

  for (int c0 = lane * 16; c0 < cols; c0 += 512) {
    int wi = c0 >> 3;
    int gi = c0 >> 5;
    uint32_t a0w = wr0[wi], b0w = wr0[wi + 1]; float s0 = __half2float(sr0[gi]);
    uint32_t a1w = wr1[wi], b1w = wr1[wi + 1]; float s1 = __half2float(sr1[gi]);
    uint32_t a2w = wr2[wi], b2w = wr2[wi + 1]; float s2 = __half2float(sr2[gi]);
    uint32_t a3w = wr3[wi], b3w = wr3[wi + 1]; float s3 = __half2float(sr3[gi]);

    #pragma unroll
    for (int t = 0; t < N; t++) {
      const float4 *xp = reinterpret_cast<const float4 *>(x + (size_t)t * x_stride + c0);
      float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      float sum8 = 8.0f * (x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w
                         + x2.x + x2.y + x2.z + x2.w + x3.x + x3.y + x3.z + x3.w);
      acc0[t] += q4_dot16_x(a0w, b0w, s0, x0, x1, x2, x3, sum8);
      acc1[t] += q4_dot16_x(a1w, b1w, s1, x0, x1, x2, x3, sum8);
      acc2[t] += q4_dot16_x(a2w, b2w, s2, x0, x1, x2, x3, sum8);
      acc3[t] += q4_dot16_x(a3w, b3w, s3, x0, x1, x2, x3, sum8);
    }
  }

  #pragma unroll
  for (int t = 0; t < N; t++) {
    float v0 = warp_sum32(acc0[t]);
    float v1 = warp_sum32(acc1[t]);
    float v2 = warp_sum32(acc2[t]);
    float v3 = warp_sum32(acc3[t]);
    if (lane == 0) {
      float *yt = y + (size_t)t * y_stride;
      yt[r0] = v0;
      if (r0 + 1 < rows) yt[r0 + 1] = v1;
      if (r0 + 2 < rows) yt[r0 + 2] = v2;
      if (r0 + 3 < rows) yt[r0 + 3] = v3;
    }
  }
}

template <int N>
__global__ void bf16_gemv_small_n_wide_kernel(
    float * __restrict__ y,
    const __nv_bfloat16 * __restrict__ w,
    const float * __restrict__ x,
    int rows, int cols, int x_stride, int y_stride) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int r = blockIdx.x * 4 + warp;
  if (r >= rows) return;

  const __nv_bfloat16 *wr = w + (size_t)r * cols;
  float acc[N];
  #pragma unroll
  for (int t = 0; t < N; t++) acc[t] = 0.0f;

  for (int c0 = lane * 8; c0 < cols; c0 += 256) {
    uint4 pack = *reinterpret_cast<const uint4 *>(wr + c0);
    const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&pack);
    float2 v0 = __bfloat1622float2(b2[0]);
    float2 v1 = __bfloat1622float2(b2[1]);
    float2 v2 = __bfloat1622float2(b2[2]);
    float2 v3 = __bfloat1622float2(b2[3]);
    #pragma unroll
    for (int t = 0; t < N; t++) {
      const float4 *xp = reinterpret_cast<const float4 *>(x + (size_t)t * x_stride + c0);
      float4 a0 = xp[0], a1 = xp[1];
      acc[t] += v0.x * a0.x + v0.y * a0.y + v1.x * a0.z + v1.y * a0.w
              + v2.x * a1.x + v2.y * a1.y + v3.x * a1.z + v3.y * a1.w;
    }
  }

  #pragma unroll
  for (int t = 0; t < N; t++) {
    float s = warp_sum32(acc[t]);
    if (lane == 0) y[(size_t)t * y_stride + r] = s;
  }
}

template <int N>
__global__ void bf16_gemv_small_n_tall_kernel(
    float * __restrict__ y,
    const __nv_bfloat16 * __restrict__ w,
    const float * __restrict__ x,
    int cols, int x_stride, int y_stride) {
  int r = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  const __nv_bfloat16 *wr = w + (size_t)r * cols;
  float acc[N];
  #pragma unroll
  for (int t = 0; t < N; t++) acc[t] = 0.0f;

  for (int c0 = tid * 8; c0 < cols; c0 += 2048) {
    uint4 pack = *reinterpret_cast<const uint4 *>(wr + c0);
    const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&pack);
    float2 v0 = __bfloat1622float2(b2[0]);
    float2 v1 = __bfloat1622float2(b2[1]);
    float2 v2 = __bfloat1622float2(b2[2]);
    float2 v3 = __bfloat1622float2(b2[3]);
    #pragma unroll
    for (int t = 0; t < N; t++) {
      const float4 *xp = reinterpret_cast<const float4 *>(x + (size_t)t * x_stride + c0);
      float4 a0 = xp[0], a1 = xp[1];
      acc[t] += v0.x * a0.x + v0.y * a0.y + v1.x * a0.z + v1.y * a0.w
              + v2.x * a1.x + v2.y * a1.y + v3.x * a1.z + v3.y * a1.w;
    }
  }

  __shared__ float sm[N][8];
  #pragma unroll
  for (int t = 0; t < N; t++) {
    float s = warp_sum32(acc[t]);
    if (lane == 0) sm[t][warp] = s;
  }
  __syncthreads();
  if (warp == 0 && lane < N) {
    float tot = sm[lane][0] + sm[lane][1] + sm[lane][2] + sm[lane][3]
              + sm[lane][4] + sm[lane][5] + sm[lane][6] + sm[lane][7];
    y[(size_t)lane * y_stride + r] = tot;
  }
}

// Fused MTP projection: res_hc[t, g, r] = e_proj[t, r] + dot(fc_hid[r], h_norm[t, g]) for g=0..3.
// Reads fc_hid[r] ONCE across up to 2 tokens x 4 streams (8 vectors) per block.
__global__ void q4_mtp_eh_proj_hc4_kernel(
    float * __restrict__ res_hc,
    const uint32_t * __restrict__ fc_hid_codes,
    const __half * __restrict__ fc_hid_scales,
    const float * __restrict__ h_norm,
    const float * __restrict__ e_proj,
    int n, int hidden, int res_stride, int h_stride, int e_stride) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int r = blockIdx.x * 4 + warp;
  int t0 = blockIdx.y * 2;
  if (r >= hidden || t0 >= n) return;
  bool has_t1 = (t0 + 1 < n);

  int words = hidden >> 3;
  int groups = hidden >> 5;
  const uint32_t *wr = fc_hid_codes + (size_t)r * words;
  const __half *sr = fc_hid_scales + (size_t)r * groups;

  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;

  const float *h0_base = h_norm + (size_t)t0 * h_stride;
  const float *h1_base = has_t1 ? (h_norm + (size_t)(t0 + 1) * h_stride) : h0_base;

  for (int c0 = lane * 16; c0 < hidden; c0 += 512) {
    int wi = c0 >> 3;
    uint32_t w0 = wr[wi];
    uint32_t w1 = wr[wi + 1];
    float sc = __half2float(sr[c0 >> 5]);
    float f0  = ((float)((w0 >>  0) & 15u) - 8.0f) * sc;
    float f1  = ((float)((w0 >>  4) & 15u) - 8.0f) * sc;
    float f2  = ((float)((w0 >>  8) & 15u) - 8.0f) * sc;
    float f3  = ((float)((w0 >> 12) & 15u) - 8.0f) * sc;
    float f4  = ((float)((w0 >> 16) & 15u) - 8.0f) * sc;
    float f5  = ((float)((w0 >> 20) & 15u) - 8.0f) * sc;
    float f6  = ((float)((w0 >> 24) & 15u) - 8.0f) * sc;
    float f7  = ((float)((w0 >> 28) & 15u) - 8.0f) * sc;
    float f8  = ((float)((w1 >>  0) & 15u) - 8.0f) * sc;
    float f9  = ((float)((w1 >>  4) & 15u) - 8.0f) * sc;
    float f10 = ((float)((w1 >>  8) & 15u) - 8.0f) * sc;
    float f11 = ((float)((w1 >> 12) & 15u) - 8.0f) * sc;
    float f12 = ((float)((w1 >> 16) & 15u) - 8.0f) * sc;
    float f13 = ((float)((w1 >> 20) & 15u) - 8.0f) * sc;
    float f14 = ((float)((w1 >> 24) & 15u) - 8.0f) * sc;
    float f15 = ((float)((w1 >> 28) & 15u) - 8.0f) * sc;

    auto dot16 = [&](const float *p) -> float {
      const float4 *xp = reinterpret_cast<const float4 *>(p);
      float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      return f0 * x0.x + f1 * x0.y + f2 * x0.z + f3 * x0.w
           + f4 * x1.x + f5 * x1.y + f6 * x1.z + f7 * x1.w
           + f8 * x2.x + f9 * x2.y + f10 * x2.z + f11 * x2.w
           + f12 * x3.x + f13 * x3.y + f14 * x3.z + f15 * x3.w;
    };
    a0 += dot16(h0_base + (size_t)0 * hidden + c0);
    a1 += dot16(h0_base + (size_t)1 * hidden + c0);
    a2 += dot16(h0_base + (size_t)2 * hidden + c0);
    a3 += dot16(h0_base + (size_t)3 * hidden + c0);
    if (has_t1) {
      b0 += dot16(h1_base + (size_t)0 * hidden + c0);
      b1 += dot16(h1_base + (size_t)1 * hidden + c0);
      b2 += dot16(h1_base + (size_t)2 * hidden + c0);
      b3 += dot16(h1_base + (size_t)3 * hidden + c0);
    }
  }

  a0 = warp_sum32(a0); a1 = warp_sum32(a1); a2 = warp_sum32(a2); a3 = warp_sum32(a3);
  if (lane == 0) {
    float ep0 = e_proj[(size_t)t0 * e_stride + r];
    float *o0 = res_hc + (size_t)t0 * res_stride;
    o0[(size_t)0 * hidden + r] = ep0 + a0;
    o0[(size_t)1 * hidden + r] = ep0 + a1;
    o0[(size_t)2 * hidden + r] = ep0 + a2;
    o0[(size_t)3 * hidden + r] = ep0 + a3;
  }
  if (has_t1) {
    b0 = warp_sum32(b0); b1 = warp_sum32(b1); b2 = warp_sum32(b2); b3 = warp_sum32(b3);
    if (lane == 0) {
      float ep1 = e_proj[(size_t)(t0 + 1) * e_stride + r];
      float *o1 = res_hc + (size_t)(t0 + 1) * res_stride;
      o1[(size_t)0 * hidden + r] = ep1 + b0;
      o1[(size_t)1 * hidden + r] = ep1 + b1;
      o1[(size_t)2 * hidden + r] = ep1 + b2;
      o1[(size_t)3 * hidden + r] = ep1 + b3;
    }
  }
}

// Small-N deduplicated Q4_0 GPU MoE (n <= 6):
// Deduplicates active experts across n tokens on GPU (no CPU sync), then reads each active
// expert's gate_up and down weights ONCE from GDDR7 across all tokens routed to it.
__global__ void moe_dedup_small_n_kernel(
    int * __restrict__ meta_exps,
    uint32_t * __restrict__ meta_masks,
    float * __restrict__ meta_wts,
    int * __restrict__ meta_count,
    const int * __restrict__ ids,
    const float * __restrict__ wts,
    int n, int k, int ids_stride, int wts_stride) {
  int active = 0;
  for (int t = 0; t < n; t++) {
    uint32_t bit = 1u << t;
    for (int j = 0; j < k; j++) {
      int eid = ids[t * ids_stride + j];
      float wt = wts[t * wts_stride + j];
      int found = -1;
      for (int a = 0; a < active; a++) {
        if (meta_exps[a] == eid) { found = a; break; }
      }
      if (found >= 0) {
        meta_masks[found] |= bit;
        meta_wts[found * 6 + t] += wt;
      } else {
        int a = active++;
        meta_exps[a] = eid;
        meta_masks[a] = bit;
        for (int u = 0; u < 6; u++) meta_wts[a * 6 + u] = 0.0f;
        meta_wts[a * 6 + t] = wt;
      }
    }
  }
  meta_count[0] = active;
}

__global__ void q4_moe_gu_swiglu_small_n_kernel(
    float * __restrict__ e_h,
    const uint32_t * __restrict__ gu_codes,
    const __half * __restrict__ gu_scales,
    const float * __restrict__ x,
    const int * __restrict__ meta_exps,
    const uint32_t * __restrict__ meta_masks,
    const int * __restrict__ meta_count,
    int inter, int hidden, int x_stride) {
  int a = blockIdx.y;
  if (a >= meta_count[0]) return;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int r0 = (blockIdx.x * 4 + warp) * 2;
  if (r0 >= inter) return;
  int r1 = (r0 + 1 < inter) ? (r0 + 1) : r0;

  int eid = meta_exps[a];
  uint32_t mask = meta_masks[a];
  int toks[6];
  int m = 0;
  for (int t = 0; t < 6; t++) {
    if ((mask >> t) & 1u) toks[m++] = t;
  }

  int words = hidden >> 3;
  int groups = hidden >> 5;
  size_t g0_row = (size_t)eid * 2 * inter + r0;
  size_t g1_row = (size_t)eid * 2 * inter + r1;
  size_t u0_row = g0_row + inter;
  size_t u1_row = g1_row + inter;
  const uint32_t *g0_wr = gu_codes + g0_row * words, *g1_wr = gu_codes + g1_row * words;
  const __half   *g0_sr = gu_scales + g0_row * groups, *g1_sr = gu_scales + g1_row * groups;
  const uint32_t *u0_wr = gu_codes + u0_row * words, *u1_wr = gu_codes + u1_row * words;
  const __half   *u0_sr = gu_scales + u0_row * groups, *u1_sr = gu_scales + u1_row * groups;

  float ga0[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, ga1[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float ua0[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, ua1[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int c0 = lane * 16; c0 < hidden; c0 += 512) {
    int wi = c0 >> 3;
    int gi = c0 >> 5;
    uint32_t gw0a = g0_wr[wi], gw0b = g0_wr[wi + 1]; float gs0 = __half2float(g0_sr[gi]);
    uint32_t gw1a = g1_wr[wi], gw1b = g1_wr[wi + 1]; float gs1 = __half2float(g1_sr[gi]);
    uint32_t uw0a = u0_wr[wi], uw0b = u0_wr[wi + 1]; float us0 = __half2float(u0_sr[gi]);
    uint32_t uw1a = u1_wr[wi], uw1b = u1_wr[wi + 1]; float us1 = __half2float(u1_sr[gi]);

    for (int i = 0; i < m; i++) {
      const float4 *xp = reinterpret_cast<const float4 *>(x + (size_t)toks[i] * x_stride + c0);
      float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      float sum8 = 8.0f * (x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w
                         + x2.x + x2.y + x2.z + x2.w + x3.x + x3.y + x3.z + x3.w);
      ga0[i] += q4_dot16_x(gw0a, gw0b, gs0, x0, x1, x2, x3, sum8);
      ga1[i] += q4_dot16_x(gw1a, gw1b, gs1, x0, x1, x2, x3, sum8);
      ua0[i] += q4_dot16_x(uw0a, uw0b, us0, x0, x1, x2, x3, sum8);
      ua1[i] += q4_dot16_x(uw1a, uw1b, us1, x0, x1, x2, x3, sum8);
    }
  }

  for (int i = 0; i < m; i++) {
    float gv0 = warp_sum32(ga0[i]), uv0 = warp_sum32(ua0[i]);
    float gv1 = warp_sum32(ga1[i]), uv1 = warp_sum32(ua1[i]);
    if (lane == 0) {
      float *dst = e_h + (size_t)(a * 6 + i) * inter;
      dst[r0] = (gv0 / (1.0f + __expf(-gv0))) * uv0;
      if (r0 + 1 < inter) dst[r0 + 1] = (gv1 / (1.0f + __expf(-gv1))) * uv1;
    }
  }
}

__global__ void q4_moe_dn_accum_small_n_kernel(
    float * __restrict__ block_out,
    const uint32_t * __restrict__ dn_codes,
    const __half * __restrict__ dn_scales,
    const float * __restrict__ e_h,
    const int * __restrict__ meta_exps,
    const uint32_t * __restrict__ meta_masks,
    const float * __restrict__ meta_wts,
    const int * __restrict__ meta_count,
    int hidden, int inter, int y_stride) {
  int a = blockIdx.y;
  if (a >= meta_count[0]) return;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int r0 = (blockIdx.x * 4 + warp) * 4;
  if (r0 >= hidden) return;
  int r1 = (r0 + 1 < hidden) ? (r0 + 1) : r0;
  int r2 = (r0 + 2 < hidden) ? (r0 + 2) : r0;
  int r3 = (r0 + 3 < hidden) ? (r0 + 3) : r0;

  int eid = meta_exps[a];
  uint32_t mask = meta_masks[a];
  int toks[6];
  float tw[6];
  int m = 0;
  for (int t = 0; t < 6; t++) {
    if ((mask >> t) & 1u) {
      toks[m] = t;
      tw[m] = meta_wts[a * 6 + t];
      m++;
    }
  }

  int words = inter >> 3;
  int groups = inter >> 5;
  size_t base_r = (size_t)eid * hidden;
  const uint32_t *wr0 = dn_codes + (base_r + r0) * words;
  const uint32_t *wr1 = dn_codes + (base_r + r1) * words;
  const uint32_t *wr2 = dn_codes + (base_r + r2) * words;
  const uint32_t *wr3 = dn_codes + (base_r + r3) * words;
  const __half *sr0 = dn_scales + (base_r + r0) * groups;
  const __half *sr1 = dn_scales + (base_r + r1) * groups;
  const __half *sr2 = dn_scales + (base_r + r2) * groups;
  const __half *sr3 = dn_scales + (base_r + r3) * groups;

  float da0[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, da1[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float da2[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, da3[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int c0 = lane * 16; c0 < inter; c0 += 512) {
    int wi = c0 >> 3;
    int gi = c0 >> 5;
    uint32_t a0w = wr0[wi], b0w = wr0[wi + 1]; float s0 = __half2float(sr0[gi]);
    uint32_t a1w = wr1[wi], b1w = wr1[wi + 1]; float s1 = __half2float(sr1[gi]);
    uint32_t a2w = wr2[wi], b2w = wr2[wi + 1]; float s2 = __half2float(sr2[gi]);
    uint32_t a3w = wr3[wi], b3w = wr3[wi + 1]; float s3 = __half2float(sr3[gi]);

    for (int i = 0; i < m; i++) {
      const float4 *hp = reinterpret_cast<const float4 *>(e_h + (size_t)(a * 6 + i) * inter + c0);
      float4 h0 = hp[0], h1 = hp[1], h2 = hp[2], h3 = hp[3];
      float sum8 = 8.0f * (h0.x + h0.y + h0.z + h0.w + h1.x + h1.y + h1.z + h1.w
                         + h2.x + h2.y + h2.z + h2.w + h3.x + h3.y + h3.z + h3.w);
      da0[i] += q4_dot16_x(a0w, b0w, s0, h0, h1, h2, h3, sum8);
      da1[i] += q4_dot16_x(a1w, b1w, s1, h0, h1, h2, h3, sum8);
      da2[i] += q4_dot16_x(a2w, b2w, s2, h0, h1, h2, h3, sum8);
      da3[i] += q4_dot16_x(a3w, b3w, s3, h0, h1, h2, h3, sum8);
    }
  }

  for (int i = 0; i < m; i++) {
    float v0 = warp_sum32(da0[i]), v1 = warp_sum32(da1[i]);
    float v2 = warp_sum32(da2[i]), v3 = warp_sum32(da3[i]);
    if (lane == 0) {
      float *dst = block_out + (size_t)toks[i] * y_stride;
      float w = tw[i];
      atomicAdd(&dst[r0], v0 * w);
      if (r0 + 1 < hidden) atomicAdd(&dst[r0 + 1], v1 * w);
      if (r0 + 2 < hidden) atomicAdd(&dst[r0 + 2], v2 * w);
      if (r0 + 3 < hidden) atomicAdd(&dst[r0 + 3], v3 * w);
    }
  }
}

// --- Split-K FP32 Q4_0 KV Attention for Small-N Verification Rounds (100% GPU occupancy) ---
template <bool SPARSE>
__global__ void q4kv_round_parts_kernel(
    float * __restrict__ part,
    const float * __restrict__ q,
    const uint32_t * __restrict__ k_codes,
    const __half * __restrict__ k_scales,
    const uint32_t * __restrict__ v_codes,
    const __half * __restrict__ v_scales,
    const int * __restrict__ sel_tokens,
    int start, int t_offset, int q_heads, int kv_heads, int group,
    int cr, int group_budget, int sel_stride, int nwg, float scale) {
  int h = blockIdx.x;
  int w = blockIdx.y;
  int ti = blockIdx.z;
  int l = threadIdx.x; // 0..31
  int t = t_offset + ti;
  int pos = start + t;
  int kv_h = h / group;
  int sc_g = l >> 2;
  int d = l * 8;

  const float *qh = q + ((size_t)t * q_heads + h) * 256 + d;
  float q0 = qh[0] * scale, q1 = qh[1] * scale, q2 = qh[2] * scale, q3 = qh[3] * scale;
  float q4 = qh[4] * scale, q5 = qh[5] * scale, q6 = qh[6] * scale, q7 = qh[7] * scale;

  int last;
  if (SPARSE) {
    int cg = (pos + 1) / cr;
    last = group_budget * cr + (pos + 1 - cg * cr) - 1;
  } else {
    last = pos;
  }
  const int *indices = SPARSE ? (sel_tokens + (size_t)ti * sel_stride) : nullptr;
  int chunks = (last + 32) / 32;

  float big = -3.0e38f;
  float total = 0.0f;
  float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f, o4 = 0.f, o5 = 0.f, o6 = 0.f, o7 = 0.f;

  for (int c = w; c < chunks; c += nwg) {
    int r0 = c * 32;
    float mine = -3.0e38f;
    for (int r = 0; r < 32; r++) {
      int idx_i = r0 + r;
      int kept = (idx_i <= last) ? idx_i : last;
      int kv_row = SPARSE ? indices[kept] : kept;
      size_t hi = (size_t)kv_row * kv_heads + kv_h;
      uint32_t kw = k_codes[hi * 32 + l];
      float ksc = __half2float(k_scales[hi * 8 + sc_g]);
      float score = warp_sum32(q4kv_dot8(kw, ksc, q0, q1, q2, q3, q4, q5, q6, q7));
      if (idx_i > last) score = -3.0e38f;
      if (r == l) mine = score;
    }
    float top = fmaxf(big, warp_max32(mine));
    float shrink = __expf(big - top);
    float p = __expf(mine - top);
    total = total * shrink + warp_sum32(p);
    o0 *= shrink; o1 *= shrink; o2 *= shrink; o3 *= shrink;
    o4 *= shrink; o5 *= shrink; o6 *= shrink; o7 *= shrink;
    for (int r = 0; r < 32; r++) {
      int idx_i = r0 + r;
      int kept = (idx_i <= last) ? idx_i : last;
      int kv_row = SPARSE ? indices[kept] : kept;
      float pr = __shfl_sync(0xffffffffu, p, r);
      size_t hi = (size_t)kv_row * kv_heads + kv_h;
      uint32_t vw = v_codes[hi * 32 + l];
      float s = pr * __half2float(v_scales[hi * 8 + sc_g]);
      o0 += ((float)((vw >>  0) & 15u) - 8.0f) * s;
      o1 += ((float)((vw >>  4) & 15u) - 8.0f) * s;
      o2 += ((float)((vw >>  8) & 15u) - 8.0f) * s;
      o3 += ((float)((vw >> 12) & 15u) - 8.0f) * s;
      o4 += ((float)((vw >> 16) & 15u) - 8.0f) * s;
      o5 += ((float)((vw >> 20) & 15u) - 8.0f) * s;
      o6 += ((float)((vw >> 24) & 15u) - 8.0f) * s;
      o7 += ((float)((vw >> 28) & 15u) - 8.0f) * s;
    }
    big = top;
  }

  float *dst = part + (((size_t)ti * q_heads + h) * 32 + w) * 260;
  dst[d + 0] = o0; dst[d + 1] = o1; dst[d + 2] = o2; dst[d + 3] = o3;
  dst[d + 4] = o4; dst[d + 5] = o5; dst[d + 6] = o6; dst[d + 7] = o7;
  if (l == 0) dst[256] = big;
  if (l == 1) dst[257] = total;
}

__global__ void q4kv_round_merge_kernel(
    float * __restrict__ y,
    const float * __restrict__ part,
    const float * __restrict__ qkvg,
    int t_offset, int q_heads, int nwg, int gate_at, int y_stride, int qkvg_stride) {
  int h = blockIdx.x;
  int ti = blockIdx.y;
  int d = threadIdx.x; // 0..255
  int t = t_offset + ti;
  const float *ph = part + ((size_t)ti * q_heads + h) * 32 * 260;
  float top = -3.0e38f;
  for (int w = 0; w < nwg; w++) {
    float bw = ph[w * 260 + 256];
    if (bw > top) top = bw;
  }
  float total = 0.0f;
  float acc = 0.0f;
  for (int w = 0; w < nwg; w++) {
    float tw = ph[w * 260 + 257];
    if (tw > 0.0f) {
      float scale_w = __expf(ph[w * 260 + 256] - top);
      total += tw * scale_w;
      acc += ph[w * 260 + d] * scale_w;
    }
  }
  float g = qkvg[(size_t)t * qkvg_stride + gate_at + h * 256 + d];
  y[(size_t)t * y_stride + h * 256 + d] = (acc / total) / (1.0f + __expf(-g));
}

// --- Vectorized float4 DeltaNet Recurrence & Commit (4 warps/block, 1024 blocks) ---
template <bool COMMIT>
__global__ void round4_dn_recur_kernel(
    float * __restrict__ o,
    float * __restrict__ state,
    const float * __restrict__ qn,
    const float * __restrict__ kn,
    const float * __restrict__ vv,
    const float * __restrict__ beta,
    const float * __restrict__ decay,
    int k_heads, int v_heads, int group, int n) {
  int h = blockIdx.x;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int v = blockIdx.y * 4 + warp;
  int g = h / group;

  size_t s_off = ((size_t)h * 128 + v) * 128 + lane * 4;
  float4 sv = *reinterpret_cast<const float4 *>(state + s_off);

  for (int t = 0; t < n; t++) {
    float dec = decay[(size_t)t * v_heads + h];
    float b = beta[(size_t)t * v_heads + h];
    float vt = vv[((size_t)t * v_heads + h) * 128 + v];
    float4 kv = *reinterpret_cast<const float4 *>(kn + ((size_t)t * k_heads + g) * 128 + lane * 4);
    float a0 = sv.x * dec, a1 = sv.y * dec, a2 = sv.z * dec, a3 = sv.w * dec;
    float kdot = warp_sum32(a0 * kv.x + a1 * kv.y + a2 * kv.z + a3 * kv.w);
    float delta = (vt - kdot) * b;
    sv.x = a0 + kv.x * delta;
    sv.y = a1 + kv.y * delta;
    sv.z = a2 + kv.z * delta;
    sv.w = a3 + kv.w * delta;
    if (!COMMIT) {
      float4 qv = *reinterpret_cast<const float4 *>(qn + ((size_t)t * k_heads + g) * 128 + lane * 4);
      float out_v = warp_sum32(sv.x * qv.x + sv.y * qv.y + sv.z * qv.z + sv.w * qv.w);
      if (lane == 0) {
        o[((size_t)t * v_heads + h) * 128 + v] = out_v;
      }
    }
  }
  if (COMMIT) {
    *reinterpret_cast<float4 *>(state + s_off) = sv;
  }
}

// --- Fused HC Mixing Kernels for Small-N (cuts 325 launches/round + hc_up DRAM traffic) ---
template <int N>
__global__ void hc_down_silu_inject_small_n_kernel(
    float * __restrict__ hc_lo,
    float * __restrict__ hc_inject,
    const uint32_t * __restrict__ down_codes,
    const __half * __restrict__ down_scales,
    const __nv_bfloat16 * __restrict__ inject_w,
    const float * __restrict__ hc_xn,
    int lr, int hc, int hc_dim, int blocks_down,
    int xn_stride, int lo_stride, int inj_stride) {
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  float inv_hc = 1.0f / (float)hc;

  if ((int)blockIdx.x < blocks_down) {
    int r0 = ((int)blockIdx.x * 4 + warp) * 4;
    if (r0 >= lr) return;
    int words = hc_dim >> 3;
    int groups = hc_dim >> 5;
    int r1 = (r0 + 1 < lr) ? (r0 + 1) : r0;
    int r2 = (r0 + 2 < lr) ? (r0 + 2) : r0;
    int r3 = (r0 + 3 < lr) ? (r0 + 3) : r0;
    const uint32_t *wr0 = down_codes + (size_t)r0 * words;
    const uint32_t *wr1 = down_codes + (size_t)r1 * words;
    const uint32_t *wr2 = down_codes + (size_t)r2 * words;
    const uint32_t *wr3 = down_codes + (size_t)r3 * words;
    const __half *sr0 = down_scales + (size_t)r0 * groups;
    const __half *sr1 = down_scales + (size_t)r1 * groups;
    const __half *sr2 = down_scales + (size_t)r2 * groups;
    const __half *sr3 = down_scales + (size_t)r3 * groups;

    float acc0[N], acc1[N], acc2[N], acc3[N];
    #pragma unroll
    for (int t = 0; t < N; t++) { acc0[t] = 0.f; acc1[t] = 0.f; acc2[t] = 0.f; acc3[t] = 0.f; }

    for (int c0 = lane * 16; c0 < hc_dim; c0 += 512) {
      int wi = c0 >> 3;
      int gi = c0 >> 5;
      uint32_t a0w = wr0[wi], b0w = wr0[wi + 1]; float s0 = __half2float(sr0[gi]);
      uint32_t a1w = wr1[wi], b1w = wr1[wi + 1]; float s1 = __half2float(sr1[gi]);
      uint32_t a2w = wr2[wi], b2w = wr2[wi + 1]; float s2 = __half2float(sr2[gi]);
      uint32_t a3w = wr3[wi], b3w = wr3[wi + 1]; float s3 = __half2float(sr3[gi]);
      #pragma unroll
      for (int t = 0; t < N; t++) {
        const float4 *xp = reinterpret_cast<const float4 *>(hc_xn + (size_t)t * xn_stride + c0);
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float sum8 = 8.0f * (x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w
                           + x2.x + x2.y + x2.z + x2.w + x3.x + x3.y + x3.z + x3.w);
        acc0[t] += q4_dot16_x(a0w, b0w, s0, x0, x1, x2, x3, sum8);
        acc1[t] += q4_dot16_x(a1w, b1w, s1, x0, x1, x2, x3, sum8);
        acc2[t] += q4_dot16_x(a2w, b2w, s2, x0, x1, x2, x3, sum8);
        acc3[t] += q4_dot16_x(a3w, b3w, s3, x0, x1, x2, x3, sum8);
      }
    }
    auto scale_silu = [&](float v) -> float {
      float z = v * inv_hc;
      return z / (1.0f + __expf(-z));
    };
    #pragma unroll
    for (int t = 0; t < N; t++) {
      float v0 = warp_sum32(acc0[t]);
      float v1 = warp_sum32(acc1[t]);
      float v2 = warp_sum32(acc2[t]);
      float v3 = warp_sum32(acc3[t]);
      if (lane == 0) {
        float *yt = hc_lo + (size_t)t * lo_stride;
        yt[r0] = scale_silu(v0);
        if (r0 + 1 < lr) yt[r0 + 1] = scale_silu(v1);
        if (r0 + 2 < lr) yt[r0 + 2] = scale_silu(v2);
        if (r0 + 3 < lr) yt[r0 + 3] = scale_silu(v3);
      }
    }
  } else {
    int r = (int)blockIdx.x - blocks_down;
    const __nv_bfloat16 *wr = inject_w + (size_t)r * hc_dim;
    float acc[N];
    #pragma unroll
    for (int t = 0; t < N; t++) acc[t] = 0.0f;
    for (int c0 = tid * 8; c0 < hc_dim; c0 += 1024) {
      uint4 pack = *reinterpret_cast<const uint4 *>(wr + c0);
      const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&pack);
      float2 v0 = __bfloat1622float2(b2[0]);
      float2 v1 = __bfloat1622float2(b2[1]);
      float2 v2 = __bfloat1622float2(b2[2]);
      float2 v3 = __bfloat1622float2(b2[3]);
      #pragma unroll
      for (int t = 0; t < N; t++) {
        const float4 *xp = reinterpret_cast<const float4 *>(hc_xn + (size_t)t * xn_stride + c0);
        float4 a0 = xp[0], a1 = xp[1];
        acc[t] += v0.x * a0.x + v0.y * a0.y + v1.x * a0.z + v1.y * a0.w
                + v2.x * a1.x + v2.y * a1.y + v3.x * a1.z + v3.y * a1.w;
      }
    }
    __shared__ float sm[N][4];
    #pragma unroll
    for (int t = 0; t < N; t++) {
      float s = warp_sum32(acc[t]);
      if (lane == 0) sm[t][warp] = s;
    }
    __syncthreads();
    if (warp == 0 && lane < N) {
      float tot = sm[lane][0] + sm[lane][1] + sm[lane][2] + sm[lane][3];
      float z = tot * inv_hc;
      hc_inject[(size_t)lane * inj_stride + r] = 2.0f / (1.0f + __expf(-z));
    }
  }
}

__device__ __forceinline__ float q4_dot8_x(uint32_t w, float sc, float4 x0, float4 x1, float sum8) {
  float d = (float)((w >>  0) & 15u) * x0.x + (float)((w >>  4) & 15u) * x0.y
          + (float)((w >>  8) & 15u) * x0.z + (float)((w >> 12) & 15u) * x0.w
          + (float)((w >> 16) & 15u) * x1.x + (float)((w >> 20) & 15u) * x1.y
          + (float)((w >> 24) & 15u) * x1.z + (float)((w >> 28) & 15u) * x1.w;
  return (d - sum8) * sc;
}

template <int N>
__global__ void hc_up_weighted_mean_small_n_kernel(
    float * __restrict__ out,
    const uint32_t * __restrict__ up_codes,
    const __half * __restrict__ up_scales,
    const float * __restrict__ hc_lo,
    const float * __restrict__ hc_xn,
    int hc, int hidden, int lr, int lo_stride, int xn_stride, int out_stride) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int d = blockIdx.x * 4 + warp;
  if (d >= hidden) return;

  int words = lr >> 3;
  int groups = lr >> 5;
  float inv_hc = 1.0f / (float)hc;
  float mean_acc[N];
  #pragma unroll
  for (int t = 0; t < N; t++) mean_acc[t] = 0.0f;

  if (lr == 256) {
    float4 lx0[N], lx1[N];
    float lsum8[N];
    int c0 = lane * 8;
    #pragma unroll
    for (int t = 0; t < N; t++) {
      const float4 *lp = reinterpret_cast<const float4 *>(hc_lo + (size_t)t * lo_stride + c0);
      lx0[t] = lp[0];
      lx1[t] = lp[1];
      lsum8[t] = 8.0f * (lx0[t].x + lx0[t].y + lx0[t].z + lx0[t].w
                       + lx1[t].x + lx1[t].y + lx1[t].z + lx1[t].w);
    }
    int gi = lane >> 2;
    for (int g = 0; g < hc; g++) {
      int row = g * hidden + d;
      uint32_t w = up_codes[(size_t)row * words + lane];
      float sc = __half2float(up_scales[(size_t)row * groups + gi]);
      #pragma unroll
      for (int t = 0; t < N; t++) {
        float gl = warp_sum32(q4_dot8_x(w, sc, lx0[t], lx1[t], lsum8[t]));
        if (lane == 0) {
          float xn_v = hc_xn[(size_t)t * xn_stride + g * hidden + d];
          mean_acc[t] += xn_v / (1.0f + __expf(-gl));
        }
      }
    }
  } else {
    for (int g = 0; g < hc; g++) {
      int row = g * hidden + d;
      const uint32_t *wr = up_codes + (size_t)row * words;
      const __half *sr = up_scales + (size_t)row * groups;
      float acc[N];
      #pragma unroll
      for (int t = 0; t < N; t++) acc[t] = 0.0f;
      for (int c0 = lane * 8; c0 < lr; c0 += 256) {
        uint32_t w = wr[c0 >> 3];
        float sc = __half2float(sr[c0 >> 5]);
        #pragma unroll
        for (int t = 0; t < N; t++) {
          const float4 *lp = reinterpret_cast<const float4 *>(hc_lo + (size_t)t * lo_stride + c0);
          float4 x0 = lp[0], x1 = lp[1];
          float s8 = 8.0f * (x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w);
          acc[t] += q4_dot8_x(w, sc, x0, x1, s8);
        }
      }
      #pragma unroll
      for (int t = 0; t < N; t++) {
        float gl = warp_sum32(acc[t]);
        if (lane == 0) {
          float xn_v = hc_xn[(size_t)t * xn_stride + g * hidden + d];
          mean_acc[t] += xn_v / (1.0f + __expf(-gl));
        }
      }
    }
  }
  if (lane == 0) {
    #pragma unroll
    for (int t = 0; t < N; t++) {
      out[(size_t)t * out_stride + d] = mean_acc[t] * inv_hc;
    }
  }
}

// --- Fused Shared Expert Kernels for Small-N (cuts 80 launches/round + s_gu/s_out DRAM) ---
template <int N>
__global__ void shared_swiglu_small_n_kernel(
    float * __restrict__ s_h,
    const uint32_t * __restrict__ gu_codes,
    const __half * __restrict__ gu_scales,
    const float * __restrict__ x,
    int shared, int hidden, int x_stride, int h_stride) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int r0 = (blockIdx.x * 4 + warp) * 2;
  if (r0 >= shared) return;
  int r1 = (r0 + 1 < shared) ? (r0 + 1) : r0;

  int words = hidden >> 3;
  int groups = hidden >> 5;
  const uint32_t *g0w = gu_codes + (size_t)r0 * words;
  const uint32_t *g1w = gu_codes + (size_t)r1 * words;
  const uint32_t *u0w = gu_codes + (size_t)(shared + r0) * words;
  const uint32_t *u1w = gu_codes + (size_t)(shared + r1) * words;
  const __half *g0s = gu_scales + (size_t)r0 * groups;
  const __half *g1s = gu_scales + (size_t)r1 * groups;
  const __half *u0s = gu_scales + (size_t)(shared + r0) * groups;
  const __half *u1s = gu_scales + (size_t)(shared + r1) * groups;

  float ga0[N], ga1[N], ua0[N], ua1[N];
  #pragma unroll
  for (int t = 0; t < N; t++) { ga0[t] = 0.f; ga1[t] = 0.f; ua0[t] = 0.f; ua1[t] = 0.f; }

  for (int c0 = lane * 16; c0 < hidden; c0 += 512) {
    int wi = c0 >> 3;
    int gi = c0 >> 5;
    uint32_t gw0a = g0w[wi], gw0b = g0w[wi + 1]; float gs0 = __half2float(g0s[gi]);
    uint32_t gw1a = g1w[wi], gw1b = g1w[wi + 1]; float gs1 = __half2float(g1s[gi]);
    uint32_t uw0a = u0w[wi], uw0b = u0w[wi + 1]; float us0 = __half2float(u0s[gi]);
    uint32_t uw1a = u1w[wi], uw1b = u1w[wi + 1]; float us1 = __half2float(u1s[gi]);
    #pragma unroll
    for (int t = 0; t < N; t++) {
      const float4 *xp = reinterpret_cast<const float4 *>(x + (size_t)t * x_stride + c0);
      float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      float sum8 = 8.0f * (x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w
                         + x2.x + x2.y + x2.z + x2.w + x3.x + x3.y + x3.z + x3.w);
      ga0[t] += q4_dot16_x(gw0a, gw0b, gs0, x0, x1, x2, x3, sum8);
      ga1[t] += q4_dot16_x(gw1a, gw1b, gs1, x0, x1, x2, x3, sum8);
      ua0[t] += q4_dot16_x(uw0a, uw0b, us0, x0, x1, x2, x3, sum8);
      ua1[t] += q4_dot16_x(uw1a, uw1b, us1, x0, x1, x2, x3, sum8);
    }
  }
  #pragma unroll
  for (int t = 0; t < N; t++) {
    float gv0 = warp_sum32(ga0[t]), uv0 = warp_sum32(ua0[t]);
    float gv1 = warp_sum32(ga1[t]), uv1 = warp_sum32(ua1[t]);
    if (lane == 0) {
      float *ht = s_h + (size_t)t * h_stride;
      ht[r0] = (gv0 / (1.0f + __expf(-gv0))) * uv0;
      if (r0 + 1 < shared) ht[r0 + 1] = (gv1 / (1.0f + __expf(-gv1))) * uv1;
    }
  }
}

template <int N>
__global__ void shared_down_write_small_n_kernel(
    float * __restrict__ block_out,
    const uint32_t * __restrict__ dn_codes,
    const __half * __restrict__ dn_scales,
    const float * __restrict__ router,
    const float * __restrict__ s_h,
    int hidden, int shared, int gate_idx,
    int router_stride, int h_stride, int y_stride) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int r0 = (blockIdx.x * 4 + warp) * 4;
  if (r0 >= hidden) return;
  int r1 = (r0 + 1 < hidden) ? (r0 + 1) : r0;
  int r2 = (r0 + 2 < hidden) ? (r0 + 2) : r0;
  int r3 = (r0 + 3 < hidden) ? (r0 + 3) : r0;

  int words = shared >> 3;
  int groups = shared >> 5;
  const uint32_t *wr0 = dn_codes + (size_t)r0 * words;
  const uint32_t *wr1 = dn_codes + (size_t)r1 * words;
  const uint32_t *wr2 = dn_codes + (size_t)r2 * words;
  const uint32_t *wr3 = dn_codes + (size_t)r3 * words;
  const __half *sr0 = dn_scales + (size_t)r0 * groups;
  const __half *sr1 = dn_scales + (size_t)r1 * groups;
  const __half *sr2 = dn_scales + (size_t)r2 * groups;
  const __half *sr3 = dn_scales + (size_t)r3 * groups;

  float acc0[N], acc1[N], acc2[N], acc3[N];
  #pragma unroll
  for (int t = 0; t < N; t++) { acc0[t] = 0.f; acc1[t] = 0.f; acc2[t] = 0.f; acc3[t] = 0.f; }

  for (int c0 = lane * 16; c0 < shared; c0 += 512) {
    int wi = c0 >> 3;
    int gi = c0 >> 5;
    uint32_t a0w = wr0[wi], b0w = wr0[wi + 1]; float s0 = __half2float(sr0[gi]);
    uint32_t a1w = wr1[wi], b1w = wr1[wi + 1]; float s1 = __half2float(sr1[gi]);
    uint32_t a2w = wr2[wi], b2w = wr2[wi + 1]; float s2 = __half2float(sr2[gi]);
    uint32_t a3w = wr3[wi], b3w = wr3[wi + 1]; float s3 = __half2float(sr3[gi]);
    #pragma unroll
    for (int t = 0; t < N; t++) {
      const float4 *hp = reinterpret_cast<const float4 *>(s_h + (size_t)t * h_stride + c0);
      float4 h0 = hp[0], h1 = hp[1], h2 = hp[2], h3 = hp[3];
      float sum8 = 8.0f * (h0.x + h0.y + h0.z + h0.w + h1.x + h1.y + h1.z + h1.w
                         + h2.x + h2.y + h2.z + h2.w + h3.x + h3.y + h3.z + h3.w);
      acc0[t] += q4_dot16_x(a0w, b0w, s0, h0, h1, h2, h3, sum8);
      acc1[t] += q4_dot16_x(a1w, b1w, s1, h0, h1, h2, h3, sum8);
      acc2[t] += q4_dot16_x(a2w, b2w, s2, h0, h1, h2, h3, sum8);
      acc3[t] += q4_dot16_x(a3w, b3w, s3, h0, h1, h2, h3, sum8);
    }
  }
  #pragma unroll
  for (int t = 0; t < N; t++) {
    float v0 = warp_sum32(acc0[t]);
    float v1 = warp_sum32(acc1[t]);
    float v2 = warp_sum32(acc2[t]);
    float v3 = warp_sum32(acc3[t]);
    if (lane == 0) {
      float g = 1.0f / (1.0f + __expf(-router[(size_t)t * router_stride + gate_idx]));
      float *yt = block_out + (size_t)t * y_stride;
      yt[r0] = g * v0;
      if (r0 + 1 < hidden) yt[r0 + 1] = g * v1;
      if (r0 + 2 < hidden) yt[r0 + 2] = g * v2;
      if (r0 + 3 < hidden) yt[r0 + 3] = g * v3;
    }
  }
}

extern "C" {

void vx_q4kv_norm_rope_store(
    float *q_out,
    uint32_t *k_codes, uint16_t *k_scales,
    uint32_t *v_codes, uint16_t *v_scales,
    const float *qkvg,
    const float *q_norm, const float *k_norm,
    const float *cos_tab, const float *sin_tab,
    const int *pos_buf, int use_pos_buf, int start, int n,
    int q_heads, int kv_heads, int rot, int cos_stride,
    int qkvg_stride, float eps, void *stream) {
  if (n <= 0) return;
  dim3 grid(q_heads + kv_heads, n);
  q4kv_norm_rope_store_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
      q_out, k_codes, (__half *)k_scales, v_codes, (__half *)v_scales,
      qkvg, q_norm, k_norm, cos_tab, sin_tab, use_pos_buf ? pos_buf : nullptr, start,
      q_heads, kv_heads, rot, cos_stride, qkvg_stride, eps);
}

void vx_q4kv_decode_attn(
    float *y, float *part,
    const float *q,
    const uint32_t *k_codes, const uint16_t *k_scales,
    const uint32_t *v_codes, const uint16_t *v_scales,
    const float *qkvg,
    const int *pos_buf, const int *indices, int mode, int pos_or_nsel,
    int q_heads, int kv_heads, float scale, void *stream) {
  // mode: 0 = dense eager (pos_or_nsel = pos), 1 = dense dyn (pos_buf[0]), 2 = sparse (indices[0..pos_or_nsel])
  const int *pb = (mode == 1) ? pos_buf : nullptr;
  const int *idx = (mode == 2) ? indices : nullptr;
  int nwg = 32;
  if (mode != 1) {
    int count = (mode == 2) ? pos_or_nsel : (pos_or_nsel + 1);
    if (2 * nwg * 32 < count) nwg = 64;
  }
  cudaStream_t st = (cudaStream_t)stream;
  q4kv_decode_parts_kernel<<<dim3(q_heads, nwg), 32, 0, st>>>(
      part, q, k_codes, (const __half *)k_scales, v_codes, (const __half *)v_scales,
      pb, idx, pos_or_nsel, kv_heads, q_heads / kv_heads, nwg, scale);
  q4kv_decode_merge_kernel<<<q_heads, 256, 0, st>>>(
      y, part, qkvg, nwg, (q_heads + 2 * kv_heads) * 256);
}

void vx_q4kv_prefill_attn(
    float *y,
    const float *q,
    const uint32_t *k_codes, const uint16_t *k_scales,
    const uint32_t *v_codes, const uint16_t *v_scales,
    const float *qkvg,
    int start, int n,
    int q_heads, int kv_heads, int gate_at,
    int y_stride, int qkvg_stride, float scale, void *stream) {
  if (n <= 0) return;
  int group = q_heads / kv_heads;
  dim3 grid(n, kv_heads);
  if (group == 8) {
    q4kv_tc_prefill_attn_g8_kernel<false><<<grid, 128, 0, (cudaStream_t)stream>>>(
        y, q, k_codes, (const __half *)k_scales, v_codes, (const __half *)v_scales,
        qkvg, nullptr, start, 0, q_heads, kv_heads, 0, 0, 0, gate_at,
        y_stride, qkvg_stride, scale);
  } else {
    q4kv_prefill_attn_gqa_kernel<false><<<grid, group * 32, 0, (cudaStream_t)stream>>>(
        y, q, k_codes, (const __half *)k_scales, v_codes, (const __half *)v_scales,
        qkvg, nullptr, start, 0, q_heads, kv_heads, group, 0, 0, 0, gate_at,
        y_stride, qkvg_stride, scale);
  }
}

void vx_qsa_batch_select(
    int *sel_tokens,
    const float *idx_q,
    const float *pooled_k,
    int start, int dense_n, int n_sparse,
    int idx_q_heads, int cr, int group_budget, int sel_stride, void *stream) {
  if (n_sparse <= 0) return;
  qsa_batch_select_kernel<<<n_sparse, 256, 0, (cudaStream_t)stream>>>(
      sel_tokens, idx_q, pooled_k, start, dense_n, idx_q_heads, cr, group_budget, sel_stride);
}

void vx_q4kv_sparse_prefill_attn(
    float *y,
    const float *q,
    const uint32_t *k_codes, const uint16_t *k_scales,
    const uint32_t *v_codes, const uint16_t *v_scales,
    const float *qkvg,
    const int *sel_tokens,
    int start, int dense_n, int n_sparse,
    int q_heads, int kv_heads, int cr, int group_budget, int sel_stride,
    int gate_at, int y_stride, int qkvg_stride, float scale, void *stream) {
  if (n_sparse <= 0) return;
  int group = q_heads / kv_heads;
  dim3 grid(n_sparse, kv_heads);
  if (group == 8) {
    q4kv_tc_prefill_attn_g8_kernel<true><<<grid, 128, 0, (cudaStream_t)stream>>>(
        y, q, k_codes, (const __half *)k_scales, v_codes, (const __half *)v_scales,
        qkvg, sel_tokens, start, dense_n, q_heads, kv_heads, cr, group_budget, sel_stride,
        gate_at, y_stride, qkvg_stride, scale);
  } else {
    q4kv_prefill_attn_gqa_kernel<true><<<grid, group * 32, 0, (cudaStream_t)stream>>>(
        y, q, k_codes, (const __half *)k_scales, v_codes, (const __half *)v_scales,
        qkvg, sel_tokens, start, dense_n, q_heads, kv_heads, group, cr, group_budget, sel_stride,
        gate_at, y_stride, qkvg_stride, scale);
  }
}

void vx_f16kv_sparse_prefill_attn(
    float *y,
    const float *q,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    const float *qkvg,
    const int *sel_tokens,
    int start, int dense_n, int n_sparse,
    int q_heads, int kv_heads, int cr, int group_budget, int sel_stride,
    int gate_at, int y_stride, int qkvg_stride, float scale, void *stream) {
  if (n_sparse <= 0) return;
  int group = q_heads / kv_heads;
  dim3 grid(n_sparse, kv_heads);
  f16kv_sparse_prefill_attn_gqa_kernel<<<grid, group * 32, 0, (cudaStream_t)stream>>>(
      y, q, (const __half *)k_cache, (const __half *)v_cache,
      qkvg, sel_tokens, start, dense_n, q_heads, kv_heads, group, cr, group_budget, sel_stride,
      gate_at, y_stride, qkvg_stride, scale);
}

void *vx_cuda_alloc_pinned(size_t bytes) {
  void *p = nullptr;
  if (bytes == 0) bytes = 64;
  if (cudaHostAlloc(&p, bytes, cudaHostAllocDefault) == cudaSuccess) return p;
  return malloc(bytes);
}

void vx_cuda_free_pinned(void *p) {
  if (!p) return;
  if (cudaFreeHost(p) != cudaSuccess) free(p);
}

void vx_tc_moe_stream_range(
    float *block_out,
    float *e_gu,
    float *e_h,
    const float *x,
    const uint8_t *gu_codes_host,
    const uint16_t *gu_scales_host,
    const uint8_t *dn_codes_host,
    const uint16_t *dn_scales_host,
    const int *active_exps,
    const int *exp_offs,
    const int *exp_toks,
    const float *exp_wts,
    int a_start,
    int a_end,
    int inter,
    int hidden,
    int x_stride,
    int y_stride,
    int gu_stride,
    int h_stride,
    int max_positions,
    void *stream) {
  if (a_start >= a_end) return;
  cudaStream_t comp_st = (cudaStream_t)stream;

  const size_t gu_c_eb = (size_t)(2 * inter) * (size_t)(hidden / 2);
  const size_t gu_s_eb = (size_t)(2 * inter) * (size_t)(hidden / 32) * 2u;
  const size_t dn_c_eb = (size_t)hidden * (size_t)(inter / 2);
  const size_t dn_s_eb = (size_t)hidden * (size_t)(inter / 32) * 2u;
  const size_t per_exp_bytes = gu_c_eb + gu_s_eb + dn_c_eb + dn_s_eb + 1024u;

  // Conservative upper bound on per-batch index arrays (fits up to 4 experts per batch).
  int max_pos_b = 64;
  for (int a0 = a_start; a0 < a_end; a0 += 4) {
    int nb = (a0 + 4 <= a_end) ? 4 : (a_end - a0);
    int p_est = 0;
    for (int le = 0; le < nb; le++) {
      int ge = active_exps[a0 + le];
      int m = exp_offs[ge + 1] - exp_offs[ge];
      if (m > 0) p_est += ((m + 15) / 16) * 16;
    }
    if (p_est > max_pos_b) max_pos_b = p_est;
  }
  size_t max_idx_bytes = align256((size_t)max_pos_b * sizeof(int)) * 2u
                       + align256((size_t)(max_pos_b / 16 + 4) * sizeof(int))
                       + align256((size_t)max_pos_b * sizeof(float));
  g_moe_ring.ensure(per_exp_bytes, max_idx_bytes);
  const int BATCH_E = g_moe_ring.batch_e;
  const int NUM_SLOTS = g_moe_ring.num_slots;

  int half_pos = max_positions / 2;
  int b = 0;
  for (int a0 = a_start; a0 < a_end; a0 += BATCH_E) {
    int nb = (a0 + BATCH_E <= a_end) ? BATCH_E : (a_end - a0);
    int pos_total = 0;
    for (int le = 0; le < nb; le++) {
      int ge = active_exps[a0 + le];
      int m = exp_offs[ge + 1] - exp_offs[ge];
      if (m > 0) pos_total += ((m + 15) / 16) * 16;
    }
    if (pos_total == 0) continue;
    int tile_total = pos_total / 16;

    if (g_moe_ring.used[b]) {
      cudaEventSynchronize(g_moe_ring.h2d_done[b]);
      cudaStreamWaitEvent(g_moe_ring.h2d_stream, g_moe_ring.comp_done[b], 0);
    }

    size_t gu_c_bytes = (size_t)nb * gu_c_eb;
    size_t gu_s_bytes = (size_t)nb * gu_s_eb;
    size_t dn_c_bytes = (size_t)nb * dn_c_eb;
    size_t dn_s_bytes = (size_t)nb * dn_s_eb;

    size_t off_guc = 0;
    size_t off_gus = align256(off_guc + gu_c_bytes);
    size_t off_dnc = align256(off_gus + gu_s_bytes);
    size_t off_dns = align256(off_dnc + dn_c_bytes);
    size_t off_rows = align256(off_dns + dn_s_bytes);
    size_t off_ident = align256(off_rows + (size_t)pos_total * sizeof(int));
    size_t off_bases = align256(off_ident + (size_t)pos_total * sizeof(int));
    size_t off_wts = align256(off_bases + (size_t)tile_total * sizeof(int));
    size_t total_bytes = off_wts + (size_t)pos_total * sizeof(float);

    uint8_t *hp = g_moe_ring.h_pin[b];
    int *h_rows = (int *)(hp + off_rows);
    int *h_ident = (int *)(hp + off_ident);
    int *h_bases = (int *)(hp + off_bases);
    float *h_wts = (float *)(hp + off_wts);

    // Pack only the active (non-zero) experts in this batch contiguously into pinned staging.
    int pos = 0, tile = 0;
    for (int le = 0; le < nb; le++) {
      int ge = active_exps[a0 + le];
      memcpy(hp + off_guc + (size_t)le * gu_c_eb, gu_codes_host + (size_t)ge * gu_c_eb, gu_c_eb);
      memcpy(hp + off_gus + (size_t)le * gu_s_eb, (const uint8_t *)gu_scales_host + (size_t)ge * gu_s_eb, gu_s_eb);
      memcpy(hp + off_dnc + (size_t)le * dn_c_eb, dn_codes_host + (size_t)ge * dn_c_eb, dn_c_eb);
      memcpy(hp + off_dns + (size_t)le * dn_s_eb, (const uint8_t *)dn_scales_host + (size_t)ge * dn_s_eb, dn_s_eb);

      int es = exp_offs[ge];
      int ee = exp_offs[ge + 1];
      int m = ee - es;
      if (m <= 0) continue;
      for (int j = 0; j < m; j++) {
        h_rows[pos] = exp_toks[es + j];
        h_ident[pos] = pos;
        h_wts[pos] = exp_wts[es + j];
        pos++;
      }
      int padded = ((m + 15) / 16) * 16;
      for (int j = m; j < padded; j++) {
        h_rows[pos] = -1;
        h_ident[pos] = -1;
        h_wts[pos] = 0.0f;
        pos++;
      }
      int nt = padded / 16;
      for (int j = 0; j < nt; j++) {
        h_bases[tile++] = le;
      }
    }

    uint8_t *dp = g_moe_ring.d_buf[b];
    cudaMemcpyAsync(dp, hp, total_bytes, cudaMemcpyHostToDevice, g_moe_ring.h2d_stream);
    cudaEventRecord(g_moe_ring.h2d_done[b], g_moe_ring.h2d_stream);

    cudaStreamWaitEvent(comp_st, g_moe_ring.h2d_done[b], 0);
    float *e_gu_slot = (b == 1 && pos_total <= half_pos) ? (e_gu + (size_t)half_pos * gu_stride) : e_gu;
    float *e_h_slot = (b == 1 && pos_total <= half_pos) ? (e_h + (size_t)half_pos * h_stride) : e_h;

    const uint32_t *d_guc = (const uint32_t *)(dp + off_guc);
    const __half *d_gus = (const __half *)(dp + off_gus);
    const uint32_t *d_dnc = (const uint32_t *)(dp + off_dnc);
    const __half *d_dns = (const __half *)(dp + off_dns);
    const int *d_rows = (const int *)(dp + off_rows);
    const int *d_ident = (const int *)(dp + off_ident);
    const int *d_bases = (const int *)(dp + off_bases);
    const float *d_wts = (const float *)(dp + off_wts);

    dim3 grid_gu((2 * inter + 63) / 64, tile_total);
    q4_mma_moe16_kernel<0><<<grid_gu, 128, 0, comp_st>>>(
        e_gu_slot, d_guc, d_gus, x, d_rows, d_bases, nullptr, nullptr,
        2 * inter, 2 * inter, hidden, x_stride, gu_stride);

    int threads = (inter <= 256) ? inter : 256;
    silu_mul_live_kernel<<<pos_total, threads, 0, comp_st>>>(
        e_h_slot, e_gu_slot, d_ident, pos_total, inter, gu_stride, h_stride);

    dim3 grid_dn((hidden + 63) / 64, tile_total);
    q4_mma_moe16_kernel<1><<<grid_dn, 128, 0, comp_st>>>(
        block_out, d_dnc, d_dns, e_h_slot, d_ident, d_bases, d_rows, d_wts,
        hidden, hidden, inter, h_stride, y_stride);

    cudaEventRecord(g_moe_ring.comp_done[b], comp_st);
    g_moe_ring.used[b] = true;
    b = (NUM_SLOTS > 1) ? (b ^ 1) : 0;
  }
}

void vx_tc_moe_stream_range_pinned(
    float *block_out,
    float *e_gu,
    float *e_h,
    const float *x,
    const uint8_t *pinned_base,
    const int *active_exps,
    const int *exp_offs,
    const int *exp_toks,
    const float *exp_wts,
    int a_start,
    int a_end,
    int inter,
    int hidden,
    int x_stride,
    int y_stride,
    int gu_stride,
    int h_stride,
    int max_positions,
    void *stream) {
  if (a_start >= a_end || !pinned_base) return;
  cudaStream_t comp_st = (cudaStream_t)stream;

  const size_t gu_c_eb = (size_t)(2 * inter) * (size_t)(hidden / 2);
  const size_t gu_s_eb = (size_t)(2 * inter) * (size_t)(hidden / 32) * 2u;
  const size_t dn_c_eb = (size_t)hidden * (size_t)(inter / 2);
  const size_t dn_s_eb = (size_t)hidden * (size_t)(inter / 32) * 2u;
  const size_t exp_eb = gu_c_eb + gu_s_eb + dn_c_eb + dn_s_eb;
  const size_t per_exp_bytes = exp_eb + 1024u;

  int max_pos_b = 64;
  for (int a0 = a_start; a0 < a_end; a0 += 4) {
    int nb = (a0 + 4 <= a_end) ? 4 : (a_end - a0);
    int p_est = 0;
    for (int le = 0; le < nb; le++) {
      int ge = active_exps[a0 + le];
      int m = exp_offs[ge + 1] - exp_offs[ge];
      if (m > 0) p_est += ((m + 15) / 16) * 16;
    }
    if (p_est > max_pos_b) max_pos_b = p_est;
  }
  size_t max_idx_bytes = align256((size_t)max_pos_b * sizeof(int)) * 2u
                       + align256((size_t)(max_pos_b / 16 + 4) * sizeof(int))
                       + align256((size_t)max_pos_b * sizeof(float));
  g_moe_ring.ensure(per_exp_bytes, max_idx_bytes);
  const int BATCH_E = g_moe_ring.batch_e;
  const int NUM_SLOTS = g_moe_ring.num_slots;

  int half_pos = max_positions / 2;
  int b = 0;
  for (int a0 = a_start; a0 < a_end; a0 += BATCH_E) {
    int nb = (a0 + BATCH_E <= a_end) ? BATCH_E : (a_end - a0);
    int pos_total = 0;
    for (int le = 0; le < nb; le++) {
      int ge = active_exps[a0 + le];
      int m = exp_offs[ge + 1] - exp_offs[ge];
      if (m > 0) pos_total += ((m + 15) / 16) * 16;
    }
    if (pos_total == 0) continue;
    int tile_total = pos_total / 16;

    if (g_moe_ring.used[b]) {
      cudaEventSynchronize(g_moe_ring.h2d_done[b]);
      cudaStreamWaitEvent(g_moe_ring.h2d_stream, g_moe_ring.comp_done[b], 0);
    }

    size_t gu_c_bytes = (size_t)nb * gu_c_eb;
    size_t gu_s_bytes = (size_t)nb * gu_s_eb;
    size_t dn_c_bytes = (size_t)nb * dn_c_eb;
    size_t dn_s_bytes = (size_t)nb * dn_s_eb;

    size_t off_guc = 0;
    size_t off_gus = align256(off_guc + gu_c_bytes);
    size_t off_dnc = align256(off_gus + gu_s_bytes);
    size_t off_dns = align256(off_dnc + dn_c_bytes);
    size_t off_rows = align256(off_dns + dn_s_bytes);
    size_t off_ident = align256(off_rows + (size_t)pos_total * sizeof(int));
    size_t off_bases = align256(off_ident + (size_t)pos_total * sizeof(int));
    size_t off_wts = align256(off_bases + (size_t)tile_total * sizeof(int));
    size_t total_bytes = off_wts + (size_t)pos_total * sizeof(float);

    uint8_t *hp = g_moe_ring.h_pin[b];
    uint8_t *dp = g_moe_ring.d_buf[b];
    int *h_rows = (int *)(hp + off_rows);
    int *h_ident = (int *)(hp + off_ident);
    int *h_bases = (int *)(hp + off_bases);
    float *h_wts = (float *)(hp + off_wts);

    // Zero-copy DirectDMA from pinned_base straight to device buffer (no host memcpy!).
    int pos = 0, tile = 0;
    for (int le = 0; le < nb; le++) {
      int ge = active_exps[a0 + le];
      const uint8_t *ep = pinned_base + (size_t)ge * exp_eb;
      cudaMemcpyAsync(dp + off_guc + (size_t)le * gu_c_eb, ep, gu_c_eb, cudaMemcpyHostToDevice, g_moe_ring.h2d_stream);
      cudaMemcpyAsync(dp + off_gus + (size_t)le * gu_s_eb, ep + gu_c_eb, gu_s_eb, cudaMemcpyHostToDevice, g_moe_ring.h2d_stream);
      cudaMemcpyAsync(dp + off_dnc + (size_t)le * dn_c_eb, ep + gu_c_eb + gu_s_eb, dn_c_eb, cudaMemcpyHostToDevice, g_moe_ring.h2d_stream);
      cudaMemcpyAsync(dp + off_dns + (size_t)le * dn_s_eb, ep + gu_c_eb + gu_s_eb + dn_c_eb, dn_s_eb, cudaMemcpyHostToDevice, g_moe_ring.h2d_stream);

      int es = exp_offs[ge];
      int ee = exp_offs[ge + 1];
      int m = ee - es;
      if (m <= 0) continue;
      for (int j = 0; j < m; j++) {
        h_rows[pos] = exp_toks[es + j];
        h_ident[pos] = pos;
        h_wts[pos] = exp_wts[es + j];
        pos++;
      }
      int padded = ((m + 15) / 16) * 16;
      for (int j = m; j < padded; j++) {
        h_rows[pos] = -1;
        h_ident[pos] = -1;
        h_wts[pos] = 0.0f;
        pos++;
      }
      int nt = padded / 16;
      for (int j = 0; j < nt; j++) {
        h_bases[tile++] = le;
      }
    }
    cudaMemcpyAsync(dp + off_rows, hp + off_rows, total_bytes - off_rows, cudaMemcpyHostToDevice, g_moe_ring.h2d_stream);
    cudaEventRecord(g_moe_ring.h2d_done[b], g_moe_ring.h2d_stream);

    cudaStreamWaitEvent(comp_st, g_moe_ring.h2d_done[b], 0);
    float *e_gu_slot = (b == 1 && pos_total <= half_pos) ? (e_gu + (size_t)half_pos * gu_stride) : e_gu;
    float *e_h_slot = (b == 1 && pos_total <= half_pos) ? (e_h + (size_t)half_pos * h_stride) : e_h;

    const uint32_t *d_guc = (const uint32_t *)(dp + off_guc);
    const __half *d_gus = (const __half *)(dp + off_gus);
    const uint32_t *d_dnc = (const uint32_t *)(dp + off_dnc);
    const __half *d_dns = (const __half *)(dp + off_dns);
    const int *d_rows = (const int *)(dp + off_rows);
    const int *d_ident = (const int *)(dp + off_ident);
    const int *d_bases = (const int *)(dp + off_bases);
    const float *d_wts = (const float *)(dp + off_wts);

    dim3 grid_gu((2 * inter + 63) / 64, tile_total);
    q4_mma_moe16_kernel<0><<<grid_gu, 128, 0, comp_st>>>(
        e_gu_slot, d_guc, d_gus, x, d_rows, d_bases, nullptr, nullptr,
        2 * inter, 2 * inter, hidden, x_stride, gu_stride);

    int threads = (inter <= 256) ? inter : 256;
    silu_mul_live_kernel<<<pos_total, threads, 0, comp_st>>>(
        e_h_slot, e_gu_slot, d_ident, pos_total, inter, gu_stride, h_stride);

    dim3 grid_dn((hidden + 63) / 64, tile_total);
    q4_mma_moe16_kernel<1><<<grid_dn, 128, 0, comp_st>>>(
        block_out, d_dnc, d_dns, e_h_slot, d_ident, d_bases, d_rows, d_wts,
        hidden, hidden, inter, h_stride, y_stride);

    cudaEventRecord(g_moe_ring.comp_done[b], comp_st);
    g_moe_ring.used[b] = true;
    b = (NUM_SLOTS > 1) ? (b ^ 1) : 0;
  }
}

int64_t vx_cuda_free_mem(void) {
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
  return (int64_t)free_b;
}

void vx_tc_mm_q4_dense(
    float *y, const uint32_t *w, const uint16_t *scales, const float *x,
    int n, int rows, int cols, int x_stride, int y_stride, void *stream) {
  if (n <= 0 || rows <= 0) return;
  dim3 grid((rows + 63) / 64, (n + 31) / 32);
  q4_mma_dense32_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
      y, w, (const __half *)scales, x, n, rows, cols, x_stride, y_stride);
}

void vx_silu_mul_live_inplace(
    float *gu, const int *ident, int positions, int inter, int gu_stride, void *stream) {
  if (positions <= 0 || inter <= 0) return;
  int threads = (inter <= 256) ? inter : 256;
  silu_mul_live_kernel<<<positions, threads, 0, (cudaStream_t)stream>>>(
      gu, gu, ident, positions, inter, gu_stride, gu_stride);
}

void vx_tc_mm_q4_moe(
    float *y, const uint32_t *w, const uint16_t *scales, const float *x,
    const int *list, const int *bases, int stride, int rows, int cols,
    int x_stride, int y_stride, int tiles, void *stream) {
  if (tiles <= 0 || rows <= 0) return;
  dim3 grid((rows + 63) / 64, tiles);
  q4_mma_moe16_kernel<0><<<grid, 128, 0, (cudaStream_t)stream>>>(
      y, w, (const __half *)scales, x, list, bases, nullptr, nullptr, stride, rows, cols, x_stride, y_stride);
}

void vx_tc_moe_down_q4_accum(
    float *block_out, const uint32_t *w, const uint16_t *scales, const float *h,
    const int *ident, const int *bases, const int *out_toks, const float *out_wts,
    int stride, int rows, int cols, int x_stride, int y_stride, int tiles, void *stream) {
  if (tiles <= 0 || rows <= 0) return;
  dim3 grid((rows + 63) / 64, tiles);
  q4_mma_moe16_kernel<1><<<grid, 128, 0, (cudaStream_t)stream>>>(
      block_out, w, (const __half *)scales, h, ident, bases, out_toks, out_wts, stride, rows, cols, x_stride, y_stride);
}

void vx_tc_mm_bf16_dense(
    float *y, const uint16_t *w, const float *x,
    int n, int rows, int cols, int x_stride, int y_stride, void *stream) {
  if (n <= 0 || rows <= 0) return;
  if (rows <= 16) {
    dim3 grid(n, rows);
    bf16_small_rows_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        y, (const __nv_bfloat16 *)w, x, n, rows, cols, x_stride, y_stride);
  } else {
    dim3 grid((rows + 63) / 64, (n + 31) / 32);
    bf16_mma_dense32_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        y, (const __nv_bfloat16 *)w, x, n, rows, cols, x_stride, y_stride);
  }
}

void vx_q4_gemv_small_n(
    float *y, const uint32_t *w_codes, const uint16_t *w_scales, const float *x,
    int n, int rows, int cols, int x_stride, int y_stride, void *stream) {
  if (n <= 0 || rows <= 0) return;
  cudaStream_t st = (cudaStream_t)stream;
  int blocks = (rows + 15) / 16;
  const __half *sc = (const __half *)w_scales;
  switch (n) {
    case 1: q4_gemv_small_n_kernel<1><<<blocks, 128, 0, st>>>(y, w_codes, sc, x, rows, cols, x_stride, y_stride); break;
    case 2: q4_gemv_small_n_kernel<2><<<blocks, 128, 0, st>>>(y, w_codes, sc, x, rows, cols, x_stride, y_stride); break;
    case 3: q4_gemv_small_n_kernel<3><<<blocks, 128, 0, st>>>(y, w_codes, sc, x, rows, cols, x_stride, y_stride); break;
    case 4: q4_gemv_small_n_kernel<4><<<blocks, 128, 0, st>>>(y, w_codes, sc, x, rows, cols, x_stride, y_stride); break;
    case 5: q4_gemv_small_n_kernel<5><<<blocks, 128, 0, st>>>(y, w_codes, sc, x, rows, cols, x_stride, y_stride); break;
    case 6: q4_gemv_small_n_kernel<6><<<blocks, 128, 0, st>>>(y, w_codes, sc, x, rows, cols, x_stride, y_stride); break;
    default:
      vx_tc_mm_q4_dense(y, w_codes, w_scales, x, n, rows, cols, x_stride, y_stride, stream);
      break;
  }
}

void vx_bf16_gemv_small_n(
    float *y, const uint16_t *w_bf16, const float *x,
    int n, int rows, int cols, int x_stride, int y_stride, void *stream) {
  if (n <= 0 || rows <= 0) return;
  cudaStream_t st = (cudaStream_t)stream;
  const __nv_bfloat16 *w = (const __nv_bfloat16 *)w_bf16;
  if (rows <= 16) {
    switch (n) {
      case 1: bf16_gemv_small_n_tall_kernel<1><<<rows, 256, 0, st>>>(y, w, x, cols, x_stride, y_stride); break;
      case 2: bf16_gemv_small_n_tall_kernel<2><<<rows, 256, 0, st>>>(y, w, x, cols, x_stride, y_stride); break;
      case 3: bf16_gemv_small_n_tall_kernel<3><<<rows, 256, 0, st>>>(y, w, x, cols, x_stride, y_stride); break;
      case 4: bf16_gemv_small_n_tall_kernel<4><<<rows, 256, 0, st>>>(y, w, x, cols, x_stride, y_stride); break;
      case 5: bf16_gemv_small_n_tall_kernel<5><<<rows, 256, 0, st>>>(y, w, x, cols, x_stride, y_stride); break;
      case 6: bf16_gemv_small_n_tall_kernel<6><<<rows, 256, 0, st>>>(y, w, x, cols, x_stride, y_stride); break;
      default:
        vx_tc_mm_bf16_dense(y, w_bf16, x, n, rows, cols, x_stride, y_stride, stream);
        break;
    }
  } else {
    int blocks = (rows + 3) / 4;
    switch (n) {
      case 1: bf16_gemv_small_n_wide_kernel<1><<<blocks, 128, 0, st>>>(y, w, x, rows, cols, x_stride, y_stride); break;
      case 2: bf16_gemv_small_n_wide_kernel<2><<<blocks, 128, 0, st>>>(y, w, x, rows, cols, x_stride, y_stride); break;
      case 3: bf16_gemv_small_n_wide_kernel<3><<<blocks, 128, 0, st>>>(y, w, x, rows, cols, x_stride, y_stride); break;
      case 4: bf16_gemv_small_n_wide_kernel<4><<<blocks, 128, 0, st>>>(y, w, x, rows, cols, x_stride, y_stride); break;
      case 5: bf16_gemv_small_n_wide_kernel<5><<<blocks, 128, 0, st>>>(y, w, x, rows, cols, x_stride, y_stride); break;
      case 6: bf16_gemv_small_n_wide_kernel<6><<<blocks, 128, 0, st>>>(y, w, x, rows, cols, x_stride, y_stride); break;
      default:
        vx_tc_mm_bf16_dense(y, w_bf16, x, n, rows, cols, x_stride, y_stride, stream);
        break;
    }
  }
}

void vx_q4_mtp_eh_proj(
    float *res_hc,
    const uint32_t *fc_hid_codes, const uint16_t *fc_hid_scales,
    const float *h_norm, const float *e_proj,
    int n, int hc, int hidden, int res_stride, int h_stride, int e_stride, void *stream) {
  if (n <= 0 || hidden <= 0) return;
  cudaStream_t st = (cudaStream_t)stream;
  if (hc == 4) {
    dim3 grid((hidden + 3) / 4, (n + 1) / 2);
    q4_mtp_eh_proj_hc4_kernel<<<grid, 128, 0, st>>>(
        res_hc, fc_hid_codes, (const __half *)fc_hid_scales,
        h_norm, e_proj, n, hidden, res_stride, h_stride, e_stride);
  }
}

void vx_q4_moe_small_n(
    float *block_out, float *e_h,
    const uint32_t *gu_codes, const uint16_t *gu_scales,
    const uint32_t *dn_codes, const uint16_t *dn_scales,
    const float *x, const int *ids, const float *wts,
    int *meta_exps, uint32_t *meta_masks, float *meta_wts, int *meta_count,
    int n, int k, int inter, int hidden, int x_stride, int y_stride,
    int ids_stride, int wts_stride, void *stream) {
  if (n <= 0 || k <= 0) return;
  cudaStream_t st = (cudaStream_t)stream;
  moe_dedup_small_n_kernel<<<1, 1, 0, st>>>(
      meta_exps, meta_masks, meta_wts, meta_count, ids, wts, n, k, ids_stride, wts_stride);
  int max_active = n * k;
  q4_moe_gu_swiglu_small_n_kernel<<<dim3((inter + 7) / 8, max_active), 128, 0, st>>>(
      e_h, gu_codes, (const __half *)gu_scales, x, meta_exps, meta_masks, meta_count,
      inter, hidden, x_stride);
  q4_moe_dn_accum_small_n_kernel<<<dim3((hidden + 15) / 16, max_active), 128, 0, st>>>(
      block_out, dn_codes, (const __half *)dn_scales, e_h, meta_exps, meta_masks, meta_wts, meta_count,
      hidden, inter, y_stride);
}

void vx_q4kv_round_attn(
    float *y, float *part,
    const float *q,
    const uint32_t *k_codes, const uint16_t *k_scales,
    const uint32_t *v_codes, const uint16_t *v_scales,
    const float *qkvg,
    const int *sel_tokens, int sparse,
    int start, int t_offset, int n_tok,
    int q_heads, int kv_heads, int cr, int group_budget, int sel_stride,
    int gate_at, int y_stride, int qkvg_stride, float scale, void *stream) {
  if (n_tok <= 0) return;
  cudaStream_t st = (cudaStream_t)stream;
  int group = q_heads / kv_heads;
  int nwg = 32;
  if (sparse) {
    q4kv_round_parts_kernel<true><<<dim3(q_heads, nwg, n_tok), 32, 0, st>>>(
        part, q, k_codes, (const __half *)k_scales, v_codes, (const __half *)v_scales,
        sel_tokens, start, t_offset, q_heads, kv_heads, group, cr, group_budget, sel_stride, nwg, scale);
  } else {
    q4kv_round_parts_kernel<false><<<dim3(q_heads, nwg, n_tok), 32, 0, st>>>(
        part, q, k_codes, (const __half *)k_scales, v_codes, (const __half *)v_scales,
        nullptr, start, t_offset, q_heads, kv_heads, group, 0, 0, 0, nwg, scale);
  }
  q4kv_round_merge_kernel<<<dim3(q_heads, n_tok), 256, 0, st>>>(
      y, part, qkvg, t_offset, q_heads, nwg, gate_at, y_stride, qkvg_stride);
}

void vx_round4_dn_recur(
    float *o, float *state,
    const float *qn, const float *kn, const float *vv,
    const float *beta, const float *decay,
    int k_heads, int v_heads, int n, void *stream) {
  if (n <= 0) return;
  int group = v_heads / k_heads;
  round4_dn_recur_kernel<false><<<dim3(v_heads, 32), 128, 0, (cudaStream_t)stream>>>(
      o, state, qn, kn, vv, beta, decay, k_heads, v_heads, group, n);
}

void vx_round4_dn_commit(
    float *state,
    const float *kn, const float *vv,
    const float *beta, const float *decay,
    int k_heads, int v_heads, int count, void *stream) {
  if (count <= 0) return;
  int group = v_heads / k_heads;
  round4_dn_recur_kernel<true><<<dim3(v_heads, 32), 128, 0, (cudaStream_t)stream>>>(
      nullptr, state, nullptr, kn, vv, beta, decay, k_heads, v_heads, group, count);
}

void vx_hc_down_silu_inject_small_n(
    float *hc_lo, float *hc_inject,
    const uint32_t *down_codes, const uint16_t *down_scales,
    const uint16_t *inject_bf16, const float *hc_xn,
    int n, int lr, int hc, int hc_dim, int has_inject,
    int xn_stride, int lo_stride, int inj_stride, void *stream) {
  if (n <= 0) return;
  cudaStream_t st = (cudaStream_t)stream;
  int blocks_down = (lr + 15) / 16;
  int total_blocks = blocks_down + (has_inject ? hc : 0);
  const __half *sc = (const __half *)down_scales;
  const __nv_bfloat16 *iw = (const __nv_bfloat16 *)inject_bf16;
  switch (n) {
    case 1: hc_down_silu_inject_small_n_kernel<1><<<total_blocks, 128, 0, st>>>(hc_lo, hc_inject, down_codes, sc, iw, hc_xn, lr, hc, hc_dim, blocks_down, xn_stride, lo_stride, inj_stride); break;
    case 2: hc_down_silu_inject_small_n_kernel<2><<<total_blocks, 128, 0, st>>>(hc_lo, hc_inject, down_codes, sc, iw, hc_xn, lr, hc, hc_dim, blocks_down, xn_stride, lo_stride, inj_stride); break;
    case 3: hc_down_silu_inject_small_n_kernel<3><<<total_blocks, 128, 0, st>>>(hc_lo, hc_inject, down_codes, sc, iw, hc_xn, lr, hc, hc_dim, blocks_down, xn_stride, lo_stride, inj_stride); break;
    case 4: hc_down_silu_inject_small_n_kernel<4><<<total_blocks, 128, 0, st>>>(hc_lo, hc_inject, down_codes, sc, iw, hc_xn, lr, hc, hc_dim, blocks_down, xn_stride, lo_stride, inj_stride); break;
    case 5: hc_down_silu_inject_small_n_kernel<5><<<total_blocks, 128, 0, st>>>(hc_lo, hc_inject, down_codes, sc, iw, hc_xn, lr, hc, hc_dim, blocks_down, xn_stride, lo_stride, inj_stride); break;
    case 6: hc_down_silu_inject_small_n_kernel<6><<<total_blocks, 128, 0, st>>>(hc_lo, hc_inject, down_codes, sc, iw, hc_xn, lr, hc, hc_dim, blocks_down, xn_stride, lo_stride, inj_stride); break;
    default: break;
  }
}

void vx_hc_up_weighted_mean_small_n(
    float *out,
    const uint32_t *up_codes, const uint16_t *up_scales,
    const float *hc_lo, const float *hc_xn,
    int n, int hc, int hidden, int lr,
    int lo_stride, int xn_stride, int out_stride, void *stream) {
  if (n <= 0) return;
  cudaStream_t st = (cudaStream_t)stream;
  int blocks = (hidden + 3) / 4;
  const __half *sc = (const __half *)up_scales;
  switch (n) {
    case 1: hc_up_weighted_mean_small_n_kernel<1><<<blocks, 128, 0, st>>>(out, up_codes, sc, hc_lo, hc_xn, hc, hidden, lr, lo_stride, xn_stride, out_stride); break;
    case 2: hc_up_weighted_mean_small_n_kernel<2><<<blocks, 128, 0, st>>>(out, up_codes, sc, hc_lo, hc_xn, hc, hidden, lr, lo_stride, xn_stride, out_stride); break;
    case 3: hc_up_weighted_mean_small_n_kernel<3><<<blocks, 128, 0, st>>>(out, up_codes, sc, hc_lo, hc_xn, hc, hidden, lr, lo_stride, xn_stride, out_stride); break;
    case 4: hc_up_weighted_mean_small_n_kernel<4><<<blocks, 128, 0, st>>>(out, up_codes, sc, hc_lo, hc_xn, hc, hidden, lr, lo_stride, xn_stride, out_stride); break;
    case 5: hc_up_weighted_mean_small_n_kernel<5><<<blocks, 128, 0, st>>>(out, up_codes, sc, hc_lo, hc_xn, hc, hidden, lr, lo_stride, xn_stride, out_stride); break;
    case 6: hc_up_weighted_mean_small_n_kernel<6><<<blocks, 128, 0, st>>>(out, up_codes, sc, hc_lo, hc_xn, hc, hidden, lr, lo_stride, xn_stride, out_stride); break;
    default: break;
  }
}

void vx_shared_swiglu_small_n(
    float *s_h,
    const uint32_t *gu_codes, const uint16_t *gu_scales,
    const float *x,
    int n, int shared, int hidden, int x_stride, int h_stride, void *stream) {
  if (n <= 0) return;
  cudaStream_t st = (cudaStream_t)stream;
  int blocks = (shared + 7) / 8;
  const __half *sc = (const __half *)gu_scales;
  switch (n) {
    case 1: shared_swiglu_small_n_kernel<1><<<blocks, 128, 0, st>>>(s_h, gu_codes, sc, x, shared, hidden, x_stride, h_stride); break;
    case 2: shared_swiglu_small_n_kernel<2><<<blocks, 128, 0, st>>>(s_h, gu_codes, sc, x, shared, hidden, x_stride, h_stride); break;
    case 3: shared_swiglu_small_n_kernel<3><<<blocks, 128, 0, st>>>(s_h, gu_codes, sc, x, shared, hidden, x_stride, h_stride); break;
    case 4: shared_swiglu_small_n_kernel<4><<<blocks, 128, 0, st>>>(s_h, gu_codes, sc, x, shared, hidden, x_stride, h_stride); break;
    case 5: shared_swiglu_small_n_kernel<5><<<blocks, 128, 0, st>>>(s_h, gu_codes, sc, x, shared, hidden, x_stride, h_stride); break;
    case 6: shared_swiglu_small_n_kernel<6><<<blocks, 128, 0, st>>>(s_h, gu_codes, sc, x, shared, hidden, x_stride, h_stride); break;
    default: break;
  }
}

void vx_shared_down_write_small_n(
    float *block_out,
    const uint32_t *dn_codes, const uint16_t *dn_scales,
    const float *router, const float *s_h,
    int n, int hidden, int shared, int gate_idx,
    int router_stride, int h_stride, int y_stride, void *stream) {
  if (n <= 0) return;
  cudaStream_t st = (cudaStream_t)stream;
  int blocks = (hidden + 15) / 16;
  const __half *sc = (const __half *)dn_scales;
  switch (n) {
    case 1: shared_down_write_small_n_kernel<1><<<blocks, 128, 0, st>>>(block_out, dn_codes, sc, router, s_h, hidden, shared, gate_idx, router_stride, h_stride, y_stride); break;
    case 2: shared_down_write_small_n_kernel<2><<<blocks, 128, 0, st>>>(block_out, dn_codes, sc, router, s_h, hidden, shared, gate_idx, router_stride, h_stride, y_stride); break;
    case 3: shared_down_write_small_n_kernel<3><<<blocks, 128, 0, st>>>(block_out, dn_codes, sc, router, s_h, hidden, shared, gate_idx, router_stride, h_stride, y_stride); break;
    case 4: shared_down_write_small_n_kernel<4><<<blocks, 128, 0, st>>>(block_out, dn_codes, sc, router, s_h, hidden, shared, gate_idx, router_stride, h_stride, y_stride); break;
    case 5: shared_down_write_small_n_kernel<5><<<blocks, 128, 0, st>>>(block_out, dn_codes, sc, router, s_h, hidden, shared, gate_idx, router_stride, h_stride, y_stride); break;
    case 6: shared_down_write_small_n_kernel<6><<<blocks, 128, 0, st>>>(block_out, dn_codes, sc, router, s_h, hidden, shared, gate_idx, router_stride, h_stride, y_stride); break;
    default: break;
  }
}

} // extern "C"

// --- Pinned Per-Expert Contiguous DirectDMA Hybrid Small-N MoE + Q6 Small-N GEMV ---

struct SmallExpArg {
  int m;
  int toks[6];
  float wts[6];
};

template <int M>
__global__ void q4_moe_one_gu_swiglu_kernel(
    float * __restrict__ e_h,
    const uint32_t * __restrict__ gu_codes,
    const __half * __restrict__ gu_scales,
    const float * __restrict__ x,
    SmallExpArg arg,
    int inter, int hidden, int x_stride) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int r0 = (blockIdx.x * 4 + warp) * 2;
  if (r0 >= inter) return;
  int r1 = (r0 + 1 < inter) ? (r0 + 1) : r0;

  int words = hidden >> 3;
  int groups = hidden >> 5;
  const uint32_t *g0w = gu_codes + (size_t)r0 * words;
  const uint32_t *g1w = gu_codes + (size_t)r1 * words;
  const uint32_t *u0w = gu_codes + (size_t)(inter + r0) * words;
  const uint32_t *u1w = gu_codes + (size_t)(inter + r1) * words;
  const __half *g0s = gu_scales + (size_t)r0 * groups;
  const __half *g1s = gu_scales + (size_t)r1 * groups;
  const __half *u0s = gu_scales + (size_t)(inter + r0) * groups;
  const __half *u1s = gu_scales + (size_t)(inter + r1) * groups;

  float ga0[M], ga1[M], ua0[M], ua1[M];
  #pragma unroll
  for (int i = 0; i < M; i++) { ga0[i] = 0.f; ga1[i] = 0.f; ua0[i] = 0.f; ua1[i] = 0.f; }

  for (int c0 = lane * 16; c0 < hidden; c0 += 512) {
    int wi = c0 >> 3;
    int gi = c0 >> 5;
    uint32_t gw0a = g0w[wi], gw0b = g0w[wi + 1]; float gs0 = __half2float(g0s[gi]);
    uint32_t gw1a = g1w[wi], gw1b = g1w[wi + 1]; float gs1 = __half2float(g1s[gi]);
    uint32_t uw0a = u0w[wi], uw0b = u0w[wi + 1]; float us0 = __half2float(u0s[gi]);
    uint32_t uw1a = u1w[wi], uw1b = u1w[wi + 1]; float us1 = __half2float(u1s[gi]);
    #pragma unroll
    for (int i = 0; i < M; i++) {
      const float4 *xp = reinterpret_cast<const float4 *>(x + (size_t)arg.toks[i] * x_stride + c0);
      float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      float sum8 = 8.0f * (x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w
                         + x2.x + x2.y + x2.z + x2.w + x3.x + x3.y + x3.z + x3.w);
      ga0[i] += q4_dot16_x(gw0a, gw0b, gs0, x0, x1, x2, x3, sum8);
      ga1[i] += q4_dot16_x(gw1a, gw1b, gs1, x0, x1, x2, x3, sum8);
      ua0[i] += q4_dot16_x(uw0a, uw0b, us0, x0, x1, x2, x3, sum8);
      ua1[i] += q4_dot16_x(uw1a, uw1b, us1, x0, x1, x2, x3, sum8);
    }
  }
  #pragma unroll
  for (int i = 0; i < M; i++) {
    float gv0 = warp_sum32(ga0[i]), uv0 = warp_sum32(ua0[i]);
    float gv1 = warp_sum32(ga1[i]), uv1 = warp_sum32(ua1[i]);
    if (lane == 0) {
      float *ht = e_h + (size_t)i * inter;
      ht[r0] = (gv0 / (1.0f + __expf(-gv0))) * uv0;
      if (r0 + 1 < inter) ht[r0 + 1] = (gv1 / (1.0f + __expf(-gv1))) * uv1;
    }
  }
}

template <int M>
__global__ void q4_moe_one_dn_accum_kernel(
    float * __restrict__ block_out,
    const uint32_t * __restrict__ dn_codes,
    const __half * __restrict__ dn_scales,
    const float * __restrict__ e_h,
    SmallExpArg arg,
    int hidden, int inter, int y_stride) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int r0 = (blockIdx.x * 4 + warp) * 4;
  if (r0 >= hidden) return;
  int r1 = (r0 + 1 < hidden) ? (r0 + 1) : r0;
  int r2 = (r0 + 2 < hidden) ? (r0 + 2) : r0;
  int r3 = (r0 + 3 < hidden) ? (r0 + 3) : r0;

  int words = inter >> 3;
  int groups = inter >> 5;
  const uint32_t *wr0 = dn_codes + (size_t)r0 * words;
  const uint32_t *wr1 = dn_codes + (size_t)r1 * words;
  const uint32_t *wr2 = dn_codes + (size_t)r2 * words;
  const uint32_t *wr3 = dn_codes + (size_t)r3 * words;
  const __half *sr0 = dn_scales + (size_t)r0 * groups;
  const __half *sr1 = dn_scales + (size_t)r1 * groups;
  const __half *sr2 = dn_scales + (size_t)r2 * groups;
  const __half *sr3 = dn_scales + (size_t)r3 * groups;

  float acc0[M], acc1[M], acc2[M], acc3[M];
  #pragma unroll
  for (int i = 0; i < M; i++) { acc0[i] = 0.f; acc1[i] = 0.f; acc2[i] = 0.f; acc3[i] = 0.f; }

  for (int c0 = lane * 16; c0 < inter; c0 += 512) {
    int wi = c0 >> 3;
    int gi = c0 >> 5;
    uint32_t a0w = wr0[wi], b0w = wr0[wi + 1]; float s0 = __half2float(sr0[gi]);
    uint32_t a1w = wr1[wi], b1w = wr1[wi + 1]; float s1 = __half2float(sr1[gi]);
    uint32_t a2w = wr2[wi], b2w = wr2[wi + 1]; float s2 = __half2float(sr2[gi]);
    uint32_t a3w = wr3[wi], b3w = wr3[wi + 1]; float s3 = __half2float(sr3[gi]);
    #pragma unroll
    for (int i = 0; i < M; i++) {
      const float4 *hp = reinterpret_cast<const float4 *>(e_h + (size_t)i * inter + c0);
      float4 h0 = hp[0], h1 = hp[1], h2 = hp[2], h3 = hp[3];
      float sum8 = 8.0f * (h0.x + h0.y + h0.z + h0.w + h1.x + h1.y + h1.z + h1.w
                         + h2.x + h2.y + h2.z + h2.w + h3.x + h3.y + h3.z + h3.w);
      acc0[i] += q4_dot16_x(a0w, b0w, s0, h0, h1, h2, h3, sum8);
      acc1[i] += q4_dot16_x(a1w, b1w, s1, h0, h1, h2, h3, sum8);
      acc2[i] += q4_dot16_x(a2w, b2w, s2, h0, h1, h2, h3, sum8);
      acc3[i] += q4_dot16_x(a3w, b3w, s3, h0, h1, h2, h3, sum8);
    }
  }
  #pragma unroll
  for (int i = 0; i < M; i++) {
    float v0 = warp_sum32(acc0[i]);
    float v1 = warp_sum32(acc1[i]);
    float v2 = warp_sum32(acc2[i]);
    float v3 = warp_sum32(acc3[i]);
    if (lane == 0) {
      float wt = arg.wts[i];
      float *yt = block_out + (size_t)arg.toks[i] * y_stride;
      yt[r0] += wt * v0;
      if (r0 + 1 < hidden) yt[r0 + 1] += wt * v1;
      if (r0 + 2 < hidden) yt[r0 + 2] += wt * v2;
      if (r0 + 3 < hidden) yt[r0 + 3] += wt * v3;
    }
  }
}

__device__ __forceinline__ float q6_dot16_x(
    uint32_t w0, uint32_t w1, uint32_t hw, float sc,
    float4 x0, float4 x1, float4 x2, float4 x3, float sum32) {
  float d = (float)(((w0 >>  0) & 15u) | (((hw >>  0) & 3u) << 4)) * x0.x
          + (float)(((w0 >>  4) & 15u) | (((hw >>  2) & 3u) << 4)) * x0.y
          + (float)(((w0 >>  8) & 15u) | (((hw >>  4) & 3u) << 4)) * x0.z
          + (float)(((w0 >> 12) & 15u) | (((hw >>  6) & 3u) << 4)) * x0.w
          + (float)(((w0 >> 16) & 15u) | (((hw >>  8) & 3u) << 4)) * x1.x
          + (float)(((w0 >> 20) & 15u) | (((hw >> 10) & 3u) << 4)) * x1.y
          + (float)(((w0 >> 24) & 15u) | (((hw >> 12) & 3u) << 4)) * x1.z
          + (float)(((w0 >> 28) & 15u) | (((hw >> 14) & 3u) << 4)) * x1.w
          + (float)(((w1 >>  0) & 15u) | (((hw >> 16) & 3u) << 4)) * x2.x
          + (float)(((w1 >>  4) & 15u) | (((hw >> 18) & 3u) << 4)) * x2.y
          + (float)(((w1 >>  8) & 15u) | (((hw >> 20) & 3u) << 4)) * x2.z
          + (float)(((w1 >> 12) & 15u) | (((hw >> 22) & 3u) << 4)) * x2.w
          + (float)(((w1 >> 16) & 15u) | (((hw >> 24) & 3u) << 4)) * x3.x
          + (float)(((w1 >> 20) & 15u) | (((hw >> 26) & 3u) << 4)) * x3.y
          + (float)(((w1 >> 24) & 15u) | (((hw >> 28) & 3u) << 4)) * x3.z
          + (float)(((w1 >> 28) & 15u) | (((hw >> 30) & 3u) << 4)) * x3.w;
  return (d - sum32) * sc;
}

template <int N>
__global__ void q6_gemv_small_n_kernel(
    float * __restrict__ y,
    const uint32_t * __restrict__ codes,
    const uint32_t * __restrict__ high,
    const __half * __restrict__ scales,
    const float * __restrict__ x,
    int rows, int cols, int x_stride, int y_stride) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int r0 = (blockIdx.x * 4 + warp) * 4;
  if (r0 >= rows) return;
  int r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
  int r2 = (r0 + 2 < rows) ? (r0 + 2) : r0;
  int r3 = (r0 + 3 < rows) ? (r0 + 3) : r0;

  int words = cols >> 3;
  int hwords = cols >> 4;
  int groups = cols >> 5;
  const uint32_t *c0p = codes + (size_t)r0 * words;
  const uint32_t *c1p = codes + (size_t)r1 * words;
  const uint32_t *c2p = codes + (size_t)r2 * words;
  const uint32_t *c3p = codes + (size_t)r3 * words;
  const uint32_t *h0p = high + (size_t)r0 * hwords;
  const uint32_t *h1p = high + (size_t)r1 * hwords;
  const uint32_t *h2p = high + (size_t)r2 * hwords;
  const uint32_t *h3p = high + (size_t)r3 * hwords;
  const __half *s0p = scales + (size_t)r0 * groups;
  const __half *s1p = scales + (size_t)r1 * groups;
  const __half *s2p = scales + (size_t)r2 * groups;
  const __half *s3p = scales + (size_t)r3 * groups;

  float acc0[N], acc1[N], acc2[N], acc3[N];
  #pragma unroll
  for (int t = 0; t < N; t++) { acc0[t] = 0.f; acc1[t] = 0.f; acc2[t] = 0.f; acc3[t] = 0.f; }

  for (int c0 = lane * 16; c0 < cols; c0 += 512) {
    int wi = c0 >> 3;
    int hi = c0 >> 4;
    int gi = c0 >> 5;
    uint32_t a0 = c0p[wi], b0 = c0p[wi + 1], hw0 = h0p[hi]; float sc0 = __half2float(s0p[gi]);
    uint32_t a1 = c1p[wi], b1 = c1p[wi + 1], hw1 = h1p[hi]; float sc1 = __half2float(s1p[gi]);
    uint32_t a2 = c2p[wi], b2 = c2p[wi + 1], hw2 = h2p[hi]; float sc2 = __half2float(s2p[gi]);
    uint32_t a3 = c3p[wi], b3 = c3p[wi + 1], hw3 = h3p[hi]; float sc3 = __half2float(s3p[gi]);
    #pragma unroll
    for (int t = 0; t < N; t++) {
      const float4 *xp = reinterpret_cast<const float4 *>(x + (size_t)t * x_stride + c0);
      float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      float sum32 = 32.0f * (x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w
                           + x2.x + x2.y + x2.z + x2.w + x3.x + x3.y + x3.z + x3.w);
      acc0[t] += q6_dot16_x(a0, b0, hw0, sc0, x0, x1, x2, x3, sum32);
      acc1[t] += q6_dot16_x(a1, b1, hw1, sc1, x0, x1, x2, x3, sum32);
      acc2[t] += q6_dot16_x(a2, b2, hw2, sc2, x0, x1, x2, x3, sum32);
      acc3[t] += q6_dot16_x(a3, b3, hw3, sc3, x0, x1, x2, x3, sum32);
    }
  }
  #pragma unroll
  for (int t = 0; t < N; t++) {
    float v0 = warp_sum32(acc0[t]);
    float v1 = warp_sum32(acc1[t]);
    float v2 = warp_sum32(acc2[t]);
    float v3 = warp_sum32(acc3[t]);
    if (lane == 0) {
      float *yt = y + (size_t)t * y_stride;
      yt[r0] = v0;
      if (r0 + 1 < rows) yt[r0 + 1] = v1;
      if (r0 + 2 < rows) yt[r0 + 2] = v2;
      if (r0 + 3 < rows) yt[r0 + 3] = v3;
    }
  }
}

struct PackJobArg {
  uint8_t *dst;
  const uint8_t *gu_c, *dn_c;
  const uint16_t *gu_s, *dn_s;
  size_t gu_cb, gu_sb, dn_cb, dn_sb, exp_b;
  int e0, e1;
};

static void *pack_pin_worker(void *p) {
  PackJobArg *a = (PackJobArg *)p;
  for (int e = a->e0; e < a->e1; e++) {
    uint8_t *ep = a->dst + (size_t)e * a->exp_b;
    memcpy(ep, a->gu_c + (size_t)e * a->gu_cb, a->gu_cb);
    memcpy(ep + a->gu_cb, a->gu_s + (size_t)e * (a->gu_sb >> 1), a->gu_sb);
    memcpy(ep + a->gu_cb + a->gu_sb, a->dn_c + (size_t)e * a->dn_cb, a->dn_cb);
    memcpy(ep + a->gu_cb + a->gu_sb + a->dn_cb, a->dn_s + (size_t)e * (a->dn_sb >> 1), a->dn_sb);
  }
  return nullptr;
}

static void release_mmap_pages(const void *ptr, size_t len) {
  uintptr_t start = ((uintptr_t)ptr + 4095u) & ~(uintptr_t)4095u;
  uintptr_t end = ((uintptr_t)ptr + len) & ~(uintptr_t)4095u;
  if (end > start) {
    madvise((void *)start, (size_t)(end - start), MADV_DONTNEED);
  }
}

struct SmallStreamState {
  bool inited;
  size_t cap_bytes;
  size_t h_cap_bytes;
  uint8_t *d_stage[2];
  float *d_h;
  cudaStream_t dma_stream;
  cudaEvent_t ev_dma[2];
  cudaEvent_t ev_comp[2];
  bool slot_busy[2];
};

static SmallStreamState g_small_stream = {};

static void ensure_small_stream(size_t exp_bytes, size_t h_bytes) {
  if (!g_small_stream.inited) {
    cudaStreamCreateWithFlags(&g_small_stream.dma_stream, cudaStreamNonBlocking);
    for (int i = 0; i < 2; i++) {
      cudaEventCreateWithFlags(&g_small_stream.ev_dma[i], cudaEventDisableTiming);
      cudaEventCreateWithFlags(&g_small_stream.ev_comp[i], cudaEventDisableTiming);
      g_small_stream.slot_busy[i] = false;
    }
    g_small_stream.inited = true;
  }
  if (exp_bytes > g_small_stream.cap_bytes) {
    for (int i = 0; i < 2; i++) {
      if (g_small_stream.d_stage[i]) cudaFree(g_small_stream.d_stage[i]);
      cudaMalloc(&g_small_stream.d_stage[i], exp_bytes);
    }
    g_small_stream.cap_bytes = exp_bytes;
  }
  if (h_bytes > g_small_stream.h_cap_bytes) {
    if (g_small_stream.d_h) cudaFree(g_small_stream.d_h);
    cudaMalloc(&g_small_stream.d_h, h_bytes);
    g_small_stream.h_cap_bytes = h_bytes;
  }
}

static void launch_one_streamed_expert(
    float *block_out, const float *x,
    const uint8_t *d_exp, size_t gu_cb, size_t gu_sb, size_t dn_cb,
    const SmallExpArg &arg, int inter, int hidden, int x_stride, int y_stride,
    cudaStream_t comp_st) {
  const uint32_t *gu_c = reinterpret_cast<const uint32_t *>(d_exp);
  const __half *gu_s = reinterpret_cast<const __half *>(d_exp + gu_cb);
  const uint32_t *dn_c = reinterpret_cast<const uint32_t *>(d_exp + gu_cb + gu_sb);
  const __half *dn_s = reinterpret_cast<const __half *>(d_exp + gu_cb + gu_sb + dn_cb);
  int gu_blocks = (inter + 7) / 8;
  int dn_blocks = (hidden + 15) / 16;
  float *d_h = g_small_stream.d_h;
  switch (arg.m) {
    case 1:
      q4_moe_one_gu_swiglu_kernel<1><<<gu_blocks, 128, 0, comp_st>>>(d_h, gu_c, gu_s, x, arg, inter, hidden, x_stride);
      q4_moe_one_dn_accum_kernel<1><<<dn_blocks, 128, 0, comp_st>>>(block_out, dn_c, dn_s, d_h, arg, hidden, inter, y_stride);
      break;
    case 2:
      q4_moe_one_gu_swiglu_kernel<2><<<gu_blocks, 128, 0, comp_st>>>(d_h, gu_c, gu_s, x, arg, inter, hidden, x_stride);
      q4_moe_one_dn_accum_kernel<2><<<dn_blocks, 128, 0, comp_st>>>(block_out, dn_c, dn_s, d_h, arg, hidden, inter, y_stride);
      break;
    case 3:
      q4_moe_one_gu_swiglu_kernel<3><<<gu_blocks, 128, 0, comp_st>>>(d_h, gu_c, gu_s, x, arg, inter, hidden, x_stride);
      q4_moe_one_dn_accum_kernel<3><<<dn_blocks, 128, 0, comp_st>>>(block_out, dn_c, dn_s, d_h, arg, hidden, inter, y_stride);
      break;
    case 4:
      q4_moe_one_gu_swiglu_kernel<4><<<gu_blocks, 128, 0, comp_st>>>(d_h, gu_c, gu_s, x, arg, inter, hidden, x_stride);
      q4_moe_one_dn_accum_kernel<4><<<dn_blocks, 128, 0, comp_st>>>(block_out, dn_c, dn_s, d_h, arg, hidden, inter, y_stride);
      break;
    case 5:
      q4_moe_one_gu_swiglu_kernel<5><<<gu_blocks, 128, 0, comp_st>>>(d_h, gu_c, gu_s, x, arg, inter, hidden, x_stride);
      q4_moe_one_dn_accum_kernel<5><<<dn_blocks, 128, 0, comp_st>>>(block_out, dn_c, dn_s, d_h, arg, hidden, inter, y_stride);
      break;
    case 6:
      q4_moe_one_gu_swiglu_kernel<6><<<gu_blocks, 128, 0, comp_st>>>(d_h, gu_c, gu_s, x, arg, inter, hidden, x_stride);
      q4_moe_one_dn_accum_kernel<6><<<dn_blocks, 128, 0, comp_st>>>(block_out, dn_c, dn_s, d_h, arg, hidden, inter, y_stride);
      break;
    default:
      break;
  }
}

extern "C" {

void *vx_pack_pin_cpu_moe_layer(
    const uint8_t *gu_codes, const uint16_t *gu_scales,
    const uint8_t *dn_codes, const uint16_t *dn_scales,
    int num_experts, int inter, int hidden) {
  const char *no_pin = getenv("VX_NO_PIN_MOE");
  if (no_pin && no_pin[0] != '\0' && no_pin[0] != '0') return nullptr;
  if (num_experts <= 0 || (inter & 31) != 0 || (hidden & 31) != 0) return nullptr;
  size_t gu_cb = (size_t)2 * inter * (hidden >> 1);
  size_t gu_sb = (size_t)2 * inter * (hidden >> 5) * 2;
  size_t dn_cb = (size_t)hidden * (inter >> 1);
  size_t dn_sb = (size_t)hidden * (inter >> 5) * 2;
  size_t exp_b = gu_cb + gu_sb + dn_cb + dn_sb;
  size_t total = (size_t)num_experts * exp_b;
  size_t alloc_sz = (total + 4095u) & ~(size_t)4095u;
  void *buf = nullptr;
  if (posix_memalign(&buf, 4096, alloc_sz) != 0 || !buf) return nullptr;

  int nt = (num_experts >= 8) ? 8 : num_experts;
  pthread_t th[8];
  PackJobArg args[8];
  for (int i = 0; i < nt; i++) {
    int e0 = (i * num_experts) / nt;
    int e1 = ((i + 1) * num_experts) / nt;
    args[i] = {(uint8_t *)buf, gu_codes, dn_codes, gu_scales, dn_scales,
               gu_cb, gu_sb, dn_cb, dn_sb, exp_b, e0, e1};
    if (i > 0) pthread_create(&th[i], nullptr, pack_pin_worker, &args[i]);
  }
  pack_pin_worker(&args[0]);
  for (int i = 1; i < nt; i++) pthread_join(th[i], nullptr);

  cudaError_t err = cudaHostRegister(buf, alloc_sz, cudaHostRegisterDefault);
  if (err != cudaSuccess) {
    free(buf);
    return nullptr;
  }
  return buf;
}

void vx_fadvise_drop(int fd, const void *mmap_base, const void *ptr, size_t len) {
  if (fd < 0 || !mmap_base || !ptr || len == 0) return;
  ptrdiff_t off = (const uint8_t *)ptr - (const uint8_t *)mmap_base;
  if (off >= 0) {
    posix_fadvise(fd, (off_t)off, (off_t)len, POSIX_FADV_DONTNEED);
  }
  release_mmap_pages(ptr, len);
}

void vx_free_pin_cpu_moe_layer(void *ptr) {
  if (!ptr) return;
  cudaHostUnregister(ptr);
  free(ptr);
}

void vx_q4_moe_stream_small_n(
    float *block_out, const float *x,
    const uint8_t *pinned_base,
    const int *active_exps, const int *exp_offs,
    const int *exp_toks, const float *exp_wts,
    int e_start, int e_end,
    int inter, int hidden, int x_stride, int y_stride,
    void *stream) {
  if (e_start >= e_end || !pinned_base) return;
  size_t gu_cb = (size_t)2 * inter * (hidden >> 1);
  size_t gu_sb = (size_t)2 * inter * (hidden >> 5) * 2;
  size_t dn_cb = (size_t)hidden * (inter >> 1);
  size_t dn_sb = (size_t)hidden * (inter >> 5) * 2;
  size_t exp_b = gu_cb + gu_sb + dn_cb + dn_sb;
  ensure_small_stream(exp_b, (size_t)6 * inter * sizeof(float));

  cudaStream_t comp_st = (cudaStream_t)stream;
  cudaStream_t dma_st = g_small_stream.dma_stream;
  int g = 0;
  for (int idx_a = e_start; idx_a < e_end; idx_a++, g++) {
    int e = active_exps[idx_a];
    int es = exp_offs[e];
    int ee = exp_offs[e + 1];
    int m = ee - es;
    if (m <= 0 || m > 6) continue;
    SmallExpArg arg;
    arg.m = m;
    for (int i = 0; i < m; i++) {
      arg.toks[i] = exp_toks[es + i];
      arg.wts[i] = exp_wts[es + i];
    }
    int slot = g & 1;
    if (g_small_stream.slot_busy[slot]) {
      cudaStreamWaitEvent(dma_st, g_small_stream.ev_comp[slot], 0);
    }
    cudaMemcpyAsync(g_small_stream.d_stage[slot], pinned_base + (size_t)e * exp_b, exp_b,
                    cudaMemcpyHostToDevice, dma_st);
    cudaEventRecord(g_small_stream.ev_dma[slot], dma_st);
    cudaStreamWaitEvent(comp_st, g_small_stream.ev_dma[slot], 0);
    launch_one_streamed_expert(block_out, x, g_small_stream.d_stage[slot],
                               gu_cb, gu_sb, dn_cb, arg, inter, hidden, x_stride, y_stride, comp_st);
    cudaEventRecord(g_small_stream.ev_comp[slot], comp_st);
    g_small_stream.slot_busy[slot] = true;
  }
}

void vx_q4_moe_stream_one_tok(
    float *block_out, const float *x,
    const uint8_t *pinned_base,
    const float *packed_host, int e_start, int e_end,
    int k_exp, int inter, int hidden, void *stream) {
  if (e_start >= e_end || !pinned_base) return;
  size_t gu_cb = (size_t)2 * inter * (hidden >> 1);
  size_t gu_sb = (size_t)2 * inter * (hidden >> 5) * 2;
  size_t dn_cb = (size_t)hidden * (inter >> 1);
  size_t dn_sb = (size_t)hidden * (inter >> 5) * 2;
  size_t exp_b = gu_cb + gu_sb + dn_cb + dn_sb;
  ensure_small_stream(exp_b, (size_t)6 * inter * sizeof(float));

  cudaStream_t comp_st = (cudaStream_t)stream;
  cudaStream_t dma_st = g_small_stream.dma_stream;
  const float *ids_f = packed_host + hidden;
  const float *wts_f = packed_host + hidden + k_exp;
  int g = 0;
  for (int i = e_start; i < e_end; i++, g++) {
    int e = (int)ids_f[i];
    SmallExpArg arg;
    arg.m = 1;
    arg.toks[0] = 0;
    arg.wts[0] = wts_f[i];
    int slot = g & 1;
    if (g_small_stream.slot_busy[slot]) {
      cudaStreamWaitEvent(dma_st, g_small_stream.ev_comp[slot], 0);
    }
    cudaMemcpyAsync(g_small_stream.d_stage[slot], pinned_base + (size_t)e * exp_b, exp_b,
                    cudaMemcpyHostToDevice, dma_st);
    cudaEventRecord(g_small_stream.ev_dma[slot], dma_st);
    cudaStreamWaitEvent(comp_st, g_small_stream.ev_dma[slot], 0);
    launch_one_streamed_expert(block_out, x, g_small_stream.d_stage[slot],
                               gu_cb, gu_sb, dn_cb, arg, inter, hidden, hidden, hidden, comp_st);
    cudaEventRecord(g_small_stream.ev_comp[slot], comp_st);
    g_small_stream.slot_busy[slot] = true;
  }
}

void vx_q6_gemv_small_n(
    float *y, const uint32_t *codes, const uint32_t *high, const uint16_t *scales,
    const float *x, int n, int rows, int cols, int x_stride, int y_stride, void *stream) {
  if (n <= 0 || rows <= 0) return;
  cudaStream_t st = (cudaStream_t)stream;
  int blocks = (rows + 15) / 16;
  const __half *sc = (const __half *)scales;
  switch (n) {
    case 1: q6_gemv_small_n_kernel<1><<<blocks, 128, 0, st>>>(y, codes, high, sc, x, rows, cols, x_stride, y_stride); break;
    case 2: q6_gemv_small_n_kernel<2><<<blocks, 128, 0, st>>>(y, codes, high, sc, x, rows, cols, x_stride, y_stride); break;
    case 3: q6_gemv_small_n_kernel<3><<<blocks, 128, 0, st>>>(y, codes, high, sc, x, rows, cols, x_stride, y_stride); break;
    case 4: q6_gemv_small_n_kernel<4><<<blocks, 128, 0, st>>>(y, codes, high, sc, x, rows, cols, x_stride, y_stride); break;
    case 5: q6_gemv_small_n_kernel<5><<<blocks, 128, 0, st>>>(y, codes, high, sc, x, rows, cols, x_stride, y_stride); break;
    case 6: q6_gemv_small_n_kernel<6><<<blocks, 128, 0, st>>>(y, codes, high, sc, x, rows, cols, x_stride, y_stride); break;
    default: break;
  }
}

} // extern "C"
