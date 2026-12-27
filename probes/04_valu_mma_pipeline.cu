// SPDX-License-Identifier: Apache-2.0
// Probe 04: Compute Pipeline, Wave64 16x16x16 BF16/INT8 MMA Latency & Throughput,
//           Hardware Accumulator Mantissa Precision, and MMA+VALU / MMA+LDS Overlap
#include <mcr/mc_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

using f32x4 = float __attribute__((ext_vector_type(4)));
using i32x4 = int32_t __attribute__((ext_vector_type(4)));
using bf16x4 = short __attribute__((ext_vector_type(4)));

// 1. VALU FP32 FMA dependent latency & ILP sweep
template <int ILP>
__global__ void valu_fma_kernel(int iters, float* __restrict__ sink, uint64_t* __restrict__ cyc) {
  float a[ILP];
#pragma unroll
  for (int i = 0; i < ILP; ++i) a[i] = 1.0f + 0.001f * (i + threadIdx.x);
  const float b = 0.999999f;
  const float c = 0.000001f;
  uint64_t t0 = clock64();
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int i = 0; i < ILP; ++i) {
      a[i] = fmaf(a[i], b, c);
    }
  }
  uint64_t t1 = clock64();
  if (blockIdx.x == 0 && threadIdx.x == 0) *cyc = t1 - t0;
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < ILP; ++i) sum += a[i];
  if (sum == 123456.7f) sink[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

// 2. SFU exp2f & byte_perm latency
__global__ void sfu_exp2_kernel(int iters, float* __restrict__ sink, uint64_t* __restrict__ cyc) {
  float a = 0.5f + 1e-4f * threadIdx.x;
  uint64_t t0 = clock64();
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    a = exp2f(a * 0.1f);
  }
  uint64_t t1 = clock64();
  if (threadIdx.x == 0) *cyc = t1 - t0;
  if (a == 123456.7f) sink[threadIdx.x] = a;
}

__global__ void byte_perm_kernel(int iters, uint32_t* __restrict__ sink, uint64_t* __restrict__ cyc) {
  uint32_t a = 0x3f803f80U + threadIdx.x;
  uint32_t b = 0x40004000U;
  uint64_t t0 = clock64();
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
#if defined(__MACA_ARCH__)
    a = __builtin_mxc_byte_perm(b, a, 0x07060302);
#else
    a = (a >> 16) | (b & 0xFFFF0000U);
#endif
  }
  uint64_t t1 = clock64();
  if (threadIdx.x == 0) *cyc = t1 - t0;
  if (a == 0xdeadbeefU) sink[threadIdx.x] = a;
}

// 3. Wave64 16x16x16 BF16 MMA & INT8 MMA Latency / Throughput
template <int ILP>
__global__ void mma_bf16_kernel(int iters, float* __restrict__ sink, uint64_t* __restrict__ cyc) {
  bf16x4 a = {0x3f80, 0x3f80, 0x3f80, 0x3f80};
  bf16x4 b = {0x3f80, 0x3f80, 0x3f80, 0x3f80};
  f32x4 d[ILP];
#pragma unroll
  for (int i = 0; i < ILP; ++i) d[i] = f32x4{0.f, 0.f, 0.f, 0.f};
  uint64_t t0 = clock64();
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int i = 0; i < ILP; ++i) {
#if defined(__MACA_ARCH__)
      d[i] = __builtin_mxc_mma_16x16x16bf16(a, b, d[i]);
#else
      d[i][0] += 1.0f;
#endif
    }
  }
  uint64_t t1 = clock64();
  if (blockIdx.x == 0 && threadIdx.x == 0) *cyc = t1 - t0;
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < ILP; ++i) sum += d[i][0];
  if (sum == 123456.7f) sink[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

template <int ILP>
__global__ void mma_i8_kernel(int iters, int32_t* __restrict__ sink, uint64_t* __restrict__ cyc) {
  int32_t a = 0x01010101;
  int32_t b = 0x01010101;
  i32x4 d[ILP];
#pragma unroll
  for (int i = 0; i < ILP; ++i) d[i] = i32x4{0, 0, 0, 0};
  uint64_t t0 = clock64();
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int i = 0; i < ILP; ++i) {
#if defined(__MACA_ARCH__)
      d[i] = __builtin_mxc_mma_16x16x16i8(a, b, d[i]);
#else
      d[i][0] += 1;
#endif
    }
  }
  uint64_t t1 = clock64();
  if (blockIdx.x == 0 && threadIdx.x == 0) *cyc = t1 - t0;
  int32_t sum = 0;
#pragma unroll
  for (int i = 0; i < ILP; ++i) sum += d[i][0];
  if (sum == 123456789) sink[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

// 4. MMA + VALU (FMA / exp2f) & MMA + LDS Overlap Probe (single wave & 4 waves/CU)
// mode: 0 = MMA only, 1 = VALU only, 2 = MMA + VALU interleaved, 3 = LDS only, 4 = MMA + LDS
template <int MODE>
__global__ void overlap_kernel(int iters, float* __restrict__ sink, uint64_t* __restrict__ cyc) {
  __shared__ uint4 s[256];
  s[threadIdx.x & 255] = make_uint4(0x3f803f80U, 0x3f803f80U, 0x3f803f80U, 0x3f803f80U);
  __syncthreads();

  bf16x4 a = {0x3f80, 0x3f80, 0x3f80, 0x3f80};
  bf16x4 b = {0x3f80, 0x3f80, 0x3f80, 0x3f80};
  f32x4 d0 = {0.f, 0.f, 0.f, 0.f}, d1 = {0.f, 0.f, 0.f, 0.f};
  f32x4 d2 = {0.f, 0.f, 0.f, 0.f}, d3 = {0.f, 0.f, 0.f, 0.f};
  float v0 = 1.0f, v1 = 1.1f, v2 = 1.2f, v3 = 1.3f;
  uint32_t lacc = 0;
  int idx = threadIdx.x & 255;

  uint64_t t0 = clock64();
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    if constexpr (MODE == 0 || MODE == 2 || MODE == 4) {
#if defined(__MACA_ARCH__)
      d0 = __builtin_mxc_mma_16x16x16bf16(a, b, d0);
      d1 = __builtin_mxc_mma_16x16x16bf16(a, b, d1);
      d2 = __builtin_mxc_mma_16x16x16bf16(a, b, d2);
      d3 = __builtin_mxc_mma_16x16x16bf16(a, b, d3);
#endif
    }
    if constexpr (MODE == 1 || MODE == 2) {
      v0 = fmaf(v0, 0.99999f, 0.00001f);
      v1 = fmaf(v1, 0.99999f, 0.00001f);
      v2 = fmaf(v2, 0.99999f, 0.00001f);
      v3 = fmaf(v3, 0.99999f, 0.00001f);
      v0 = fmaf(v0, 0.99999f, 0.00001f);
      v1 = fmaf(v1, 0.99999f, 0.00001f);
      v2 = fmaf(v2, 0.99999f, 0.00001f);
      v3 = fmaf(v3, 0.99999f, 0.00001f);
    }
    if constexpr (MODE == 3 || MODE == 4) {
      uint4 r0 = s[idx];
      uint4 r1 = s[(idx + 64) & 255];
      uint4 r2 = s[(idx + 128) & 255];
      uint4 r3 = s[(idx + 192) & 255];
      lacc ^= r0.x ^ r1.y ^ r2.z ^ r3.w;
    }
  }
  uint64_t t1 = clock64();
  if (blockIdx.x == 0 && threadIdx.x == 0) *cyc = t1 - t0;
  float tot = d0[0] + d1[0] + d2[0] + d3[0] + v0 + v1 + v2 + v3 + (float)(lacc & 1u);
  if (tot == 987654.3f) sink[blockIdx.x * blockDim.x + threadIdx.x] = tot;
}

// 5. BF16 MMA Hardware Accumulator Mantissa Precision Probe:
// Compute C = A * B + C where C = 1.0f and A[0]*B[0] = 2^(-k) (only k_elem=0 nonzero)
// Exact IEEE FP32 preserves k up to 23 (and rounds-to-even at k=24 if >= 2^-24+eps).
__global__ void mma_acc_precision_kernel(int shift_k, float* __restrict__ out_val) {
  int lane = threadIdx.x;
  int grp = lane >> 4;
  // Convert 2^(-shift_k) to BF16 (exact power-of-two in BF16!)
  float small = ldexpf(1.0f, -shift_k);
  uint32_t sb = __float_as_uint(small);
  short s_bf16 = static_cast<short>(sb >> 16);
  short one_bf16 = 0x3f80;
  // Put only element 0 (grp == 0, elem 0) nonzero -> dot product = 1.0 * 2^(-k) = 2^(-k)
  bf16x4 a = {0, 0, 0, 0};
  bf16x4 b = {0, 0, 0, 0};
  if (grp == 0) {
    a[0] = s_bf16;
    b[0] = one_bf16;
  }
  f32x4 acc = {1.0f, 1.0f, 1.0f, 1.0f};
#if defined(__MACA_ARCH__)
  acc = __builtin_mxc_mma_16x16x16bf16(a, b, acc);
#endif
  if (lane == 0) *out_val = acc[0];
}

int main() {
  float* d_fsink = nullptr;
  int32_t* d_isink = nullptr;
  uint32_t* d_usink = nullptr;
  uint64_t* d_cyc = nullptr;
  mcMalloc(&d_fsink, 104 * 1024 * sizeof(float));
  mcMalloc(&d_isink, 104 * 1024 * sizeof(int32_t));
  mcMalloc(&d_usink, 4096);
  mcMalloc(&d_cyc, sizeof(uint64_t));
  uint64_t cyc = 0;

  std::printf("=== 1. VALU FP32 FMA LATENCY & ILP (1 Wave64) ===\n");
  auto run_fma = [&](auto ilp_tag) {
    constexpr int ILP = decltype(ilp_tag)::value;
    int iters = 4096;
    valu_fma_kernel<ILP><<<1, 64>>>(iters, d_fsink, d_cyc);
    mcDeviceSynchronize();
    mcMemcpy(&cyc, d_cyc, sizeof(uint64_t), mcMemcpyDeviceToHost);
    double cyc_per_iter = (double)cyc / iters;
    std::printf("FMA ILP=%2d : %6.2f cyc/iter | %6.2f cyc/fma | %.2f fma/cyc/wave\n",
                ILP, cyc_per_iter, cyc_per_iter / ILP, (double)ILP / cyc_per_iter);
  };
  run_fma(std::integral_constant<int, 1>{});
  run_fma(std::integral_constant<int, 2>{});
  run_fma(std::integral_constant<int, 4>{});
  run_fma(std::integral_constant<int, 8>{});
  run_fma(std::integral_constant<int, 12>{});

  // Full-chip FP32 FMA TFLOPS (104 CUs x 4 waves/CU x ILP=8)
  {
    int blocks = 104 * 2, threads = 256, iters = 20000;
    valu_fma_kernel<8><<<blocks, threads>>>(100, d_fsink, d_cyc);
    mcDeviceSynchronize();
    mcEvent_t s, e; mcEventCreate(&s); mcEventCreate(&e);
    mcEventRecord(s);
    valu_fma_kernel<8><<<blocks, threads>>>(iters, d_fsink, d_cyc);
    mcEventRecord(e); mcEventSynchronize(e);
    float ms = 0.0f; mcEventElapsedTime(&ms, s, e);
    mcEventDestroy(s); mcEventDestroy(e);
    double tflops = (double)blocks * threads * iters * 8.0 * 2.0 / (ms * 1e-3) / 1e12;
    std::printf("Full-chip FP32 FMA peak: %.2f TFLOPS\n\n", tflops);
  }

  // SFU & byte_perm latency
  sfu_exp2_kernel<<<1, 64>>>(4096, d_fsink, d_cyc);
  mcDeviceSynchronize();
  mcMemcpy(&cyc, d_cyc, sizeof(uint64_t), mcMemcpyDeviceToHost);
  std::printf("=== 2. SFU & BYTE_PERM LATENCY ===\n");
  std::printf("exp2f     dependent latency: %.2f cycles\n", (double)cyc / 4096.0);
  byte_perm_kernel<<<1, 64>>>(4096, d_usink, d_cyc);
  mcDeviceSynchronize();
  mcMemcpy(&cyc, d_cyc, sizeof(uint64_t), mcMemcpyDeviceToHost);
  std::printf("byte_perm dependent latency: %.2f cycles\n\n", (double)cyc / 4096.0);

  // BF16 & INT8 MMA Latency + Full-chip TFLOPS/TOPS
  std::printf("=== 3. WAVE64 16x16x16 MMA LATENCY & FULL-CHIP THROUGHPUT ===\n");
  mma_bf16_kernel<1><<<1, 64>>>(4096, d_fsink, d_cyc);
  mcDeviceSynchronize();
  mcMemcpy(&cyc, d_cyc, sizeof(uint64_t), mcMemcpyDeviceToHost);
  std::printf("BF16 MMA (ILP=1) latency : %.2f cycles/mma\n", (double)cyc / 4096.0);
  mma_bf16_kernel<4><<<1, 64>>>(4096, d_fsink, d_cyc);
  mcDeviceSynchronize();
  mcMemcpy(&cyc, d_cyc, sizeof(uint64_t), mcMemcpyDeviceToHost);
  std::printf("BF16 MMA (ILP=4) rate    : %.2f cycles/mma (1 wave)\n", (double)cyc / (4096.0 * 4.0));

  mma_i8_kernel<1><<<1, 64>>>(4096, d_isink, d_cyc);
  mcDeviceSynchronize();
  mcMemcpy(&cyc, d_cyc, sizeof(uint64_t), mcMemcpyDeviceToHost);
  std::printf("INT8 MMA (ILP=1) latency : %.2f cycles/mma\n", (double)cyc / 4096.0);
  mma_i8_kernel<4><<<1, 64>>>(4096, d_isink, d_cyc);
  mcDeviceSynchronize();
  mcMemcpy(&cyc, d_cyc, sizeof(uint64_t), mcMemcpyDeviceToHost);
  std::printf("INT8 MMA (ILP=4) rate    : %.2f cycles/mma (1 wave)\n", (double)cyc / (4096.0 * 4.0));

  // Full-chip BF16 & INT8 MMA peak across 104 CUs (208 CTAs x 4 waves = 832 waves)
  for (int waves_per_cta : {4, 8}) {
    int blocks = 104 * 2, threads = waves_per_cta * 64, iters = 10000;
    mcEvent_t s, e; mcEventCreate(&s); mcEventCreate(&e);
    mma_bf16_kernel<4><<<blocks, threads>>>(100, d_fsink, d_cyc);
    mcDeviceSynchronize();
    mcEventRecord(s);
    mma_bf16_kernel<4><<<blocks, threads>>>(iters, d_fsink, d_cyc);
    mcEventRecord(e); mcEventSynchronize(e);
    float ms_bf = 0.0f; mcEventElapsedTime(&ms_bf, s, e);

    mma_i8_kernel<4><<<blocks, threads>>>(100, d_isink, d_cyc);
    mcDeviceSynchronize();
    mcEventRecord(s);
    mma_i8_kernel<4><<<blocks, threads>>>(iters, d_isink, d_cyc);
    mcEventRecord(e); mcEventSynchronize(e);
    float ms_i8 = 0.0f; mcEventElapsedTime(&ms_i8, s, e);
    mcEventDestroy(s); mcEventDestroy(e);

    // Each 16x16x16 MMA = 2 * 16 * 16 * 16 = 8192 ops per Wave64!
    double total_waves = (double)blocks * waves_per_cta;
    double bf_tflops = total_waves * iters * 4.0 * 8192.0 / (ms_bf * 1e-3) / 1e12;
    double i8_tops = total_waves * iters * 4.0 * 8192.0 / (ms_i8 * 1e-3) / 1e12;
    std::printf("Full-chip (%d waves/CTA): BF16 MMA = %6.1f TFLOPS | INT8 MMA = %6.1f TOPS\n",
                waves_per_cta, bf_tflops, i8_tops);
  }

  // 4. Dual-Issue / Overlap Probe
  std::printf("\n=== 4. MMA + VALU / MMA + LDS OVERLAP (4 waves/CTA) ===\n");
  auto run_ov = [&](auto mode_tag, const char* label) -> double {
    constexpr int M = decltype(mode_tag)::value;
    int iters = 4096;
    overlap_kernel<M><<<1, 256>>>(iters, d_fsink, d_cyc);
    mcDeviceSynchronize();
    mcMemcpy(&cyc, d_cyc, sizeof(uint64_t), mcMemcpyDeviceToHost);
    double c = (double)cyc / iters;
    std::printf("%-20s : %7.2f cycles/iter\n", label, c);
    return c;
  };
  double c_mma = run_ov(std::integral_constant<int, 0>{}, "MMA_only (4x)");
  double c_val = run_ov(std::integral_constant<int, 1>{}, "VALU_only (8x FMA)");
  double c_mv  = run_ov(std::integral_constant<int, 2>{}, "MMA + VALU");
  double c_lds = run_ov(std::integral_constant<int, 3>{}, "LDS_only (4x u4)");
  double c_ml  = run_ov(std::integral_constant<int, 4>{}, "MMA + LDS");
  std::printf("MMA+VALU overlap: %.1f%% (serial=%.1f vs combined=%.1f)\n",
              100.0 * (c_mma + c_val - c_mv) / std::min(c_mma, c_val), c_mma + c_val, c_mv);
  std::printf("MMA+LDS  overlap: %.1f%% (serial=%.1f vs combined=%.1f)\n",
              100.0 * (c_mma + c_lds - c_ml) / std::min(c_mma, c_lds), c_mma + c_lds, c_ml);

  // 5. BF16 MMA Accumulator Precision Probe
  std::printf("\n=== 5. BF16 MMA HARDWARE ACCUMULATOR MANTISSA PRECISION ===\n");
  float h_out = 0.0f;
  int max_preserved_k = 0;
  for (int k = 10; k <= 25; ++k) {
    mma_acc_precision_kernel<<<1, 64>>>(k, d_fsink);
    mcDeviceSynchronize();
    mcMemcpy(&h_out, d_fsink, sizeof(float), mcMemcpyDeviceToHost);
    bool preserved = (h_out > 1.0f);
    if (preserved) max_preserved_k = k;
    std::printf("1.0 + 2^(-%2d) -> %.10f (%s)\n", k, h_out, preserved ? "PRESERVED" : "LOST");
  }
  std::printf("Effective accumulator mantissa bits: >= %d bits (IEEE FP32 = 23 explicit bits)\n", max_preserved_k);

  mcFree(d_fsink);
  mcFree(d_isink);
  mcFree(d_usink);
  mcFree(d_cyc);
  return 0;
}
