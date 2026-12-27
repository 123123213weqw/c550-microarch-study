// SPDX-License-Identifier: Apache-2.0
// Probe 06: Single-CU SIMD Partition Scaling, Active-Wave Occupancy,
//           and L2 Partition-Camping / Stride Hashing Probe
#include <mcr/mc_runtime.h>

#include <cstdint>
#include <cstdio>

// Run W Wave64s in a single CTA on 1 CU:
// Throughput scales linearly up to (#SIMDs per CU), then saturates!
__global__ void simd_scaling_kernel(int iters, float* __restrict__ sink, uint64_t* __restrict__ cyc) {
  float a0 = 1.0f + 1e-4f * threadIdx.x;
  float a1 = 1.1f + 1e-4f * threadIdx.x;
  float a2 = 1.2f + 1e-4f * threadIdx.x;
  float a3 = 1.3f + 1e-4f * threadIdx.x;
  __syncthreads();
  uint64_t t0 = clock64();
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
    a0 = fmaf(a0, 0.999999f, 0.000001f);
    a1 = fmaf(a1, 0.999999f, 0.000001f);
    a2 = fmaf(a2, 0.999999f, 0.000001f);
    a3 = fmaf(a3, 0.999999f, 0.000001f);
  }
  __syncthreads();
  uint64_t t1 = clock64();
  if (threadIdx.x == 0) *cyc = t1 - t0;
  float s = a0 + a1 + a2 + a3;
  if (s == 123456.7f) sink[threadIdx.x] = s;
}

// Same for BF16 MMA across W Wave64s on 1 CU -> reveals #Matrix Units per CU!
using f32x4 = float __attribute__((ext_vector_type(4)));
using bf16x4 = short __attribute__((ext_vector_type(4)));

__global__ void mma_simd_scaling_kernel(int iters, float* __restrict__ sink, uint64_t* __restrict__ cyc) {
  bf16x4 a = {0x3f80, 0x3f80, 0x3f80, 0x3f80};
  bf16x4 b = {0x3f80, 0x3f80, 0x3f80, 0x3f80};
  f32x4 d0 = {0.f, 0.f, 0.f, 0.f}, d1 = {0.f, 0.f, 0.f, 0.f};
  __syncthreads();
  uint64_t t0 = clock64();
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
#if defined(__MACA_ARCH__)
    d0 = __builtin_mxc_mma_16x16x16bf16(a, b, d0);
    d1 = __builtin_mxc_mma_16x16x16bf16(a, b, d1);
#endif
  }
  __syncthreads();
  uint64_t t1 = clock64();
  if (threadIdx.x == 0) *cyc = t1 - t0;
  if (d0[0] + d1[0] == 999999.0f) sink[threadIdx.x] = d0[0];
}

// L2 Partition Camping probe: 104 CTAs read uint4 at varying power-of-2 CTA address strides
__global__ void l2_camping_kernel(const uint4* __restrict__ buf,
                                  size_t mask_vecs,
                                  size_t cta_stride_vecs,
                                  int iters,
                                  uint32_t* __restrict__ sink) {
  size_t base = (size_t)blockIdx.x * cta_stride_vecs + threadIdx.x;
  uint32_t acc = 0;
  for (int i = 0; i < iters; ++i) {
    uint4 v = buf[(base + (size_t)i * 256) & mask_vecs];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0xdeadbeefU) sink[blockIdx.x * 256 + threadIdx.x] = acc;
}

int main() {
  float* d_fsink = nullptr;
  uint32_t* d_usink = nullptr;
  uint64_t* d_cyc = nullptr;
  mcMalloc(&d_fsink, 4096 * sizeof(float));
  mcMalloc(&d_usink, 104 * 256 * sizeof(uint32_t));
  mcMalloc(&d_cyc, sizeof(uint64_t));
  uint64_t cyc = 0;

  std::printf("=== 1. SINGLE-CU VALU FMA SCALING (1..16 Wave64s in 1 CTA) ===\n");
  std::printf("%8s | %12s | %18s\n", "Waves", "Total_Cyc", "FMA_insts/cyc/CU");
  int iters = 4096;
  for (int w : {1, 2, 3, 4, 6, 8, 12, 16}) {
    simd_scaling_kernel<<<1, w * 64>>>(iters, d_fsink, d_cyc);
    mcDeviceSynchronize();
    mcMemcpy(&cyc, d_cyc, sizeof(uint64_t), mcMemcpyDeviceToHost);
    double insts_per_cyc = (double)w * iters * 4.0 / (double)cyc;
    std::printf("%8d | %12llu | %18.2f\n", w, (unsigned long long)cyc, insts_per_cyc);
  }

  std::printf("\n=== 2. SINGLE-CU BF16 MMA SCALING (1..16 Wave64s in 1 CTA) ===\n");
  std::printf("%8s | %12s | %18s | %16s\n", "Waves", "Total_Cyc", "MMA_insts/cyc/CU", "BF16_FLOP/cyc/CU");
  for (int w : {1, 2, 3, 4, 6, 8, 12, 16}) {
    mma_simd_scaling_kernel<<<1, w * 64>>>(iters, d_fsink, d_cyc);
    mcDeviceSynchronize();
    mcMemcpy(&cyc, d_cyc, sizeof(uint64_t), mcMemcpyDeviceToHost);
    double mma_per_cyc = (double)w * iters * 2.0 / (double)cyc;
    std::printf("%8d | %12llu | %18.3f | %16.1f\n",
                w, (unsigned long long)cyc, mma_per_cyc, mma_per_cyc * 8192.0);
  }

  std::printf("\n=== 3. L2 PARTITION CAMPING PROBE (104 CTAs x 256 thr, 64 MB buffer) ===\n");
  const size_t sz = 64ULL * 1024 * 1024;
  void* d_buf = nullptr;
  mcMalloc(&d_buf, sz);
  mcMemset(d_buf, 3, sz);
  size_t mask_vecs = (sz / 16) - 1;
  for (size_t stride_b : {4096ULL, 8192ULL, 16384ULL, 32768ULL, 65536ULL, 131072ULL, 262144ULL, 524288ULL, 1048576ULL}) {
    int rep = 2000;
    l2_camping_kernel<<<104, 256>>>(reinterpret_cast<const uint4*>(d_buf), mask_vecs, stride_b / 16, 100, d_usink);
    mcDeviceSynchronize();
    mcEvent_t s, e; mcEventCreate(&s); mcEventCreate(&e);
    mcEventRecord(s);
    l2_camping_kernel<<<104, 256>>>(reinterpret_cast<const uint4*>(d_buf), mask_vecs, stride_b / 16, rep, d_usink);
    mcEventRecord(e); mcEventSynchronize(e);
    float ms = 0.0f; mcEventElapsedTime(&ms, s, e);
    mcEventDestroy(s); mcEventDestroy(e);
    double gbs = (double)104 * 256 * rep * 16.0 / (ms * 1e-3) / 1e9;
    std::printf("CTA_stride=%7zu KB -> %8.1f GB/s\n", stride_b / 1024, gbs);
  }

  mcFree(d_buf);
  mcFree(d_fsink);
  mcFree(d_usink);
  mcFree(d_cyc);
  return 0;
}
