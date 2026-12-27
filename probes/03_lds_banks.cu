// SPDX-License-Identifier: Apache-2.0
// Probe 03: LDS (Shared Memory) Bank Count, Latency, Broadcast, and Bandwidth
#include <mcr/mc_runtime.h>

#include <cstdint>
#include <cstdio>

// Pointer-chase in LDS to measure exact single-load latency (cycles)
__global__ void lds_latency_kernel(uint32_t* __restrict__ sink, uint64_t* __restrict__ cyc) {
  __shared__ uint32_t s[1024];
  int tid = threadIdx.x;
  for (int i = tid; i < 1024; i += blockDim.x) {
    s[i] = (i + 17) & 1023;
  }
  __syncthreads();
  if (tid != 0) return;
  uint32_t idx = 0;
  for (int i = 0; i < 128; ++i) idx = s[idx];
  uint64_t t0 = clock64();
#pragma unroll 1
  for (int i = 0; i < 4096; ++i) {
    idx = s[idx];
  }
  uint64_t t1 = clock64();
  *sink = idx;
  *cyc = t1 - t0;
}

// Bank-conflict stride sweep across all 64 lanes of a Wave64!
// Each lane repeatedly reads s[(lane * stride) & 4095] (4-byte words)
__global__ void lds_bank_stride_kernel(int stride, int iters,
                                       uint32_t* __restrict__ sink,
                                       uint64_t* __restrict__ cyc) {
  __shared__ uint32_t s[4096];
  int lane = threadIdx.x;
  for (int i = lane; i < 4096; i += blockDim.x) {
    s[i] = (uint32_t)((i * stride) & 4095);
  }
  __syncthreads();
  uint32_t base = (uint32_t)((lane * stride) & 4095);
  uint32_t acc = 0;
  // Use dependent index masking to prevent dead-code elimination & keep exact stride address!
  uint64_t t0 = clock64();
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
    uint32_t addr = (base + (acc & 0u)) & 4095u;
    uint32_t v = s[addr];
    acc += v;
    base = (base + 64u * (uint32_t)stride) & 4095u;  // advance by full wave
  }
  uint64_t t1 = clock64();
  if (lane == 0) *cyc = t1 - t0;
  if (acc == 0xdeadbeefU) sink[lane] = acc;
}

// LDS bandwidth across 4B / 8B / 16B loads (4 Wave64s = 256 threads per CTA, 104 CTAs)
template <typename VecT>
__global__ void lds_bw_kernel(int iters, uint32_t* __restrict__ sink) {
  __shared__ uint4 s_buf[1024];  // 16 KB
  int tid = threadIdx.x;
  for (int i = tid; i < 1024; i += blockDim.x) {
    s_buf[i] = make_uint4(i, i + 1, i + 2, i + 3);
  }
  __syncthreads();
  const VecT* sp = reinterpret_cast<const VecT*>(s_buf);
  constexpr size_t n_vecs = (1024 * 16) / sizeof(VecT);
  uint32_t acc = 0;
  size_t idx = tid % n_vecs;
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
    VecT v0 = sp[(idx + 0) % n_vecs];
    VecT v1 = sp[(idx + 256) % n_vecs];
    VecT v2 = sp[(idx + 512) % n_vecs];
    VecT v3 = sp[(idx + 768) % n_vecs];
    acc ^= reinterpret_cast<const uint32_t*>(&v0)[0] ^
           reinterpret_cast<const uint32_t*>(&v1)[0] ^
           reinterpret_cast<const uint32_t*>(&v2)[0] ^
           reinterpret_cast<const uint32_t*>(&v3)[0];
  }
  if (acc == 0xdeadbeefU) sink[blockIdx.x * 256 + tid] = acc;
}

template <typename VecT>
static void bench_lds_bw(const char* name, uint32_t* d_sink) {
  int blocks = 104 * 2;
  int threads = 256;
  int iters = 40000;
  lds_bw_kernel<VecT><<<blocks, threads>>>(100, d_sink);
  mcDeviceSynchronize();
  mcEvent_t s, e;
  mcEventCreate(&s);
  mcEventCreate(&e);
  mcEventRecord(s);
  lds_bw_kernel<VecT><<<blocks, threads>>>(iters, d_sink);
  mcEventRecord(e);
  mcEventSynchronize(e);
  float ms = 0.0f;
  mcEventElapsedTime(&ms, s, e);
  mcEventDestroy(s);
  mcEventDestroy(e);
  double total_bytes = (double)blocks * threads * iters * 4.0 * sizeof(VecT);
  double tbs = total_bytes / (ms * 1e-3) / 1e12;
  std::printf("LDS BW %-12s : %6.2f TB/s (chip-wide across 104 CUs, %.1f GB/s/CU)\n",
              name, tbs, (tbs * 1e3) / 104.0);
}

int main() {
  uint32_t* d_sink = nullptr;
  uint64_t* d_cyc = nullptr;
  mcMalloc(&d_sink, 104 * 2 * 256 * sizeof(uint32_t));
  mcMalloc(&d_cyc, sizeof(uint64_t));

  lds_latency_kernel<<<1, 64>>>(d_sink, d_cyc);
  mcDeviceSynchronize();
  uint64_t cyc = 0;
  mcMemcpy(&cyc, d_cyc, sizeof(uint64_t), mcMemcpyDeviceToHost);
  std::printf("=== 1. LDS POINTER-CHASE LATENCY ===\n");
  std::printf("LDS_latency_cycles: %.2f cycles/load\n\n", (double)cyc / 4096.0);

  std::printf("=== 2. LDS BANK STRIDE SWEEP (Wave64, 4-byte words) ===\n");
  std::printf("%10s | %14s | %10s\n", "Stride_4B", "Cycles/Load", "Ratio_vs_1");
  double base_c = 0.0;
  for (int st : {0, 1, 2, 4, 8, 16, 32, 64}) {
    int iters = 8192;
    lds_bank_stride_kernel<<<1, 64>>>(st, iters, d_sink, d_cyc);
    mcDeviceSynchronize();
    mcMemcpy(&cyc, d_cyc, sizeof(uint64_t), mcMemcpyDeviceToHost);
    double c = (double)cyc / iters;
    if (st == 1) base_c = c;
    std::printf("%10d | %14.2f | %9.2fx\n", st, c, (base_c > 0.0 ? c / base_c : 1.0));
  }

  std::printf("\n=== 3. LDS PEAK READ BANDWIDTH (208 CTAs x 256 thr) ===\n");
  bench_lds_bw<uint32_t>("uint32 (4B)", d_sink);
  bench_lds_bw<uint2>("uint2  (8B)", d_sink);
  bench_lds_bw<uint4>("uint4  (16B)", d_sink);

  mcFree(d_sink);
  mcFree(d_cyc);
  return 0;
}
