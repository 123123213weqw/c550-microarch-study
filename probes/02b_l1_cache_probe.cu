// SPDX-License-Identifier: Apache-2.0
// Probe 02B: Non-volatile L1-Cached P-Chase (Exact L1 Capacity, Latency, and Cache Line Size)
#include <mcr/mc_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

__global__ void pchase_l1_kernel(const uint32_t* __restrict__ next_arr,
                                 uint32_t mask,
                                 int iters,
                                 uint32_t* __restrict__ sink_out,
                                 uint64_t* __restrict__ cycles_out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  uint32_t idx = 0;
  for (int i = 0; i < 4096; ++i) {
    idx = next_arr[idx & mask];
  }
  uint64_t t0 = clock64();
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
    idx = next_arr[idx & mask];
  }
  uint64_t t1 = clock64();
  *sink_out = idx;
  *cycles_out = t1 - t0;
}

static double run_l1(size_t bytes, size_t stride_bytes, int iters,
                     uint32_t* d_buf, uint32_t* d_sink, uint64_t* d_cyc,
                     bool rand_perm) {
  size_t n_nodes = bytes / stride_bytes;
  if (n_nodes < 2) n_nodes = 2;
  size_t stride_u32 = stride_bytes / 4;
  size_t total_u32 = n_nodes * stride_u32;
  uint32_t mask = (uint32_t)((16ULL * 1024 * 1024) / 4 - 1);

  std::vector<uint32_t> order(n_nodes);
  std::iota(order.begin(), order.end(), 0);
  if (rand_perm) {
    std::mt19937 rng(42);
    std::shuffle(order.begin() + 1, order.end(), rng);
  }
  std::vector<uint32_t> h_arr(total_u32, 0);
  for (size_t i = 0; i < n_nodes; ++i) {
    h_arr[order[i] * stride_u32] = order[(i + 1) % n_nodes] * (uint32_t)stride_u32;
  }
  mcMemcpy(d_buf, h_arr.data(), total_u32 * 4, mcMemcpyHostToDevice);
  mcDeviceSynchronize();
  (void)mcGetLastError();
  pchase_l1_kernel<<<1, 64>>>(d_buf, mask, iters, d_sink, d_cyc);
  mcError_t e = mcDeviceSynchronize();
  if (e != mcSuccess) return -1.0;
  uint64_t cyc = 0;
  mcMemcpy(&cyc, d_cyc, sizeof(uint64_t), mcMemcpyDeviceToHost);
  return (double)cyc / (double)iters;
}

int main() {
  uint32_t *d_buf = nullptr, *d_sink = nullptr;
  uint64_t* d_cyc = nullptr;
  mcMalloc(&d_buf, 16ULL * 1024 * 1024);
  mcMemset(d_buf, 0, 16ULL * 1024 * 1024);
  mcMalloc(&d_sink, 64);
  mcMalloc(&d_cyc, sizeof(uint64_t));

  std::printf("=== L1-CACHED P-CHASE (stride=64B, random perm) ===\n");
  std::printf("%10s | %12s\n", "Size_KB", "Cycles/Load");
  for (size_t kb : {2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096, 8192, 12288}) {
    double c = run_l1(kb * 1024ULL, 64, 32768, d_buf, d_sink, d_cyc, true);
    std::printf("%10zu | %12.2f\n", kb, c);
  }

  std::printf("\n=== L1 CACHE LINE PROBE (sequential walk on 64 KB > L1) ===\n");
  std::printf("%10s | %12s\n", "Stride_B", "Cycles/Load");
  for (size_t st : {4, 8, 16, 32, 64, 128, 256}) {
    double c = run_l1(64 * 1024ULL, st, 32768, d_buf, d_sink, d_cyc, false);
    std::printf("%10zu | %12.2f\n", st, c);
  }

  mcFree(d_buf); mcFree(d_sink); mcFree(d_cyc);
  return 0;
}
