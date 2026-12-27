// SPDX-License-Identifier: Apache-2.0
// Probe 02: Memory Hierarchy Dissection (P-Chase L1/L2/HBM Latency & Capacity,
//           Cache Line Size, L1/L2 TLB, and L2/HBM Vectorized & NT-Store Bandwidth)
// Uses volatile loads + explicit bounds mask so compiler cannot hoist or mis-index.
#include <mcr/mc_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#define MC_CHECK(call)                                                         \
  do {                                                                         \
    mcError_t _e = (call);                                                     \
    if (_e != mcSuccess) {                                                     \
      std::printf("MC_ERROR %s:%d rc=%d\n", __FILE__, __LINE__, (int)_e);      \
      return 1;                                                                \
    }                                                                          \
  } while (0)

__global__ void pchase_kernel(const volatile uint32_t* __restrict__ next_arr,
                              uint32_t max_u32_mask,
                              int iters,
                              uint32_t* __restrict__ sink_out,
                              uint64_t* __restrict__ cycles_out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  uint32_t idx = 0;
  for (int i = 0; i < 2048; ++i) {
    idx = next_arr[idx & max_u32_mask];
  }
  uint64_t t0 = clock64();
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
    idx = next_arr[idx & max_u32_mask];
  }
  uint64_t t1 = clock64();
  *sink_out = idx;
  *cycles_out = t1 - t0;
}

__global__ void clock_cal_kernel(int iters, volatile float* __restrict__ sink,
                                 uint64_t* __restrict__ cyc) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  float x = *sink;
  uint64_t t0 = clock64();
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
    x = fmaf(x, 0.999999f, 0.000001f);
  }
  uint64_t t1 = clock64();
  *sink = x;
  *cyc = t1 - t0;
}

template <typename VecT, bool NT_STORE>
__global__ void stream_copy_kernel(const VecT* __restrict__ src,
                                   VecT* __restrict__ dst,
                                   size_t n_vecs) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = idx; i < n_vecs; i += stride) {
    VecT v = src[i];
    if constexpr (NT_STORE && sizeof(VecT) == 16) {
      const uint32_t* vp = reinterpret_cast<const uint32_t*>(&v);
      uint32_t* dp = reinterpret_cast<uint32_t*>(dst + i);
      __builtin_nontemporal_store(vp[0], dp + 0);
      __builtin_nontemporal_store(vp[1], dp + 1);
      __builtin_nontemporal_store(vp[2], dp + 2);
      __builtin_nontemporal_store(vp[3], dp + 3);
    } else {
      dst[i] = v;
    }
  }
}

__global__ void l2_read_kernel(const uint4* __restrict__ src,
                               size_t n_vecs,
                               int repeats,
                               uint32_t* __restrict__ sink) {
  size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  uint32_t acc = 0;
  for (int r = 0; r < repeats; ++r) {
    for (size_t i = tid; i < n_vecs; i += stride) {
      uint4 v = src[i];
      acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  }
  if (acc == 0xdeadbeefU) sink[tid & 1023] = acc;
}

// Honest un-hoistable LDS bandwidth benchmark (data-dependent address step)
template <typename VecT>
__global__ void lds_bw_honest_kernel(int iters, uint32_t* __restrict__ sink) {
  __shared__ uint4 s_buf[1024];  // 16 KB
  int tid = threadIdx.x;
  for (int i = tid; i < 1024; i += blockDim.x) {
    s_buf[i] = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();
  const VecT* sp = reinterpret_cast<const VecT*>(s_buf);
  constexpr uint32_t kMask = (uint32_t)((1024 * 16) / sizeof(VecT)) - 1u;
  uint32_t acc = 0;
  uint32_t idx = (uint32_t)tid & kMask;
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
    uint32_t base = (idx + (acc & 1u)) & kMask;
    VecT v0 = sp[(base + 0u) & kMask];
    VecT v1 = sp[(base + 256u) & kMask];
    VecT v2 = sp[(base + 512u) & kMask];
    VecT v3 = sp[(base + 768u) & kMask];
    acc ^= reinterpret_cast<const uint32_t*>(&v0)[0] ^
           reinterpret_cast<const uint32_t*>(&v1)[0] ^
           reinterpret_cast<const uint32_t*>(&v2)[0] ^
           reinterpret_cast<const uint32_t*>(&v3)[0];
    idx = (idx + 1u) & kMask;
  }
  if (acc == 0xdeadbeefU) sink[blockIdx.x * 256 + tid] = acc;
}

static double run_pchase(size_t bytes, size_t stride_bytes, int iters,
                         uint32_t* d_buf, uint32_t* d_sink, uint64_t* d_cyc,
                         bool random_perm = true) {
  size_t n_nodes = bytes / stride_bytes;
  if (n_nodes < 2) n_nodes = 2;
  size_t stride_u32 = stride_bytes / sizeof(uint32_t);
  size_t total_u32 = n_nodes * stride_u32;
  // Round mask up to power-of-2 - 1 <= allocated 256MB/4 - 1
  uint32_t mask = (uint32_t)((256ULL * 1024 * 1024) / 4 - 1);

  std::vector<uint32_t> order(n_nodes);
  std::iota(order.begin(), order.end(), 0);
  if (random_perm) {
    std::mt19937 rng(42);
    std::shuffle(order.begin() + 1, order.end(), rng);
  }
  std::vector<uint32_t> h_arr(total_u32, 0);
  for (size_t i = 0; i < n_nodes; ++i) {
    uint32_t cur = order[i];
    uint32_t nxt = order[(i + 1) % n_nodes];
    h_arr[cur * stride_u32] = nxt * (uint32_t)stride_u32;
  }
  mcMemcpy(d_buf, h_arr.data(), total_u32 * sizeof(uint32_t), mcMemcpyHostToDevice);
  mcDeviceSynchronize();
  (void)mcGetLastError();
  pchase_kernel<<<1, 64>>>(d_buf, mask, iters, d_sink, d_cyc);
  mcError_t e = mcDeviceSynchronize();
  if (e != mcSuccess) {
    std::printf("  [pchase ERR rc=%d bytes=%zu stride=%zu]\n", (int)e, bytes, stride_bytes);
    return -1.0;
  }
  uint64_t cyc = 0;
  mcMemcpy(&cyc, d_cyc, sizeof(uint64_t), mcMemcpyDeviceToHost);
  return (double)cyc / (double)iters;
}

template <typename VecT, bool NT_STORE>
static double bench_stream_bw(const void* d_src, void* d_dst, size_t bytes, int iters = 30) {
  size_t n_vecs = bytes / sizeof(VecT);
  int threads = 256;
  int blocks = (int)std::min<size_t>((n_vecs + threads - 1) / threads, 104 * 8);
  for (int i = 0; i < 5; ++i) {
    stream_copy_kernel<VecT, NT_STORE><<<blocks, threads>>>(
        reinterpret_cast<const VecT*>(d_src), reinterpret_cast<VecT*>(d_dst), n_vecs);
  }
  mcDeviceSynchronize();
  mcEvent_t s, e; mcEventCreate(&s); mcEventCreate(&e);
  mcEventRecord(s);
  for (int i = 0; i < iters; ++i) {
    stream_copy_kernel<VecT, NT_STORE><<<blocks, threads>>>(
        reinterpret_cast<const VecT*>(d_src), reinterpret_cast<VecT*>(d_dst), n_vecs);
  }
  mcEventRecord(e); mcEventSynchronize(e);
  float ms = 0.0f; mcEventElapsedTime(&ms, s, e);
  mcEventDestroy(s); mcEventDestroy(e);
  return (2.0 * (double)bytes) / ((ms * 1e-3) / iters) / 1e9;
}

template <typename VecT>
static void bench_lds_honest(const char* name, uint32_t* d_sink) {
  int blocks = 104 * 2, threads = 256, iters = 20000;
  lds_bw_honest_kernel<VecT><<<blocks, threads>>>(100, d_sink);
  mcDeviceSynchronize();
  mcEvent_t s, e; mcEventCreate(&s); mcEventCreate(&e);
  mcEventRecord(s);
  lds_bw_honest_kernel<VecT><<<blocks, threads>>>(iters, d_sink);
  mcEventRecord(e); mcEventSynchronize(e);
  float ms = 0.0f; mcEventElapsedTime(&ms, s, e);
  mcEventDestroy(s); mcEventDestroy(e);
  double total_bytes = (double)blocks * threads * iters * 4.0 * sizeof(VecT);
  double tbs = total_bytes / (ms * 1e-3) / 1e12;
  double b_per_cyc_cu = (tbs * 1e12) / (104.0 * 1.6e9);
  std::printf("Honest LDS BW %-12s : %6.2f TB/s (%6.1f GB/s/CU, %5.1f B/cyc/CU @1.6GHz)\n",
              name, tbs, (tbs * 1e3) / 104.0, b_per_cyc_cu);
}

int main() {
  float* d_fsink = nullptr;
  uint64_t* d_cyc = nullptr;
  uint32_t* d_sink = nullptr;
  MC_CHECK(mcMalloc(&d_fsink, sizeof(float)));
  MC_CHECK(mcMalloc(&d_cyc, sizeof(uint64_t)));
  MC_CHECK(mcMalloc(&d_sink, 104 * 2 * 256 * sizeof(uint32_t)));
  float init_f = 1.0001f;
  MC_CHECK(mcMemcpy(d_fsink, &init_f, sizeof(float), mcMemcpyHostToDevice));

  clock_cal_kernel<<<1, 64>>>(20000, d_fsink, d_cyc);
  mcDeviceSynchronize();
  auto t_wall0 = std::chrono::steady_clock::now();
  clock_cal_kernel<<<1, 64>>>(200000, d_fsink, d_cyc);
  mcDeviceSynchronize();
  auto t_wall1 = std::chrono::steady_clock::now();
  uint64_t cal_cyc = 0;
  mcMemcpy(&cal_cyc, d_cyc, sizeof(uint64_t), mcMemcpyDeviceToHost);
  double wall_us = std::chrono::duration<double, std::micro>(t_wall1 - t_wall0).count();
  double tick_ghz = (double)cal_cyc / (wall_us * 1e3);
  std::printf("=== CLOCK64 CALIBRATION ===\n");
  std::printf("clock64_ticks=%llu wall_us=%.1f est_clock64_rate=%.4f GHz (FMA cyc=%.2f)\n\n",
              (unsigned long long)cal_cyc, wall_us, tick_ghz, (double)cal_cyc / 200000.0);

  const size_t max_pchase = 256ULL * 1024 * 1024;
  uint32_t* d_buf = nullptr;
  MC_CHECK(mcMalloc(&d_buf, max_pchase));
  MC_CHECK(mcMemset(d_buf, 0, max_pchase));

  std::printf("=== 1. P-CHASE CACHE HIERARCHY (stride=128B, random perm) ===\n");
  std::printf("%12s | %12s | %10s\n", "Size_KB", "Cycles/Load", "Est_ns");
  std::vector<size_t> sizes_kb = {
      2, 4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256, 512,
      1024, 2048, 4096, 6144, 8192, 10240, 12288, 16384, 32768, 65536, 131072};
  for (size_t kb : sizes_kb) {
    int iters = (kb <= 512) ? 32768 : ((kb <= 16384) ? 16384 : 8192);
    double c = run_pchase(kb * 1024ULL, 128, iters, d_buf, d_sink, d_cyc, true);
    if (c < 0) break;
    std::printf("%12zu | %12.2f | %10.2f\n", kb, c, (tick_ghz > 0.01 ? c / tick_ghz : 0.0));
  }

  std::printf("\n=== 2. CACHE LINE SIZE PROBE (sequential walk on 128 KB, varying stride) ===\n");
  std::printf("%12s | %12s\n", "Stride_B", "Cycles/Load");
  for (size_t st : {4, 8, 16, 32, 64, 128, 256, 512}) {
    double c = run_pchase(128 * 1024ULL, st, 16384, d_buf, d_sink, d_cyc, false);
    if (c < 0) break;
    std::printf("%12zu | %12.2f\n", st, c);
  }

  std::printf("\n=== 3A. TLB PROBE (stride=64KB, random perm) ===\n");
  std::printf("%10s | %10s | %12s\n", "Pages_64KB", "Span_MB", "Cycles/Load");
  for (size_t np : {4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 2048}) {
    size_t span = np * 65536ULL;
    if (span > max_pchase) break;
    double c = run_pchase(span, 65536ULL, 8192, d_buf, d_sink, d_cyc, true);
    if (c < 0) break;
    std::printf("%10zu | %10.2f | %12.2f\n", np, span / (1024.0 * 1024.0), c);
  }

  std::printf("\n=== 3B. TLB PROBE (stride=2MB, random perm) ===\n");
  std::printf("%10s | %10s | %12s\n", "Pages_2MB", "Span_MB", "Cycles/Load");
  for (size_t np : {2, 4, 8, 16, 24, 32, 48, 64, 96, 128}) {
    size_t span = np * 2ULL * 1024 * 1024;
    if (span > max_pchase) break;
    double c = run_pchase(span, 2ULL * 1024 * 1024, 4096, d_buf, d_sink, d_cyc, true);
    if (c < 0) break;
    std::printf("%10zu | %10.2f | %12.2f\n", np, span / (1024.0 * 1024.0), c);
  }
  mcFree(d_buf);

  std::printf("\n=== 4. HBM STREAMING COPY BANDWIDTH (256 MB src -> 256 MB dst = 512 MB/iter) ===\n");
  const size_t hbm_bytes = 256ULL * 1024 * 1024;
  void *d_src = nullptr, *d_dst = nullptr;
  MC_CHECK(mcMalloc(&d_src, hbm_bytes));
  MC_CHECK(mcMalloc(&d_dst, hbm_bytes));
  MC_CHECK(mcMemset(d_src, 1, hbm_bytes));
  std::printf("uint32 (4B)  copy      : %.1f GB/s\n", bench_stream_bw<uint32_t, false>(d_src, d_dst, hbm_bytes));
  std::printf("uint2  (8B)  copy      : %.1f GB/s\n", bench_stream_bw<uint2, false>(d_src, d_dst, hbm_bytes));
  std::printf("uint4  (16B) copy      : %.1f GB/s\n", bench_stream_bw<uint4, false>(d_src, d_dst, hbm_bytes));
  std::printf("uint4  (16B) NT-store  : %.1f GB/s\n", bench_stream_bw<uint4, true>(d_src, d_dst, hbm_bytes));

  std::printf("\n=== 5. L2 AGGREGATE READ BANDWIDTH (varying working set, uint4 16B) ===\n");
  for (size_t mb : {1, 2, 4, 6, 8, 12, 16, 32, 64}) {
    size_t sz = mb * 1024ULL * 1024;
    size_t n_vecs = sz / 16;
    int repeats = (mb <= 8) ? 200 : 40;
    int blocks = 104 * 4;
    l2_read_kernel<<<blocks, 256>>>(reinterpret_cast<const uint4*>(d_src), n_vecs, 5, d_sink);
    mcDeviceSynchronize();
    mcEvent_t s, e; mcEventCreate(&s); mcEventCreate(&e);
    mcEventRecord(s);
    l2_read_kernel<<<blocks, 256>>>(reinterpret_cast<const uint4*>(d_src), n_vecs, repeats, d_sink);
    mcEventRecord(e); mcEventSynchronize(e);
    float ms = 0.0f; mcEventElapsedTime(&ms, s, e);
    mcEventDestroy(s); mcEventDestroy(e);
    double gbs = ((double)sz * repeats) / (ms * 1e-3) / 1e9;
    std::printf("L2_read %3zu MB : %8.1f GB/s\n", mb, gbs);
  }

  std::printf("\n=== 6. HONEST UN-HOISTABLE LDS BANDWIDTH ===\n");
  bench_lds_honest<uint32_t>("uint32 (4B)", d_sink);
  bench_lds_honest<uint2>("uint2  (8B)", d_sink);
  bench_lds_honest<uint4>("uint4  (16B)", d_sink);

  mcFree(d_src);
  mcFree(d_dst);
  mcFree(d_fsink);
  mcFree(d_cyc);
  mcFree(d_sink);
  return 0;
}
