// SPDX-License-Identifier: Apache-2.0
// Probe 05: Eager vs CUDAGraph Empty Launch Overhead + Multi-GPU 8x8 P2P Topology & PCIe BW
// Strictly zero device spin-waits (host-orchestrated mcMemcpyPeerAsync + mcDeviceCanAccessPeer).
#include <mcr/mc_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

__global__ void empty_kernel() {}

int main() {
  // 1. Eager vs CUDAGraph Empty-Kernel Launch Latency (GPU 0)
  mcSetDevice(0);
  for (int i = 0; i < 100; ++i) empty_kernel<<<1, 64>>>();
  mcDeviceSynchronize();

  const int N_LAUNCH = 2000;
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < N_LAUNCH; ++i) empty_kernel<<<1, 64>>>();
  mcDeviceSynchronize();
  auto t1 = std::chrono::steady_clock::now();
  double eager_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / N_LAUNCH;

  // Capture 100-node CUDAGraph and replay 20 times (= 2000 nodes)
  mcStream_t st;
  mcStreamCreate(&st);
  mcGraph_t graph;
  mcGraphExec_t exec;
  mcStreamBeginCapture(st, mcStreamCaptureModeGlobal);
  for (int i = 0; i < 100; ++i) empty_kernel<<<1, 64, 0, st>>>();
  mcStreamEndCapture(st, &graph);
  mcGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
  mcGraphLaunch(exec, st);
  mcStreamSynchronize(st);

  auto g0 = std::chrono::steady_clock::now();
  for (int r = 0; r < 20; ++r) mcGraphLaunch(exec, st);
  mcStreamSynchronize(st);
  auto g1 = std::chrono::steady_clock::now();
  double graph_node_us = std::chrono::duration<double, std::micro>(g1 - g0).count() / (20.0 * 100.0);
  mcGraphExecDestroy(exec);
  mcGraphDestroy(graph);
  mcStreamDestroy(st);

  std::printf("=== 1. LAUNCH OVERHEAD (EMPTY KERNEL) ===\n");
  std::printf("Eager launch latency       : %.3f us/kernel\n", eager_us);
  std::printf("CUDAGraph per-node latency : %.3f us/node (%.2fx faster)\n\n",
              graph_node_us, eager_us / (graph_node_us > 1e-6 ? graph_node_us : 1e-6));

  // 2. Host <-> Device Pinned PCIe Bandwidth (GPU 0, 128 MB)
  const size_t pcie_bytes = 128ULL * 1024 * 1024;
  void *h_pin = nullptr, *d_buf0 = nullptr;
  mcMallocHost(&h_pin, pcie_bytes);
  mcMalloc(&d_buf0, pcie_bytes);
  mcEvent_t es, ee;
  mcEventCreate(&es);
  mcEventCreate(&ee);
  for (int i = 0; i < 3; ++i) mcMemcpy(d_buf0, h_pin, pcie_bytes, mcMemcpyHostToDevice);
  mcEventRecord(es);
  for (int i = 0; i < 10; ++i) mcMemcpy(d_buf0, h_pin, pcie_bytes, mcMemcpyHostToDevice);
  mcEventRecord(ee); mcEventSynchronize(ee);
  float ms_h2d = 0.0f; mcEventElapsedTime(&ms_h2d, es, ee);
  mcEventRecord(es);
  for (int i = 0; i < 10; ++i) mcMemcpy(h_pin, d_buf0, pcie_bytes, mcMemcpyDeviceToHost);
  mcEventRecord(ee); mcEventSynchronize(ee);
  float ms_d2h = 0.0f; mcEventElapsedTime(&ms_d2h, es, ee);
  mcEventDestroy(es); mcEventDestroy(ee);
  std::printf("=== 2. PINNED PCIE BANDWIDTH (128 MB, GPU 0) ===\n");
  std::printf("H2D: %.2f GB/s | D2H: %.2f GB/s\n\n",
              (10.0 * pcie_bytes) / (ms_h2d * 1e-3) / 1e9,
              (10.0 * pcie_bytes) / (ms_d2h * 1e-3) / 1e9);
  mcFreeHost(h_pin);
  mcFree(d_buf0);

  // 3. Multi-GPU 8x8 P2P Accessibility & Unidirectional Bandwidth Matrix
  int n_gpus = 0;
  mcGetDeviceCount(&n_gpus);
  if (n_gpus < 2) return 0;

  std::printf("=== 3. %dx%d P2P PEER ACCESS MATRIX ===\n", n_gpus, n_gpus);
  for (int i = 0; i < n_gpus; ++i) {
    for (int j = 0; j < n_gpus; ++j) {
      if (i == j) {
        std::printf("  -");
      } else {
        int can = 0;
        mcDeviceCanAccessPeer(&can, i, j);
        std::printf("%3d", can);
      }
    }
    std::printf("\n");
  }

  const size_t p2p_bytes = 64ULL * 1024 * 1024;
  std::vector<void*> bufs(n_gpus, nullptr);
  for (int i = 0; i < n_gpus; ++i) {
    mcSetDevice(i);
    mcMalloc(&bufs[i], p2p_bytes);
    mcMemset(bufs[i], i + 1, p2p_bytes);
    for (int j = 0; j < n_gpus; ++j) {
      if (i == j) continue;
      int can = 0;
      mcDeviceCanAccessPeer(&can, i, j);
      if (can) (void)mcDeviceEnablePeerAccess(j, 0);
    }
  }
  (void)mcGetLastError();

  std::printf("\n=== 4. %dx%d UNIDIRECTIONAL P2P BANDWIDTH MATRIX (GB/s, 64 MB) ===\n", n_gpus, n_gpus);
  std::printf("src\\dst");
  for (int j = 0; j < n_gpus; ++j) std::printf("   GPU%d", j);
  std::printf("\n");
  for (int i = 0; i < n_gpus; ++i) {
    mcSetDevice(i);
    mcEvent_t s, e; mcEventCreate(&s); mcEventCreate(&e);
    std::printf("  GPU%d ", i);
    for (int j = 0; j < n_gpus; ++j) {
      if (i == j) {
        std::printf("     -");
        continue;
      }
      mcMemcpyPeer(bufs[j], j, bufs[i], i, p2p_bytes);
      mcDeviceSynchronize();
      mcEventRecord(s);
      for (int r = 0; r < 10; ++r) {
        mcMemcpyPeer(bufs[j], j, bufs[i], i, p2p_bytes);
      }
      mcEventRecord(e);
      mcEventSynchronize(e);
      float ms = 0.0f;
      mcEventElapsedTime(&ms, s, e);
      double gbs = (10.0 * p2p_bytes) / (ms * 1e-3) / 1e9;
      std::printf("%6.1f", gbs);
    }
    mcEventDestroy(s); mcEventDestroy(e);
    std::printf("\n");
  }

  for (int i = 0; i < n_gpus; ++i) {
    mcSetDevice(i);
    mcFree(bufs[i]);
  }
  return 0;
}
