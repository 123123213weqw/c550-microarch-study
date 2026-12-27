// SPDX-License-Identifier: Apache-2.0
// Probe 01: Hardware Device Properties, Clocks, and Runtime Limits
#include <mcr/mc_runtime.h>

#include <cstdio>
#include <cstdint>

int main() {
  int count = 0;
  mcError_t err = mcGetDeviceCount(&count);
  if (err != mcSuccess || count <= 0) {
    std::printf("ERROR: mcGetDeviceCount failed rc=%d count=%d\n", (int)err, count);
    return 1;
  }
  std::printf("DEVICE_COUNT: %d\n", count);

  mcDeviceProp_t prop{};
  err = mcGetDeviceProperties(&prop, 0);
  if (err != mcSuccess) {
    std::printf("ERROR: mcGetDeviceProperties failed rc=%d\n", (int)err);
    return 1;
  }

  std::printf("name: %s\n", prop.name);
  std::printf("major.minor: %d.%d\n", prop.major, prop.minor);
  std::printf("multiProcessorCount (CUs): %d\n", prop.multiProcessorCount);
  std::printf("warpSize: %d\n", prop.warpSize);
  std::printf("clockRate_kHz: %d (%.3f GHz)\n", prop.clockRate, prop.clockRate / 1e6);
  std::printf("memoryClockRate_kHz: %d (%.3f GHz)\n", prop.memoryClockRate, prop.memoryClockRate / 1e6);
  std::printf("memoryBusWidth_bits: %d\n", prop.memoryBusWidth);
  double theo_hbm_gbs = 2.0 * (double)prop.memoryClockRate * 1e3 * ((double)prop.memoryBusWidth / 8.0) / 1e9;
  std::printf("theoretical_hbm_bw_gbs_ddr2x: %.1f\n", theo_hbm_gbs);
  std::printf("totalGlobalMem_bytes: %zu (%.2f GiB)\n", prop.totalGlobalMem, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
  std::printf("l2CacheSize_bytes: %d (%.2f MiB)\n", prop.l2CacheSize, prop.l2CacheSize / (1024.0 * 1024.0));
  std::printf("sharedMemPerBlock_bytes: %zu\n", prop.sharedMemPerBlock);
  std::printf("sharedMemPerMultiprocessor_bytes: %zu\n", prop.sharedMemPerMultiprocessor);
  std::printf("regsPerBlock: %d\n", prop.regsPerBlock);
  std::printf("regsPerMultiprocessor: %d\n", prop.regsPerMultiprocessor);
  std::printf("maxThreadsPerBlock: %d\n", prop.maxThreadsPerBlock);
  std::printf("maxThreadsPerMultiProcessor: %d\n", prop.maxThreadsPerMultiProcessor);
  std::printf("maxWavesPerCU: %d\n", prop.maxThreadsPerMultiProcessor / (prop.warpSize > 0 ? prop.warpSize : 64));
  std::printf("maxBlocksPerMultiProcessor: %d\n", prop.maxBlocksPerMultiProcessor);
  std::printf("totalConstMem_bytes: %zu\n", prop.totalConstMem);
  std::printf("asyncEngineCount: %d\n", prop.asyncEngineCount);
  std::printf("concurrentKernels: %d\n", prop.concurrentKernels);
  std::printf("unifiedAddressing: %d\n", prop.unifiedAddressing);
  std::printf("managedMemory: %d\n", prop.managedMemory);
  std::printf("pciBusID: %d, pciDeviceID: %d\n", prop.pciBusID, prop.pciDeviceID);

  // Measure actual GPU clock64() tick rate vs wall clock!
  return 0;
}
