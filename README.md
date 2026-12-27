# MetaX C550 Microarchitecture Dissection & Chip Architecture Study

Engineering notebook, visual guide, and reproducible microbenchmark suite dissecting the **MetaX C550 (MACA / Wave64)** GPU microarchitecture from first principles via controlled hardware probes.

## Executive Summary: Measured MetaX C550 Silicon Parameters

| Subsystem | Parameter | Measured / Verified Value | How Derived |
|---|---|---:|---|
| **Chip & Array** | Compute Units (CUs / APs) | **104 CUs** | `mcGetDeviceProperties` |
| | Native SIMD Width | **Wave64 (`warpSize = 64`)** | Device prop + shuffle/MMA probes |
| | Boost / Idle Single-CU Clock | **1.600 GHz** (idle P-state ~0.91 GHz) | Device prop + `clock64()` calibration |
| | SIMD / Matrix Partitions per CU | **4 SIMDs + 4 Matrix Units / CU** | Linear 1→4 wave MMA scaling (`341 → 1365 FLOP/cyc/CU`) |
| | Max Residency per CU | **32 Wave64s (2,048 thr) / 32 CTAs** | Device prop |
| **Register File** | Physical 32-bit Registers / CU | **131,072 regs = 512 KB / CU** (`128 KB / SIMD`) | `regsPerMultiprocessor = 131072` |
| **Compute Pipeline** | VALU FP32 FMA Latency / Issue | **32 cycles** / **4 cycles per Wave64** (16-wide ALU) | ILP 1→12 sweep (`32 + 4*(ILP-1)`) |
| | SFU `exp2f` / `byte_perm` Latency | **76 cycles** / **32 cycles** | Dependent chain `clock64()` |
| | Wave64 `16×16×16` BF16 MMA | **32 cyc** lat / **20 cyc** rate / **277.3 TFLOPS** | 1-wave & 104-CU 8-wave/CTA peak |
| | Wave64 `16×16×16` INT8 MMA | **32 cyc** lat / **14 cyc** rate / **505.8 TOPS** | **1.82×** BF16 MMA throughput |
| | BF16 MMA Accumulator Precision | **Full IEEE-754 FP32 (23 explicit mantissa bits)** | `1.0 + 2^-23` preserved, `2^-24` lost |
| | Dual-Issue Overlap (`MMA+VALU` / `MMA+LDS`) | **100% (`MMA+VALU`)** / **90.8% (`MMA+LDS`)** | Interleaved vs serial cycle probes |
| **LDS (Shared Mem)** | Capacity / CU | **64 KB / CU** | Device prop |
| | Pointer-Chase Latency | **60 cycles** (~37.5 ns @ 1.6 GHz) | LDS P-Chase |
| | Physical Banks & Issue Width | **32 banks × 4B**, 16-lane beat, HW broadcast (`1.00×`) | Stride 0..64 sweep (plateaus at stride 32) |
| | Honest Un-Hoistable Peak BW | **18.18 TB/s** (**109.2 B/cyc/CU** = 85.3% of 128 B/cyc) | Data-dependent `uint4` (16B) probe |
| **Cache & TLB** | Per-CU L1D Cache | **16 KB / CU**, **64 B cache line**, **60 cycles** | Non-volatile P-Chase (`16→20 KB` cliff) |
| | `volatile` Memory Qualifier | **Sets L1-bypass (`glc`)** (`60 → 210 cyc` at 2 KB) | Volatile vs non-volatile P-Chase |
| | Global Shared L2 Cache | **8.00 MiB**, **~4.0–4.3 TB/s** read BW (`~160 cyc` hit) | Multi-CU working-set read sweep |
| | L2 Partition Camping | **2.6× drop** (`4.30 → 1.63 TB/s`) at 256–512 KB CTA stride | Power-of-2 CTA stride probe |
| | L1 uTLB & Huge Page Size | **32 entries × 2 MB pages = 64 MB L1 TLB reach** | 2MB & 64KB stride P-Chase (`64→96 MB` +70 cyc) |
| **HBM Memory** | Capacity & Bus | **63.59 GiB**, **4096-bit @ 1.8 GHz DDR** (`1,843.2 GB/s` theo) | Device prop |
| | Sustained Read / Copy BW | **1,636 GB/s read (88.8%)** / **1,444 GB/s copy (78.3%)** | 64–256 MB streaming `uint2`/`uint4` |
| **Control & P2P** | Empty Kernel Launch Overhead | **4.77 us Eager** vs **1.71 us/node CUDAGraph (`2.79×`)** | 2,000-launch & 100-node graph replay |
| | Host↔Device Pinned PCIe | **49.3 GB/s H2D** / **55.96 GB/s D2H** | PCIe Gen5 x16 |
| | 8-GPU MetaXLink Topology | **Symmetric All-to-All**, **54.8–55.8 GB/s uni** (~110 GB/s bi/link) | 8×8 `mcMemcpyPeer` matrix |

---

## Repository Contents

- **[`docs/VISUAL_GUIDE_FROM_ZERO.md`](docs/VISUAL_GUIDE_FROM_ZERO.md)** *(Start here!)*: Beginner-friendly, picture-first walkthrough of **how** every GPU subsystem works and **why** physics & silicon economics force it to be built that way (with 3 architectural illustrations in `docs/figures/`).
- [`docs/C550_MICROARCH_DEEP_DIVE.md`](docs/C550_MICROARCH_DEEP_DIVE.md): Full silicon architecture walkthrough, Mermaid block diagrams, mathematical derivations from probe outputs, and comparison vs NVIDIA Hopper/Blackwell & AMD CDNA3.
- [`docs/INTERVIEW_QA.md`](docs/INTERVIEW_QA.md): 15 deep Chip Architecture & GPU Microarchitecture interview questions with structured answers grounded in real hardware data.
- [`probes/`](probes/): All 7 safe, bounded MACA C++ microbenchmarks (`01` through `06` + `02b`).
- [`results/c550_measured_summary.txt`](results/c550_measured_summary.txt): Clean archived raw outputs from all probes.
