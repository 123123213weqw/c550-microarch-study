# MetaX C550 Microarchitecture Deep Dive (Measured Silicon Analysis)

This document reconstructs the full hardware microarchitecture of the **MetaX C550** GPU directly from controlled microbenchmark measurements (`probes/01..06`), translating raw cycle counts and bandwidth curves into clean chip-architecture mental models.

---

## 1. Chip-Level Block Diagram

```mermaid
flowchart TB
    subgraph HOST["Host & Control Path"]
        CPU["Host CPU<br/>PCIe Gen5 x16: 49.3 GB/s H2D / 56.0 GB/s D2H"]
        CP["Command Processor & Hardware Queues<br/>Eager Launch: 4.77 us | CUDAGraph Node: 1.71 us"]
    end

    subgraph CHIP["MetaX C550 Die (104 CUs @ 1.60 GHz, Wave64)"]
        subgraph CU["1 of 104 Compute Units (CU / AP) — Max 32 Waves (2,048 thr)"]
            S0["SIMD 0 + Matrix 0<br/>16-wide FP32 ALU<br/>128 KB RF"]
            S1["SIMD 1 + Matrix 1<br/>16-wide FP32 ALU<br/>128 KB RF"]
            S2["SIMD 2 + Matrix 2<br/>16-wide FP32 ALU<br/>128 KB RF"]
            S3["SIMD 3 + Matrix 3<br/>16-wide FP32 ALU<br/>128 KB RF"]
            LDS["64 KB LDS (Shared Memory)<br/>32 Banks x 4B = 128 B/cyc/CU<br/>60 cyc lat | HW Broadcast | 18.2 TB/s chip"]
            L1["16 KB Vector L1D Cache<br/>64B Line | 60 cyc lat<br/>Non-Coherent (volatile bypasses L1)"]
            UTLB["L1 uTLB: 32 Entries<br/>2 MB Huge Pages = 64 MB Reach"]
        end
        XBAR["On-Chip Crossbar / NoC<br/>(Power-of-2 L2 Slice Hashing; 256-512 KB Camping Cliff)"]
        L2["8.00 MiB Shared L2 Cache<br/>~4.0-4.3 TB/s Read BW | ~160 cyc Hit"]
    end

    HBM["63.59 GiB HBM (4096-bit @ 1.8 GHz DDR)<br/>1,843 GB/s Theo | 1,636 GB/s Read | 1,444 GB/s Copy"]
    LINK["8-GPU Symmetric All-to-All MetaXLink Fabric<br/>54.8-55.8 GB/s Uni (~110 GB/s Bi) per Pair"]

    CPU --> CP --> CU
    CU --> XBAR --> L2 --> HBM
    L2 <--> LINK
```

---

## 2. Compute Unit (CU) & Wave64 Execution Pipeline

### 2.1 Deriving the 4-SIMD, 16-Wide Physical ALU Structure
From **Probe 04 (VALU FMA ILP Sweep)** on 1 Wave64:
- `ILP = 1`: `32.12 cycles/iter`
- `ILP = 2`: `36.10 cycles/iter` (`+4.0` cycles)
- `ILP = 4`: `44.10 cycles/iter` (`+4.0` cycles/FMA)
- `ILP = 8`: `60.10 cycles/iter` (`+4.0` cycles/FMA)
- `ILP = 12`: `76.02 cycles/iter` (`+4.0` cycles/FMA)

**Exact hardware formula**:
$$\text{Cycles}(\text{ILP}) = L_{\text{FMA}} + 4 \times (\text{ILP} - 1) = 32 + 4(\text{ILP} - 1)$$

Why **exactly 4 cycles** per Wave64 FMA?
- A Wave64 has **64 lanes**. Executing it over **4 clock cycles** proves each SIMD partition has a **16-wide physical FP32 vector ALU** ($64 / 16 = 4$ cycles per wave instruction, identical in principle to AMD GCN/CDNA's 16-wide Wave64 SIMDs!).
- **Single-CU Wave Scaling (Probe 06)** independently proves **4 SIMD partitions per CU**:
  - At `ILP = 4`, one wave executes 4 FMAs (`4 × 4 = 16` busy cycles) inside a `44`-cycle dependency window, leaving 28 idle cycles per SIMD.
  - Thus **2 waves can interleave on the same SIMD** with zero slowdown (`2 × 16 = 32 < 44`), and across **4 SIMDs**, **`1, 2, 3, 4, 6, 8` Wave64s ALL finish in the exact same `180,268` cycles**!
  - At `12` waves (`3` waves/SIMD → `3 × 16 = 48 > 44`), total cycles jump by `1.5×` (`270,392`).

### 2.2 Register File Sizing (`512 KB / CU`)
- `regsPerMultiprocessor = 131,072` 32-bit registers = **`512 KB` SRAM per CU** (`128 KB` per SIMD partition — **8× larger than the 64 KB LDS and 32× larger than the 16 KB L1D**!).
- At max residency (`32` Wave64s/CU = `2,048` threads/CU): `131,072 / 2,048 = 64` 32-bit registers per thread.
- If a kernel uses `128` VGPRs/thread, max occupancy drops to `16` waves/CU (`4` waves/SIMD); at `256` VGPRs/thread, `8` waves/CU (`2` waves/SIMD).

---

## 3. Matrix Core (`16×16×16` MMA) & Dual-Issue Concurrency

### 3.1 Four Independent Matrix Units per CU
From **Probe 06 (Single-CU BF16 MMA Scaling, 2 independent MMAs/iter)**:
- `1 wave`: `196,680` cyc (`341.2 FLOP/cyc/CU`)
- `2 waves`: `196,680` cyc (`682.4 FLOP/cyc/CU` — exact `2.00×`)
- `3 waves`: `196,680` cyc (`1,023.6 FLOP/cyc/CU` — exact `3.00×`)
- `4 waves`: `196,680` cyc (`1,364.8 FLOP/cyc/CU` — exact `4.00×`!)
- `6 waves`: `295,000` cyc (`1.50×` time — waves 5 & 6 share SIMDs 0 & 1!)
- `8 waves`: `295,000` cyc (`1,819.9 FLOP/cyc/CU` — hides the `32`-cycle MMA latency across 2 waves/Matrix Unit!)
- `16 waves`: `565,336` cyc (`1,899.3 FLOP/cyc/CU`)

**Measured Full-Chip Peak (104 CUs, 8 waves/CTA)**:
- **BF16 `16×16×16` MMA**: **`277.3 TFLOPS`** (`32`-cycle latency, `20`-cycle single-wave rate)
- **INT8 `16×16×16` MMA**: **`505.8 TOPS`** (`32`-cycle latency, `14`-cycle single-wave rate — **`1.82×` faster than BF16**)

### 3.2 True IEEE-754 FP32 Hardware Accumulator
Probe 04 tested `1.0f + 2^(-k) * 1.0f` directly through `__builtin_mxc_mma_16x16x16bf16`:
- `k = 10 .. 23`: **ALL PRESERVED** (`1.0 + 2^-23 = 1.0000001192`)
- `k = 24`: **LOST** (`1.0000000000`)
- **Architectural takeaway**: Unlike reduced-precision FP22 accumulators found in some FP8 tensor engines, C550's BF16 MMA implements a **full 23-bit explicit mantissa IEEE-754 FP32 accumulator** — explaining why long-context FlashDecoding/Attention online softmax accumulations remain numerically rock-solid.

### 3.3 True Dual-Issue Overlap (`MMA + VALU` and `MMA + LDS`)
Probe 04 interleaved `4× BF16 MMA` with `8× FP32 FMA` and `4× uint4 LDS loads`:
- `MMA_only (4x)`: `80.02 cyc`
- `VALU_only (8x FMA)`: `52.01 cyc`
- **`MMA + VALU`**: **`76.03 cyc`** → **`100%` hardware concurrency!** Matrix instructions and VALU instructions run on independent execution pipes.
- `LDS_only (4x u4)`: `44.05 cyc`
- **`MMA + LDS`**: **`84.05 cyc`** → **`90.8%` overlap!**
- **Why this matters for FlashAttention / K8V4**: Softmax (`exp2f`, `fmaf`), `byte_perm` INT4→BF16 unpacking, and LDS staging can be **completely hidden behind `16×16×16` MMA cycles** as long as each CU has ≥ 4 active waves!

---

## 4. LDS (Shared Memory): 32-Bank Proof & Compiler-Hoisting Lesson

### 4.1 Exact 32-Bank, 16-Lane Beat Proof (Probe 03)
Wave64 stride sweep across 4-byte words (`smem[(lane * stride) & 4095]`):

| Stride (4B words) | Cycles/Load | Extra Penalty | Bank-Conflict Interpretation |
|---:|---:|---:|---|
| `0` (Broadcast) | **88.00** | `+0` (`1.00×`) | **Hardware Broadcast supported** (all lanes read same address conflict-free) |
| `1` | **88.00** | `+0` (`1.00×`) | 0-way conflict |
| `2` | **88.00** | `+0` (`1.00×`) | **0-way conflict!** (`16 lanes × stride 2 = 32` fits in **32 banks**!) |
| `4` | **92.00** | `+4` | 2-way conflict per 16-lane beat |
| `8` | **100.00** | `+12` | 4-way conflict |
| `16` | **116.00** | `+28` | 8-way conflict |
| `32` | **148.00** | `+60` | 16-way conflict (max for 16-lane beat) |
| `64` | **148.00** | `+60` | **Exact plateau at stride 32 → proves 32 physical 4B banks!** |

### 4.2 Honest Bandwidth & Microbenchmarking Pitfall
- Naive constant-index LDS read loops got hoisted/CSE'd by `mxcc -O3` to a fake `105 TB/s`.
- Making the LDS index data-dependent (`base = (idx + (acc & 1u)) & kMask`) revealed the **true physical silicon ceiling**:
  - `uint32 (4B)`: `5.90 TB/s` (`35.4 B/cyc/CU`)
  - `uint2  (8B)`: `11.80 TB/s` (`70.9 B/cyc/CU`)
  - **`uint4 (16B)`: `18.18 TB/s` (`174.8 GB/s/CU`, `109.2 B/cyc/CU @ 1.6 GHz`)** — **`85.3%` of theoretical `32 banks × 4B = 128 B/cyc/CU`**!

---

## 5. Cache Hierarchy, `volatile` Bypass, L2 Partition Camping & TLB

### 5.1 L1D Cache (`16 KB / CU`, `64 B` Line, `60 Cycles`)
From non-volatile P-Chase (**Probe 02B**):
- `2 KB .. 16 KB`: flat **`60.00 cycles`** (~37.5 ns @ 1.6 GHz)
- `20 KB`: jumps to **`114.76 cycles`**; `24 KB`: **`171.63 cycles`** → exact **`16 KB` per-CU L1D**!
- Sequential stride walk on 64 KB (`> 16 KB` L1): `4B → 71.9`, `8B → 75.9`, `16B → 88.8`, `32B → 116.2`, **`64B → 175.6` (100% miss!)** → exact **`64-byte` L1 cache line**!
- **Crucial MACA ISA quirk**: Marking a global pointer `volatile` immediately jumped `2 KB` latency from `60 cyc` to `210 cyc` — proving **`volatile` sets the L1-bypass (`glc`) flag** in hardware (bypassing the non-coherent L1D to hit L2 directly!).

### 5.2 Shared L2 Cache (`8.00 MiB`, `4.0–4.3 TB/s`) & Partition Camping
- Chip-wide multi-CU read sweep (**Probe 02**): peaks at **`3,986–4,300 GB/s`** (`4 MB` working set), rolls off at **`8 MB` (`2,652 GB/s`)**, and settles at **`1,615–1,668 GB/s` (`12–64 MB` = HBM)** — exact confirmation of `l2CacheSize_bytes = 8.00 MiB`.
- **L2 Partition Camping (Probe 06)**: When 104 CTAs read a 64 MB buffer separated by a power-of-2 CTA stride:
  - `4–64 KB` stride: **`4,049–4,300 GB/s`** (evenly hashed across all L2 slices)
  - **`256–512 KB` stride: collapses to `1,633–1,690 GB/s` (`2.6×` slowdown!)** — all CTAs hash-collide onto the same L2 slice(s) / HBM channels!
  - **Engineering rule**: Pad/swizzle KV-cache or GEMM strides (e.g., `208 B` / `416 B` non-power-of-2 slots in MX-GQA-K8V4 naturally defeat L2 partition camping!).

### 5.3 L1 uTLB (`32 Entries × 2 MB Huge Pages = 64 MB Reach`)
- **2 MB stride P-Chase (Probe 02 Section 3B)**:
  - `2 .. 32` pages (`4 MB .. 64 MB`): flat **`204–228 cycles`**
  - **`48 .. 128` pages (`96 MB .. 256 MB`): jumps to `280–304 cycles` (`+70 cycles` TLB miss penalty!)**
- **64 KB stride P-Chase (Section 3A)**: flat at `215 cycles` up to `1,024` pages (`64 MB`), then jumps at `2,048` pages (`128 MB`)!
- **Architectural conclusion**: Hardware uses **`2 MB` huge pages** with a **`32`-entry L1 uTLB (`64 MB` reach)**! When serving **1M-token contexts** (multi-GB random paged KV caches), random `block_table` lookups exceed the 64 MB L1 uTLB reach — explaining why **LDS-cached per-token block lookup** and **larger `block_size` (e.g., 256)** dramatically reduce TLB thrashing!

### 5.4 HBM Subsystem
- `4096-bit` bus @ `1.800 GHz` DDR → **`1,843.2 GB/s` theoretical**.
- Measured sustained **Read BW = `1,636 GB/s` (`88.8%`)**, **Copy BW = `1,444 GB/s` (`78.3%`)**.

---

## 6. Control Path & 8-GPU Symmetric MetaXLink Fabric

- **Kernel Launch Latency**: Eager `4.774 us` → CUDAGraph `1.712 us/node` (**`2.79×`** reduction in host/CP dispatch overhead).
- **8-GPU Interconnect (Probe 05)**:
  - Every `(src, dst)` pair reports `mcDeviceCanAccessPeer == 1` and sustains an identical **`54.8–55.8 GB/s` unidirectional** (`~110 GB/s` bidirectional per pair, matching PCIe Gen5 x16-class per-link BW but with **full all-to-all non-blocking symmetry** across all 8 GPUs!).

---

## 7. Architecture Comparison: MetaX C550 vs NVIDIA Hopper (H100) vs AMD CDNA3 (MI300X)

| Feature | MetaX C550 (Measured) | NVIDIA H100 (Hopper) | AMD MI300X (CDNA3) |
|---|---|---|---|
| **SIMT Width** | **Wave64** (4× 16-wide SIMDs/CU) | Warp32 (4× sub-partitions/SM) | Wave64 (4× 16-wide SIMDs/CU) |
| **Compute Units** | **104 CUs** @ 1.6 GHz | 132 SMs @ 1.83 GHz | 304 CUs @ 2.1 GHz |
| **Register File / CU** | **512 KB** (`131K × 4B`) | 256 KB (`64K × 4B`) | 512 KB VGPR + AGPR |
| **LDS / Shared Mem** | **64 KB** (32 banks × 4B) | Up to 228 KB (32 banks × 4B) | 64 KB (32 banks × 4B) |
| **L1D Cache / CU** | **16 KB** (64B line, non-coherent) | 256 KB unified L1/SMEM | 32 KB (64B line, non-coherent) |
| **Shared L2 Cache** | **8 MiB** (~4.3 TB/s) | 50 MiB (~12 TB/s) | 4 MiB/XCD + 256 MiB Infinity Cache |
| **Matrix Precision** | BF16 (`277 TFLOPS`), INT8 (`506 TOPS`), **Full FP32 Acc** | FP8/BF16/INT8 (`989/1979 TFLOPS`), FP22 FP8 Acc | FP8/BF16/INT8, Full FP32 Acc |
| **Async DMA Engine** | Software prefetch + `uint4` | Hardware **TMA** (`cp.async.bulk`) | `buffer_load_lds` |
| **HBM Bandwidth** | **1.84 TB/s** theo (**1.64 TB/s** read) | 3.35 TB/s theo | 5.3 TB/s theo |
