# How a GPU Works — and Why It *Has* to Be Built That Way

> **Start here if you have little hardware background.** Every single strange feature of a modern AI GPU (Wave64, giant 512 KB register files, 32 memory banks, non-coherent L1 caches, L2 slices, TLBs, CUDAGraphs) is **not an arbitrary choice** — it is forced by **physics** (wires are slow, transistors cost area & power) and **math** (AI needs millions of identical multiply-adds per millisecond).

All numbers in the pictures below are **real measurements from MetaX C550 silicon** (see [`results/c550_measured_summary.txt`](../results/c550_measured_summary.txt) and [`probes/`](../probes/)).

---

## Picture 1: The Big Picture — A GPU Is a 104-Factory Mega-Campus

![Inside a GPU: How MetaX C550 Works & Why Every Layer Exists](figures/01_gpu_factory_overview.jpg)

### How it works (left to right)
1. **Host CPU & Command Processor (The Project Manager)**
   - Your Python/PyTorch code runs on the **Host CPU**. It sends work orders ("run this matrix multiply") over **PCIe Gen5** (`~50 GB/s`) into a ring buffer on the GPU.
   - **Eager Launch (`4.77 us`) vs. CUDAGraph (`1.71 us`, 2.79× faster):** Handing workers 1 blueprint at a time and waiting for them to read it wastes microseconds. CUDAGraph hands the GPU the entire recipe book upfront so its on-chip Command Processor replays 100 steps with almost zero CPU chatter.
2. **104 Compute Units (104 Identical Mini-Factories)**
   - A CPU has a few giant "genius" cores (great at hard single-threaded decisions). A GPU instead stamps out **104 simpler, identical factories (CUs)** side by side.
   - Inside *each* CU are **4 SIMD vector engines + 4 Matrix Cores**, a **512 KB Register File**, **64 KB Shared Memory (LDS)**, a **16 KB L1D Cache**, and an **L1 uTLB**.
3. **Shared L2 Cache (8 MiB) → HBM Memory (64 GB) → 8-GPU MetaXLink**
   - All 104 CUs share one **8 MiB L2 Cache** (`~160 cycles`, `4.3 TB/s`) as a central factory-floor depot.
   - Behind L2 sits **64 GB of HBM** (`~380 cycles`, `1.64 TB/s` measured read) — a huge off-chip warehouse stacked right next to the GPU die.
   - Finally, **MetaXLink** connects all 8 GPUs directly in a symmetric All-to-All mesh (`~55 GB/s` unidirectional / `~110 GB/s` bidirectional per pair) so giant models (like 700B+ LLMs) can act as one mega-GPU.

### Why it *has* to be a Pyramid (The Fundamental Law of Chip Design)
| Memory Level | Size | Speed (Latency) | Everyday Analogy |
|---|---:|---:|---|
| **Registers** | **512 KB / CU** | **0 cycles** (instant!) | Tools literally in your hands |
| **LDS / L1D** | **64 KB / 16 KB / CU** | **60 cycles** | Team whiteboard / desk drawer |
| **L2 Cache** | **8 MiB (whole chip)** | **~160 cycles** | Factory floor supply room |
| **HBM** | **64 GB (off-die)** | **~380 cycles** | Massive warehouse across the street |

**Why can't we just make 64 GB of 0-cycle registers?**
Because of two unbreakable laws of silicon physics:
1. **Speed of light + wire capacitance:** A larger memory needs longer wires and bigger address decoders. Pushing electrons further takes more cycles and burns more energy.
2. **Transistor area (cost):** 1 bit of fast SRAM (Registers/L1/LDS) takes **6–8 transistors**; 1 bit of DRAM (HBM) takes **1 transistor + 1 tiny capacitor**. Putting 64 GB of SRAM on-chip would require a silicon wafer the size of a dining table.

> **Interview 1-liner:** *"A memory hierarchy exists because physics forbids a memory that is simultaneously huge, instant, and cheap. Every GPU optimization is simply keeping data as high up the pyramid as possible."*

---

## Picture 2: Inside 1 Compute Unit — Wave64, Latency Hiding & Dual-Issue

![Why GPUs Use Wave64, Latency Hiding & Dual-Issue Pipelines](figures/02_wave64_simd_dual_issue.jpg)

### 1. Why Wave64? (Amortize Control Logic)
- **The CPU problem:** A CPU core spends most of its silicon area on *smart control* — branch predictors, out-of-order schedulers, instruction decoders — leaving only a small fraction for actual math (ALUs).
- **The GPU solution:** In AI and graphics, thousands of numbers need the **exact same formula** (e.g., multiply every pixel or matrix element by $W$). So the GPU uses **1 instruction decoder** to command **64 threads in lockstep** — called a **Wave64** (NVIDIA uses 32, called a Warp; MetaX C550 & AMD use 64).
- **The hardware detail we proved on C550:** Each SIMD partition physically has **16 FP32 math lanes**, so one Wave64 instruction marches through it in **4 clock beats** (`Lanes 0–15`, `16–31`, `32–47`, `48–63`) = **4 cycles per FMA**. Because control logic is shared across 64 threads, nearly the entire chip area goes into math engines.
- **Tradeoff (Why `if/else` hurts GPUs):** If 1 thread in a Wave64 takes `if` and 63 take `else`, the hardware has to run *both* paths with masks turned off. That's called **warp/wave divergence**.

### 2. Why a Giant 512 KB Register File? (Zero-Cost Latency Hiding)
- **The problem:** Fetching data from HBM takes **~380 cycles**. On a CPU, when a thread waits 380 cycles for RAM, the core tries to guess ahead (out-of-order execution) or stalls.
- **The GPU trick:** Don't guess — **switch to another worker in 0 cycles!**
  - When **Wave 0** asks HBM for data and has to wait 380 cycles, the scheduler instantly runs **Wave 1**, then **Wave 2**, then **Wave 3**... By the time it comes back to Wave 0, the data has arrived.
- **Why this *forces* a huge Register File (`512 KB / CU`, 8× larger than LDS):**
  - On a CPU, switching tasks takes thousands of cycles because you have to save the old thread's variables to RAM and load the new thread's variables.
  - On a GPU, **all 32 active Waves keep their private variables parked inside the Register File at the same time**. Switching waves only changes a 5-bit wave ID pointer — **literally 0 cycles**.
  - **The catch (Occupancy Cliff):** If your kernel uses too many registers per thread, fewer Waves fit in the 512 KB file → fewer waves to swap to → the GPU stalls waiting for HBM.

### 3. Why Dual-Issue Overlap? ("100% Free Softmax!")
- Look at the right panel: inside 1 CU, the **Matrix Core (Track A)**, **Vector ALU (Track B)**, and **LDS Load Pipe (Track C)** are **separate physical circuits**.
- When a kernel runs an `80-cycle` BF16 Matrix Multiply (`16×16×16`) *and* a `52-cycle` Vector ALU sequence (`softmax`, scaling, `byte_perm` dequantization) interleaved together, our real C550 measurement took **`76 cycles` total — NOT `80 + 52 = 132`!**
- **Why this matters for FlashAttention & Quantization:** As long as your dequantization (`INT4/INT8 → BF16`) or `softmax` math is shorter than the Matrix Core work, the Vector ALU executes it **in the shadow of the Matrix Core for FREE (100% overlap)**.

---

## Picture 3: Why GPU Memory Has Weird Traps (Banks, Non-Coherent L1, L2 Camping & TLB)

![Why GPU Memory Works This Way: 32 Banks, Non-Coherent L1, L2 Camping & TLB](figures/03_memory_banks_cache_tlb.jpg)

### 1. Shared Memory (LDS): Why 32 Banks = 32 Grocery Checkout Lanes
- **Why not one giant fast SRAM?** A single SRAM port can only read **1 address per cycle**. If 16 threads in a beat need 16 different numbers at once, a 16-port SRAM would blow up chip area quadratically.
- **The clever hardware trick:** Slice the 64 KB SRAM into **32 independent 4-byte-wide mini-SRAMs ("Banks")**, like 32 supermarket checkout lanes (`Bank = (byte_addr / 4) % 32`).
  - **Stride = 1 (Green):** Thread 0 goes to Bank 0, Thread 1 to Bank 1 ... Thread 15 to Bank 15. All 16 finish together in **1 beat (`88 cyc`)**.
  - **Stride = 0 (Broadcast):** All 16 threads ask for the *exact same* address → hardware reads once and broadcasts to all 16 (**0 conflict, `88 cyc`**).
  - **Stride = 32 (Red — Traffic Jam):** Every thread lands on `Bank 0`! All 16 shoppers pile into Lane 0 one by one → **16-way Bank Conflict (`148 cyc`, nearly 2× slower)**.
  - **The Fix:** Add `+8B` row padding or use **XOR Swizzling** (`col ^ row`) so threads spread cleanly across all 32 banks.

### 2. Why Is L1 Cache NOT Coherent Across 104 CUs?
- On an 8-core CPU, if Core 0 writes to address `X`, hardware automatically sends invalidation messages to Cores 1–7 so they never see stale data (**Cache Coherence**).
- **Why GPUs refuse to do this:** A GPU has **104 CUs** (thousands of threads) banging on memory every cycle. Broadcasting coherence snoops across 104 L1 caches would burn enormous power and clog the on-chip network.
- **How GPUs solve it instead:** Make each CU's `16 KB L1D` **private and non-coherent**, and make the shared `8 MiB L2` the single point of truth. When two CUs need to talk (like a P2P flag or spinlock), you use `volatile` / atomic / `glc`, which tells the CU: *"skip my private L1 (`60 cyc`) and go straight to shared L2 (`~210 cyc`)"* — directly observed in `probes/02b_l1_cache_probe.cu`.

### 3. What Is L2 Partition Camping?
- Just like LDS is sliced into 32 banks, the **8 MiB L2 Cache** is sliced into parallel **L2 slices/partitions** so all 104 CUs can pull `4.30 TB/s` simultaneously.
- Addresses are hashed to slices using certain address bits. If every block strides by a power-of-2 like **`256 KB` or `512 KB`**, every single CU hits **the exact same L2 slice (`Slice 0`)** while all other slices sit idle.
- On real C550 silicon (`probes/04_hbm_l2_bandwidth.cu`), L2 bandwidth collapses by **2.6× (`4.30 TB/s → 1.63 TB/s`)** from this exact effect. Fix: pad tensor strides or swizzle block IDs.

### 4. What Is a TLB? (The 64 MB Sticky-Note Phonebook)
- Programs use **Virtual Addresses** (clean, contiguous addresses per process), while HBM stores data at scattered **Physical Addresses**.
- Translating Virtual → Physical requires reading a multi-level **Page Table** stored in HBM (which is slow).
- So each CU keeps a tiny **L1 uTLB** — a **32-entry sticky-note phonebook** right next to the core. With **2 MB huge pages**, those 32 sticky notes cover **`32 × 2 MB = 64 MB`** with 1-cycle translation.
- **What happens when an AI model touches > 64 MB randomly** (like a 1M-token KV cache)? The sticky-note book misses! The GPU has to walk the Page Table in HBM, adding a **`+70 cycle` penalty** on top of the memory load — measured directly as a sharp staircase step right at `64 MB → 96 MB` in `probes/02_cache_tlb_pchase.cu`.

---

## Next Steps for Interview Prep
1. Read through this visual guide once until you can explain **"why it HAS to be this way"** for all 7 concepts without looking at notes.
2. Move to [`C550_MICROARCH_DEEP_DIVE.md`](C550_MICROARCH_DEEP_DIVE.md) to see the math and microbenchmark curves behind each number.
3. Drill [`INTERVIEW_QA.md`](INTERVIEW_QA.md) out loud (15 real chip architecture interview questions).
