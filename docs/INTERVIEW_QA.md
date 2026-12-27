# Chip Architecture & GPU Microarchitecture Interview Q&A

15 high-frequency GPU/AI-chip architecture interview questions, answered from first principles and backed by real MetaX C550 silicon measurements.

---

### Q1. Wave64 vs Warp32: What are the silicon trade-offs?
- **Area & Control Power**: Wave64 amortizes instruction fetch, decode, scoreboard, and PC/issue logic across **64 threads** instead of 32 — cutting front-end control area/power roughly in half per ALU lane.
- **Physical Execution**: On a 16-wide SIMD ALU (as measured on C550: `4 cycles/Wave64 FMA`), one Wave64 takes 4 cycles to drain; a 32-thread Warp takes 2 cycles on a 16-wide sub-partition.
- **Costs of Wave64**: (1) Worse branch divergence efficiency when control flow diverges inside 64 threads; (2) Smaller operations (like `16×16` tiles or 32-dim reductions) require **HalfWave32** mapping (`lane & 31`, `32 × 4 = 128`) or **multi-Q packing (`QPack`)** so lanes don't sit idle.

### Q2. Why do AMD CDNA / MetaX GPUs separate Scalar (SGPR + SALU) from Vector (VGPR + VALU)?
- Most GPU kernel metadata (loop counters, base pointers, strides, block IDs, branch predicates) is **uniform across all 64 lanes**.
- Storing uniform state in a 64-lane VGPR wastes **64× SRAM area and dynamic switching energy**. A dedicated 1-lane SALU + SGPR file frees VGPR pressure, boosts wave occupancy, and enables parallel address arithmetic alongside VALU/MMA!

### Q3. How does a CU pack a 512 KB Register File (8× larger than LDS) with multi-TB/s bandwidth?
- A naive 3-read-1-write (3R1W) SRAM of 512 KB would blow up die area and wire routing.
- Real GPUs use **single-port (1R1W) multi-bank SRAM** paired with an **Operand Collector** (staging buffers that gather operands across cycles when bank conflicts happen) and a tiny **Register File Cache (RFC)** for recently written values. Compilers schedule instructions to spread source register bank IDs.

### Q4. How do you empirically determine the number of SIMD partitions and ALU width of an unknown GPU?
1. Run an ILP sweep (`ILP = 1, 2, 4, 8, 12`) of `fmaf` on 1 wave: slope `Δcycles / ΔILP = 4` → `Wave64 / 4 = 16`-wide physical ALU; intercept `ILP=1` gives pipeline latency (`32` cycles).
2. Run a fixed-ILP (`ILP=4`, or 2-MMA) kernel on 1 CU sweeping `1, 2, 3, 4, 6, 8, 12, 16` waves: the wave count where **MMA throughput stops scaling linearly at 1 wave/unit** (`1→4` waves = exact `4.00×`, `6` waves = `1.50×` cycles!) directly reveals **4 independent Matrix/SIMD partitions per CU**.

### Q5. How do you prove LDS Bank Count and avoid Bank Conflicts?
- Sweep 4-byte word `stride = 0, 1, 2, 4, 8, 16, 32, 64` across Wave64:
  - `stride = 0` equals `stride = 1` → **hardware broadcast** works conflict-free.
  - `stride = 2` has **0 conflict** while `stride = 4` adds conflict penalty, and conflict **plateaus at `stride = 32` (`stride 64 == stride 32`)** → proves **32 physical 4B banks** accessed in 16-lane beats (`16 × 2 = 32` distinct banks).
- To eliminate conflicts on 2D tiles (row-major write + column-major MMA read), use **XOR Swizzling** (`phys_col = col ^ (row & mask)`) or bank-conflict padding (e.g., stride `128 + 8 = 136` bytes).

### Q6. Why did our first LDS bandwidth microbenchmark report a fake `105 TB/s`, and how did we fix it?
- With compile-time-invariant addresses (`sp[(tid + 256) % n]`), LLVM `-O3` hoisted the loads out of the loop!
- Adding a cheap data-dependent bit (`base = (idx + (acc & 1u)) & kMask`) defeated hoisting and gave **`18.18 TB/s` = `109.2 B/cyc/CU`**, which sanity-checks cleanly against physical silicon (`32 banks × 4B = 128 B/cyc/CU`, `85.3%` achieved). **Always sanity-check microbenchmarks against first-principles hardware limits!**

### Q7. Why do GPUs intentionally omit hardware L1 Cache Coherency (unlike CPU MESI)?
- Maintaining MESI/MOESI directory coherence across 104+ CUs and tens of thousands of in-flight threads would consume huge interconnect bandwidth, tag-snoop energy, and latency.
- Instead, GPUs adopt a **weak scoped memory model**: L1D (`16 KB/CU`) is private and non-coherent; cross-CTA/cross-GPU synchronization uses explicit `acquire/release` fences or L1-bypass flags (`glc` / `volatile`) to converge at the **globally shared L2 cache** (`8 MiB`) or fine-grained coherent memory.

### Q8. Why does `volatile` jump P-Chase latency from `60 cycles` to `210 cycles` on C550?
- Because `volatile` forces the compiler to emit an **L1-bypass (`glc`) load**, skipping the `16 KB` non-coherent L1D (`60 cyc`) and reading directly from shared L2 (`~160–210 cyc`).

### Q9. What is L2 Partition Camping, and how did we see it on C550?
- The `8 MiB` L2 is physically partitioned into multiple slices mapped by address hash bits.
- When 104 CTAs access addresses separated by `256 KB` or `512 KB` (powers of two aligning with slice hash bits), all CTAs collide on the same slice(s), collapsing aggregate read bandwidth from **`4.30 TB/s` down to `1.63 TB/s` (`2.6×` loss)**.
- Fix: non-power-of-2 slot strides (like `208 B` / `416 B`), CTA swizzling, or XOR hash permutations.

### Q10. Why does TLB reach matter for 1M-context LLM inference?
- On C550, our P-Chase probes measured a **`32`-entry L1 uTLB** with **`2 MB` huge pages = `64 MB` L1 TLB reach** (`+70 cycles` penalty once working set exceeds `64 MB`).
- A 1M-token KV cache spans **tens of GBs** across randomly allocated physical blocks. Every random block-table hop risks a TLB miss — which is why (a) larger `block_size` (e.g., 256), (b) caching block lookups once per token in LDS, and (c) compact KV formats (`MX-MLA-320` / `MX-GQA-K8V4`) improve both bandwidth **and** TLB hit rate!

### Q11. Why does MMA + VALU dual-issue overlap matter so much for FlashAttention?
- In FlashAttention / FlashDecoding, the inner loop alternates Matrix ops (`Q@K^T`, `P@V`) with Vector ops (online softmax `exp2f`, rescaling, INT4→BF16 `byte_perm` unpack).
- Because C550 achieves **`100%` overlap between BF16 MMA and VALU FMA** and **`90.8%` overlap between MMA and LDS loads**, carefully interleaved wave schedules hide nearly all dequantization & softmax overhead behind Matrix Core latency!

### Q12. How do you test whether a Tensor/Matrix Core uses true FP32 accumulation or reduced FP22 accumulation?
- Compute $C = A \cdot B + C$ with $C = 1.0$ and $A \cdot B = 2^{-k}$ (exact power of two in BF16) sweeping $k = 10 \dots 25$.
- If the hardware accumulator truncates mantissa bits (e.g., FP22 with 13-bit mantissa), $1.0 + 2^{-14}$ drops to $1.0$. On C550, $1.0 + 2^{-23}$ is preserved and $2^{-24}$ is lost — proving **full 23-bit IEEE FP32 accumulation**.

### Q13. When does Non-Temporal Store (`__builtin_nontemporal_store`) help vs hurt?
- **Helps**: Streaming write-only data that will not be read soon (e.g., KDA `128×128` recurrent state checkpoints, output activations) — bypassing L1/L2 prevents evicting hot weights/KV blocks from the `8 MiB` L2.
- **Hurts**: Small intermediate tensors immediately consumed by the next fused kernel (e.g., Split-K `partial_o` read right away by `reduce_splits`), where L2 residency avoids an unnecessary HBM round-trip!

### Q14. Why is CUDAGraph `2.79×` faster on launch overhead (`4.77 us → 1.71 us/node`)?
- Eager launch incurs host driver API validation, argument marshaling, PCIe doorbell ring, and Command Processor packet parsing per kernel.
- CUDAGraph pre-compiles the entire DAG into a device-side command buffer submitted with **one doorbell ring**, cutting per-kernel dispatch overhead by ~`3 us` — critical when decoding a 45–64 layer LLM (hundreds of tiny kernels per token!).

### Q15. What does a symmetric `55 GB/s` 8×8 All-to-All P2P matrix imply for TP8 AllReduce design?
- Every GPU has a direct, non-blocking ~`55 GB/s` unidirectional (~`110 GB/s` bidirectional) path to every other GPU (`7 × 55 ≈ 385 GB/s` aggregate egress per GPU!).
- **Small messages (<256 KB, LLM Decode TP8 AllReduce)**: Latency-bound → **One-Shot All-to-All P2P** (each rank writes directly to all 7 peers in 1 hop using `mcDeviceMallocFinegrained` flags) beats Ring AllReduce (`14` hops)!
- **Large messages (>4 MB, Prefill / Training)**: Bandwidth-bound → **Ring / Tree / Multi-path AllReduce** saturates all 7 outgoing links simultaneously.
