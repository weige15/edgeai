# Lab 1 Report — FP32 SGEMM in CUDA

GPU: NVIDIA GeForce RTX 4050 Laptop GPU · CUDA 12.8 · benchmark numbers are taken from the screenshot in each part (M = N = K = 4096 unless noted)

---

## Part 0 — Know your GPU

### Q1

> Report your GPU's name, compute capability, SM count, peak FP32 GFLOP/s, and peak DRAM GB/s, and show that the peaks match the formulas above.

| Item | Value | Source |
|---|---|---|
| GPU name | NVIDIA GeForce RTX 4050 Laptop GPU | `cudaGetDeviceProperties` |
| Compute capability | 8.9 (Ada Lovelace) | `cudaGetDeviceProperties` |
| SM count | 20 | `cudaGetDeviceProperties` (`multiProcessorCount`) |
| CUDA cores | 2560 (20 SMs × 128) | spec sheet |
| Boost clock | 1.755 GHz | spec sheet |
| Memory | GDDR6, 16 Gbps per pin, 96-bit bus | spec sheet |
| **Peak FP32** | **≈ 8,986 GFLOP/s** | formula below |
| **Peak DRAM bandwidth** | **192 GB/s** | formula below |

Peak FP32 = 2 × CUDA cores × boost clock = 2 × 2560 × 1.755 GHz = 8,985.6 ≈ **8,986 GFLOP/s** (the 2 is because one FMA counts as two floating-point operations).

Peak DRAM bandwidth = data rate × bus width ÷ 8 = 16 Gbps × 96 bit ÷ 8 = **192 GB/s**.

### Q2

> What is the ridge point of your GPU's roofline (FLOP/byte), and what is the arithmetic intensity of SGEMM with M = N = K = 4096, assuming A and B are each read from DRAM exactly once and C is written exactly once? Should SGEMM at this size be compute-bound or memory-bound on your GPU?

**FLOPs**

$$\text{FLOPs} = 2 \times M \times N \times K = 2 \times 4096^3 = 137{,}438{,}953{,}472$$

**Bytes**

$$\text{Bytes} = 4 \times (MK + KN + MN) = 4 \times 3 \times 4096^2 = 201{,}326{,}592$$

**Arithmetic Intensity**

$$\text{AI} = \frac{\text{FLOPs}}{\text{Bytes}} = \frac{4096}{6} \approx 682.67 \text{ FLOPs/byte}$$

**Ridge point**

$$\text{Ridge} = \frac{\text{Peak FP32}}{\text{Peak DRAM BW}} = \frac{8{,}986\ \text{GFLOP/s}}{192\ \text{GB/s}} \approx 46.8\ \text{FLOP/byte}$$

**Conclusion.** The SGEMM arithmetic intensity (≈ 682.67 FLOP/byte) is about 14.6× the ridge point (46.8 FLOP/byte), so at M = N = K = 4096 SGEMM is **compute-bound** on this GPU: with ideal data reuse, DRAM bandwidth is not the limit and the FP32 peak (≈ 8,986 GFLOP/s) is the ceiling.

---

## Part 1 — The naive kernel and the profiler

### Q1

> Screenshot the benchmark results.

![Benchmark: naive at 1024³, 2048³ and 4096³](image-18.png)

![Benchmark: cuBLAS at 1024³, 2048³ and 4096³](image-19.png)

### Q2

> Using ncu numbers, show whether the naive kernel is limited by memory access or by FP32 math (quote the metrics you used). What percentage of your GPU's peak FP32 GFLOP/s does it reach?

The naive kernel is **limited by memory access, not by FP32 math.** ncu (`sgemm_naive`, M = N = K = 2048):

| Metric (GPU Speed Of Light) | Value |
|---|---|
| Memory Throughput | **98.87 %** |
| Compute (SM) Throughput | **11.98 %** |

Memory Throughput is close to 100 % while Compute (SM) Throughput is about 12 %, so the kernel is bound by the memory system.

Supporting metrics from Memory Workload Analysis and Warp State Statistics:

- L1/TEX Cache Throughput 99.02 %, L2 Cache Throughput 1.70 %, DRAM Throughput 0.20 %: the bottleneck is the L1/TEX load path, not DRAM.
- Global load sectors per request = 8,862,564,352 / 537,001,984 ≈ 16.5, versus the ideal 4 for a fully coalesced FP32 warp load.
- The dominant stall is LG throttle (the load/store queue is full).

![ncu global-load requests and sectors, naive vs coalesced (2048³)](image-17.png)

**Share of peak FP32:** the naive kernel reaches 97.1 GFLOP/s (4096³), so

$$\frac{97.1}{8{,}986} \approx 1.08\ \%$$

of the 8,986 GFLOP/s peak from Part 0.

The harness's %peakF column uses its own estimate (12,058 GFLOP/s, from the observed 2.355 GHz clock); this report uses the spec-sheet boost clock as required.

![ncu GPU Speed Of Light Throughput, naive (2048³)](image.png)

![ncu GPU Throughput chart, naive (2048³): Memory ≈ 99 %, Compute ≈ 12 %](image-7.png)

![ncu Compute Workload Analysis, naive (2048³)](image-9.png)

![ncu Pipe Utilization, naive (2048³): FMA pipe almost idle](image-8.png)

![ncu Warp State Statistics, naive (2048³): dominant stall is LG Throttle](image-10.png)

![ncu Warp State chart, naive (2048³)](image-11.png)

---

## Part 2 — Coalescing

### Q1

> Screenshot the benchmark results.

![Benchmark: cuBLAS, naive and coalesced at 4096³](image-12.png)

### Q2

> The code performs the same FLOPs and the same loads in the same order. Explain why the speed changed, using the global-load sectors-per-request (or the equivalent ncu metric) before and after.

A warp issues one load request for 32 threads, and the memory system serves it in 32-byte sectors. The number of sectors per request depends only on how far apart the 32 threads' addresses are. In the inner loop each thread loads one element of A (`A[row*K + k]`) and one of B (`B[k*N + col]`).

| Global load | naive (`row` varies within a warp) | coalesced (`col` varies within a warp) |
|---|---|---|
| A | 32 sectors (stride K between threads) | 1 sector (all threads read the same address) |
| B | 1 sector (all threads read the same address) | 4 sectors (32 consecutive floats = 128 B) |
| Average per request | (32 + 1) / 2 = 16.5 | (1 + 4) / 2 = 2.5 |

Measured with ncu at 2048³ (sectors / requests):

- naive: 8,862,564,352 / 537,001,984 = **16.5**
- coalesced: 1,342,701,568 / 537,001,984 = **2.5**

![ncu global-load requests and sectors, naive vs coalesced (2048³) (same output as in Part 1 Q2)](image-17.png)

The number of requests is identical (537,001,984); only the sectors per request dropped, by 6.6×. The kernel is bound by the L1/TEX load path (L1/TEX throughput ≈ 99 % in both runs), so moving 6.6× fewer sectors through it makes the kernel faster: the kernel time at 2048³ dropped from 176.97 ms to 21.46 ms (8.2×), and at 4096³ from 97.3 to 701.5 GFLOP/s.


### Q3

> In the Memory Workload Analysis chart, which level of the memory hierarchy (L1, L2, DRAM) is now busiest? Each element of A is loaded N times in total (once per column of C), and each element of B M times (once per row of C). Where do those repeated loads get served from?

**L1 is the busiest level.** ncu (coalesced, 2048³):

| Level | Throughput | Hit rate |
|---|---|---|
| L1/TEX | **99.20 %** | 94.96 % |
| L2 | 7.53 % | 97.68 % |
| DRAM | 1.59 % | — |

Every load request goes to L1 first, and A and B are each re-read many times (A elements N times, B elements M times). Because each element is re-read by many threads in the same block at about the same time, the first read brings the 32-byte sector into L1 and later reads hit there: about 95 % of the sectors are served from L1. Only the remaining ~5 % miss L1 and go to L2, and of those 97.68 % hit in L2, so only ~0.1 % of all requested sectors reach DRAM. This is why L2 and DRAM are nearly idle while L1 is saturated.

![ncu GPU Speed Of Light Throughput, coalesced (2048³)](image-20.png)

![ncu Memory Workload Analysis, coalesced (2048³): L1 and L2 hit rates](image-13.png)

![ncu Memory Chart, coalesced (2048³): 537 M requests into L1, only 2.16 GB read from L2 and 51 MB from DRAM](image-14.png)


---

## Part 3 — Tiling with shared memory and registers

### Q1

> Show the results: a screenshot of the benchmark results for `smem16`, `smem32` and all six reg2d configurations, and the table from the experiment above.
>
> (Table columns: time; registers/thread; shared memory per block; theoretical and achieved occupancy; dominant warp stall; shared-memory bank conflicts.)

![Benchmark: all kernels at 4096³ (source of the Part 3 and Part 4 times)](image-22.png)

Time and GFLOP/s are from the benchmark above (M = N = K = 4096). This is a laptop GPU: under load it hits its power limit and the SM clock drops (observed 2010–2355 MHz), so absolute numbers vary by up to ~20 % between runs. The ranking stays the same (128x128x16_8x8 fastest, the two 4x4 configurations slowest), except that the two 4x4 configurations are within ~2 % of each other and swap order between runs. Registers come from `make` (ptxas). Occupancy, stalls, bank conflicts and FMA pipe utilization come from ncu (`reports/ncu_reg2d_<config>_4096_4096_4096.ncu-rep`); these counts and ratios do not depend on the clock. Stall values are warp cycles per issued instruction.

| Config | Time (ms) | GFLOP/s | Regs/thread | Smem/block | Threads/block | Theoretical occ. | Achieved occ. |
|----------------|--------|--------|--------|--------|--------|------------|------------|
| 128x128x8_8x8 | 38.81 | 3,541 | 124 | 8 KB | 256 | 33.3% | 32.8% |
| 64x64x8_4x4 | 53.85 | 2,553 | 48 | 4 KB | 256 | 83.3% | 82.2% |
| 128x64x8_8x4 | 42.47 | 3,236 | 80 | 6 KB | 256 | 50.0% | 49.0% |
| 128x128x16_8x8 | 37.08 | 3,707 | 116 | 16 KB | 256 | 33.3% | 33.0% |
| 128x128x32_8x8 | 41.09 | 3,345 | 124 | 32 KB | 256 | 33.3% | 33.0% |
| 128x128x8_4x4 | 52.87 | 2,600 | 64 | 8 KB | 1024 | 66.7% | 66.4% |

| Config | Top stalls | Smem bank conflicts (ld / st) | FMA pipe |
|-------------------|---------------------------------------------|--------------------|--------|
| 128x128x8_8x8 | long_scoreboard 1.56, not_selected 1.41, short_scoreboard 1.12 | 268.4M / 117.4M | 39.6% |
| 64x64x8_4x4 | long_scoreboard 5.78, short_scoreboard 2.15, not_selected 2.13 | 0 / 234.9M | 32.6% |
| 128x64x8_8x4 | long_scoreboard 3.61, not_selected 2.18, selected 1.00 | 0 / 234.9M | 35.6% |
| 128x128x16_8x8 | long_scoreboard 1.68, not_selected 1.40, short_scoreboard 1.27 | 268.4M / 251.7M | 40.0% |
| 128x128x32_8x8 | long_scoreboard 2.12, short_scoreboard 1.48, not_selected 1.37 | 268.5M / 527.9M | 36.4% |
| 128x128x8_4x4 | long_scoreboard 7.31, mio_throttle 5.28, barrier 3.30 | 0 / 122.0M | 23.8% |

### Q2

> In 3a, how many shared-memory loads does each thread do per FMA? In 3b with TM = TN = 8? Relate this to why 3b is faster.

In 3a, each step of the inner loop `acc += As[ty][i] * Bs[i][tx]` does 2 shared-memory loads for 1 FMA, so **2 smem loads per FMA**.

In 3b, for each k a thread loads TM values of A and TN values of B from shared memory into registers, then does TM × TN FMAs with them. That is (TM + TN) / (TM × TN) = 16 / 64 = **0.25 smem loads per FMA** with TM = TN = 8, 8× fewer than 3a.

3b is faster because each value loaded into a register is reused 8 times (`ra[i]` across TN columns, `rb[j]` across TM rows), while 3a uses each loaded value only once. In 3a the shared-memory load instructions, not the FMA units, limit throughput: every FMA must wait for two loads to be issued and completed. With 8× fewer loads per FMA, the FMA units spend much less time waiting. At 4096³, smem16 reaches 927.3 GFLOP/s and reg2d_128x128x8_8x8 reaches 3,540.9 GFLOP/s (3.8×).

### Q3

> Which configuration is fastest on your GPU? Pick one that is clearly slower and explain the difference using ncu metrics (e.g. register pressure → lower occupancy, bank conflicts, too few blocks to fill the SMs, barrier stalls).

**Fastest:** reg2d_128x128x16_8x8, 37.08 ms (3,706.8 GFLOP/s).

**Clearly slower:** reg2d_128x128x8_4x4, 52.87 ms (2,599.8 GFLOP/s), 1.43× slower.

| Metric (ncu) | 128x128x16_8x8 | 128x128x8_4x4 |
|---|---|---|
| smem loads per FMA, (TM + TN) / (TM × TN) | 0.25 | 0.5 |
| Stall: mio_throttle (cycles / issued inst.) | 0.37 | **5.28** |
| FMA pipe utilization | 40.0 % | **23.8 %** |
| Theoretical / achieved occupancy | 33.3 % / 33.0 % | 66.7 % / 66.4 % |

With TM = TN = 4, each thread does 0.5 shared-memory loads per FMA, twice as many as with 8×8. The MIO queue that handles shared-memory instructions fills up, so warps stall on mio_throttle (5.28 vs 0.37 cycles per issued instruction, 14× more). While warps wait for shared-memory loads, the FMA units sit idle: FMA pipe utilization drops from 40.0 % to 23.8 %. The 4×4 configuration has twice the occupancy (66.7 % vs 33.3 %, because it uses only 64 registers per thread), but more resident warps do not help when they all wait on the same saturated shared-memory pipe.

![ncu occupancy, FMA pipe and mio_throttle, reg2d_128x128x16_8x8 vs reg2d_128x128x8_4x4](image-24.png)

---

## Part 4 — Your own optimizations

### Q1

> For each optimization: what did you try, what were the times before and after (and the speedup), and why do you think it worked or did not work?

Chain: `reg2d_128x128x16_8x8` → `custom_vec4` → `custom_vec4_nobank` → `custom_vec4_nobank_dbuf`

#### Step 1: `custom_vec4` = `reg2d_128x128x16_8x8` + float4 global loads (successful)

**What I tried.** Load the A and B tiles from global memory with `float4` (one 128-bit `LDG.128` instruction moves 4 floats instead of 1). B is stored into shared memory as `float4` too, but A must be stored with 4 scalar stores because it is transposed: the 4 values `A[m][k..k+3]` go to `As[k..k+3][m]`, which are 128 floats apart. The C write-back also uses `float4`.

**Time.** 37.08 ms → 31.74 ms (3,706.8 → 4,330.2 GFLOP/s), **1.17× faster**.

| ncu metric | reg2d_128x128x16_8x8 | custom_vec4 |
|---|---|---|
| Global load instructions | 34,078,720 | 8,519,680 (÷4.0) |
| Shared store instructions | 33,554,432 | 20,971,520 (÷1.6) |
| Total instructions executed | 3.10 G | 2.69 G |
| FMA pipe utilization | 40.0 % | 44.2 % |

![ncu instruction counts and FMA pipe, reg2d_128x128x16_8x8 vs custom_vec4](image-27.png)

**Why it worked.** The same tile data is moved with 4× fewer global load instructions. Shared stores drop only 1.6× (A: 2,048 scalar stores; B: 2,048/4 = 512 float4 stores; 4,096 → 2,560), because the transposed A store cannot be vectorized. With fewer load/store instructions to issue, the warps spend a larger share of their issue slots on FMAs, so FMA pipe utilization rises from 40.0 % to 44.2 %.

#### Step 2: `custom_vec4_nobank` = `custom_vec4` + conflict-free Bs reads (failed, < 1.05×)

**What I tried.** In `custom_vec4`, each thread reads its 8 B values from `Bs[k][tc*8 .. tc*8+7]`. Neighbouring threads start 8 floats apart, so threads tc and tc + 4 start 32 floats apart and hit the same bank (tc = 0 → float 0 → bank 0; tc = 4 → float 32 → bank 0). `custom_vec4_nobank` splits each thread's 8 columns into two float4 pieces at `p*64 + tc*4` (p = 0, 1), so neighbours start 4 floats apart and 8 consecutive threads cover all 32 banks. The C write-back uses the same column mapping.

**Time.** 31.74 ms → 30.80 ms (4,330.2 → 4,462.9 GFLOP/s), **1.03×**, below the 1.05× threshold.

| ncu metric | custom_vec4 | custom_vec4_nobank |
|---|---|---|
| Shared load bank conflicts | 268,435,456 | **0** |
| Shared store bank conflicts | 50,331,648 | 50,331,648 |
| Stall: short_scoreboard (shared memory) | 1.52 | 1.25 |
| Stall: mio_throttle | 0.36 | 0.22 |
| Stall: long_scoreboard (global memory) | 1.34 | **1.66** |
| FMA pipe utilization | 44.2 % | 45.1 % |

![ncu shared-memory bank conflicts and stalls, custom_vec4 vs custom_vec4_nobank](image-25.png)

**Why it did not work.** The fix itself worked: shared-memory load conflicts dropped to 0, and the stalls tied to shared memory went down (short_scoreboard 1.52 → 1.25, mio_throttle 0.36 → 0.22). But the stall on global memory went up (long_scoreboard 1.34 → 1.66), and FMA pipe utilization rose only from 44.2 % to 45.1 %. Each tile iteration first loads the A and B tiles from global memory, then synchronizes, then computes, and while a warp waits for the global load it cannot do any FMA. Making the compute phase faster only exposes more of the global-load wait: the bottleneck moved from shared memory to global-load latency. This motivates step 3, double buffering, which overlaps the next tile's global load with the current tile's compute.

#### Step 3: `custom_vec4_nobank_dbuf` = `custom_vec4_nobank` + double buffering (successful)

**What I tried.** Two shared-memory buffers, `As[2][..]` and `Bs[2][..]`. In each iteration a thread first issues the global loads for the next tile into registers (`nextA`, `nextB`), then computes the current tile from `As[cur]` / `Bs[cur]`, then stores the registers into the other buffer `As[cur^1]` / `Bs[cur^1]`, synchronizes once, and swaps `cur`. A global load does not block when it is issued; the warp only waits when it first uses the result. The current tile's FMAs therefore run while the next tile's data is in flight. Because the next tile is written into the other buffer, it never overwrites data that other warps are still reading, so one `__syncthreads()` per tile is enough instead of two. No `cp.async` is used, so the kernel also runs on sm_75 (T4).

**Time.** 30.80 ms → 27.84 ms (4,462.9 → 4,937.0 GFLOP/s), **1.11× faster**.

| ncu metric | custom_vec4_nobank | custom_vec4_nobank_dbuf |
|---|---|---|
| Stall: long_scoreboard (global memory) | 1.66 | **0.03** |
| Stall: barrier | 0.40 | 0.26 |
| FMA pipe utilization | 45.1 % | **63.4 %** |
| Achieved occupancy | 32.5 % | 32.9 % |
| Registers / thread, shared memory / block | 128, 16 KiB (16.38 KB in ncu) | 125, 32 KiB (32.77 KB in ncu) |

![ncu stalls, FMA pipe, occupancy and resources, custom_vec4_nobank vs custom_vec4_nobank_dbuf](image-26.png)


**Why it worked.** Step 2 showed that warps were waiting for global loads (long_scoreboard 1.66). Double buffering hides that latency behind the current tile's compute: long_scoreboard drops to 0.03, and the barrier stall also drops (0.40 → 0.26) because there is one sync per tile instead of two. FMA pipe utilization rises from 45.1 % to 63.4 %. The extra 16 KiB of shared memory did not lower occupancy (≈33 % in both, still limited by registers).
