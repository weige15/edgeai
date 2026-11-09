# Part 3 experiment: reg2d configurations (RTX 4050 Laptop, 4096³, CUDA 12.8)

Time = harness median (L2 flushed, `./sgemm all 4096 4096 4096`). Registers / smem from `make` (ptxas).
Occupancy, stalls, bank conflicts, FMA pipe from `reports/ncu_reg2d_<config>_4096_4096_4096.ncu-rep`
(ncu --set full, re-profiled with nvcc 12.8). Stall values are warp cycles per issued instruction
(higher = worse).

| Config | Time (ms) | GFLOP/s | Regs/thread | Smem/block | Threads/block | Theoretical occ. | Achieved occ. | Top stalls | Smem bank conflicts (ld / st) | FMA pipe |
|---|---|---|---|---|---|---|---|---|---|---|
| 128x128x8_8x8  | 31.08 | 4,422 | 124 | 8 KB  | 256  | 33.3% | 32.8% | long_scoreboard 1.56, not_selected 1.41, short_scoreboard 1.12 | 268.4M / 117.4M | 39.6% |
| 64x64x8_4x4    | 40.70 | 3,377 | 48  | 4 KB  | 256  | 83.3% | 82.2% | long_scoreboard 5.78, short_scoreboard 2.15, not_selected 2.13 | 0 / 234.9M | 32.6% |
| 128x64x8_8x4   | 35.38 | 3,885 | 80  | 6 KB  | 256  | 50.0% | 49.0% | long_scoreboard 3.61, not_selected 2.18, selected 1.00 | 0 / 234.9M | 35.6% |
| 128x128x16_8x8 | 30.20 | 4,551 | 116 | 16 KB | 256  | 33.3% | 33.0% | long_scoreboard 1.68, not_selected 1.40, short_scoreboard 1.27 | 268.4M / 251.7M | 40.0% |
| 128x128x32_8x8 | 33.46 | 4,107 | 124 | 32 KB | 256  | 33.3% | 33.0% | long_scoreboard 2.12, short_scoreboard 1.48, not_selected 1.37 | 268.5M / 527.9M | 36.4% |
| 128x128x8_4x4  | 47.31 | 2,905 | 64  | 8 KB  | 1024 | 66.7% | 66.4% | long_scoreboard 7.31, mio_throttle 5.28, barrier 3.30 | 0 / 122.0M | 23.8% |
