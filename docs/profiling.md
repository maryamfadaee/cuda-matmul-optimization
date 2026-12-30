# Profiling: why each kernel runs at its speed

Hardware counters were collected with nvprof on a GeForce 940MX by
`python/profile_kernels.py`; the full data is in `results/profile.csv`. nvprof
replays kernels to collect counters, so speeds come from `results/benchmark.csv`.

Sizes: N = 256 (all three matrices fit in the 1 MB L2 cache) and N = 512 (they do
not). Profiling the naive kernel at N = 1024 failed with `cudaErrorUnknown`; the
cause was not confirmed.

## Counters at N = 512

Utilization is nvprof's level from 0 (idle) to 10 (saturated).

| Kernel | GFLOP/s | L2 read transactions | DRAM read (MB) | DRAM util. | Shared util. | FP32 util. |
|---|---:|---:|---:|---:|---:|---:|
| naive_uncoalesced | 11.4 | 71.3 M | 25.6 | 1 | 0 | 1 |
| naive | 38.5 | 16.8 M | 22.3 | 3 | 0 | 2 |
| tiled_16 | 100.5 | 2.1 M | 23.2 | 7 | 7 | 3 |
| tiled_32 | 105.8 | 1.0 M | 15.8 | 5 | 8 | 2 |
| reg_2x2 | 235.9 | 1.0 M | 11.9 | 8 | 9 | 4 |
| reg_4x4 | 390.5 | 0.5 M | 6.8 | 8 | 7 | 6 |

## Findings

**Coalescing.** Per warp and per step of k, the naive kernel makes 4 L2 read
transactions and the uncoalesced one 17, a ratio of 4.25. The measured slowdown is
4.4x at N = 256 and 3.4x at N = 512. DRAM is nearly idle in the uncoalesced kernel
and both kernels read a similar amount from it, so the cost is in the number of
transactions, not in DRAM bandwidth.

**L2 capacity.** At N = 256 the naive kernel reads almost nothing from DRAM (under
0.2 MB); at N = 512 it reads 22 MB, and its throughput drops from 48.0 to
38.5 GFLOP/s. At N = 256 it saturates the texture unit, which serves global loads
(10 of 10).

**Shared memory limits the 32x32 tiled kernel.** At N = 256, where DRAM is almost
idle, halving the shared loads per multiply-add (1.25 to 0.625, tiled_32 to reg_2x2)
raises throughput 2.1x, from 100.3 to 211.0 GFLOP/s, while shared-memory utilization
stays at 8 of 10. Register tiling also reduces other per-element instructions, so
not all of the gain has to come from shared memory.

**Shared loads per multiply-add are 1.25, not 2.** nvcc merges four consecutive reads
of A into one 128-bit load (visible as `LDS.U.128` in the disassembly).

**No bank conflicts on shared loads** in any kernel. The register-tiled kernels have
some on stores, when B is written; this was accepted by design because each value is
written once and read many times.

**The best kernel has no single bottleneck.** At N = 512, reg_4x4 is at 8 of 10 for
DRAM, 7 for shared memory and 6 for FP32 units. Memory dependencies are its largest
stall reason (35%).

## Limitations

- The table shows one profiling run. A second run gave the same picture, with DRAM
  traffic at N = 512 within about 2% and utilization levels within one step.
- The host-device copies reach only about 1.3 GB/s (pageable) and 1.6 GB/s (pinned)
  in all directions, well below the PCIe 3.0 x4 limit. The cause is unknown.