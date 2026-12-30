# Roofline analysis

A kernel cannot run faster than the GPU's compute peak, nor faster than DRAM
bandwidth times the work it does per byte:

    speed <= min(peak FLOP/s, bandwidth x FLOP per byte)

![Roofline](../results/roofline.png)

## Measured limits

`tools/peak_test.cu` measures both limits and checks the results of its kernels.

| Limit | Data sheet | Measured |
|---|---:|---:|
| DRAM read bandwidth | 14.4 GB/s | 13.73 GB/s |
| DRAM copy bandwidth (read + write) | 14.4 GB/s | 13.56 GB/s |
| FP32 multiply-add | 954 GFLOP/s | 907 GFLOP/s |

The two limits meet at 66 FLOP per byte. To the left of that point a kernel is
limited by DRAM bandwidth, to the right by compute.

## Kernels at N = 512

FLOP per byte uses the DRAM bytes read and written, counted by the hardware
(`results/profile.csv`), so it includes the effect of coalescing and the L2 cache.
Speeds come from `results/benchmark.csv`.

| Kernel | FLOP/byte | GFLOP/s | Limit at that point | Share of limit |
|---|---:|---:|---:|---:|
| naive_uncoalesced | 10.0 | 11.4 | 137.4 | 8% |
| naive | 11.4 | 38.5 | 156.6 | 25% |
| tiled_16 | 10.9 | 100.5 | 150.2 | 67% |
| tiled_32 | 15.7 | 105.8 | 215.1 | 49% |
| reg_2x2 | 20.4 | 235.9 | 279.9 | 84% |
| reg_4x4 | 33.9 | 390.5 | 466.1 | 84% |

## Reading the plot

- naive_uncoalesced, naive and tiled_16 need a similar number of DRAM bytes per FLOP
  but differ 9x in speed, so DRAM bandwidth does not explain the difference. The
  counters in [profiling.md](profiling.md) do.
- tiled_32 is far below its limit because shared memory holds it back.
- Register tiling moves the kernels up and to the right, to 84% of what DRAM
  bandwidth allows.
- Reaching the compute peak would take about 66 FLOP per byte, roughly half the DRAM
  traffic of reg_4x4, for example with an extra level of blocking for the L2 cache.
  This was not tried.

N = 256 is not plotted: everything fits in L2, almost no DRAM traffic is left and
FLOP per DRAM byte loses its meaning.

## Accuracy

The optimizations do not change the result. Every tiled and register-tiled kernel
gave output bit-identical to the naive kernel in all shapes compared, because each
element of C is still summed in the same order.