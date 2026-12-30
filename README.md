# CUDA Matrix Multiplication Optimization

Single-precision matrix multiplication (`C = A × B`) in CUDA C++, optimized step by
step on a deliberately modest GPU: an NVIDIA GeForce 940MX laptop GPU (Maxwell,
compute capability 5.0).

**Result:** about 10x faster than a naive CUDA kernel for N >= 512, reaching 84% of
what the GPU's memory bandwidth allows at N = 512. Every step is measured, validated
against a float64 reference and explained with hardware counters.

![Roofline](results/roofline.png)

| Step | What changes | GFLOP/s at N = 512 |
|---|---|---:|
| Naive, uncoalesced | one thread per element, threads of a warp read scattered addresses | 11.4 |
| Naive | same algorithm, neighbouring threads read neighbouring addresses | 38.5 |
| Tiled 16x16 | each block loads tiles of A and B into shared memory once | 100.5 |
| Tiled 32x32 | larger tiles, fewer global loads | 105.8 |
| + Registers 2x2 | each thread computes 2x2 elements, reusing values in registers | 235.9 |
| + Registers 4x4 | each thread computes 4x4 elements | 390.5 |

## Why a low-end GPU?

On a 940MX the gap between compute and memory is extreme:

| Metric | Theoretical peak | Measured |
|---|---:|---:|
| FP32 throughput | 954 GFLOP/s | 907 GFLOP/s |
| DRAM read bandwidth (DDR3, 64-bit) | 14.4 GB/s | 13.7 GB/s |
| Ridge point (roofline) | 66 FLOP/byte | 66 FLOP/byte |

A kernel needs about 66 floating-point operations per DRAM byte to become
compute-bound, so the effect of every memory optimization is directly visible. There
are no Tensor Cores on this GPU; all work uses standard FP32 CUDA cores.

## Results

Median kernel throughput in GFLOP/s (higher is better). NumPy runs on the CPU
(Intel Core i5-7200U).

| N | Uncoalesced | Naive | Tiled 16x16 | Tiled 32x32 | + Registers 2x2 | + Registers 4x4 | NumPy (CPU) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 10.4 | 43.7 | 73.3 | 74.6 | 141.2 | 171.9 | 34.4 |
| 256 | 10.8 | 48.0 | 92.7 | 100.3 | 211.0 | 346.3 | 95.2 |
| 512 | 11.4 | 38.5 | 100.5 | 105.8 | 235.9 | 390.5 | 114.6 |
| 1024 | 11.3 | 36.8 | 93.4 | 107.5 | 195.4 | 357.4 | 127.5 |
| 1536 | 10.7 | 35.8 | 84.8 | 96.9 | 192.8 | 364.7 | 143.0 |
| 2048 | not run (TDR limit) | 33.3 | 87.7 | 100.8 | 179.1 | 356.3 | 85.7 |

![Throughput](results/throughput.png)

### End to end against NumPy

GPU times are for the best kernel (registers 4x4) and include uploading A and B and
downloading C. NumPy timings are noisy on this laptop and the cause was not
isolated, so the last column gives the range of medians over seven benchmark runs.

| N | GPU, pageable (ms) | GPU, pinned (ms) | NumPy, this run (ms) | NumPy, seven runs (ms) |
|---:|---:|---:|---:|---:|
| 128 | 0.26 | 0.26 | 0.12 | 0.12-0.29 |
| 256 | 0.74 | 0.67 | 0.35 | 0.35-0.61 |
| 512 | 3.03 | 2.77 | 2.34 | 2.3-6.5 |
| 1024 | 14.8 | 13.6 | 16.8 | 15.9-28.0 |
| 1536 | 39.7 | 36.6 | 50.7 | 49.7-82.0 |
| 2048 | 82.8 | 77.2 | 200.6 | 123-201 |

![Time](results/time.png)

With pinned buffers the GPU is faster than every NumPy run for N >= 1024. For small
matrices the transfers dominate and the CPU usually wins.

Pinned memory cuts end-to-end time by about 7-10% for N >= 256. Allocating the
buffers is not included above: at N = 2048 it costs about 16 ms once, against a
saving of about 6 ms per multiplication, so it only pays off when buffers are reused.

## What explains the speedups

- **Coalescing:** the uncoalesced kernel makes 4.25x more L2 transactions than the
  naive one and is 3.4-4.4x slower at the profiled sizes, although both read a
  similar amount from DRAM.
- **Shared-memory tiling** cuts L2 transactions by up to 16x. After that, shared
  memory itself becomes the main limit of the 32x32 kernel.
- **Register tiling** relieves shared memory by reusing each loaded value several
  times, and also halves the L2 traffic again with 4x4 elements per thread.
- **What remains:** the best kernel is close to the DRAM bandwidth limit. Going
  further would need less DRAM traffic, for example an extra level of blocking for
  the L2 cache.

Details: [docs/profiling.md](docs/profiling.md) for the hardware counters and
[docs/roofline.md](docs/roofline.md) for the roofline analysis.

## Correctness validation

GPU results are compared with a float64 reference computed by NumPy. Instead of a
fixed tolerance, each element is checked against a standard floating-point error
bound for dot products (Higham, *Accuracy and Stability of Numerical Algorithms*):

```
|C_gpu[i][j] - C_ref[i][j]| <= gamma(K + 1) * (|A| @ |B|)[i][j]
gamma(n) = n*u / (1 - n*u),   u = 2^-24
```

The bound holds for any summation order (with or without FMA), so a correct
implementation is not rejected, while typical indexing bugs exceed it by orders of
magnitude. The validator itself is tested against known-good results, single
corrupted elements, transposed operands, NaNs and malformed files
(`python/test_reference.py`).

## Repository layout

```
include/
  cuda_check.h          CUDA error-checking macros
  matrix_io.h           C++ reader/writer for the binary matrix format
  matmul_kernels.cuh    kernel launcher declarations
src/
  main.cu               load, upload, warm-up, time, download, save
  kernels/naive.cu      naive kernels (coalesced and uncoalesced mapping)
  kernels/tiled.cu      shared-memory tiling (16x16 and 32x32)
  kernels/regtiled.cu   shared-memory plus register tiling (2x2 and 4x4)
python/
  matrix_io.py          binary matrix format shared with the CUDA programs
  generate.py           reproducible random inputs A (M×K), B (K×N)
  reference.py          float64 reference and error-bound check
  validate.py           command-line validation of a GPU result file
  test_reference.py     self-tests for I/O and validation
  benchmark.py          runs all kernels and NumPy over a set of sizes
  profile_kernels.py    collects hardware counters with nvprof
  plot_results.py       throughput and time plots
  plot_roofline.py      roofline plot
scripts/
  build.bat             build script (CUDA 11.0 + MSVC 14.29)
tools/
  env_test.cu           device query and kernel smoke test
  peak_test.cu          measures DRAM bandwidth and FP32 peak
results/                CSV data, run metadata and plots
docs/
  environment.md        hardware, toolchain, build flags, platform constraints
  profiling.md          why each kernel runs at its speed
  roofline.md           distance of each kernel from the hardware limits
```

Matrices are stored in a small binary format: a 12-byte header (`"MTRX"`,
`uint32` rows, `uint32` cols) followed by row-major little-endian `float32` data.

## Getting started

### Requirements

- Windows 10 and an NVIDIA GPU (developed and tested only on a GeForce 940MX)
- CUDA Toolkit 11.0
- Visual Studio with the MSVC v142 (14.29) toolset
- Python 3 with NumPy and Matplotlib (`requirements.txt`)

The exact versions used and the reasons behind each build flag are documented in
[docs/environment.md](docs/environment.md). Paths at the top of
`scripts/build.bat` may need to be adjusted for other machines.

### Build

```bat
scripts\build.bat
build\env_test.exe
```

### Benchmark

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python python/test_reference.py
python python/benchmark.py
python python/plot_results.py
```

### Profile and roofline

`profile_kernels.py` reads hardware counters and needs an elevated PowerShell.

```powershell
build\peak_test.exe results\peak.csv
python python/profile_kernels.py
python python/plot_roofline.py
```

### Run a single kernel

```powershell
python python/generate.py --m 1000 --k 777 --n 513
build\matmul.exe data\1000x777x513_seed0 reg_4x4
python python/validate.py data\1000x777x513_seed0 data\1000x777x513_seed0\C_reg_4x4.bin
```

## Platform notes

- Windows WDDM enforces a ~2 s kernel timeout (TDR), which limits the largest
  matrix sizes for slow kernels.
- The idle GPU runs at reduced clocks; benchmarks use warm-up iterations and
  repeated measurements.
- `nvprof` is used for profiling because Nsight Compute does not support Maxwell.

## License

[MIT](LICENSE)