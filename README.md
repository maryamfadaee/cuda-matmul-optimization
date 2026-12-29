# CUDA Matrix Multiplication Optimization

Implementing, validating, benchmarking and optimizing single-precision matrix
multiplication (`C = A × B`) in CUDA C++, step by step, on a deliberately
modest GPU: an NVIDIA GeForce 940MX laptop GPU (Maxwell, compute capability 5.0).

The goal is not only fast code, but understanding *why* each version performs
the way it does: memory access patterns, data reuse, parallel execution, and the
limits imposed by the hardware. Every optimization is measured, validated
against a reference, and documented, including the ones that do not help.

> **Status:** work in progress. The naive kernels are implemented, validated and
> benchmarked against NumPy. Shared-memory tiling is next.

## Why a low-end GPU?

On a 940MX the gap between compute and memory is extreme:

| Metric | Theoretical peak |
|---|---|
| FP32 throughput | 384 cores × 2 FLOP × 1.242 GHz ≈ **954 GFLOP/s** |
| DRAM bandwidth (DDR3, 64-bit) | 900 MHz × 2 × 8 B ≈ **14.4 GB/s** |
| Ridge point (roofline) | 954 / 14.4 ≈ **66 FLOP/byte** |

A kernel needs about 66 floating-point operations per byte loaded from DRAM to
become compute-bound. A naive matrix multiplication performs about 0.25 FLOP per
byte if nothing is reused from caches, so this hardware makes the effect of every
memory optimization directly visible.

There are no Tensor Cores on this GPU; all work uses standard FP32 CUDA cores.

## Roadmap

- [x] **Environment verification**: toolchain compatibility, device properties,
      error checking, profiler setup ([docs/environment.md](docs/environment.md))
- [x] **CPU reference and validation**: float64 NumPy reference with an
      error-bound based tolerance and self-tests
- [x] **Naive CUDA kernel**: one thread per output element, with a controlled
      experiment on memory coalescing
- [x] **Benchmarking**: CPU vs GPU, kernel time vs end-to-end time, every run validated
- [ ] **Shared-memory tiling**
- [ ] **Further optimizations**: thread coarsening / register tiling, launch configuration
- [ ] **Profiling and analysis** with `nvprof`
- [ ] **Final write-up** with roofline analysis

## Correctness validation

GPU results are compared with a float64 reference computed by NumPy. Instead of a
fixed tolerance, each element is checked against a standard floating-point error
bound for dot products (Higham, *Accuracy and Stability of Numerical Algorithms*):

```
|C_gpu[i][j] - C_ref[i][j]| <= gamma(K + 1) * (|A| @ |B|)[i][j]
gamma(n) = n*u / (1 - n*u),   u = 2^-24
```

The bound holds for any summation order (with or without FMA), so a correct
implementation is never rejected, while it remains orders of magnitude tighter
than the error produced by typical indexing bugs. The validator itself is tested
against known-good results, single corrupted elements, transposed operands, NaNs
and malformed files (`python/test_reference.py`).

## Results

## Results

Median kernel throughput in GFLOP/s (higher is better). NumPy runs on the CPU.

| N | Uncoalesced | Naive | Tiled 16x16 | Tiled 32x32 | NumPy (CPU) |
|---:|---:|---:|---:|---:|---:|
| 128 | 10.4 | 43.7 | 73.3 | 74.2 | 32.7 |
| 256 | 10.8 | 48.0 | 86.0 | 93.0 | 57.2 |
| 512 | 11.1 | 36.9 | 100.3 | 105.8 | 84.8 |
| 1024 | 11.3 | 36.8 | 93.5 | 107.4 | 135.3 |
| 1536 | 10.9 | 35.8 | 86.3 | 104.4 | 145.9 |
| 2048 | not run (TDR limit) | 32.9 | 84.6 | 103.2 | 139.4 |

![Throughput](results/throughput.png)

Shared-memory tiling with 32x32 blocks makes the kernel about 3x faster than the
naive version for N >= 512. Every result passes the float64 error-bound check.

End to end, including uploading A and B and downloading C, the GPU does not beat
NumPy's optimized BLAS at any tested size. At N = 2048 the best kernel takes
206 ms end to end, against 123 ms for NumPy.

**CPU baseline variability.** NumPy timings vary between benchmark runs: across
five runs the N = 2048 median ranged from 123 to 179 ms, and the N = 1024 median
from 16 to 28 ms. The cause was not isolated, so treat CPU/GPU ratios as
approximate. The table shows the last run.

## Repository layout

```
include/
  cuda_check.h          CUDA error-checking macros
  matrix_io.h           C++ reader/writer for the binary matrix format
  matmul_kernels.cuh    kernel launcher declarations
src/
  main.cu               load, upload, warm-up, time, download, save
  kernels/naive.cu      naive kernels (coalesced and uncoalesced mapping)
python/
  matrix_io.py          binary matrix format shared with the CUDA programs
  generate.py           reproducible random inputs A (M×K), B (K×N)
  reference.py          float64 reference and error-bound check
  validate.py           command-line validation of a GPU result file
  test_reference.py     self-tests for I/O and validation
  benchmark.py          runs all kernels and NumPy over a set of sizes
  plot_results.py       throughput and time plots from the benchmark CSV
scripts/
  build.bat             build script (CUDA 11.0 + MSVC 14.29)
tools/
  env_test.cu           device query and kernel smoke test
results/                benchmark CSV, metadata and plots
docs/
  environment.md        hardware, toolchain, build flags, platform constraints
```

Matrices are stored in a small binary format: a 12-byte header (`"MTRX"`,
`uint32` rows, `uint32` cols) followed by row-major little-endian `float32` data.

## Getting started

### Requirements

- Windows 10, NVIDIA GPU with compute capability 5.0 or newer
- CUDA Toolkit 11.0
- Visual Studio with the MSVC v142 (14.29) toolset
- Python 3 with NumPy and Matplotlib

The exact versions used and the reasons behind each build flag are documented in
[docs/environment.md](docs/environment.md). Paths at the top of
`scripts/build.bat` may need to be adjusted for other machines.

### Build

```bat
scripts\build.bat
build\env_test.exe
```

### Run

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python python/test_reference.py
python python/benchmark.py
python python/plot_results.py
```

A single kernel can also be run and validated by hand:

```powershell
python python/generate.py --m 1000 --k 777 --n 513
build\matmul.exe data\1000x777x513_seed0 naive
python python/validate.py data\1000x777x513_seed0 data\1000x777x513_seed0\C_naive.bin
```

## Platform notes

- Windows WDDM enforces a ~2 s kernel timeout (TDR), which limits the largest
  matrix sizes for slow kernels.
- The idle GPU runs at reduced clocks; benchmarks use warm-up iterations and
  repeated measurements.
- `nvprof` is used for profiling because Nsight Compute does not support Maxwell.