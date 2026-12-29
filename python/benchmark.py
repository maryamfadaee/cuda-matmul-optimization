"""Benchmark the CUDA kernels and a NumPy CPU baseline over a set of matrix sizes.

For every shape: generate the inputs if they are missing, run build/matmul.exe
once per kernel, time NumPy's float32 matmul, validate every result against the
float64 reference, and write results/benchmark.csv and results/benchmark_meta.json.

Usage (from the project root):
    python python/benchmark.py
    python python/benchmark.py --sizes 256 512 --kernels naive --no-cpu
"""

import argparse
import csv
import datetime
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from generate import default_out_dir, generate_inputs
from matrix_io import read_matrix, write_matrix
from reference import check_result

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MATMUL_EXE = PROJECT_ROOT / "build" / "matmul.exe"
RESULTS_DIR = PROJECT_ROOT / "results"

# (M, K, N). Squares show how performance scales; the odd shape keeps the
# edge-handling path (sizes that are not multiples of the block) in the benchmark.
DEFAULT_SHAPES = [(s, s, s) for s in (
    128, 256, 512, 1024, 1536, 2048)] + [(1000, 777, 513)]

# Largest dimension each kernel may run at. A single launch must stay well below
# the ~2 s Windows TDR limit: naive_uncoalesced at 2048 is estimated at ~1.6 s.
# Every new kernel gets an entry here; unknown kernels are refused.
KERNEL_MAX_DIM = {
    "naive": 2048,
    "naive_uncoalesced": 1536,
    "tiled_16": 2048,
    "tiled_32": 2048,
    "reg_2x2": 2048,
    "reg_4x4": 2048,
}

CPU_IMPL = "numpy_cpu"
RUN_TIMEOUT_S = 300

CSV_FIELDS = [
    "impl", "m", "k", "n",
    "time_ms_median", "time_ms_min",
    "e2e_ms_median", "e2e_pinned_ms_median", "pinned_alloc_ms",
    "gflops", "gflops_e2e",
    "passed", "max_ratio",
    "warmup", "reps",
]

RESULT_RE = re.compile(r"^RESULT (.+)$", re.MULTILINE)
DEVICE_RE = re.compile(r"^Device\s*:\s*(.+)$", re.MULTILINE)


def gflops(m, k, n, ms):
    """Throughput for one C = A @ B with A (m x k), B (k x n): 2*m*n*k FLOPs."""
    return 2.0 * m * n * k / (ms * 1.0e6)


# ---- Inputs -------------------------------------------------------------------

def ensure_inputs(m, k, n, seed):
    """Return (data_dir, A, B), generating and saving the inputs if needed."""
    data_dir = default_out_dir(m, k, n, seed)
    a_path, b_path = data_dir / "A.bin", data_dir / "B.bin"
    if a_path.exists() and b_path.exists():
        a, b = read_matrix(a_path), read_matrix(b_path)
        if a.shape == (m, k) and b.shape == (k, n):
            return data_dir, a, b
    a, b = generate_inputs(m, k, n, seed)
    write_matrix(a_path, a)
    write_matrix(b_path, b)
    return data_dir, a, b


# ---- Measurements -------------------------------------------------------------

def run_gpu_kernel(data_dir, kernel, warmup, reps):
    """Run matmul.exe once; return (RESULT fields as a dict, device name or None)."""
    cmd = [str(MATMUL_EXE), str(data_dir), kernel,
           "--warmup", str(warmup), "--reps", str(reps)]
    proc = subprocess.run(cmd, capture_output=True,
                          text=True, timeout=RUN_TIMEOUT_S)
    if proc.returncode != 0:
        raise RuntimeError(f"matmul.exe exited with code {proc.returncode}\n"
                           f"{proc.stdout}{proc.stderr}")
    match = RESULT_RE.search(proc.stdout)
    if match is None:
        raise RuntimeError(
            f"no RESULT line in matmul.exe output\n{proc.stdout}")
    fields = dict(item.split("=", 1) for item in match.group(1).split())
    device = DEVICE_RE.search(proc.stdout)
    return fields, (device.group(1).strip() if device else None)


def time_numpy(a, b, warmup, reps):
    """Time a @ b on the CPU; return (last result, list of times in ms)."""
    for _ in range(warmup):
        a @ b
    times_ms = []
    c = None
    for _ in range(reps):
        t0 = time.perf_counter()
        c = a @ b
        times_ms.append((time.perf_counter() - t0) * 1.0e3)
    return c, times_ms


def make_row(impl, m, k, n, median_ms, min_ms, e2e_ms, result, warmup, reps,
             e2e_pinned_ms=None, pinned_alloc_ms=None):
    """One CSV row. The pinned-memory columns stay empty for the CPU."""
    def optional(ms):
        return "" if ms is None else f"{ms:.4f}"

    return {
        "impl": impl, "m": m, "k": k, "n": n,
        "time_ms_median": f"{median_ms:.4f}",
        "time_ms_min": f"{min_ms:.4f}",
        "e2e_ms_median": f"{e2e_ms:.4f}",
        "e2e_pinned_ms_median": optional(e2e_pinned_ms),
        "pinned_alloc_ms": optional(pinned_alloc_ms),
        "gflops": f"{gflops(m, k, n, median_ms):.3f}",
        "gflops_e2e": f"{gflops(m, k, n, e2e_ms):.3f}",
        "passed": result.passed,
        "max_ratio": f"{result.max_ratio:.3e}",
        "warmup": warmup, "reps": reps,
    }


def print_row(row):
    status = "PASS" if row["passed"] else "FAIL"
    pinned = row["e2e_pinned_ms_median"] or "-"
    print(f"  {row['impl']:<18} median {float(row['time_ms_median']):>10.3f} ms"
          f"  {float(row['gflops']):>8.2f} GFLOP/s"
          f"  e2e {float(row['e2e_ms_median']):>10.3f} ms"
          f"  pinned {pinned:>9}"
          f"  {status} (max ratio {row['max_ratio']})", flush=True)


# ---- Environment metadata -----------------------------------------------------

def cpu_name():
    if sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or None


def numpy_blas():
    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        return {"name": blas.get("name"), "version": blas.get("version")}
    except Exception:  # the config layout is not a stable API
        return None


def git_state():
    """Commit the results were produced with, and whether the tree had edits."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                              text=True, timeout=10).stdout.strip()
    try:
        commit = git("rev-parse", "--short", "HEAD")
        dirty = bool(git("status", "--porcelain",
                     "--", ".", ":(exclude)results"))
        return {"commit": commit, "dirty": dirty} if commit else None
    except (OSError, subprocess.SubprocessError):
        return None


# ---- Main ---------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+",
                        help="square sizes N to run instead of the default shapes")
    parser.add_argument("--kernels", nargs="+", default=list(KERNEL_MAX_DIM))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3,
                        help="GPU warm-up launches")
    parser.add_argument("--reps", type=int, default=10,
                        help="GPU timed launches")
    parser.add_argument("--cpu-warmup", type=int, default=2)
    parser.add_argument("--cpu-reps", type=int, default=5)
    parser.add_argument("--no-cpu", action="store_true",
                        help="skip the NumPy baseline")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    unknown = [k for k in args.kernels if k not in KERNEL_MAX_DIM]
    if unknown:
        parser.error(
            f"no size limit defined for {unknown}; add them to KERNEL_MAX_DIM")
    if args.reps < 1 or args.cpu_reps < 1 or args.warmup < 0 or args.cpu_warmup < 0:
        parser.error("reps must be >= 1 and warm-up counts >= 0")
    if args.sizes and min(args.sizes) <= 0:
        parser.error("sizes must be positive")
    if not MATMUL_EXE.exists():
        print(
            f"ERROR: {MATMUL_EXE} not found; run scripts\\build.bat first", file=sys.stderr)
        return 2

    shapes = [(s, s, s) for s in args.sizes] if args.sizes else DEFAULT_SHAPES
    rows, errors, device = [], 0, None

    for m, k, n in shapes:
        print(f"\n== {m}x{k}x{n} ==", flush=True)
        data_dir, a, b = ensure_inputs(m, k, n, args.seed)

        if not args.no_cpu:
            c, times = time_numpy(a, b, args.cpu_warmup, args.cpu_reps)
            median = statistics.median(times)
            # The CPU already holds the data, so its end-to-end time is its compute time.
            row = make_row(kernel, m, k, n,
                           float(fields["kernel_ms_median"]),
                           float(fields["kernel_ms_min"]),
                           float(fields["end_to_end_ms_median"]),
                           check_result(a, b, c),
                           int(fields["warmup"]), int(fields["reps"]),
                           float(fields["end_to_end_pinned_ms_median"]),
                           float(fields["pinned_alloc_ms"]))
            rows.append(row)
            print_row(row)

        for kernel in args.kernels:
            limit = KERNEL_MAX_DIM[kernel]
            if max(m, k, n) > limit:
                print(f"  {kernel:<18} skipped (largest dimension above {limit})")
                continue
            try:
                fields, dev = run_gpu_kernel(
                    data_dir, kernel, args.warmup, args.reps)
                if (int(fields["m"]), int(fields["k"]), int(fields["n"])) != (m, k, n):
                    raise RuntimeError(
                        f"matmul.exe reported a different shape: {fields}")
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                print(f"  {kernel:<18} ERROR: {e}", file=sys.stderr)
                errors += 1
                continue
            device = device or dev
            c = read_matrix(data_dir / f"C_{kernel}.bin")
            row = make_row(kernel, m, k, n,
                           float(fields["kernel_ms_median"]),
                           float(fields["kernel_ms_min"]),
                           float(fields["end_to_end_ms_median"]),
                           check_result(a, b, c),
                           int(fields["warmup"]), int(fields["reps"]))
            rows.append(row)
            print_row(row)

    # ---- Save -------------------------------------------------------------------
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "benchmark.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    meta = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(),
        "gpu": device,
        "cpu": cpu_name(),
        "cpu_logical_cores": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numpy_blas": numpy_blas(),
        "seed": args.seed,
        "gpu_timing": {
            "warmup": args.warmup, "reps": args.reps,
            "time": "median and min of CUDA-event kernel times",
            "e2e": "median host-clock time of H2D A,B + kernel + D2H C (pageable memory)",
        },
        "gpu_timing": {
            "warmup": args.warmup, "reps": args.reps,
            "time": "median and min of CUDA-event kernel times",
            "e2e": "median host-clock time of H2D A,B + kernel + D2H C (pageable memory)",
            "e2e_pinned": "same as e2e, but with host buffers from cudaMallocHost",
            "pinned_alloc": "one-time cost of cudaMallocHost for A, B and C; not part of e2e",
        },
        "kernel_max_dim": {k: KERNEL_MAX_DIM[k] for k in args.kernels},
        "validation": "float64 reference; pass if |err| <= gamma(K+1) * (|A| @ |B|) everywhere",
    }
    meta_path = args.out_dir / "benchmark_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # ---- Summary ----------------------------------------------------------------
    failures = sum(not r["passed"] for r in rows)
    print(f"\n{'impl':<18} {'shape':>15} {'median ms':>11} {'GFLOP/s':>9} {'e2e ms':>11}  valid")
    for r in rows:
        shape = f"{r['m']}x{r['k']}x{r['n']}"
        print(f"{r['impl']:<18} {shape:>15} {float(r['time_ms_median']):>11.3f}"
              f" {float(r['gflops']):>9.2f} {float(r['e2e_ms_median']):>11.3f}"
              f"  {'PASS' if r['passed'] else 'FAIL'}")
    print(f"\n{len(rows)} runs, {failures} validation failures, {errors} errors")
    print(f"Wrote {csv_path} and {meta_path}")

    if errors:
        return 2
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
