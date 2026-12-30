"""Collect GPU hardware counters for the CUDA kernels with nvprof.

Runs build/matmul.exe under nvprof for every kernel and size, keeps the raw logs in
build/profile/, and writes one row per run to results/profile.csv.

nvprof replays each kernel several times to collect all counters, so nothing here is
a timing: use python/benchmark.py for speed and this script for the reasons behind it.

Reading the counters needs administrator rights: run from an elevated PowerShell.

Usage (from the project root):
    python python/profile_kernels.py
    python python/profile_kernels.py --sizes 256 --kernels naive tiled_32
"""

import argparse
import csv
import re
import subprocess
import sys

from benchmark import KERNEL_MAX_DIM, MATMUL_EXE, PROJECT_ROOT, RESULTS_DIR, ensure_inputs

LOG_DIR = PROJECT_ROOT / "build" / "profile"
RUN_TIMEOUT_S = 300
# 256 fits in the 1 MB L2 cache, 512 does not. Larger sizes are left out: profiling
# the naive kernel at 1024 failed with cudaErrorUnknown on the 940MX.
DEFAULT_SIZES = [256, 512]

METRICS = [
    # Global memory: L1/texture cache -> L2 -> DRAM
    "gld_transactions_per_request", "global_hit_rate",
    "l2_tex_read_transactions", "l2_tex_read_hit_rate",
    "dram_read_bytes", "dram_write_bytes", "dram_utilization",
    # How busy the execution units are (0 = idle, 10 = saturated)
    "ldst_fu_utilization", "tex_fu_utilization", "single_precision_fu_utilization",
    "shared_utilization", "issue_slot_utilization",
    # Work done
    "inst_executed", "inst_executed_shared_loads", "flop_count_sp",
    "achieved_occupancy",
    # Why warps were waiting (% of stall cycles)
    "stall_exec_dependency", "stall_memory_dependency", "stall_texture", "stall_sync",
    "stall_pipe_busy", "stall_memory_throttle", "stall_inst_fetch", "stall_not_selected",
    "stall_other",
]
EVENTS = ["shared_ld_bank_conflict", "shared_st_bank_conflict"]

# Computed here from the counters, to make kernels and sizes comparable.
DERIVED = ["flop_per_dram_byte", "shared_loads_per_fma"]

# A value is "52.86%", "15673600", "1.5" or a level such as "Mid (4)".
VALUE = r"(?:[A-Za-z]+ \(\d+\)|[\d.]+(?:e[+-]?\d+)?%?)"
METRIC_RE = re.compile(
    rf"^\s+\d+\s+(\w+)\s+.*?\s+{VALUE}\s+{VALUE}\s+({VALUE})\s*$")
EVENT_RE = re.compile(
    r"^\s+\d+\s+(\w+)\s+[\d.]+\s+[\d.]+\s+([\d.]+)\s+[\d.]+\s*$")


def to_number(text):
    """'Mid (4)' -> 4, '52.86%' -> 52.86, '15673600' -> 15673600."""
    level = re.search(r"\((\d+)\)", text)
    value = float(level.group(1) if level else text.rstrip("%"))
    return int(value) if value.is_integer() else value


def parse_log(text):
    """Return {counter: average over the kernel's invocations} from an nvprof log."""
    values = {}
    for line in text.splitlines():
        for regex, names in ((EVENT_RE, EVENTS), (METRIC_RE, METRICS)):
            match = regex.match(line)
            if match and match.group(1) in names:
                values[match.group(1)] = to_number(match.group(2))
    return values


def profile(data_dir, kernel, log_path):
    """Run one kernel under nvprof and return its counters."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        log_path.unlink()  # never parse a log left over from an earlier run
    cmd = ["nvprof", "--metrics", ",".join(METRICS), "--events", ",".join(EVENTS),
           "--log-file", str(log_path),
           str(MATMUL_EXE), str(data_dir), kernel, "--warmup", "0", "--reps", "1"]
    proc = subprocess.run(cmd, capture_output=True,
                          text=True, timeout=RUN_TIMEOUT_S)
    log = log_path.read_text(
        encoding="utf-8", errors="replace") if log_path.exists() else ""

    if "ERR_NVGPUCTRPERM" in log:
        raise PermissionError("no permission to read GPU counters; "
                              "run this script from an elevated PowerShell")
    if proc.returncode != 0:
        raise RuntimeError(f"nvprof exited with code {proc.returncode}\n"
                           f"{proc.stdout}{proc.stderr}{log}")
    values = parse_log(log)
    missing = [name for name in METRICS + EVENTS if name not in values]
    if missing:
        print(f"  warning: {kernel}: no value for {', '.join(missing)}; see {log_path}",
              file=sys.stderr)
    return values


def add_derived(values, n):
    """Add ratios for an N x N x N multiplication (N^3 multiply-adds, 2 FLOP each)."""
    fma = n ** 3
    if "dram_read_bytes" in values and "dram_write_bytes" in values:
        dram_bytes = values["dram_read_bytes"] + values["dram_write_bytes"]
        if dram_bytes:
            values["flop_per_dram_byte"] = round(2 * fma / dram_bytes, 3)
    if "inst_executed_shared_loads" in values:
        # The counter counts warp instructions; each one serves up to 32 threads.
        values["shared_loads_per_fma"] = round(
            32 * values["inst_executed_shared_loads"] / fma, 3)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--kernels", nargs="+", default=list(KERNEL_MAX_DIM),
                        choices=list(KERNEL_MAX_DIM))
    args = parser.parse_args(argv)
    if min(args.sizes) <= 0:
        parser.error("sizes must be positive")
    if not MATMUL_EXE.exists():
        print(
            f"ERROR: {MATMUL_EXE} not found; run scripts\\build.bat first", file=sys.stderr)
        return 2

    rows, errors = [], 0
    for n in args.sizes:
        print(f"\n== {n}x{n}x{n} ==", flush=True)
        data_dir, _, _ = ensure_inputs(n, n, n, seed=0)
        for kernel in args.kernels:
            if n > KERNEL_MAX_DIM[kernel]:
                print(
                    f"  {kernel:<18} skipped (size above {KERNEL_MAX_DIM[kernel]})")
                continue
            try:
                values = profile(data_dir, kernel, LOG_DIR /
                                 f"{kernel}_{n}.txt")
            except OSError as e:  # no permission or nvprof not found: no run can work
                print(f"ERROR: {e}", file=sys.stderr)
                return 2
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                print(f"  {kernel:<18} ERROR: {e}", file=sys.stderr)
                errors += 1
                continue
            add_derived(values, n)
            rows.append({"kernel": kernel, "n": n, **values})
            print(f"  {kernel:<18} L2 hit {values.get('l2_tex_read_hit_rate', '-'):>6} %"
                  f"  DRAM read {values.get('dram_read_bytes', 0) / 1e6:>8.1f} MB"
                  f"  DRAM {values.get('dram_utilization', '-'):>2}/10"
                  f"  LD/ST {values.get('ldst_fu_utilization', '-'):>2}/10"
                  f"  FP32 {values.get('single_precision_fu_utilization', '-'):>2}/10",
                  flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "profile.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["kernel", "n", *DERIVED, *METRICS, *EVENTS])
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"\nWrote {csv_path} ({len(rows)} runs, {errors} errors); raw logs in {LOG_DIR}")
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
