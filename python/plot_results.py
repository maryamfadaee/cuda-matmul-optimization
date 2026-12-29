"""Plot results/benchmark.csv: throughput and time versus matrix size.

Only square shapes (M = K = N) are plotted, and only runs that passed validation.
Writes results/throughput.png and results/time.png.

Usage (from the project root):
    python python/plot_results.py
"""

from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files, no window

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

CPU_IMPL = "numpy_cpu"

# Colour follows the implementation, never its position in a particular plot:
# append each new kernel to IMPL_ORDER so it takes the next colour and the
# existing ones keep theirs.
IMPL_ORDER = ["naive", "naive_uncoalesced", CPU_IMPL, "tiled_16", "tiled_32",
              "reg_2x2", "reg_4x4"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
LABELS = {
    "naive": "naive (GPU)",
    "naive_uncoalesced": "naive, uncoalesced (GPU)",
    CPU_IMPL: "NumPy float32 (CPU)",
    "tiled_16": "tiled 16x16 (GPU)",
    "tiled_32": "tiled 32x32 (GPU)",
    "reg_2x2": "tiled 32x32 + registers 2x2 (GPU)",
    "reg_4x4": "tiled 64x64 + registers 4x4 (GPU)",
}

# The time plot shows the baseline, the best kernel and the CPU; more lines
# would be unreadable. All kernels are in the throughput plot and the CSV.
TIME_IMPLS = ["naive", "reg_4x4", CPU_IMPL]

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def load_series(csv_path):
    """Return {impl: sorted list of (N, row)} for validated square shapes."""
    series = defaultdict(list)
    skipped = 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m, k, n = int(row["m"]), int(row["k"]), int(row["n"])
            if not (m == k == n):
                continue
            if row["passed"] != "True":
                skipped += 1
                continue
            series[row["impl"]].append((n, row))
    if skipped:
        print(
            f"warning: {skipped} failed run(s) left out of the plots", file=sys.stderr)
    return {impl: sorted(points, key=lambda p: p[0]) for impl, points in series.items()}


def ordered_impls(series):
    known = [i for i in IMPL_ORDER if i in series]
    return known + sorted(i for i in series if i not in IMPL_ORDER)


def color_of(impl, series):
    """Fixed slot for known implementations; unknown ones take the slots after them."""
    order = IMPL_ORDER + sorted(i for i in series if i not in IMPL_ORDER)
    return COLORS[order.index(impl) % len(COLORS)]


def footnote(meta_path):
    """One line describing the hardware, from benchmark_meta.json if present."""
    if not meta_path.exists():
        return ""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    parts = [f"GPU: {meta['gpu']}" if meta.get("gpu") else None,
             f"CPU: {meta['cpu']}" if meta.get("cpu") else None,
             f"NumPy {meta['numpy']}" if meta.get("numpy") else None]
    return " · ".join(p for p in parts if p)


def style_axes(ax, sizes):
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(True, which="major", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=10)
    ax.set_xlabel("Matrix size N (A, B, C are N×N)", color=TEXT_2, fontsize=11)


def finish(fig, ax, title, note, out_path, legend_handles=None):
    ax.set_title(title, loc="left", fontsize=15,
                 color=TEXT, weight="bold", pad=14)
    ax.legend(handles=legend_handles, frameon=False,
              fontsize=10, labelcolor=TEXT)
    if note:
        fig.text(0.01, 0.005, note, fontsize=9,
                 color=TEXT_2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_path, dpi=120, facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_throughput(series, note, out_path):
    fig, ax = plt.subplots(figsize=(10, 6))
    sizes = sorted({n for points in series.values() for n, _ in points})
    for impl in ordered_impls(series):
        xs = [n for n, _ in series[impl]]
        ys = [float(row["gflops"]) for _, row in series[impl]]
        ax.plot(xs, ys, color=color_of(impl, series), linewidth=2, marker="o", markersize=8,
                label=LABELS.get(impl, impl))
    style_axes(ax, sizes)
    ax.set_ylabel("GFLOP/s, median time (log scale, higher is better)",
                  color=TEXT_2, fontsize=11)
    finish(fig, ax, "Matrix multiplication throughput", note, out_path)


def plot_time(series, note, out_path):
    """GPU kernel-only and end-to-end time (pageable, pinned) against the CPU time."""
    series = {impl: points for impl,
              points in series.items() if impl in TIME_IMPLS}
    fig, ax = plt.subplots(figsize=(10, 6))
    sizes = sorted({n for points in series.values() for n, _ in points})
    handles = []
    for impl in ordered_impls(series):
        xs = [n for n, _ in series[impl]]
        color, label = color_of(impl, series), LABELS.get(impl, impl)
        kernel = [float(row["time_ms_median"]) for _, row in series[impl]]
        ax.plot(xs, kernel, color=color, linewidth=2, marker="o", markersize=8)
        handles.append(Line2D([], [], color=color,
                       linewidth=2, marker="o", label=label))
        if impl != CPU_IMPL:
            e2e = [float(row["e2e_ms_median"]) for _, row in series[impl]]
            ax.plot(xs, e2e, color=color, linewidth=2, linestyle="--")
            pinned = [float(row["e2e_pinned_ms_median"])
                      for _, row in series[impl]]
            ax.plot(xs, pinned, color=color, linewidth=2, linestyle=":")
    handles += [
        Line2D([], [], color=TEXT_2, linewidth=2, label="GPU: kernel only"),
        Line2D([], [], color=TEXT_2, linewidth=2, linestyle="--",
               label="GPU: end-to-end, pageable memory"),
        Line2D([], [], color=TEXT_2, linewidth=2, linestyle=":",
               label="GPU: end-to-end, pinned memory"),
    ]
    style_axes(ax, sizes)
    ax.set_ylabel("Time, ms, median (log scale, lower is better)",
                  color=TEXT_2, fontsize=11)
    finish(fig, ax, "Time per multiplication: GPU vs CPU",
           note, out_path, handles)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    csv_path = args.results_dir / "benchmark.csv"
    if not csv_path.exists():
        print(
            f"ERROR: {csv_path} not found; run python/benchmark.py first", file=sys.stderr)
        return 2
    series = load_series(csv_path)
    if not series:
        print("ERROR: no validated square-shape runs to plot", file=sys.stderr)
        return 2

    note = footnote(args.results_dir / "benchmark_meta.json")
    plot_throughput(series, note, args.results_dir / "throughput.png")
    plot_time(series, note, args.results_dir / "time.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
