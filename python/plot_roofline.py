"""Roofline plot: every kernel against the measured limits of the GPU.

Combines three result files:
    results/peak.csv       measured DRAM bandwidth and FP32 peak (build/peak_test.exe)
    results/profile.csv    DRAM bytes per kernel                 (profile_kernels.py)
    results/benchmark.csv  kernel throughput                     (benchmark.py)
and writes results/roofline.png.

Usage (from the project root):
    python python/plot_roofline.py
"""

from plot_results import GRID, IMPL_ORDER, RESULTS_DIR, TEXT, TEXT_2, color_of
from matplotlib.ticker import FuncFormatter, NullLocator
import matplotlib.pyplot as plt
import csv
import sys

import matplotlib

matplotlib.use("Agg")  # render to files, no window


# At N = 256 everything fits in L2 and almost no DRAM traffic is left, so FLOP per
# DRAM byte is only meaningful at the larger profiled size.
N = 512

# GeForce 940MX data sheet values, see docs/environment.md.
SPEC_BANDWIDTH = 14.4  # GB/s
SPEC_PEAK = 953.9      # GFLOP/s, FP32

SHORT_LABELS = {
    "naive": "naive",
    "naive_uncoalesced": "naive, uncoalesced",
    "tiled_16": "tiled 16x16",
    "tiled_32": "tiled 32x32",
    "reg_2x2": "+ registers 2x2",
    "reg_4x4": "+ registers 4x4",
}
LABEL_BELOW = {"tiled_16"}  # its right side is taken by tiled_32


def read_rows(name):
    with open(RESULTS_DIR / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def roof(intensity, bandwidth, peak):
    """Highest possible GFLOP/s at this many FLOP per DRAM byte."""
    return min(peak, bandwidth * intensity)


def load_points():
    """Return [(kernel, FLOP per DRAM byte, GFLOP/s)] at size N, in IMPL_ORDER."""
    speed = {r["impl"]: float(r["gflops"]) for r in read_rows("benchmark.csv")
             if r["m"] == r["k"] == r["n"] == str(N) and r["passed"] == "True"}
    points = []
    for row in read_rows("profile.csv"):
        kernel = row["kernel"]
        if int(row["n"]) != N or kernel not in speed:
            continue
        if not row.get("dram_write_bytes"):
            raise ValueError("profile.csv has no dram_write_bytes; "
                             "run python/profile_kernels.py again")
        dram_bytes = float(row["dram_read_bytes"]) + \
            float(row["dram_write_bytes"])
        points.append((kernel, 2 * N ** 3 / dram_bytes, speed[kernel]))
    if not points:
        raise ValueError(
            f"no kernel has both a profile and a benchmark at N = {N}")
    return sorted(points, key=lambda p: IMPL_ORDER.index(p[0]))


def plot(points, bandwidth, peak, out_path):
    fig, ax = plt.subplots(figsize=(10, 6))
    x_min, x_max = 4, 256

    for bw, top, style, label in (
            (SPEC_BANDWIDTH, SPEC_PEAK, "--", "data sheet"),
            (bandwidth, peak, "-", "measured")):
        xs = [x_min, top / bw, x_max]
        ax.plot(xs, [roof(x, bw, top) for x in xs], color=TEXT_2 if style == "--" else TEXT,
                linewidth=1.2 if style == "--" else 2, linestyle=style,
                label=f"limit, {label}: {bw:.1f} GB/s, {top:.0f} GFLOP/s")

    for kernel, x, y in points:
        ax.plot(x, y, marker="o", markersize=10, color=color_of(kernel, {}),
                markeredgecolor="white", markeredgewidth=1.5, linestyle="none", zorder=3)
        below = kernel in LABEL_BELOW
        ax.annotate(f"{SHORT_LABELS.get(kernel, kernel)}: {y:.0f}", (x, y),
                    xytext=(0, -20) if below else (10, -4), textcoords="offset points",
                    ha="center" if below else "left", fontsize=10, color=TEXT)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(5, 1500)
    ax.set_xticks([4, 8, 16, 32, 64, 128, 256])
    ax.set_yticks([5, 10, 20, 50, 100, 200, 500, 1000])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_locator(NullLocator())
    ax.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=10)
    ax.set_xlabel("FLOP per byte read from or written to DRAM (log scale)",
                  color=TEXT_2, fontsize=11)
    ax.set_ylabel("GFLOP/s (log scale)", color=TEXT_2, fontsize=11)
    ax.set_title(f"Roofline: GeForce 940MX, FP32, N = {N}", loc="left", fontsize=15,
                 color=TEXT, weight="bold", pad=14)
    ax.legend(frameon=False, fontsize=10, labelcolor=TEXT, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, facecolor="white")
    plt.close(fig)


def main():
    try:
        peaks = {r["quantity"]: float(r["value"])
                 for r in read_rows("peak.csv")}
        points = load_points()
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    bandwidth, peak = peaks["read_gbps"], peaks["fma_gflops"]

    print(f"Measured limits: {bandwidth:.2f} GB/s, {peak:.1f} GFLOP/s, "
          f"ridge at {peak / bandwidth:.1f} FLOP/byte\n")
    print(f"{'kernel':<18} {'FLOP/byte':>9} {'GFLOP/s':>8} {'limit':>7} {'of limit':>9}")
    for kernel, x, y in points:
        limit = roof(x, bandwidth, peak)
        print(f"{kernel:<18} {x:>9.1f} {y:>8.1f} {limit:>7.1f} {y / limit:>8.0%}")

    out_path = RESULTS_DIR / "roofline.png"
    plot(points, bandwidth, peak, out_path)
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
