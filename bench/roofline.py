"""Draws the roofline of this machine from the two ceilings the bench measures.

Run from the repository root: python3 bench/roofline.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Copied by hand from `tiny_llm_bench fma` (fma_chain_16: 1 core, scalar).
MEASURED_PEAK_GFLOP_PER_SECOND: float = 32.65

# Copied by hand from `tiny_llm_bench fma` (fma_chain_neon_16: 1 core, NEON): the mean of three
# runs, 109.24, 108.28 and 108.74 GFLOP/s (8 Dec 2026).
MEASURED_NEON_PEAK_GFLOP_PER_SECOND: float = 108.75

# Copied by hand from `tiny_llm_bench triad` (1 thread): the mean of three runs, 63.6, 80.3
# and 78.0 GB/s.
MEASURED_BANDWIDTH_GB_PER_SECOND: float = 74.0

# Operation name -> arithmetic intensity, in FLOP per byte.
OPERATIONS: dict[str, float] = {
    "matvec 2048 x 2048": 0.5,
    "matmul N = 1024": 171.0,
}

# Name -> (arithmetic intensity in FLOP/byte, measured GFLOP/s), copied by hand from
# `tiny_llm_bench matmul` and `tiny_llm_bench matvec` (8 Dec 2026, 1 core).
MEASURED_POINTS: dict[str, tuple[float, float]] = {
    "naive N = 1024": (170.7, 2.60),
    "ikj N = 1024": (170.7, 32.67),
    "engine matvec 2048 x 2048": (0.5, 4.38),
    # `tiny_llm_bench neon`, the mean of three runs (8 Dec 2026, 1 core).
    "dot_neon_1 matvec": (0.5, 11.65),
    "matmul_neon matvec": (0.5, 37.43),
}

# Next to this script, whatever the directory it is run from.
OUTPUT_PATH: Path = Path(__file__).parent / "roofline.png"


def attainable_gflop_per_second(
    intensity: np.ndarray, peak_gflop_per_second: float, bandwidth_gb_per_second: float
) -> np.ndarray:
    """Returns min(peak, intensity * bandwidth) for every intensity."""
    # Element by element over the whole array, no Python loop.
    return np.minimum(peak_gflop_per_second, intensity * bandwidth_gb_per_second)


def plot_roofline(
    peak_gflop_per_second: float,
    neon_peak_gflop_per_second: float,
    bandwidth_gb_per_second: float,
    operations: dict[str, float],
    measured_points: dict[str, tuple[float, float]],
    output_path: Path,
) -> None:
    """Draws the scalar and NEON rooflines on log-log axes, their ridge points, each operation and
    each measured point, and saves it. Operations and measured points are compared with the NEON
    ceiling, the real one of the core."""
    # From 0.01 to 1000 FLOP/byte, evenly spaced on the log axis.
    intensities = np.logspace(-2, 3, 200)
    gflop_per_second = attainable_gflop_per_second(
        intensities, peak_gflop_per_second, bandwidth_gb_per_second
    )
    neon_gflop_per_second = attainable_gflop_per_second(
        intensities, neon_peak_gflop_per_second, bandwidth_gb_per_second
    )
    # Where intensity * bandwidth reaches the peak: left of it, memory bound.
    ridge_intensity = peak_gflop_per_second / bandwidth_gb_per_second
    neon_ridge_intensity = neon_peak_gflop_per_second / bandwidth_gb_per_second

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(
        intensities,
        gflop_per_second,
        label=f"min({peak_gflop_per_second:.1f} GFLOP/s, I x {bandwidth_gb_per_second:.0f} GB/s)",
    )
    ax.axvline(
        ridge_intensity,
        linestyle="--",
        color="gray",
        label=f"ridge point, I = {ridge_intensity:.2f} FLOP/byte",
    )
    ax.loglog(
        intensities,
        neon_gflop_per_second,
        label=f"NEON: min({neon_peak_gflop_per_second:.1f} GFLOP/s, I x {bandwidth_gb_per_second:.0f} GB/s)",
    )
    ax.axvline(
        neon_ridge_intensity,
        linestyle=":",
        color="gray",
        label=f"NEON ridge point, I = {neon_ridge_intensity:.2f} FLOP/byte",
    )

    for name, intensity in operations.items():
        attainable = min(neon_peak_gflop_per_second, intensity * bandwidth_gb_per_second)
        ax.scatter([intensity], [attainable], zorder=3)
        ax.annotate(
            f"{name}\n{attainable:.1f} GFLOP/s",
            (intensity, attainable),
            textcoords="offset points",
            xytext=(0, 12),
            ha="center",
        )

    # Measured versions sit below the ceiling: the gap is what is left to win.
    for name, (intensity, measured) in measured_points.items():
        attainable = min(neon_peak_gflop_per_second, intensity * bandwidth_gb_per_second)
        percent_of_ceiling = 100.0 * measured / attainable
        ax.scatter([intensity], [measured], marker="x", zorder=3)
        ax.annotate(
            f"{name}\n{measured:.1f} GFLOP/s ({percent_of_ceiling:.0f} %)",
            (intensity, measured),
            textcoords="offset points",
            xytext=(0, -28),
            ha="center",
        )

    ax.set_xlabel("arithmetic intensity (FLOP/byte)")
    ax.set_ylabel("attainable GFLOP/s")
    ax.set_title("Roofline: 1 core, scalar and NEON FMA (Apple M4)")
    ax.grid(True, which="both", alpha=0.3)
    # Room above the ceiling, so the labels do not touch the frame.
    ax.set_ylim(0.5, 4 * neon_peak_gflop_per_second)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Draws the roofline with the measured ceilings."""
    plot_roofline(
        MEASURED_PEAK_GFLOP_PER_SECOND,
        MEASURED_NEON_PEAK_GFLOP_PER_SECOND,
        MEASURED_BANDWIDTH_GB_PER_SECOND,
        OPERATIONS,
        MEASURED_POINTS,
        OUTPUT_PATH,
    )
    print(f"roofline written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
