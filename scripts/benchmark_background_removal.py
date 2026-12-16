# ruff: noqa: INP001
"""Benchmark background removal during elastix pre-processing.

Each (mode, size) pair runs in its own subprocess so that peak memory is measured per run.

Usage:
    uv run python scripts/benchmark_background_removal.py --sizes 2048 16384 --modes none sharp tophat

Baseline before the rewrite (10-core M-series Mac, uniform random uint8 image, pixel size 1 um):
    size     none   tophat  blackhat  bilateral  sharp    smooth
    2048     0.00s  0.01s   0.01s     0.01s      0.45s    0.33s
    16384    0.02s  0.27s   0.54s     0.25s      27.4s    -
    47000    0.21s  3.02s   -         3.36s      385.4s   -
    peak RSS at 16384 (this script): none 0.91 GB, tophat 1.45 GB, sharp 2.01 GB
"""

from __future__ import annotations

import argparse
import resource
import subprocess
import sys
import time

MODES = ("none", "sharp", "smooth", "blackhat", "tophat", "bilateral")


def run_single(mode: str, size: int) -> None:
    """Run pre-processing once and print the timing and peak memory."""
    import numpy as np
    import SimpleITK as sitk

    from image2image_reg.models import Preprocessing
    from image2image_reg.utils.preprocessing import preprocess

    array = np.random.default_rng(0).integers(0, 255, size=(size, size), dtype=np.uint8)
    image = sitk.GetImageFromArray(array)
    del array
    preprocessing = Preprocessing(background_subtract=mode)
    start = time.perf_counter()
    preprocess(image, None, preprocessing, 1.0, False, [])
    elapsed = time.perf_counter() - start
    # ru_maxrss is reported in bytes on macOS and in kilobytes on Linux
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_gb = peak / 1e9 if sys.platform == "darwin" else peak / 1e6
    print(f"{mode:10s} {size:6d}  {elapsed:8.2f}s  peak RSS {peak_gb:6.2f} GB", flush=True)


def main() -> None:
    """Run the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[2048, 16384])
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--single", nargs=2, metavar=("MODE", "SIZE"), help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.single:
        run_single(args.single[0], int(args.single[1]))
        return
    for size in args.sizes:
        for mode in args.modes:
            subprocess.run([sys.executable, __file__, "--single", mode, str(size)], check=True)  # noqa: S603


if __name__ == "__main__":
    main()
