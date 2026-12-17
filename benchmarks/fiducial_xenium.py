"""Validate fiducial registration on the full public 10x Genomics H&E and DAPI pair.

Use the two full-size images in section 1 of the 10x Genomics Fiji analysis
guide or tiled pyramids that preserve their level-zero pixels. Run registration
and export as separate processes so each has a separate peak RSS measurement.
"""

# ruff: noqa: INP001

from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from image2image_reg.workflows.fiducial import FiducialImage, FiducialTransform, register_fiducial

# Visually marked structures in the two published images. Fiji's published affine
# was used only to locate the regions to annotate. These coordinates are never
# supplied to the registration workflow. Values are in native XY pixels.
_LANDMARKS = np.array(
    [
        (1193, 506, 986.5, 417.3),
        (2281, 3801, 1929.1, 3226.3),
        (4972, 5790, 4226.1, 4906.0),
        (7306, 4037, 6207.0, 3402.9),
        (6923, 4861, 5883.4, 4106.0),
        (8370, 3657, 7111.4, 3071.1),
        (730, 3175, 602.5, 2695.8),
        (5288, 648, 4475.6, 522.8),
        (1782, 2071, 1494.5, 1751.3),
        (7438, 2365, 6309.9, 1977.2),
    ]
)


def main() -> None:
    """Measure one stage and report held-out native-pixel landmark error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["register", "export"])
    parser.add_argument("dapi", type=Path)
    parser.add_argument("he", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    transform_path = args.output / f"001-{args.he.stem}.transform.json"
    started = perf_counter()
    report = {"stage": args.stage, "system": platform.platform(), "opencv_threads": cv2.getNumThreads()}
    if args.stage == "register":
        results = register_fiducial(
            FiducialImage(args.dapi, preprocessing="invert", spacing=(1.0, 1.0)),
            [FiducialImage(args.he, preprocessing="hematoxylin", spacing=(1.0, 1.0))],
            args.output,
            nonlinear=True,
            overwrite=True,
        )
        if results[0].error:
            raise SystemExit(results[0].error)
        report["nonlinear_skip_reason"] = results[0].nonlinear_skip_reason
    transform = FiducialTransform.load(transform_path)
    if args.stage == "export":
        transform.export(args.he, args.output / "registered.ome.tif", overwrite=True)
    report["seconds"] = perf_counter() - started
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["peak_rss_bytes"] = peak_rss if sys.platform == "darwin" else peak_rss * 1024
    report["reference_size_xy"] = transform.reference.size
    report["moving_size_xy"] = transform.moving.size
    mapped = transform.map_reference_points(_LANDMARKS[:, :2])
    errors = np.linalg.norm(mapped - _LANDMARKS[:, 2:], axis=1)
    report["median_error_moving_px"], report["p95_error_moving_px"] = np.percentile(errors, [50, 95]).tolist()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
