"""Measure the landmark error of elastix registrations on image pairs with known landmarks.

The manifest is a JSON list with one entry per pair:

    {
      "name": "lung-lesion",
      "target": "he.jpg", "target_pixel_size": 3.48, "target_preprocessing": "brightfield",
      "source": "prospc.jpg", "source_pixel_size": 3.48, "source_preprocessing": "brightfield",
      "landmarks": "lung-lesion.csv",
      "registration": ["rigid", "affine"]
    }

Paths are relative to the manifest. The landmarks CSV is the one written by `save_landmarks`: XY pixel positions
in the target (reference) and source (moving) image. They are never given to the registration. Pre-processing is the
name of a `Preprocessing` preset and defaults to "basic", the registration defaults to rigid then affine.

Every pair is registered with each configuration (see `CONFIGS`). With `--perturb` the source image is also
rotated, mirrored and shifted by known amounts before it is registered, which measures how far from the correct
overlap a registration can start. Perturbed images are read into memory, so use that option with images of modest
size. The error is the distance between the registered target landmarks and the source landmarks, in the physical
units of the pixel sizes. For comparison, `least_squares_affine_median` reports the median error of an affine
transform fitted to the evaluation landmarks by least squares.

Each run also records the quality measures of the registration (`qc_*` columns, see
`image2image_reg.elastix.quality`), and the summary compares their pass / warn / fail status with the landmark
success, which shows whether the thresholds of the quality check separate good from failed registrations.

    uv run python benchmarks/elastix_landmarks.py manifest.json output --perturb --repeats 3
"""

# ruff: noqa: INP001

from __future__ import annotations

import argparse
import json
import typing as ty
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import tifffile
from skimage.transform import estimate_transform

from image2image_reg.models import Preprocessing
from image2image_reg.workflows import ElastixReg
from image2image_reg.workflows.fiducial import load_landmarks

# keyword arguments of `ElastixReg.register` for each configuration; only "retry" registers failed pairs a second time
CONFIGS: dict[str, dict[str, ty.Any]] = {
    "baseline": {"retry": False},
    "retry": {"retry": True},
    "start": {"retry": False, "auto_initialize": True},
    "mask": {"retry": False, "auto_mask": True},
    "schedule": {"retry": False, "linear_pixel_size": 2.0, "nonlinear_pixel_size": 8.0},
    "all": {
        "retry": False,
        "auto_initialize": True,
        "auto_mask": True,
        "linear_pixel_size": 2.0,
        "nonlinear_pixel_size": 8.0,
    },
}

# name: (counter-clockwise rotation in degrees, mirrored, shift as a fraction of the image size)
PERTURBATIONS: dict[str, tuple[float, bool, float]] = {
    "rot15": (15, False, 0),
    "rot45": (45, False, 0),
    "rot90": (90, False, 0),
    "rot180": (180, False, 0),
    "flip": (0, True, 0),
    "flip-rot120": (120, True, 0),
    "shift": (0, False, 0.4),
    "shift-rot30": (30, False, 0.4),
}


def perturb(
    image: np.ndarray, points: np.ndarray, angle: float, flip: bool, shift: float
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror, rotate and shift an image on a canvas that holds all of it, and move its points along.

    Parameters
    ----------
    image : np.ndarray
        Image, (height, width) or (height, width, channels).
    points : np.ndarray
        XY pixel positions in the image, shape (n, 2).
    angle : float
        Counter-clockwise rotation about the image centre, in degrees.
    flip : bool
        Mirror the image left to right before it is rotated.
    shift : float
        Empty margin added to the left and to the top, as a fraction of the image width and height.

    Returns
    -------
    tuple of np.ndarray
        The new image, filled with the colour of the image border, and the points in it.
    """
    height, width = image.shape[:2]
    centre = np.array([(width - 1) / 2, (height - 1) / 2])
    matrix = np.eye(3)
    matrix[:2] = cv2.getRotationMatrix2D(tuple(centre), angle, 1.0)
    if flip:
        matrix = matrix @ np.array([[-1, 0, width - 1], [0, 1, 0], [0, 0, 1]], dtype=float)
    corners = np.array([[0, 0, 1], [width - 1, 0, 1], [0, height - 1, 1], [width - 1, height - 1, 1]], dtype=float)
    moved = (matrix @ corners.T).T[:, :2]
    offset = np.array([shift * width, shift * height]) - moved.min(axis=0)
    matrix[:2, 2] += offset
    size = np.ceil(moved.max(axis=0) + offset).astype(int) + 1
    border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    fill = np.median(border.reshape(len(border), -1), axis=0)
    new_image = cv2.warpAffine(
        image, matrix[:2], (int(size[0]), int(size[1])), flags=cv2.INTER_LINEAR, borderValue=fill.tolist()
    )
    new_points = (matrix @ np.column_stack([points, np.ones(len(points))]).T).T[:, :2]
    return new_image, new_points


def register(
    pair: dict[str, ty.Any], source: Path, output: Path, config: dict[str, ty.Any]
) -> tuple[ty.Any, dict[str, ty.Any] | None]:
    """Register the source image of a pair.

    Returns the transform from target to source physical positions and the quality of the registration.
    """
    obj = ElastixReg(name="benchmark", output_dir=output, cache=False)
    for which, path in (("target", pair["target"]), ("source", source)):
        preprocessing = getattr(Preprocessing, pair.get(f"{which}_preprocessing", "basic"))()
        obj.add_modality(which, path, pixel_size=pair[f"{which}_pixel_size"], preprocessing=preprocessing)
    obj.add_registration_path("source", "target", pair.get("registration", ["rigid", "affine"]))
    obj.register(**config)
    transform = obj.transformations["source"]["full-transform-seq"].final_transform
    return transform, obj.registration_nodes[0].get("quality")


def quality_columns(quality: dict[str, ty.Any] | None) -> dict[str, ty.Any]:
    """Return the quality of a registration as `qc_*` columns."""
    if quality is None:
        return {"qc_status": None}
    return {f"qc_{key}": "; ".join(value) if key == "reasons" else value for key, value in quality.items()}


def measure(transform: ty.Any, target: np.ndarray, source: np.ndarray) -> dict[str, float]:
    """Return the landmark errors of a transform, for landmarks in physical units."""
    start = np.linalg.norm(target - source, axis=1)
    errors = np.linalg.norm(np.array([transform.TransformPoint(p) for p in target.tolist()]) - source, axis=1)
    median, p90 = np.percentile(errors, [50, 90])
    return {
        "median": float(median),
        "p90": float(p90),
        "max": float(errors.max()),
        # fraction of landmarks that are closer to their pair than before the registration
        "robustness": float((errors < start).mean()),
    }


def main() -> None:
    """Register every pair with every configuration and report the landmark errors."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--perturb", action="store_true", help="also register perturbed copies of the source")
    parser.add_argument("--repeats", type=int, default=1, help="registrations per case, as elastix samples randomly")
    parser.add_argument("--success", type=float, default=100.0, help="largest median error of a successful run")
    args = parser.parse_args()

    rows = []
    for pair in json.loads(args.manifest.read_text()):
        for key in ("target", "source", "landmarks"):
            pair[key] = args.manifest.parent / pair[key]
        target_px, source_px = load_landmarks(pair["landmarks"])
        target = target_px * pair["target_pixel_size"]
        source = source_px * pair["source_pixel_size"]
        fit = estimate_transform("affine", target, source)
        least_squares_affine_median = float(np.median(np.linalg.norm(fit(target) - source, axis=1)))

        cases = {"original": (pair["source"], source_px)}
        if args.perturb:
            image = cv2.imread(str(pair["source"]), cv2.IMREAD_UNCHANGED)
            image = image[..., ::-1] if image.ndim == 3 else image  # OpenCV reads BGR
            for name, perturbation in PERTURBATIONS.items():
                path = args.output / "images" / f"{pair['name']}-{name}.tiff"
                path.parent.mkdir(parents=True, exist_ok=True)
                new_image, new_points = perturb(image, source_px, *perturbation)
                tifffile.imwrite(path, new_image, photometric="rgb" if new_image.ndim == 3 else "minisblack")
                cases[name] = (path, new_points)

        for case, (path, points) in cases.items():
            source = points * pair["source_pixel_size"]
            for config in args.configs:
                for repeat in range(args.repeats):
                    row = {
                        "pair": pair["name"],
                        "case": case,
                        "config": config,
                        "repeat": repeat,
                        "least_squares_affine_median": least_squares_affine_median,
                    }
                    started = perf_counter()
                    try:
                        project = args.output / "projects" / f"{pair['name']}-{case}-{config}-{repeat}"
                        transform, quality = register(pair, path, project, CONFIGS[config])
                        row.update(measure(transform, target, source))
                        row.update(quality_columns(quality))
                    except Exception as error:  # noqa: BLE001
                        row["error"] = f"{type(error).__name__}: {str(error).splitlines()[-1][:200]}"
                    row["seconds"] = perf_counter() - started
                    row["success"] = row.get("median", np.inf) <= args.success
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    (args.output / "results.json").write_text(json.dumps(rows, indent=1))

    print(
        f"\n{'config':10s} {'runs':>5s} {'success':>8s} {'median of medians':>18s} {'median of p90':>14s} {'s/run':>6s}"
    )
    for config in args.configs:
        selected = [row for row in rows if row["config"] == config]
        good = [row for row in selected if row["success"]]
        medians, p90s = ([row[key] for row in good] or [np.nan] for key in ("median", "p90"))
        print(
            f"{config:10s} {len(selected):5d} {len(good) / len(selected):8.0%} {np.median(medians):18.1f}"
            f" {np.median(p90s):14.1f} {np.mean([row['seconds'] for row in selected]):6.1f}"
        )

    print(f"\n{'quality':8s} {'success':>8s} {'failure':>8s}")
    for status in ("pass", "warn", "fail", None):
        selected = [row for row in rows if row.get("qc_status") == status]
        n_good = sum(row["success"] for row in selected)
        print(f"{status or 'n/a':8s} {n_good:8d} {len(selected) - n_good:8d}")


if __name__ == "__main__":
    main()
