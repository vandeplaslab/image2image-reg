"""Register multiple microscopy images to a common reference using natural landmarks."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING

import cv2
import numpy as np
import SimpleITK as sitk
import tifffile
from dask import config as dask_config
from image2image_io.config import CONFIG
from image2image_io.readers import get_simple_reader
from image2image_io.readers.tiff_reader import TiffImageReader
from image2image_io.readers.utilities import tifffile_to_dask
from loguru import logger

from image2image_reg.elastix.tiles import resample_region
from image2image_reg.fiducial import (
    Detector,
    LinearModel,
    Matcher,
    NonlinearModel,
    Preprocessing,
    Selection,
    _as_affine,
    _detect,
    _Features,
    _fit_spline,
    _get_plane,
    _locally_consistent,
    _map_points,
    _match,
    _Plane,
    _predict,
    _ransac,
    _refine,
    _Settings,
    _ThinPlateSpline,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from dask.array import Array
    from image2image_io.readers import BaseReader
    from koyo.typing import PathLike
    from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class FiducialImage:
    """Image path with optional channel, preprocessing and physical XY pixel spacing in micrometers."""

    path: PathLike
    channel: str | int | None = None
    preprocessing: Preprocessing = "intensity"
    spacing: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        """Validate settings independently of opening the image."""
        if self.preprocessing not in ("intensity", "invert", "hematoxylin"):
            msg = f"Unknown fiducial preprocessing: {self.preprocessing}."
            raise ValueError(msg)
        if self.spacing is not None and (
            len(self.spacing) != 2 or not np.isfinite(self.spacing).all() or min(self.spacing) <= 0
        ):
            msg = "Pixel spacing must contain two positive finite numbers in XY order."
            raise ValueError(msg)


@dataclass(frozen=True)
class _Grid:
    size: tuple[int, int]
    spacing: tuple[float, float]

    def __post_init__(self) -> None:
        if (
            len(self.size) != 2
            or any(not isinstance(value, int) or value <= 0 for value in self.size)
            or len(self.spacing) != 2
            or not np.isfinite(self.spacing).all()
            or min(self.spacing) <= 0
        ):
            msg = "A fiducial grid requires positive XY dimensions and finite positive pixel spacing."
            raise ValueError(msg)

    @classmethod
    def from_reader(cls, reader: BaseReader, spacing: tuple[float, float] | None) -> _Grid:
        x, y = reader.image_shape[::-1]
        if spacing is None:
            spacing = reader.resolution, reader.resolution
        return cls((int(x), int(y)), (float(spacing[0]), float(spacing[1])))


@dataclass(frozen=True)
class FiducialTransform:
    """Reference-to-moving sample map with native XY grids and an optional nonlinear correction."""

    model: LinearModel
    reference: _Grid
    moving: _Grid
    affine: NDArray[np.float64]
    spline: sitk.BSplineTransform | None = None
    tps: _ThinPlateSpline | None = None

    def as_sitk(self) -> sitk.Transform:
        """Return the affine or B-spline as a SimpleITK transform. TPS uses tile resampling via export."""
        if self.tps is not None:
            msg = "Thin-plate splines have no direct SimpleITK equivalent. Use map_reference_points or export."
            raise ValueError(msg)
        affine = _as_affine(self.affine)
        if self.spline is None:
            return affine
        return sitk.CompositeTransform([affine, self.spline])

    def map_reference_points(self, points: ArrayLike) -> NDArray[np.float64]:
        """Map an array of reference XY pixel coordinates to moving XY pixel coordinates."""
        pixels = np.asarray(points, dtype=np.float64)
        if pixels.ndim != 2 or pixels.shape[1] != 2 or not np.isfinite(pixels).all():
            msg = "Expected a finite (N, 2) array of reference XY points."
            raise ValueError(msg)
        return self._map_physical(pixels * self.reference.spacing) / self.moving.spacing

    def _map_physical(self, physical: NDArray) -> NDArray:
        if self.spline is not None:
            physical = _map_points(self.spline, physical)
        elif self.tps is not None:
            physical = self.tps.map_points(physical)
        return _predict(self.affine, physical)

    def save(self, path: PathLike) -> Path:
        """Save the fitted transform and both native grids as a versioned JSON file."""
        path = Path(path)
        spline = None
        if self.spline is not None:
            spline = {"fixed_parameters": self.spline.GetFixedParameters(), "parameters": self.spline.GetParameters()}
        data = {
            "version": 1,
            "direction": "reference_to_moving",
            "units": "micrometer",
            "model": self.model,
            "reference": asdict(self.reference),
            "moving": asdict(self.moving),
            "affine": self.affine.tolist(),
            "spline": spline,
        }
        if self.tps is not None:
            data["version"] = 2
            data["tps"] = {
                "reference": self.tps.reference.tolist(),
                "displacement": self.tps.displacement.tolist(),
                "scale": self.tps.scale,
                "smoothing": self.tps.smoothing,
            }
        _write_json(path, data)
        return path

    @classmethod
    def load(cls, path: PathLike) -> FiducialTransform:
        """Load a transform written by :meth:`save`."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or data.get("version") not in (1, 2)
            or data.get("direction") != "reference_to_moving"
            or data.get("units") != "micrometer"
            or data.get("model") not in ("affine", "similarity")
        ):
            msg = "Unsupported fiducial transform version, direction, units or linear model."
            raise ValueError(msg)
        affine = np.asarray(data.get("affine"), dtype=np.float64)
        if affine.shape != (2, 3) or not np.isfinite(affine).all() or np.linalg.det(affine[:, :2]) == 0:
            msg = "Expected a finite nonsingular 2 x 3 fiducial affine matrix."
            raise ValueError(msg)
        try:
            reference, moving = (
                _Grid(tuple(data[key]["size"]), tuple(data[key]["spacing"])) for key in ("reference", "moving")
            )
            spline = None
            tps = None
            if data["spline"] is not None:
                spline = sitk.BSplineTransform(2, 3)
                spline.SetFixedParameters(data["spline"]["fixed_parameters"])
                spline.SetParameters(data["spline"]["parameters"])
            elif data["version"] == 2:
                params = data["tps"]
                tps = _ThinPlateSpline(
                    np.asarray(params["reference"], dtype=np.float64),
                    np.asarray(params["displacement"], dtype=np.float64),
                    float(params["scale"]),
                    float(params["smoothing"]),
                )
        except (KeyError, TypeError) as error:
            msg = "Invalid grid or spline data in the fiducial transform."
            raise ValueError(msg) from error
        return cls(data["model"], reference, moving, affine, spline, tps)

    def export(self, moving: PathLike, output: PathLike, *, tile_size: int = 512, overwrite: bool = False) -> Path:
        """Apply this transform to the moving image and write a tiled full-resolution OME-TIFF."""
        output = Path(output)
        if tile_size < 16 or tile_size % 16:
            msg = "TIFF tile size must be a positive multiple of 16."
            raise ValueError(msg)
        if output.resolve() == Path(moving).resolve():
            msg = "Registered output must differ from the input image."
            raise ValueError(msg)
        if output.exists() and not overwrite:
            raise FileExistsError(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        reader = _open_reader(moving)
        try:
            if tuple(reader.image_shape[::-1]) != self.moving.size:
                msg = "Moving image dimensions do not match the saved transform."
                raise ValueError(msg)
            with TemporaryDirectory(dir=output.parent) as tmp:
                temporary = Path(tmp) / "registered.ome.tiff"
                _write_registered_tiff(reader, self, temporary, tile_size)
                if overwrite:
                    temporary.replace(output)
                else:
                    output.hardlink_to(temporary)
        finally:
            reader.close()
        return output


@dataclass(frozen=True)
class FiducialResult:
    """Files, timing and outcome of one moving image in a registration batch."""

    moving: Path
    transform: Path | None
    landmarks: Path | None
    registered_image: Path | None
    registration_seconds: float
    export_seconds: float | None = None
    nonlinear_skip_reason: str | None = None
    error: str | None = None


def register_fiducial(
    reference: FiducialImage | PathLike,
    moving: Sequence[FiducialImage | PathLike],
    output_dir: PathLike,
    *,
    detector: Detector = "sift",
    matcher: Matcher = "ratio",
    selection: Selection = "neighborhood",
    model: LinearModel = "affine",
    nonlinear: bool = False,
    nonlinear_model: NonlinearModel | None = None,
    max_side: int = 2048,
    max_features: int = 5000,
    refine_tiles: int = 6,
    ratio: float = 0.8,
    ransac_threshold: float = 4.0,
    min_inliers: int = 10,
    export: bool = False,
    tile_size: int = 512,
    overwrite: bool = False,
) -> list[FiducialResult]:
    """Register each moving image directly to the reference, with shared reference features.

    The RANSAC threshold is in moving preview pixels. With neighborhood selection, local
    displacement agreement also filters fine landmarks. ``nonlinear=True`` selects B-spline
    by default. Setting ``nonlinear_model`` selects and enables that fit. ``refine_tiles`` caps windows per
    axis. Outputs include per-image transforms and matches and a batch report. Failed moving
    images have an error in the result and do not interrupt the remaining registrations.
    """
    if not moving:
        msg = "Specify a reference image and at least one moving image."
        raise ValueError(msg)
    if detector not in ("sift", "orb") or matcher not in ("ratio", "mutual"):
        msg = "Unknown fiducial detector or matcher."
        raise ValueError(msg)
    if model not in ("affine", "similarity") or selection not in ("ransac", "neighborhood"):
        msg = "Unknown fiducial linear model or point selection."
        raise ValueError(msg)
    if nonlinear_model not in (None, "bspline", "tps"):
        msg = "Unknown fiducial nonlinear model."
        raise ValueError(msg)
    if nonlinear and nonlinear_model is None:
        nonlinear_model = "bspline"
    if (
        max_side < 64
        or min_inliers < 3
        or max_features < min_inliers
        or refine_tiles < 1
        or not 0 < ratio < 1
        or not 0 < ransac_threshold < np.inf
    ):
        msg = "Invalid fiducial image size, feature count, match ratio, or RANSAC threshold."
        raise ValueError(msg)
    if export and (tile_size < 16 or tile_size % 16):
        msg = "TIFF tile size must be a positive multiple of 16."
        raise ValueError(msg)
    settings = _Settings(
        detector, matcher, selection, model, ratio, ransac_threshold, min_inliers, max_features, refine_tiles
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reference = reference if isinstance(reference, FiducialImage) else FiducialImage(reference)
    images = [image if isinstance(image, FiducialImage) else FiducialImage(image) for image in moving]
    results = []
    reference_started = perf_counter()
    reference_reader = _open_reader(reference.path)
    try:
        ref_grid = _Grid.from_reader(reference_reader, reference.spacing)
        ref_plane = _get_plane(reference_reader, ref_grid.spacing, reference.channel, reference.preprocessing, max_side)
        ref_features = _detect(ref_plane, detector, max_features, np.zeros(2, dtype=int), ref_plane.size)
        if len(ref_features.points) < min_inliers:
            msg = f"Reference image has only {len(ref_features.points)} usable keypoints."
            raise ValueError(msg)
        ref_fine = _get_plane(
            reference_reader, ref_grid.spacing, reference.channel, reference.preprocessing, max_side * 4
        )
        reference_seconds = perf_counter() - reference_started
        for index, image in enumerate(images, 1):
            path = Path(image.path)
            prefix = f"{index:03d}-{path.stem}"
            transform_path = output_dir / f"{prefix}.transform.json"
            landmark_path = output_dir / f"{prefix}.landmarks.csv"
            export_path = output_dir / f"{prefix}.registered.ome.tiff"
            started = perf_counter()
            try:
                destinations = (
                    (transform_path, landmark_path, export_path) if export else (transform_path, landmark_path)
                )
                _check_destinations(destinations, (Path(reference.path).resolve(), path.resolve()), overwrite)
                transform, landmarks, reason = _register_pair(
                    image, ref_grid, ref_features, ref_fine, settings, max_side, nonlinear_model
                )
                # Publish the transform last so it indicates a completed fit with available diagnostics.
                _write_landmarks(landmark_path, transform, landmarks)
                transform.save(transform_path)
            except (OSError, ValueError, RuntimeError, cv2.error, IndexError, KeyError) as error:
                logger.warning(f"Fiducial registration failed for {path.name}: {error}")
                results.append(FiducialResult(path, None, None, None, perf_counter() - started, error=str(error)))
                continue
            registration_seconds = perf_counter() - started
            export_seconds, export_error, registered_image = None, None, None
            if export:
                started = perf_counter()
                try:
                    registered_image = transform.export(path, export_path, tile_size=tile_size, overwrite=overwrite)
                except (OSError, ValueError, RuntimeError) as error:
                    export_error = f"Export failed: {error}"
                    logger.warning(f"{path.name}: {export_error}")
                export_seconds = perf_counter() - started
            results.append(
                FiducialResult(
                    path,
                    transform_path,
                    landmark_path,
                    registered_image,
                    registration_seconds,
                    export_seconds,
                    reason,
                    export_error,
                )
            )
    finally:
        reference_reader.close()
    _write_json(
        output_dir / "fiducial-report.json",
        {
            "reference": asdict(reference),
            "reference_seconds": reference_seconds,
            "moving_images": [asdict(image) for image in images],
            "settings": {
                **asdict(settings),
                "max_side": max_side,
                "nonlinear": nonlinear_model is not None,
                "nonlinear_model": nonlinear_model,
            },
            "results": [asdict(result) for result in results],
        },
    )
    return results


class _TiledTiffReader(TiffImageReader):
    def get_dask_pyr(self) -> list[Array]:
        """Keep native TIFF chunks so small windows read only the source tiles they touch."""
        return tifffile_to_dask(self.path, self.series_index)


def _open_reader(path: PathLike) -> BaseReader:
    if not Path(path).exists():
        raise FileNotFoundError(path)
    if Path(path).suffix.lower() in (".tif", ".tiff"):
        return _TiledTiffReader(path, init_pyramid=False, auto_pyramid=False)
    # get_simple_reader temporarily mutates CONFIG. Restore it even when opening fails.
    with CONFIG.temporary_overwrite(init_pyramid=False, auto_pyramid=False):
        return get_simple_reader(path, init_pyramid=False, auto_pyramid=False, quiet=CONFIG.quiet)


def _write_json(path: Path, data: dict) -> None:
    with TemporaryDirectory(dir=path.parent) as tmp:
        temporary = Path(tmp) / path.name
        temporary.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
        temporary.replace(path)


@dataclass(frozen=True)
class _Landmarks:
    stage: str
    reference: NDArray[np.float64]
    moving: NDArray[np.float64]
    linear_inliers: NDArray[np.bool_]
    spline_inliers: NDArray[np.bool_] | None = None


def _register_pair(
    image: FiducialImage,
    ref_grid: _Grid,
    ref_features: _Features,
    ref_fine: _Plane,
    settings: _Settings,
    max_side: int,
    nonlinear_model: NonlinearModel | None,
) -> tuple[FiducialTransform, tuple[_Landmarks, _Landmarks], str | None]:
    reader = _open_reader(image.path)
    try:
        mov_grid = _Grid.from_reader(reader, image.spacing)
        preview = _get_plane(reader, mov_grid.spacing, image.channel, image.preprocessing, max_side)
        features = _detect(preview, settings.detector, settings.max_features, np.zeros(2, dtype=int), preview.size)
        coarse_ref, coarse_mov = _match(ref_features, features, settings)
        threshold = settings.ransac_threshold * float(np.sqrt(np.prod(preview.scale)))
        matrix, coarse_inliers = _ransac(coarse_ref, coarse_mov, settings, threshold)
        fine = _get_plane(reader, mov_grid.spacing, image.channel, image.preprocessing, max_side * 4)
        fine_ref, fine_mov = _refine(ref_fine, fine, coarse_ref[coarse_inliers], matrix, settings, threshold)
        fine_pixel = float(np.sqrt(np.prod(fine.scale)))
    finally:
        reader.close()
    if settings.selection == "neighborhood":
        selected = _locally_consistent(fine_ref, fine_mov, matrix, max(3 * fine_pixel, threshold / 2))
    else:
        selected = np.ones(len(fine_ref), dtype=bool)
    fine_inliers = np.zeros(len(fine_ref), dtype=bool)
    try:
        matrix, accepted = _ransac(
            fine_ref[selected], fine_mov[selected], settings, settings.ransac_threshold * fine_pixel
        )
    except ValueError:
        pass  # Keep the valid coarse linear fit when fine landmarks are insufficient.
    else:
        fine_inliers[selected] = accepted
    spline, reason = None, None
    if nonlinear_model is not None:
        if settings.selection == "ransac":
            selected = fine_inliers
        extent = (np.asarray(ref_grid.size) - 1) * ref_grid.spacing
        try:
            spline, reason = _fit_spline(fine_ref[selected], fine_mov[selected], matrix, extent, nonlinear_model)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            reason = f"{nonlinear_model} fitting failed: {error}"
    if isinstance(spline, _ThinPlateSpline):
        transform = FiducialTransform(settings.model, ref_grid, mov_grid, matrix, tps=spline)
        controls = {tuple(point) for point in spline.reference}
        selected = np.array([tuple(point) in controls for point in fine_ref])
    else:
        transform = FiducialTransform(settings.model, ref_grid, mov_grid, matrix, spline)
    landmarks = (
        _Landmarks("coarse", coarse_ref, coarse_mov, coarse_inliers),
        _Landmarks("fine", fine_ref, fine_mov, fine_inliers, selected if spline is not None else None),
    )
    return transform, landmarks, reason


def _check_destinations(destinations: Sequence[Path], inputs: tuple[Path, Path], overwrite: bool) -> None:
    for path in destinations:
        if path.resolve() in inputs:
            msg = f"Output path would replace an input image: {path}."
            raise ValueError(msg)
        if path.exists() and not overwrite:
            raise FileExistsError(path)


def _write_landmarks(path: Path, transform: FiducialTransform, landmarks: Sequence[_Landmarks]) -> None:
    with TemporaryDirectory(dir=path.parent) as tmp:
        temporary = Path(tmp) / path.name
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "stage",
                    "reference_x",
                    "reference_y",
                    "moving_x",
                    "moving_y",
                    "linear_inlier",
                    "spline_inlier",
                    "error_moving_px",
                ]
            )
            for group in landmarks:
                reference = group.reference / transform.reference.spacing
                moving = group.moving / transform.moving.spacing
                errors = np.linalg.norm(transform.map_reference_points(reference) - moving, axis=1)
                spline = group.spline_inliers
                if spline is None:
                    spline = np.zeros(len(reference), dtype=bool)
                writer.writerows(
                    (group.stage, *fixed, *source, int(is_linear), int(is_spline), error)
                    for fixed, source, is_linear, is_spline, error in zip(
                        reference, moving, group.linear_inliers, spline, errors, strict=True
                    )
                )
        temporary.replace(path)


def _write_registered_tiff(reader: BaseReader, transform: FiducialTransform, output: Path, tile_size: int) -> None:
    x, y = transform.reference.size
    spacing = transform.reference.spacing
    itk_transform = transform.as_sitk() if transform.tps is None else None
    extrasamples = None
    if reader.is_rgb:
        samples = reader.get_channel(0, split_rgb=False).shape[-1]
        channel_groups, shape, axes = (range(samples),), (y, x, samples), "YXS"
        if isinstance(reader, TiffImageReader):
            extrasamples = reader.fh.series[reader.series_index].pages[0].extrasamples or None
        elif samples == 4:
            extrasamples = ("unassalpha",)
    else:
        channel_groups = tuple((channel,) for channel in range(reader.n_channels))
        shape, axes = ((len(channel_groups), y, x), "CYX") if len(channel_groups) > 1 else ((y, x), "YX")

    def tiles() -> Iterator[NDArray]:
        for channels in channel_groups:
            for top in range(0, y, tile_size):
                for left in range(0, x, tile_size):
                    region = (top, left, min(tile_size, y - top), min(tile_size, x - left))
                    tile_transform = (
                        itk_transform if itk_transform is not None else _displacement_tile(transform, region)
                    )
                    layers = [
                        resample_region(
                            reader,
                            tile_transform,
                            channel,
                            origin=(0.0, 0.0),
                            spacing=spacing,
                            region=region,
                            source_spacing=transform.moving.spacing,
                        )
                        for channel in channels
                    ]
                    yield np.stack(layers, axis=-1) if reader.is_rgb else layers[0]

    metadata = {
        "axes": axes,
        "PhysicalSizeX": spacing[0],
        "PhysicalSizeY": spacing[1],
        "PhysicalSizeXUnit": "µm",
        "PhysicalSizeYUnit": "µm",
    }
    if axes == "CYX":
        metadata["Channel"] = {"Name": reader.channel_names}
    with dask_config.set(scheduler="synchronous"):
        tifffile.imwrite(
            output,
            tiles(),
            shape=shape,
            dtype=reader.dtype,
            ome=True,
            bigtiff=True,
            tile=(tile_size, tile_size),
            photometric="rgb" if reader.is_rgb else "minisblack",
            extrasamples=extrasamples,
            compression="deflate",
            maxworkers=1,
            metadata=metadata,
        )


def _displacement_tile(transform: FiducialTransform, region: tuple[int, int, int, int]) -> sitk.Transform:
    """Evaluate a TPS once per output tile so all channels share the same displacement."""
    top, left, height, width = region
    sx, sy = transform.reference.spacing
    xx, yy = np.meshgrid(np.arange(left, left + width) * sx, np.arange(top, top + height) * sy)
    points = np.column_stack((xx.ravel(), yy.ravel()))
    displacement = transform._map_physical(points) - points
    field = sitk.GetImageFromArray(displacement.reshape(height, width, 2), isVector=True)
    field.SetOrigin((left * sx, top * sy))
    field.SetSpacing((sx, sy))
    return sitk.DisplacementFieldTransform(field)
