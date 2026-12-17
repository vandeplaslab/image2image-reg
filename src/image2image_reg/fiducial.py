"""Feature matching and landmark fitting for 2D fiducial registration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np
import SimpleITK as sitk
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from image2image_io.readers import BaseReader
    from numpy.typing import NDArray

Detector = Literal["sift", "orb"]
Matcher = Literal["ratio", "mutual"]
Selection = Literal["ransac", "neighborhood"]
LinearModel = Literal["similarity", "affine"]
NonlinearModel = Literal["bspline", "tps"]
Preprocessing = Literal["intensity", "invert", "hematoxylin"]


@dataclass(frozen=True)
class _Settings:
    detector: Detector
    matcher: Matcher
    selection: Selection
    model: LinearModel
    ratio: float
    ransac_threshold: float
    min_inliers: int
    max_features: int
    refine_tiles: int


@dataclass(frozen=True)
class _Plane:
    array: Any
    scale: NDArray[np.float64]
    offset: NDArray[np.float64]
    preprocessing: Preprocessing

    @property
    def size(self) -> NDArray[np.int64]:
        return np.asarray(self.array.shape[:2][::-1])

    def read(self, low: NDArray, high: NDArray) -> NDArray[np.uint8]:
        x0, y0 = low
        x1, y1 = high
        pixels = self.array[y0:y1, x0:x1]
        if hasattr(pixels, "compute"):
            pixels = pixels.compute(scheduler="synchronous")
        pixels = np.asarray(pixels)
        if self.preprocessing == "hematoxylin":
            from skimage.color import rgb2hed

            pixels = rgb2hed(pixels)[..., 0]
        elif pixels.ndim == 3:
            pixels = np.mean(pixels, axis=2, dtype=np.float32)
        sample = pixels[::4, ::4]
        sample = sample[np.isfinite(sample)]
        if not sample.size or (low_value := float(sample.min())) == (high_value := float(sample.max())):
            return np.zeros(pixels.shape, dtype=np.uint8)
        if pixels.dtype != np.uint8 or self.preprocessing == "hematoxylin":
            high_value = float(np.percentile(sample, 99.8))
            if high_value <= low_value:
                high_value = float(sample.max())
            pixels = np.nan_to_num(pixels, nan=low_value)
            pixels = np.rint((np.clip(pixels, low_value, high_value) - low_value) * (255 / (high_value - low_value)))
        image = pixels.astype(np.uint8, copy=False)
        if self.preprocessing == "invert":
            image = 255 - image
        return image


def _get_plane(
    reader: BaseReader,
    spacing: tuple[float, float],
    channel: str | int | None,
    preprocessing: Preprocessing,
    max_side: int,
) -> _Plane:
    # Use actual array dimensions per axis because pyramid levels can be rounded differently.
    full_size = np.asarray(reader.image_shape[::-1])
    level_sizes = [np.asarray(reader.get_image_shape_for_shape(level.shape)[::-1]) for level in reader.pyramid]
    level = next((i for i, size in enumerate(level_sizes) if max(size) <= max_side), len(level_sizes) - 1)
    level_scale = full_size / level_sizes[level]
    stride = max(1, int(np.ceil(max(level_sizes[level]) / max_side)))
    if channel is None and reader.is_rgb:
        array = reader.get_channel(0, pyramid=level, split_rgb=False)[::stride, ::stride, :3]
    else:
        if isinstance(channel, str):
            channel = reader.channel_names.index(channel)
        index = 0 if channel is None else channel
        if not 0 <= index < reader.n_channels:
            msg = f"Channel index {index} is out of range for {reader.name}."
            raise ValueError(msg)
        array = reader.get_channel(index, pyramid=level, split_rgb=True)[::stride, ::stride]
    if array.ndim != (3 if reader.is_rgb and channel is None else 2):
        msg = "Expected a 2D image plane or RGB image."
        raise ValueError(msg)
    if preprocessing == "hematoxylin" and (array.ndim != 3 or array.shape[2] != 3):
        msg = "Hematoxylin preprocessing requires RGB input without an explicit channel."
        raise ValueError(msg)
    return _Plane(array, level_scale * stride * spacing, (level_scale - 1) / 2 * spacing, preprocessing)


@dataclass(frozen=True)
class _Features:
    points: NDArray[np.float64]
    descriptors: NDArray | None


def _detect(plane: _Plane, detector: Detector, limit: int, low: NDArray, high: NDArray) -> _Features:
    if np.min(high - low) < 32:
        return _Features(np.empty((0, 2)), None)
    image = plane.read(low, high)
    algorithm = (
        cv2.SIFT_create(nfeatures=limit)
        if detector == "sift"
        else cv2.ORB_create(nfeatures=limit, edgeThreshold=15, fastThreshold=12)
    )
    keypoints, descriptors = algorithm.detectAndCompute(image, None)
    points = np.asarray([point.pt for point in keypoints], dtype=np.float64).reshape(-1, 2)
    return _Features((points + low) * plane.scale + plane.offset, descriptors)


def _match(reference: _Features, moving: _Features, settings: _Settings) -> tuple[NDArray, NDArray]:
    if reference.descriptors is None or moving.descriptors is None:
        return reference.points[:0], moving.points[:0]
    norm = cv2.NORM_L2 if settings.detector == "sift" else cv2.NORM_HAMMING
    matcher = cv2.BFMatcher(norm, crossCheck=settings.matcher == "mutual")
    if settings.matcher == "mutual":
        matches = matcher.match(reference.descriptors, moving.descriptors)
    else:
        nearest = matcher.knnMatch(reference.descriptors, moving.descriptors, k=2)
        matches = [
            pair[0] for pair in nearest if len(pair) == 2 and pair[0].distance < settings.ratio * pair[1].distance
        ]
    # A location may have multiple orientations. Keep the highest ranked one-to-one correspondence.
    source_seen, target_seen = set(), set()
    source_indices, target_indices = [], []
    for match in sorted(matches, key=lambda match: match.distance):
        source = tuple(reference.points[match.queryIdx])
        target = tuple(moving.points[match.trainIdx])
        if source in source_seen or target in target_seen:
            continue
        source_seen.add(source)
        target_seen.add(target)
        source_indices.append(match.queryIdx)
        target_indices.append(match.trainIdx)
    return reference.points[source_indices], moving.points[target_indices]


def _predict(matrix: NDArray, points: NDArray) -> NDArray:
    return points @ matrix[:, :2].T + matrix[:, 2]


def _ransac(
    reference: NDArray, moving: NDArray, settings: _Settings, threshold: float
) -> tuple[NDArray, NDArray[np.bool_]]:
    fit = cv2.estimateAffine2D if settings.model == "affine" else cv2.estimateAffinePartial2D
    if len(reference) < settings.min_inliers:
        msg = f"Only {len(reference)} candidate matches, need at least {settings.min_inliers}."
        raise ValueError(msg)
    matrix, mask = fit(reference, moving, method=cv2.RANSAC, ransacReprojThreshold=threshold, maxIters=5000)
    if matrix is None or mask is None or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix[:, :2])) < 1e-8:
        msg = "No nondegenerate linear fit found."
        raise ValueError(msg)
    inliers = mask.ravel().astype(bool)
    if inliers.sum() < max(settings.min_inliers, 0.1 * len(reference)):
        msg = f"Only {inliers.sum()} of {len(reference)} matches supported the linear fit."
        raise ValueError(msg)
    reference_threshold = threshold / np.sqrt(abs(np.linalg.det(matrix[:, :2])))
    for points, tolerance in ((reference[inliers], reference_threshold), (moving[inliers], threshold)):
        hull = cv2.convexHull(points.astype(np.float32))
        if cv2.contourArea(hull) <= 16 * tolerance**2:
            msg = "Linear inliers have insufficient spatial coverage."
            raise ValueError(msg)
    return matrix, inliers


def _refine(
    ref_plane: _Plane,
    mov_plane: _Plane,
    ref_inliers: NDArray,
    matrix: NDArray,
    settings: _Settings,
    coarse_threshold: float,
) -> tuple[NDArray, NDArray]:
    # Visit a bounded number of evenly spaced windows across the estimated overlap.
    mov_bounds = np.array([[0, 0], [mov_plane.size[0], 0], [0, mov_plane.size[1]], mov_plane.size])
    inverse = np.linalg.inv(matrix[:, :2])
    projected = (mov_bounds * mov_plane.scale + mov_plane.offset - matrix[:, 2]) @ inverse.T - ref_plane.offset
    projected /= ref_plane.scale
    low = np.maximum(projected.min(axis=0), 0)
    high = np.minimum(projected.max(axis=0), ref_plane.size)
    if np.any(high <= low):
        return ref_inliers[:0], ref_inliers[:0]
    n = min(settings.refine_tiles, max(1, int(np.ceil(max(high - low) / 384))))
    # Include the observed overlap to make partial-field registration useful on sparse tissue.
    support = (ref_inliers - ref_plane.offset) / ref_plane.scale
    supported_low = np.maximum(low, support.min(axis=0) - 192)
    supported_high = np.minimum(high, support.max(axis=0) + 192)
    if np.any(supported_high <= supported_low):
        return ref_inliers[:0], ref_inliers[:0]
    axes = [np.linspace(a, b, 2 * n + 1)[1::2] for a, b in zip(supported_low, supported_high, strict=True)]
    reference_matches, moving_matches = [], []
    ref_half = np.minimum(192, np.ceil((supported_high - supported_low) / (2 * n) + 24))
    mov_half = np.minimum(
        384, (np.abs(matrix[:, :2]) @ (ref_half * ref_plane.scale) + 3 * coarse_threshold) / mov_plane.scale
    )
    search_radius = max(3 * coarse_threshold, float(np.linalg.norm(ref_half * ref_plane.scale)) * 0.15)
    for y in axes[1]:
        for x in axes[0]:
            center = np.array([x, y])
            mov_center = (
                _predict(matrix, center * ref_plane.scale + ref_plane.offset) - mov_plane.offset
            ) / mov_plane.scale
            ref_low = np.maximum(0, np.floor(center - ref_half)).astype(int)
            ref_high = np.minimum(ref_plane.size, np.ceil(center + ref_half)).astype(int)
            mov_low = np.maximum(0, np.floor(mov_center - mov_half)).astype(int)
            mov_high = np.minimum(mov_plane.size, np.ceil(mov_center + mov_half)).astype(int)
            ref = _detect(ref_plane, settings.detector, 500, ref_low, ref_high)
            mov = _detect(mov_plane, settings.detector, 700, mov_low, mov_high)
            a, b = _match(ref, mov, settings)
            residual = np.linalg.norm(_predict(matrix, a) - b, axis=1)
            selected = np.flatnonzero(residual <= search_radius)[:64]
            reference_matches.extend(a[selected])
            moving_matches.extend(b[selected])
    reference = np.asarray(reference_matches).reshape(-1, 2)
    moving = np.asarray(moving_matches).reshape(-1, 2)
    if len(reference):
        _, indices = np.unique(np.rint(reference / ref_plane.scale), axis=0, return_index=True)
        reference, moving = reference[indices], moving[indices]
    return reference, moving


def _locally_consistent(reference: NDArray, moving: NDArray, affine: NDArray, tolerance: float) -> NDArray[np.bool_]:
    if len(reference) < 5:
        return np.zeros(len(reference), dtype=bool)
    residuals = moving - _predict(affine, reference)
    _, neighbors = cKDTree(reference).query(reference, k=min(7, len(reference)))
    surrounding = residuals[neighbors[:, 1:]]
    center = np.median(surrounding, axis=1)
    spread = np.median(np.linalg.norm(surrounding - center[:, None, :], axis=2), axis=1)
    return np.linalg.norm(residuals - center, axis=1) <= np.minimum(2 * tolerance, tolerance + spread)


def _as_affine(matrix: NDArray) -> sitk.AffineTransform:
    affine = sitk.AffineTransform(2)
    affine.SetMatrix(matrix[:, :2].ravel().tolist())
    affine.SetTranslation(matrix[:, 2].tolist())
    return affine


def _map_points(transform: sitk.Transform, points: NDArray) -> NDArray:
    return np.asarray([transform.TransformPoint(point) for point in points], dtype=np.float64).reshape(-1, 2)


_MAX_TPS_LANDMARKS = 128
_TPS_SMOOTHING = 0.001


@dataclass(frozen=True)
class _ThinPlateSpline:
    reference: NDArray[np.float64]
    displacement: NDArray[np.float64]
    scale: float
    smoothing: float
    _interpolator: RBFInterpolator = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if (
            self.reference.ndim != 2
            or self.reference.shape[1] != 2
            or not 3 <= len(self.reference) <= _MAX_TPS_LANDMARKS
            or self.reference.shape != self.displacement.shape
            or not np.isfinite(self.reference).all()
            or not np.isfinite(self.displacement).all()
            or not 0 < self.scale < np.inf
            or not 0 < self.smoothing < np.inf
        ):
            msg = "Invalid thin-plate spline control points, scale or smoothing."
            raise ValueError(msg)
        interpolator = RBFInterpolator(
            self.reference / self.scale,
            self.displacement / self.scale,
            kernel="thin_plate_spline",
            smoothing=self.smoothing,
        )
        object.__setattr__(self, "_interpolator", interpolator)

    def map_points(self, points: NDArray) -> NDArray:
        if not len(points):
            return points.copy()
        warped = np.empty_like(points, dtype=np.float64)
        for start in range(0, len(points), 8192):
            batch = points[start : start + 8192]
            warped[start : start + len(batch)] = batch + self.scale * self._interpolator(batch / self.scale)
        return warped


def _spread_controls(points: NDArray, limit: int = _MAX_TPS_LANDMARKS) -> NDArray:
    """Keep a bounded set of controls spread over the matched tissue."""
    if len(points) <= limit:
        return np.arange(len(points))
    indices = np.empty(limit, dtype=int)
    nearest = np.full(len(points), np.inf)
    candidate = np.linalg.norm(points - points.mean(axis=0), axis=1).argmin()
    for i in range(len(indices)):
        indices[i] = candidate
        distances = np.sum((points - points[candidate]) ** 2, axis=1)
        np.minimum(nearest, distances, out=nearest)
        candidate = nearest.argmax()
    return indices


_MIN_SPLINE_LANDMARKS = 24


def _fit_controls(
    reference: NDArray, target: NDArray, extent: NDArray, model: NonlinearModel
) -> sitk.BSplineTransform | _ThinPlateSpline:
    """Fit a nonlinear correction that maps reference points onto linearly back-projected targets."""
    if model == "tps":
        indices = _spread_controls(reference)
        return _ThinPlateSpline(
            reference[indices], target[indices] - reference[indices], float(extent.max()), _TPS_SMOOTHING
        )
    # Define a small image with the same physical extent as the entire reference slide.
    domain = sitk.Image([32, 32], sitk.sitkUInt8)
    domain.SetSpacing((extent / 31).tolist())
    transform = sitk.LandmarkBasedTransformInitializer(
        sitk.BSplineTransform(2, 3), reference.ravel(), target.ravel(), [], domain, 6
    )
    return sitk.BSplineTransform(transform)


def _evaluate(spline: sitk.BSplineTransform | _ThinPlateSpline, points: NDArray) -> NDArray:
    return spline.map_points(points) if isinstance(spline, _ThinPlateSpline) else _map_points(spline, points)


def _spline_problem(spline: sitk.BSplineTransform | _ThinPlateSpline, extent: NDArray) -> str | None:
    """Return a reason when the correction folds the reference grid or extrapolates excessively."""
    # Keep both finite-difference samples inside the spline domain. Outside it SimpleITK returns identity.
    xx, yy = np.meshgrid(*(np.linspace(0.001, 0.999, 32) * size for size in extent))
    samples = np.column_stack((xx.ravel(), yy.ravel()))
    step_x, step_y = extent / 10000
    shift_x, shift_y = np.array([step_x, 0]), np.array([0, step_y])
    dx = (_evaluate(spline, samples + shift_x) - _evaluate(spline, samples - shift_x)) / (2 * step_x)
    dy = (_evaluate(spline, samples + shift_y) - _evaluate(spline, samples - shift_y)) / (2 * step_y)
    jacobian = dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0]
    if not np.isfinite(jacobian).all() or jacobian.min() < 0.1:
        return "Nonlinear fit folded or compressed the reference grid excessively."
    if isinstance(spline, _ThinPlateSpline):
        observed = np.linalg.norm(spline.displacement, axis=1).max()
        extrapolated = np.linalg.norm(spline.map_points(samples) - samples, axis=1).max()
        if extrapolated > 3 * observed:
            return "Thin-plate spline extrapolated beyond three times the observed landmark displacement."
    return None


def _fit_spline(
    reference: NDArray, moving: NDArray, matrix: NDArray, extent: NDArray, model: NonlinearModel = "bspline"
) -> tuple[sitk.BSplineTransform | _ThinPlateSpline | None, str | None]:
    if len(reference) < _MIN_SPLINE_LANDMARKS:
        return None, f"Fewer than {_MIN_SPLINE_LANDMARKS} usable landmarks for nonlinear fitting."
    cells = np.unique(np.clip((reference / extent * 4).astype(int), 0, 3), axis=0)
    if len(cells) < 4:
        return None, "Landmarks cover fewer than four cells of the reference grid."
    target = (moving - matrix[:, 2]) @ np.linalg.inv(matrix[:, :2]).T
    indices = np.random.default_rng(0).permutation(len(reference))
    train, test = indices[len(indices) // 5 :], indices[: len(indices) // 5]
    candidate = _fit_controls(reference[train], target[train], extent, model)
    affine_error = np.linalg.norm(_predict(matrix, reference[test]) - moving[test], axis=1)
    spline_error = np.linalg.norm(_predict(matrix, _evaluate(candidate, reference[test])) - moving[test], axis=1)
    if not np.isfinite(spline_error).all() or np.median(spline_error) >= np.median(affine_error) * 0.95:
        return None, "Nonlinear fit did not improve median held-out landmark error by 5%."
    if np.percentile(spline_error, 95) > np.percentile(affine_error, 95) * 1.05:
        return None, "Nonlinear fit increased high-percentile held-out landmark error."
    spline = _fit_controls(reference[indices], target[indices], extent, model)
    reason = _spline_problem(spline, extent)
    return (None, reason) if reason else (spline, None)


def _fit_linear(reference: NDArray, moving: NDArray, model: LinearModel) -> NDArray[np.float64]:
    """Least-squares reference-to-moving 2 x 3 matrix from all landmark pairs, without outlier rejection."""
    minimum = 3 if model == "affine" else 2
    if len(reference) < minimum:
        msg = f"A {model} fit needs at least {minimum} landmark pairs, got {len(reference)}."
        raise ValueError(msg)
    x, y = reference.T
    ones, zeros = np.ones_like(x), np.zeros_like(x)
    if model == "affine":
        design = np.column_stack((x, y, ones))
        solution, _, rank, _ = np.linalg.lstsq(design, moving, rcond=None)
        matrix = solution.T
        degenerate = rank < 3
    else:
        # x' = a x - b y + tx, y' = b x + a y + ty
        design = np.vstack((np.column_stack((x, -y, ones, zeros)), np.column_stack((y, x, zeros, ones))))
        (a, b, tx, ty), _, rank, _ = np.linalg.lstsq(design, np.concatenate(moving.T), rcond=None)
        matrix = np.array([[a, -b, tx], [b, a, ty]])
        degenerate = rank < 4
    determinant = np.linalg.det(matrix[:, :2])
    if degenerate or not np.isfinite(matrix).all() or abs(determinant) < 1e-8:
        msg = "Landmarks are collinear or coincident, so the linear fit is degenerate."
        raise ValueError(msg)
    return matrix
