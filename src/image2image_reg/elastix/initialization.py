"""Automatic start of a registration: coarse tissue mask and a search for the overlap of two images."""

from __future__ import annotations

import cv2
import numpy as np
import SimpleITK as sitk
from loguru import logger

from image2image_reg.utils.mask import generate_tissue_mask

SEARCH_SIZE = 128
"""Longest side (in pixels) of the larger image in the thumbnails on which every rotation is tried."""

ANGLE_STEP = 5.0
"""Step (in degrees) between the rotations that are tried. A step has to move the edges of a thumbnail of
`SEARCH_SIZE` by no more than a few pixels, or the correct rotation is stepped over."""

REFINE_SIZE = 384
"""Longest side (in pixels) of the larger image in the thumbnails on which the best rotations are refined."""

ANGLE_REFINE_STEP = 1.0
"""Step (in degrees) between the rotations that are tried around each of the best rotations."""

N_CANDIDATES = 5
"""Number of rotations (peaks of the score) that are refined."""

MINIMUM_SCORE = 0.1
"""Smallest correlation (0-1) of the image edges at the best overlap for it to be used as the start."""

MASK_SIZE = 512
"""Longest side (in pixels) of the thumbnail the tissue mask is made on."""

MASK_COVERAGE = (0.005, 0.9)
"""Fraction of the image a tissue mask has to cover to be used: less is debris, more leaves nothing to mask out."""


def tissue_mask(image: sitk.Image) -> sitk.Image | None:
    """Return a coarse mask of the tissue in a pre-processed image, in which tissue is brighter than background.

    The mask is made on a thumbnail (smoothing, Otsu threshold, small objects removed, holes filled) and extends a
    little beyond the tissue, so that its outline stays inside the mask.

    Parameters
    ----------
    image : sitk.Image
        Pre-processed, single-channel 2D image.

    Returns
    -------
    sitk.Image, optional
        Mask (uint8, 0 or 1) on the grid of the image. None when no plausible tissue was found: the mask would
        cover (almost) nothing or (almost) everything.
    """
    array = sitk.GetArrayViewFromImage(image)  # type: ignore[no-untyped-call]
    height, width = array.shape
    scale = MASK_SIZE / max(height, width)
    thumbnail = cv2.resize(
        array, (max(1, round(width * scale)), max(1, round(height * scale))), None, 0, 0, cv2.INTER_AREA
    )
    mask = generate_tissue_mask(thumbnail, expand_px=0.03 * MASK_SIZE, min_size_px=0.02 * MASK_SIZE)
    if not MASK_COVERAGE[0] < mask.mean() < MASK_COVERAGE[1]:
        return None
    mask = cv2.resize(mask.astype(np.uint8), (width, height), None, 0, 0, cv2.INTER_NEAREST)
    mask = sitk.GetImageFromArray(mask)  # type: ignore[no-untyped-call]
    mask.CopyInformation(image)  # type: ignore[no-untyped-call]
    return mask


def _edges(image: sitk.Image, mask: sitk.Image | None, pixel_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the edge strength of an image at `pixel_size` and the matrix from its pixels to physical positions.

    Edges are used as they are bright in every modality, whether the tissue itself is bright or dark.
    """
    array = sitk.GetArrayViewFromImage(image)  # type: ignore[no-untyped-call]
    spacing, origin = np.array(image.GetSpacing()[:2]), np.array(image.GetOrigin()[:2])  # type: ignore[no-untyped-call]
    size = np.maximum(1, np.round(np.array(array.shape[::-1]) * spacing / pixel_size)).astype(int)
    thumbnail = cv2.resize(array, tuple(size.tolist()), None, 0, 0, cv2.INTER_AREA).astype(np.float32)
    low, high = (float(value) for value in np.percentile(thumbnail, (1, 99)))
    thumbnail = np.clip((thumbnail - low) / max(high - low, 1e-6), 0, 1)
    edges = cv2.magnitude(cv2.Sobel(thumbnail, cv2.CV_32F, 1, 0), cv2.Sobel(thumbnail, cv2.CV_32F, 0, 1))
    # the border of the image is not an edge of the tissue
    edges[[0, -1], :] = 0
    edges[:, [0, -1]] = 0
    edges -= edges.mean()
    if mask is not None:
        mask_array = sitk.GetArrayViewFromImage(mask)  # type: ignore[no-untyped-call]
        edges *= cv2.resize(mask_array, tuple(size.tolist()), None, 0, 0, cv2.INTER_NEAREST) > 0
    # thumbnail pixel u covers image pixels u * step to (u + 1) * step, and image pixel i is centred on i * spacing
    step = np.array(array.shape[::-1]) * spacing / size
    to_physical = np.array([[step[0], 0, origin[0] + (step[0] - spacing[0]) / 2],
                            [0, step[1], origin[1] + (step[1] - spacing[1]) / 2],
                            [0, 0, 1]])  # fmt: skip
    return edges, to_physical


def estimate_initial_transform(
    source: sitk.Image,
    target: sitk.Image,
    source_mask: sitk.Image | None = None,
    target_mask: sitk.Image | None = None,
) -> np.ndarray | None:
    """Search for the rotation, mirroring and shift that overlay the source image on the target image.

    The edges of both images are compared on thumbnails: the source is tried at every rotation, mirrored and not,
    the best shift of each is found by cross-correlation, and the best rotations are refined on larger thumbnails.
    The search is exhaustive, so it does not depend on where the images start, but it is only as accurate as the
    thumbnails and assumes that the pixel sizes are right.

    Parameters
    ----------
    source : sitk.Image
        Pre-processed, single-channel 2D image that is registered.
    target : sitk.Image
        Pre-processed, single-channel 2D image that is registered to.
    source_mask : sitk.Image, optional
        Mask on the grid of the source image; edges outside it are ignored.
    target_mask : sitk.Image, optional
        Mask on the grid of the target image; edges outside it are ignored.

    Returns
    -------
    np.ndarray, optional
        2 x 3 matrix that maps physical positions in the target image onto the source image. None when the images
        have too little in common at the best overlap for it to be trusted.
    """
    extent = max(
        side * spacing
        for image in (source, target)
        for side, spacing in zip(image.GetSize()[:2], image.GetSpacing()[:2], strict=True)  # type: ignore[no-untyped-call]
    )

    def search(size: int, candidates: list[tuple[float, bool]]) -> list[tuple[float, np.ndarray]]:
        moving, moving_to_physical = _edges(source, source_mask, extent / size)
        fixed, fixed_to_physical = _edges(target, target_mask, extent / size)
        if not moving.any() or not fixed.any():
            return []
        return [
            (score, moving_to_physical @ np.linalg.inv(to_fixed) @ np.linalg.inv(fixed_to_physical))
            for score, to_fixed in _overlay(moving, fixed, candidates)
        ]

    # every rotation, mirrored and not, on small thumbnails
    angles = np.arange(0, 360, ANGLE_STEP)
    scores = np.array([score for score, _ in search(SEARCH_SIZE, [(a, f) for f in (False, True) for a in angles])])
    if not len(scores):
        return None
    scores = scores.reshape(2, len(angles))
    # the peaks of the score are refined, as the best rotation of a coarse search is not always the correct one
    peaks = (scores >= np.roll(scores, 1, axis=1)) & (scores >= np.roll(scores, -1, axis=1))
    best = sorted(zip(*np.nonzero(peaks), strict=True), key=lambda peak: -scores[peak])[:N_CANDIDATES]
    offsets = np.arange(-ANGLE_STEP / 2, ANGLE_STEP / 2 + 1e-6, ANGLE_REFINE_STEP)
    refined = [(float(angles[index] + offset), bool(flip)) for flip, index in best for offset in offsets]
    results = search(REFINE_SIZE, refined)
    index = int(np.argmax([score for score, _ in results]))
    score, matrix = results[index]
    logger.trace(f"Best overlap: rotation={refined[index][0]:.1f}, mirrored={refined[index][1]}, score={score:.3f}")
    return matrix[:2] if score >= MINIMUM_SCORE else None


def _overlay(
    moving: np.ndarray, fixed: np.ndarray, candidates: list[tuple[float, bool]]
) -> list[tuple[float, np.ndarray]]:
    """Find the best shift of the moving edges on the fixed edges for every candidate (rotation, mirrored).

    Returns
    -------
    list of tuple
        Per candidate, the correlation (0-1) at its best shift and the 3 x 3 matrix from moving to fixed pixels.
    """
    # both images are centred on a canvas that is large enough for any shift at which they still touch
    size = cv2.getOptimalDFTSize(int(max(fixed.shape) + np.hypot(*moving.shape)) + 1)
    offset = (size - fixed.shape[1]) // 2, (size - fixed.shape[0]) // 2
    canvas = np.zeros((size, size), np.float32)
    canvas[offset[1] : offset[1] + fixed.shape[0], offset[0] : offset[0] + fixed.shape[1]] = fixed
    fixed_fft = np.fft.rfft2(canvas)
    fixed_norm = float(np.linalg.norm(fixed))
    centre = ((moving.shape[1] - 1) / 2, (moving.shape[0] - 1) / 2)
    mirror = np.array([[-1, 0, moving.shape[1] - 1], [0, 1, 0], [0, 0, 1]], dtype=float)

    results = []
    for angle, flip in candidates:
        to_fixed = np.eye(3)
        to_fixed[:2] = cv2.getRotationMatrix2D(centre, angle, 1.0)
        to_fixed[:2, 2] += (size - 1) / 2 - np.array(centre)
        if flip:
            to_fixed = to_fixed @ mirror
        rotated = cv2.warpAffine(moving, to_fixed[:2], (size, size), flags=cv2.INTER_LINEAR)
        correlation = np.fft.irfft2(fixed_fft * np.conj(np.fft.rfft2(rotated)), s=(size, size))
        row, column = np.unravel_index(np.argmax(correlation), correlation.shape)
        score = float(correlation[row, column]) / (fixed_norm * float(np.linalg.norm(rotated)) + 1e-12)
        # a peak in the second half of the (periodic) correlation is a negative shift
        shift = [column - size if column > size // 2 else column, row - size if row > size // 2 else row]
        to_fixed[:2, 2] += np.array(shift) - offset
        results.append((score, to_fixed))
    return results
