"""Automatic generation of coarse tissue masks."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu


def _dilate(mask: np.ndarray, radius: float) -> np.ndarray:
    """Dilate mask by `radius` pixels using a Euclidean distance transform."""
    if radius <= 0 or not mask.any():
        return mask
    return ndimage.distance_transform_edt(~mask) <= radius


def _erode(mask: np.ndarray, radius: float) -> np.ndarray:
    """Erode mask by `radius` pixels using a Euclidean distance transform."""
    if radius <= 0:
        return mask
    return ndimage.distance_transform_edt(mask) > radius


def generate_tissue_mask(
    image: np.ndarray,
    dark_tissue: bool = False,
    expand_px: float = 0.0,
    min_size_px: float = 0.0,
    smooth_px: float = 2.0,
) -> np.ndarray:
    """Generate a coarse binary mask of the tissue in a single-channel (e.g. pre-processed) image.

    The image is smoothed and thresholded with Otsu. Nearby fragments are merged by morphological closing, small
    objects are removed, holes are filled and the mask is finally expanded beyond the tissue.

    Parameters
    ----------
    image : np.ndarray
        2D image.
    dark_tissue : bool
        If True, tissue is darker than the background (e.g. brightfield image that was not inverted).
    expand_px : float
        Distance (in pixels) by which the mask is expanded beyond the detected tissue.
    min_size_px : float
        Side length (in pixels) of the smallest square object to keep; smaller objects are removed.
    smooth_px : float
        Amount of smoothing (in pixels), used as Gaussian sigma and morphological closing radius.

    Returns
    -------
    np.ndarray
        Boolean mask with the same shape as the image.
    """
    intensity = np.asarray(image, dtype=np.float32)
    if intensity.ndim != 2:
        raise ValueError(f"Expected a 2D image, got shape {intensity.shape}.")
    if dark_tissue:
        intensity = intensity.max() - intensity
    if smooth_px > 0:
        intensity = ndimage.gaussian_filter(intensity, sigma=smooth_px)
    if intensity.max() <= intensity.min():
        return np.zeros(intensity.shape, dtype=bool)

    mask = intensity > threshold_otsu(intensity)
    # close gaps between nearby fragments before removing small objects
    mask = _erode(_dilate(mask, smooth_px), smooth_px)
    if min_size_px > 0:
        labels, _ = ndimage.label(mask)
        keep = np.bincount(labels.ravel()) >= min_size_px**2
        keep[0] = False
        mask = keep[labels]
    mask = ndimage.binary_fill_holes(mask)
    mask = _dilate(mask, expand_px)
    return ndimage.binary_fill_holes(mask)


def mask_to_polygons(mask: np.ndarray, epsilon: float = 1.0) -> list[np.ndarray]:
    """Convert binary mask to a list of simplified outer polygons.

    Parameters
    ----------
    mask : np.ndarray
        2D binary mask.
    epsilon : float
        Maximum distance (in pixels) between the original contour and the simplified polygon.

    Returns
    -------
    list[np.ndarray]
        One (N, 2) array of (y, x) pixel coordinates per connected object; holes are ignored.
    """
    mask = np.asarray(mask, dtype=np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        contour = cv2.approxPolyDP(contour, epsilon=epsilon, closed=True)[:, 0, :]
        if len(contour) >= 3:
            polygons.append(contour[:, ::-1].astype(np.float64))
    return polygons
