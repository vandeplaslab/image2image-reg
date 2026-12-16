"""Automatic generation of coarse tissue masks."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu


def _normalize(image: np.ndarray) -> np.ndarray:
    """Scale image to 0-1 using the 1st and 99th percentile."""
    image = image.astype(np.float32)
    low, high = np.percentile(image, (1, 99))
    if high <= low:
        return np.zeros_like(image)
    return np.clip((image - low) / (high - low), 0, 1)


def _to_foreground_intensity(image: np.ndarray, is_rgb: bool) -> np.ndarray:
    """Convert image to a single 2D channel where tissue is bright and background is dark."""
    if is_rgb:
        # brightfield: tissue is darker and/or more saturated than the (white) background
        rgb = image[..., :3].astype(np.float32)
        if rgb.max() > 1:
            rgb /= 255.0 if rgb.max() <= 255 else rgb.max()
        darkness = 1 - rgb.mean(axis=-1)
        c_max, c_min = rgb.max(axis=-1), rgb.min(axis=-1)
        saturation = (c_max - c_min) / (c_max + 1e-6)
        return np.maximum(darkness, saturation)
    if image.ndim == 3:
        # fluorescence: channels-first, use max projection of normalized channels
        return np.max([_normalize(channel) for channel in image], axis=0)
    return _normalize(image)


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
    is_rgb: bool | None = None,
    expand_px: float = 0.0,
    min_size_px: float = 0.0,
    smooth_px: float = 2.0,
) -> np.ndarray:
    """Generate a coarse binary mask of the tissue in an image.

    The image is converted to a single channel (brightfield: darkness/saturation, fluorescence: max projection),
    smoothed and thresholded with Otsu. Small objects are removed, holes are filled, the outline is smoothed by
    morphological closing and the mask is finally expanded beyond the tissue.

    Parameters
    ----------
    image : np.ndarray
        2D grayscale, RGB(A) (Y, X, 3/4) or channels-first multichannel (C, Y, X) image.
    is_rgb : bool, optional
        Whether the image is a brightfield RGB image. If None, it is guessed from the shape.
    expand_px : float
        Distance (in pixels) by which the mask is expanded beyond the detected tissue.
    min_size_px : float
        Side length (in pixels) of the smallest square object to keep; smaller objects are removed.
    smooth_px : float
        Amount of smoothing (in pixels), used as Gaussian sigma and morphological closing radius.

    Returns
    -------
    np.ndarray
        Boolean mask with the same (Y, X) shape as the image.
    """
    image = np.asarray(image)
    if is_rgb is None:
        is_rgb = image.ndim == 3 and image.shape[-1] in (3, 4)
    intensity = _to_foreground_intensity(image, is_rgb)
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
