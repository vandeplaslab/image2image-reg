"""Region selection and rendering for zoomed-in registration previews."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from image2image_reg.utils.visuals import create_overlap_img

#: Height (px) of the label strip drawn above each zoom panel.
LABEL_HEIGHT = 16
#: Gap (px) between the tiles of a zoom panel.
PANEL_GAP = 4
#: Maximum width/height (px) of a user-specified region; larger regions are rendered at a coarser spacing.
MAX_ROI_SIZE = 2048

#: Crop as (x, y, spacing, width, height): top-left corner in um relative to the grid origin, spacing in um and
#: output size in px.
Crop = tuple[float, float, float, int, int]


def tissue_mask(image: np.ndarray) -> np.ndarray:
    """Return a foreground mask of a greyscale image using Otsu thresholding.

    The background is assumed to dominate the image border, so this works for both dark (fluorescence) and bright
    (brightfield) backgrounds.

    Parameters
    ----------
    image : np.ndarray
        2D greyscale image.

    Returns
    -------
    mask : np.ndarray
        Boolean mask that is True on tissue. All False when the image is constant.
    """
    from skimage.filters import threshold_otsu

    image = np.asarray(image, dtype=np.float64)
    if image.size == 0 or np.ptp(image) == 0:
        return np.zeros(image.shape, dtype=bool)
    threshold = threshold_otsu(image)
    border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    if np.median(border) > threshold:
        return image < threshold
    return image > threshold


def select_zoom_regions(
    image: np.ndarray,
    n_regions: int,
    window: int,
    mask: np.ndarray | None = None,
    min_tissue_fraction: float = 0.5,
) -> list[tuple[int, int]]:
    """Pick up to `n_regions` well-spread, detail-rich window centres in a low-resolution image.

    Windows are scored by their mean gradient magnitude in the tissue interior; the tissue/background boundary is
    excluded, as it would otherwise dominate the score. Windows with less than `min_tissue_fraction` tissue are
    rejected, unless the image has no tissue at all, in which case every window is a candidate. Regions
    are picked greedily and neighbours within roughly `sqrt(tissue_area / n_regions)` of a pick are suppressed, so
    the picks spread across the tissue.

    Parameters
    ----------
    image : np.ndarray
        2D greyscale image.
    n_regions : int
        Maximum number of regions to return.
    window : int
        Window size (px) in `image` coordinates.
    mask : np.ndarray, optional
        Tissue mask. Computed with `tissue_mask` if not provided.
    min_tissue_fraction : float
        Minimum fraction of tissue pixels within a window.

    Returns
    -------
    centres : list[tuple[int, int]]
        Window centres as (y, x) pixel indices, best first. May contain fewer than `n_regions` entries.
    """
    image = np.asarray(image, dtype=np.float64)
    if n_regions <= 0 or image.ndim != 2 or image.size == 0:
        return []
    height, width = image.shape
    window = int(max(1, min(window, height, width)))
    if mask is None:
        mask = tissue_mask(image)
    mask = np.asarray(mask, dtype=bool)

    gradient = ndimage.gaussian_gradient_magnitude(image, sigma=1)
    if mask.any():
        tissue_fraction = ndimage.uniform_filter(mask.astype(np.float64), window, mode="constant")
        # erode past the gradient's footprint (sigma=1) so the tissue edge does not count as detail
        interior = ndimage.binary_erosion(mask, iterations=3)
        score = ndimage.uniform_filter(gradient * (interior if interior.any() else mask), window, mode="constant")
        score[tissue_fraction < min_tissue_fraction] = -np.inf
        area = float(mask.sum())
    else:
        score = ndimage.uniform_filter(gradient, window, mode="constant")
        area = float(image.size)

    # only keep centres whose window fits entirely within the image
    low, high = window // 2, window - window // 2
    score[:low] = score[height - high + 1 :] = -np.inf
    score[:, :low] = score[:, width - high + 1 :] = -np.inf

    radius = max(window, math.ceil(math.sqrt(area / n_regions)))
    centres: list[tuple[int, int]] = []
    while len(centres) < n_regions:
        y, x = np.unravel_index(int(np.argmax(score)), score.shape)
        if not np.isfinite(score[y, x]):
            break
        centres.append((int(y), int(x)))
        score[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1] = -np.inf
    return centres


def fit_crop(centre: tuple[float, float], size: int, spacing: float, extent: tuple[float, float]) -> Crop:
    """Return a square crop of `size` px centred at `centre`, shifted (and shrunk if needed) to lie within `extent`.

    Parameters
    ----------
    centre : tuple[float, float]
        Crop centre (x, y) in um, relative to the grid origin.
    size : int
        Crop width and height in px.
    spacing : float
        Crop pixel spacing in um.
    extent : tuple[float, float]
        Grid width and height in um.
    """
    width = int(max(1, min(size, math.floor(extent[0] / spacing))))
    height = int(max(1, min(size, math.floor(extent[1] / spacing))))
    x = float(np.clip(centre[0] - width * spacing / 2, 0, max(0.0, extent[0] - width * spacing)))
    y = float(np.clip(centre[1] - height * spacing / 2, 0, max(0.0, extent[1] - height * spacing)))
    return x, y, spacing, width, height


def roi_to_crop(
    roi: tuple[float, float, float, float],
    spacing: float,
    extent: tuple[float, float],
    max_size: int = MAX_ROI_SIZE,
) -> Crop | None:
    """Convert a user region to a crop, clipped to `extent` and coarsened so neither side exceeds `max_size` px.

    Parameters
    ----------
    roi : tuple[float, float, float, float]
        Region (x, y, width, height) in um, relative to the grid origin.
    spacing : float
        Preferred crop pixel spacing in um.
    extent : tuple[float, float]
        Grid width and height in um.
    max_size : int
        Maximum crop width/height in px.

    Returns
    -------
    crop : Crop | None
        The crop, or None if the region does not overlap the grid.
    """
    x, y, width, height = roi
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(extent[0], x + width), min(extent[1], y + height)
    if x1 <= x0 or y1 <= y0:
        return None
    spacing = max(spacing, max(x1 - x0, y1 - y0) / max_size)
    return x0, y0, spacing, max(1, round((x1 - x0) / spacing)), max(1, round((y1 - y0) / spacing))


def render_zoom_panel(images: list[np.ndarray], names: list[str]) -> np.ndarray:
    """Render the colour overlay of `images` next to each image's greyscale crop.

    Parameters
    ----------
    images : list[np.ndarray]
        Crops of identical height and width, one per modality (single-channel or RGB).
    names : list[str]
        Modality names, used as tile labels.

    Returns
    -------
    panel : np.ndarray
        RGB uint8 image with tiles `overlay, names[0], names[1], ...` from left to right.
    """
    from PIL import Image, ImageDraw

    if any(np.ptp(image) > 0 for image in images):
        overlap, greys = create_overlap_img(images)
    else:
        # nothing to blend (e.g. all crops outside of the images), which would divide by zero
        height, width = images[0].shape[:2]
        overlap, greys = np.zeros((height, width, 3)), [np.zeros((height, width))] * len(images)
    tiles = [np.nan_to_num(overlap).astype(np.uint8)]
    tiles.extend(np.dstack([np.nan_to_num(grey).clip(0, 255).astype(np.uint8)] * 3) for grey in greys)
    labels = ["overlay", *names]

    height, width = tiles[0].shape[:2]
    panel = np.full((height + LABEL_HEIGHT, len(tiles) * (width + PANEL_GAP) - PANEL_GAP, 3), 255, dtype=np.uint8)
    for i, tile in enumerate(tiles):
        left = i * (width + PANEL_GAP)
        panel[LABEL_HEIGHT:, left : left + width] = tile

    pil_panel = Image.fromarray(panel)
    draw = ImageDraw.Draw(pil_panel)
    for i, label in enumerate(labels):
        draw.text((i * (width + PANEL_GAP) + 2, 2), label, fill=(0, 0, 0))
    return np.asarray(pil_panel)
