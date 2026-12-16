"""Tests for automatic tissue mask generation."""

from __future__ import annotations

import numpy as np
import pytest

from image2image_reg.utils.mask import generate_tissue_mask, mask_to_polygons


def _disk(shape: tuple[int, int], center: tuple[int, int], radius: int) -> np.ndarray:
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return (yy - center[0]) ** 2 + (xx - center[1]) ** 2 <= radius**2


def _bright_tissue(shape=(200, 200), seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Bright tissue disk on a dark, noisy background."""
    rng = np.random.default_rng(seed)
    tissue = _disk(shape, (100, 100), 50)
    image = rng.normal(10, 3, shape) + tissue * 200
    return image.astype(np.float32), tissue


def test_single_object():
    image, tissue = _bright_tissue()
    mask = generate_tissue_mask(image, smooth_px=1)
    assert mask.shape == tissue.shape
    assert mask.dtype == bool
    # mask closely matches the tissue
    assert (mask & tissue).sum() / tissue.sum() > 0.95
    assert (mask & ~tissue).sum() / tissue.sum() < 0.05


def test_dark_tissue_on_light_background():
    image, tissue = _bright_tissue()
    image = 255 - image
    mask = generate_tissue_mask(image, dark_tissue=True, smooth_px=1)
    assert (mask & tissue).sum() / tissue.sum() > 0.95
    assert not mask[5, 5]


def test_requires_2d_image():
    with pytest.raises(ValueError, match="2D"):
        generate_tissue_mask(np.zeros((10, 10, 3)))


def test_small_objects_removed():
    image, _ = _bright_tissue()
    image[_disk(image.shape, (10, 10), 2)] = 200  # small debris
    mask = generate_tissue_mask(image, smooth_px=1, min_size_px=10)
    assert not mask[10, 10]
    assert mask[100, 100]
    assert len(mask_to_polygons(mask)) == 1


def test_holes_filled():
    image, _ = _bright_tissue()
    image[_disk(image.shape, (100, 100), 10)] = 10
    mask = generate_tissue_mask(image, smooth_px=1)
    assert mask[100, 100]


def test_expansion_grows_mask():
    image, _ = _bright_tissue()
    base = generate_tissue_mask(image, smooth_px=1)
    expanded = generate_tissue_mask(image, smooth_px=1, expand_px=10)
    assert expanded.sum() > base.sum()
    assert (expanded & base).sum() == base.sum()
    # pixel 8 px outside the tissue edge is covered after expansion
    assert not base[100, 158] and expanded[100, 158]


def test_separate_objects_and_merging_with_smoothing():
    shape = (200, 200)
    image = np.zeros(shape, dtype=np.float32)
    image[50:150, 40:98] = 100
    image[50:150, 102:160] = 100
    assert len(mask_to_polygons(generate_tissue_mask(image, smooth_px=0))) == 2
    assert len(mask_to_polygons(generate_tissue_mask(image, smooth_px=4))) == 1


def test_constant_image_returns_empty():
    mask = generate_tissue_mask(np.full((50, 50), 7, dtype=np.uint8))
    assert not mask.any()
    assert mask_to_polygons(mask) == []


@pytest.mark.parametrize("epsilon", [0.5, 2.0])
def test_mask_to_polygons_yx_order(epsilon: float):
    mask = np.zeros((100, 200), dtype=bool)
    mask[10:30, 50:150] = True
    (polygon,) = mask_to_polygons(mask, epsilon=epsilon)
    assert polygon.shape[1] == 2
    assert polygon[:, 0].min() == 10 and polygon[:, 0].max() == 29
    assert polygon[:, 1].min() == 50 and polygon[:, 1].max() == 149
