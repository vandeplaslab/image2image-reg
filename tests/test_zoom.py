"""Test zoomed-in registration previews."""

from __future__ import annotations

import warnings
from pathlib import Path
from unittest.mock import patch

import click
import numpy as np
import pytest

from image2image_reg.cli.elastix import arg_split_zoom_rois
from image2image_reg.utils.zoom import (
    LABEL_HEIGHT,
    PANEL_GAP,
    fit_crop,
    render_zoom_panel,
    roi_to_crop,
    select_zoom_regions,
    tissue_mask,
)


def _blobs(background: float = 0.0, foreground: float = 1.0) -> np.ndarray:
    """Return a 200x300 image with two textured squares on a flat background."""
    rng = np.random.default_rng(42)
    image = np.full((200, 300), background)
    for y, x in [(20, 20), (120, 200)]:
        image[y : y + 60, x : x + 60] = foreground + rng.normal(0, 0.2, (60, 60))
    return image


@pytest.mark.parametrize(("background", "foreground"), [(0.0, 1.0), (1.0, 0.0)])
def test_tissue_mask_handles_dark_and_bright_background(background: float, foreground: float) -> None:
    mask = tissue_mask(_blobs(background, foreground))
    assert mask[50, 50]
    assert mask[150, 230]
    assert not mask[0, 0]
    assert not mask[150, 50]


def test_tissue_mask_of_constant_image_is_empty() -> None:
    assert not tissue_mask(np.ones((10, 10))).any()


def test_select_zoom_regions_picks_tissue_and_spreads() -> None:
    centres = select_zoom_regions(_blobs(), n_regions=2, window=20)
    assert len(centres) == 2
    blobs = {(0 if y < 100 else 1) for y, _ in centres}
    assert blobs == {0, 1}, "Both regions should not land on the same blob."
    for y, x in centres:
        assert _blobs()[y, x] > 0.5 or tissue_mask(_blobs())[y, x]


def test_select_zoom_regions_ignores_tissue_boundary() -> None:
    from scipy import ndimage

    # flat tissue disc on a bright background, with faint texture only in its centre; the disc edge is the strongest
    # gradient in the image, but it is not detail
    yy, xx = np.mgrid[:400, :400]
    image = np.full((400, 400), 0.95)
    image[(yy - 200) ** 2 + (xx - 200) ** 2 < 150**2] = 0.6
    centre = (yy - 200) ** 2 + (xx - 200) ** 2 < 40**2
    texture = ndimage.gaussian_filter(np.random.default_rng(1).random((400, 400)), 2)
    image[centre] += (texture[centre] - texture[centre].mean()) * 0.5
    y, x = select_zoom_regions(image, n_regions=1, window=16)[0]
    assert np.hypot(y - 200, x - 200) < 40


def test_select_zoom_regions_keeps_windows_inside_image() -> None:
    image = np.zeros((50, 50))
    image[:10, :10] = 1 + np.random.default_rng(0).normal(0, 0.1, (10, 10))
    for y, x in select_zoom_regions(image, n_regions=5, window=16):
        assert 8 <= y <= 42
        assert 8 <= x <= 42


def test_select_zoom_regions_without_tissue_still_returns_regions() -> None:
    assert len(select_zoom_regions(np.zeros((64, 64)), n_regions=1, window=8)) == 1


def test_select_zoom_regions_with_no_regions() -> None:
    assert select_zoom_regions(_blobs(), n_regions=0, window=8) == []


def test_fit_crop_is_centred_and_clipped() -> None:
    assert fit_crop((50.0, 50.0), 20, 0.5, (100.0, 100.0)) == (45.0, 45.0, 0.5, 20, 20)
    # shifted to stay inside the grid
    assert fit_crop((1.0, 99.0), 20, 0.5, (100.0, 100.0)) == (0.0, 90.0, 0.5, 20, 20)
    # shrunk when the grid is smaller than the crop
    assert fit_crop((5.0, 5.0), 100, 1.0, (10.0, 40.0)) == (0.0, 0.0, 1.0, 10, 40)


def test_roi_to_crop() -> None:
    assert roi_to_crop((10, 20, 30, 40), 0.5, (100, 100)) == (10, 20, 0.5, 60, 80)
    # clipped to the grid
    assert roi_to_crop((-10, 90, 30, 40), 1.0, (100, 100)) == (0, 90, 1.0, 20, 10)
    # outside of the grid
    assert roi_to_crop((200, 200, 10, 10), 1.0, (100, 100)) is None
    # coarsened when too large
    assert roi_to_crop((0, 0, 100, 50), 0.1, (100, 100), max_size=100) == (0, 0, 1.0, 100, 50)


def test_render_zoom_panel_layout() -> None:
    rng = np.random.default_rng(0)
    images = [rng.random((30, 40)), (rng.random((30, 40, 3)) * 255).astype(np.uint8)]
    panel = render_zoom_panel(images, ["target", "source"])
    assert panel.dtype == np.uint8
    assert panel.shape == (30 + LABEL_HEIGHT, 3 * 40 + 2 * PANEL_GAP, 3)


def test_render_zoom_panel_of_empty_crops() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        panel = render_zoom_panel([np.zeros((20, 30)), np.zeros((20, 30))], ["target", "source"])
    assert not panel[LABEL_HEIGHT:, :30].any()


def test_arg_split_zoom_rois() -> None:
    assert arg_split_zoom_rois(None, None, ()) is None
    assert arg_split_zoom_rois(None, None, ("1, 2.5,3,4",)) == [(1.0, 2.5, 3.0, 4.0)]
    with pytest.raises(click.BadParameter):
        arg_split_zoom_rois(None, None, ("1,2,3",))
    with pytest.raises(click.BadParameter):
        arg_split_zoom_rois(None, None, ("1,2,0,4",))


@pytest.fixture(scope="module")
def registered_project(tmp_path_factory: pytest.TempPathFactory):
    from tests.test_register import _make_ellipse_project

    obj = _make_ellipse_project(tmp_path_factory.mktemp("zoom"))
    obj.register()
    assert obj.is_registered
    return obj


def test_preview_without_zoom_writes_no_zoom_images(registered_project) -> None:
    registered_project.preview(overwrite=True)
    assert not list((registered_project.overlap_dir / "zoom").glob("*.png"))


def test_preview_with_auto_zoom(registered_project) -> None:
    from PIL import Image

    obj = registered_project
    obj.preview(zoom=True, n_zoom=2, zoom_size=128, overwrite=True)
    paths = sorted(obj.zoom_dir.glob("zoom_source_to_target_*.png"))
    assert 1 <= len(paths) <= 2
    for path in paths:
        assert np.asarray(Image.open(path)).shape == (128 + LABEL_HEIGHT, 3 * 128 + 2 * PANEL_GAP, 3)
        path.unlink()


def test_preview_with_zoom_roi_matches_full_resolution_transform(registered_project) -> None:
    from image2image_reg.elastix.transform import transform_images_for_pyramid
    from image2image_reg.utils import zoom

    obj = registered_project
    captured: list[list[np.ndarray]] = []

    def _capture(images: list[np.ndarray], names: list[str]) -> np.ndarray:
        captured.append(images)
        return render_zoom_panel(images, names)

    # the full-resolution transformed image; the region straddles an edge of its content, wherever the registration
    # (which is sensitive to tiny changes for these images) placed it, so the comparison is not of empty crops
    _, transform_seq, _ = obj._prepare_transform("source")
    full = np.squeeze(transform_images_for_pyramid(obj.get_wrapper(name="source"), transform_seq, 0))
    spacing = transform_seq.output_spacing[0]
    rows, cols = np.nonzero(full)
    row = int(np.median(rows))
    roi = (max(0, int(cols[rows == row].min() * spacing) - 100), max(0, int(row * spacing) - 75), 200, 150)

    with patch.object(zoom, "render_zoom_panel", _capture):
        obj.preview(zoom=True, zoom_rois=[roi], overwrite=True)
    path = obj.zoom_dir / f"zoom_source_to_target_x{roi[0]}_y{roi[1]}_w200_h150.png"
    assert path.exists()
    target_crop, source_crop = captured[0]
    assert target_crop.shape == (150, 200, 3)
    assert source_crop.shape == (150, 200)

    # the crop must match the same region of the full-resolution transformed image
    y, x = round(roi[1] / spacing), round(roi[0] / spacing)
    expected = full[y : y + round(150 / spacing), x : x + round(200 / spacing)].astype(np.float64)
    assert expected.shape == source_crop.shape
    assert np.corrcoef(expected.ravel(), source_crop.astype(np.float64).ravel())[0, 1] > 0.95

    # existing images are skipped unless overwrite is set
    mtime = Path(path).stat().st_mtime_ns
    obj.preview(zoom=True, zoom_rois=[roi])
    assert Path(path).stat().st_mtime_ns == mtime
