"""Automatic start of a registration: search for the overlap, tissue mask and pyramids set from the pixel size."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import SimpleITK as sitk

from image2image_reg.cli.elastix import _register
from image2image_reg.constants import MINIMUM_PYRAMID_SIZE, PRE_ALIGNED_MINIMUM_PYRAMID_SIZE
from image2image_reg.elastix.initialization import estimate_initial_transform, tissue_mask
from image2image_reg.elastix.registration import Registration
from image2image_reg.elastix.registration_utils import _set_pyramid, register_2d_images
from image2image_reg.elastix.transform_sequence import TransformSequence
from image2image_reg.models import Preprocessing
from image2image_reg.utils._test import get_test_file
from image2image_reg.workflows import ElastixReg

SPACING = 2.0
POINTS = np.array([(float(x), float(y)) for x in range(80, 700, 150) for y in range(80, 580, 120)])
OPTIONS = {"auto_initialize": True, "auto_mask": True, "linear_pixel_size": 2.0, "nonlinear_pixel_size": 8.0}


def _wrapper(image: sitk.Image) -> SimpleNamespace:
    return SimpleNamespace(image=image, mask=None, release_image_data=lambda: None)


@pytest.fixture(scope="module")
def fixed() -> sitk.Image:
    """Image of blobs on a dark background, without any symmetry."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:300, 0:360]
    blobs = np.zeros((300, 360), np.float32)
    for _ in range(25):
        cy, cx, r = rng.uniform(40, 260), rng.uniform(40, 320), rng.uniform(5, 16)
        blobs += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
    image = sitk.GetImageFromArray((255 * blobs / blobs.max()).astype(np.uint8))
    image.SetSpacing((SPACING, SPACING))
    return image


def _truth(angle: float, mirrored: bool) -> sitk.AffineTransform:
    """Transform from the fixed to the moving image: mirrored about the centre, rotated and shifted."""
    truth = sitk.AffineTransform(2)
    truth.SetCenter((360.0, 300.0))
    if mirrored:
        truth.Scale((-1.0, 1.0))
    truth.Rotate(0, 1, np.radians(angle))
    truth.SetTranslation((130.0, -70.0))
    return truth


def _moved(fixed: sitk.Image, truth: sitk.Transform) -> sitk.Image:
    """The fixed image moved by `truth` onto a larger canvas."""
    canvas = sitk.Image(560, 500, sitk.sitkUInt8)
    canvas.SetSpacing((SPACING, SPACING))
    return sitk.Resample(fixed, canvas, truth.GetInverse(), sitk.sitkLinear, 0)


def _error(got: np.ndarray, truth: sitk.Transform) -> float:
    """Largest distance (physical units) between mapped points and where they belong."""
    expected = np.array([truth.TransformPoint(tuple(point)) for point in POINTS])
    return float(np.linalg.norm(got - expected, axis=1).max())


@pytest.mark.parametrize(("angle", "mirrored"), [(0, False), (70, False), (180, False), (25, True), (250, True)])
def test_start_is_found_for_any_rotation_and_mirroring(fixed: sitk.Image, angle: float, mirrored: bool) -> None:
    truth = _truth(angle, mirrored)

    matrix = estimate_initial_transform(_moved(fixed, truth), fixed)

    assert matrix is not None
    assert matrix.shape == (2, 3)
    # a few pixels of the thumbnails the search runs on; the registration that follows refines it
    assert _error(POINTS @ matrix[:, :2].T + matrix[:, 2], truth) < 15


def test_start_is_not_found_without_common_content(fixed: sitk.Image) -> None:
    blank = sitk.Image(300, 300, sitk.sitkUInt8)
    blank.SetSpacing((SPACING, SPACING))
    assert estimate_initial_transform(blank, fixed) is None

    rng = np.random.default_rng(1)
    noise = sitk.GetImageFromArray(rng.integers(0, 255, (300, 360), dtype=np.uint8))
    noise.SetSpacing((SPACING, SPACING))
    assert estimate_initial_transform(noise, fixed) is None


def test_tissue_mask_covers_the_tissue() -> None:
    yy, xx = np.mgrid[0:600, 0:900]
    tissue = (xx - 300) ** 2 / 200**2 + (yy - 280) ** 2 / 150**2 < 1
    rng = np.random.default_rng(0)
    image = sitk.GetImageFromArray((tissue * rng.integers(120, 255, tissue.shape)).astype(np.uint8))
    image.SetSpacing((0.5, 0.5))
    image.SetOrigin((10.0, 20.0))

    mask = tissue_mask(image)

    assert mask is not None
    assert (mask.GetSize(), mask.GetSpacing(), mask.GetOrigin()) == (image.GetSize(), (0.5, 0.5), (10.0, 20.0))
    array = sitk.GetArrayFromImage(mask).astype(bool)
    assert array[tissue].all()
    # the mask extends a little beyond the tissue, not over the whole image
    assert tissue.mean() < array.mean() < 1.5 * tissue.mean()


@pytest.mark.parametrize("value", [0, 200])
def test_tissue_mask_needs_tissue_and_background(value: int) -> None:
    assert tissue_mask(sitk.GetImageFromArray(np.full((300, 400), value, np.uint8))) is None


def test_pyramid_is_set_from_pixel_size() -> None:
    rigid = deepcopy(dict(Registration["rigid"].value))
    # 0.5 um/px target and 0.25 um/px source that finish at 2 um/px: 2000 x 1500 px in the finest level
    _set_pyramid(rigid, 2.0, MINIMUM_PYRAMID_SIZE, ((8000, 6000), 0.5), ((16000, 12000), 0.25))

    assert rigid["NumberOfResolutions"] == ["5"]
    assert rigid["FixedImagePyramidSchedule"][::2] == ["64", "32", "16", "8", "4"]
    assert rigid["MovingImagePyramidSchedule"][::2] == ["128", "64", "32", "16", "8"]
    # one pixel of each level
    assert rigid["MaximumStepLength"] == ["32.0", "16.0", "8.0", "4.0", "2.0"]
    assert rigid["ImageSampler"] == ["RandomCoordinate"]
    assert rigid["MaximumNumberOfIterations"] == ["500"]
    assert "GridSpacingSchedule" not in rigid
    # the preset itself is not modified
    assert Registration["rigid"].value["NumberOfResolutions"] == ["10"]


def test_pyramid_of_aligned_and_non_linear_models() -> None:
    affine = deepcopy(dict(Registration["affine"].value))
    _set_pyramid(affine, 2.0, PRE_ALIGNED_MINIMUM_PYRAMID_SIZE, ((8000, 6000), 0.5), ((8000, 6000), 0.5))
    assert affine["FixedImagePyramidSchedule"][::2] == ["16", "8", "4"]

    non_linear = deepcopy(dict(Registration["nl"].value))
    _set_pyramid(non_linear, 8.0, PRE_ALIGNED_MINIMUM_PYRAMID_SIZE, ((32000, 24000), 0.5), ((32000, 24000), 0.5))
    assert non_linear["FixedImagePyramidSchedule"][::2] == ["64", "32", "16"]
    # the grid of control points gets finer with the image
    assert non_linear["GridSpacingSchedule"][::2] == ["4", "2", "1"]

    # an image that is coarser than the requested pixel size is used as it is
    rigid = deepcopy(dict(Registration["rigid"].value))
    _set_pyramid(rigid, 2.0, MINIMUM_PYRAMID_SIZE, ((500, 400), 4.0), ((500, 400), 4.0))
    assert rigid["FixedImagePyramidSchedule"][::2] == ["4", "2", "1"]


def _registered_error(maps: list[dict], truth: sitk.Transform) -> float:
    sequence = TransformSequence(maps, [0] * len(maps))
    return _error(np.array([sequence.final_transform.TransformPoint(tuple(point)) for point in POINTS]), truth)


def test_registration_starts_from_the_overlap(fixed: sitk.Image, tmp_path: Path) -> None:
    truth = _truth(250, mirrored=True)
    moving = _moved(fixed, truth)
    model = [dict(Registration["rigid"].value)]

    # too far for an optimiser, which cannot mirror an image at all
    assert (
        _registered_error(register_2d_images(_wrapper(moving), _wrapper(fixed), model, tmp_path / "off"), truth) > 100
    )

    maps = register_2d_images(_wrapper(moving), _wrapper(fixed), model, tmp_path / "on", **OPTIONS)

    # the start comes back first, so the list is the complete transform
    assert len(maps) == 2
    assert list(maps[0]["Transform"]) == ["AffineTransform"]
    assert _registered_error(maps, truth) < 2


def test_given_start_is_not_searched_for(fixed: sitk.Image, tmp_path: Path) -> None:
    moving = _moved(fixed, _truth(0, mirrored=False))
    with patch("image2image_reg.elastix.registration_utils.estimate_initial_transform") as search:
        register_2d_images(
            _wrapper(moving),
            _wrapper(fixed),
            [dict(Registration["rigid"].value)],
            tmp_path,
            pre_aligned=True,
            auto_initialize=True,
        )
    search.assert_not_called()


def test_cli_passes_the_options() -> None:
    obj = MagicMock()
    with patch("image2image_reg.workflows.elastix.ElastixReg.from_path", return_value=obj):
        _register(
            "project.wsireg",
            histogram_match=False,
            max_registration_pixels=None,
            write_images=False,
            fmt="ome-tiff",
            write_registered=True,
            write_not_registered=False,
            write_attached=False,
            write_merged=False,
            remove_merged=False,
            original_size=True,
            as_uint8=False,
            **OPTIONS,
        )
    assert OPTIONS.items() <= obj.register.call_args.kwargs.items()


def test_workflow_passes_the_options(tmp_path: Path) -> None:
    obj = ElastixReg(name="test.wsireg", output_dir=tmp_path, cache=True, merge=True)
    obj.add_modality("source", get_test_file("ellipse_moving.tiff"), preprocessing=Preprocessing.basic())
    obj.add_modality("target", get_test_file("ellipse_target.tiff"), preprocessing=Preprocessing.basic())
    obj.add_registration_path("source", "target", transform=["rigid"])

    target = "image2image_reg.elastix.registration_utils.register_2d_images"
    with patch(target, wraps=register_2d_images) as register:
        obj.register(**OPTIONS)

    assert OPTIONS.items() <= register.call_args.kwargs.items()
    assert obj.is_registered
