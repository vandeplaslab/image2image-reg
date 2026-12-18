"""Registrations that start from a known alignment: an initial transform or a manual pre-alignment."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import itk
import numpy as np
import pytest
import SimpleITK as sitk
import tifffile

from image2image_reg.constants import PRE_ALIGNED_MINIMUM_PYRAMID_SIZE
from image2image_reg.elastix.registration import Registration
from image2image_reg.elastix.registration_utils import (
    _level_step_lengths,
    _pyramid_levels,
    _shorten_for_aligned_start,
    register_2d_images,
)
from image2image_reg.elastix.transform_sequence import TransformSequence
from image2image_reg.elastix.transformation_map import BASE_RIGID_TRANSFORM
from image2image_reg.models import BoundingBox, Preprocessing
from image2image_reg.workflows import ElastixReg
from image2image_reg.workflows import elastix as elastix_workflow
from image2image_reg.workflows.elastix import _is_pre_aligned, _without_alignment

SPACING = 2.0
CENTER = (360.0, 300.0)
# maps points of the fixed image to the moving image: far outside the capture range of an optimizer
TRUTH = sitk.Euler2DTransform(CENTER, np.radians(70), (120.0, -90.0))


def _wrapper(image: sitk.Image) -> SimpleNamespace:
    return SimpleNamespace(image=image, mask=None, release_image_data=lambda: None)


def _rigid(angle_deg: float, tx: float, ty: float, center: tuple[float, float] = CENTER) -> dict:
    """Elastix rigid transform; its values are numbers and it has no grid, like a freshly fitted transform."""
    tform = deepcopy(BASE_RIGID_TRANSFORM)
    tform["CenterOfRotationPoint"] = list(center)
    tform["TransformParameters"] = [np.radians(angle_deg), tx, ty]
    return tform


@pytest.fixture(scope="module")
def rotated_pair() -> tuple[sitk.Image, sitk.Image]:
    """Fixed image of blobs and the same blobs rotated and shifted on a larger canvas."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:300, 0:360]
    blobs = np.zeros((300, 360), np.float32)
    for _ in range(25):
        cy, cx, r = rng.uniform(30, 270), rng.uniform(30, 330), rng.uniform(5, 16)
        blobs += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
    fixed = sitk.GetImageFromArray((255 * blobs / blobs.max()).astype(np.uint8))
    fixed.SetSpacing((SPACING, SPACING))
    canvas = sitk.Image(520, 480, sitk.sitkUInt8)
    canvas.SetSpacing((SPACING, SPACING))
    return fixed, sitk.Resample(fixed, canvas, TRUTH.GetInverse(), sitk.sitkLinear, 0)


def _max_error(maps: list[dict]) -> float:
    """Largest distance (physical units) between the composed maps and the true transform."""
    sequence = TransformSequence(maps, [0] * len(maps))
    points = [(float(x), float(y)) for x in range(40, 700, 130) for y in range(40, 580, 110)]
    got = np.array([sequence.final_transform.TransformPoint(p) for p in points])
    return float(np.abs(got - np.array([TRUTH.TransformPoint(p) for p in points])).max())


@pytest.mark.parametrize(
    "initial_transform",
    [
        _rigid(66, 112.0, -84.0),
        # the same transform split in two: a translation followed by a rotation about the translated centre
        [_rigid(0, 112.0, -84.0), _rigid(66, 0, 0, center=(CENTER[0] + 112.0, CENTER[1] - 84.0))],
    ],
    ids=["single", "two-maps"],
)
def test_initial_transform_is_refined_and_returned(rotated_pair, tmp_path: Path, initial_transform) -> None:
    fixed, moving = rotated_pair
    n_initial = 1 if isinstance(initial_transform, dict) else len(initial_transform)

    maps = register_2d_images(
        _wrapper(moving),
        _wrapper(fixed),
        [dict(Registration["rigid"].value)],
        tmp_path,
        initial_transform=initial_transform,
    )

    # the initial maps come back first, on the grid of the fixed image, so the list is the complete transform
    assert len(maps) == n_initial + 1
    assert [int(v) for v in maps[0]["Size"]] == list(fixed.GetSize())
    assert [float(v) for v in maps[0]["Spacing"]] == [SPACING, SPACING]
    assert _max_error(maps[:n_initial]) > 20  # the start is close but clearly off
    assert _max_error(maps) < 2  # and elastix refined it instead of replacing it


def _start_translation(tmp_path: Path, **kwargs) -> tuple[float, float]:
    """Return the translation elastix starts from for a small moving canvas and a large target canvas."""
    pmap = itk.ParameterObject.New().GetDefaultParameterMap("translation", 1)
    pmap["MaximumNumberOfIterations"] = ["0"]
    tform = register_2d_images(
        _wrapper(sitk.GetImageFromArray(np.zeros((200, 240), np.uint8))),
        _wrapper(sitk.GetImageFromArray(np.zeros((400, 400), np.uint8))),
        [{key: list(value) for key, value in pmap.items()}],
        tmp_path,
        **kwargs,
    )
    return tuple(float(v) for v in tform[-1]["TransformParameters"])


def test_pre_aligned_starts_from_identity(tmp_path: Path) -> None:
    # without a known start elastix aligns the centres of the two canvases
    assert _start_translation(tmp_path / "auto") == pytest.approx((-80, -100), abs=1)
    assert _start_translation(tmp_path / "aligned", pre_aligned=True) == (0.0, 0.0)


def test_aligned_start_shortens_linear_pyramid() -> None:
    side = 8 * PRE_ALIGNED_MINIMUM_PYRAMID_SIZE
    assert _pyramid_levels(side, PRE_ALIGNED_MINIMUM_PYRAMID_SIZE) == 4

    rigid = deepcopy(dict(Registration["rigid"].value))
    assert _shorten_for_aligned_start(rigid, side, spacing=0.5)
    assert rigid["NumberOfResolutions"] == ["4"]
    # one pixel of each level, coarsest first, instead of the preset's 100 ... 1 um
    assert rigid["MaximumStepLength"] == ["4.0", "2.0", "1.0", "0.5"]
    # the preset itself is not modified
    assert Registration["rigid"].value["NumberOfResolutions"] == ["10"]


def test_aligned_start_keeps_non_linear_and_short_maps() -> None:
    non_linear = deepcopy(dict(Registration["nl"].value))
    assert not _shorten_for_aligned_start(non_linear, 2048, spacing=0.5)
    assert non_linear == Registration["nl"].value

    # a custom map that already has few resolutions keeps its own step lengths
    custom = deepcopy(dict(Registration["rigid"].value))
    custom.update(NumberOfResolutions=["2"], MaximumStepLength=["7", "3"])
    assert not _shorten_for_aligned_start(custom, 2048, spacing=0.5)
    assert custom["MaximumStepLength"] == ["7", "3"]


def test_level_step_lengths_follow_pyramid_schedule() -> None:
    pmap = {"NumberOfResolutions": ["3"], "ImagePyramidSchedule": ["16", "16", "4", "4", "1", "1"]}
    assert _level_step_lengths(pmap, spacing=0.5) == ["8.0", "2.0", "0.5"]


def test_is_pre_aligned() -> None:
    plain = Preprocessing.basic()
    translated = Preprocessing.basic(translate_x=5)
    assert _is_pre_aligned(translated, plain)
    assert _is_pre_aligned(plain, Preprocessing.basic(translate_y=-3))
    assert _is_pre_aligned(Preprocessing.basic(affine=np.eye(3)), None)
    # a rotation or a flip only fixes the orientation, the images are not overlaid yet
    assert not _is_pre_aligned(Preprocessing.basic(rotate_counter_clockwise=90, flip="h"), plain)
    assert not _is_pre_aligned(None, None)

    def cropped(x: int, **kwargs) -> Preprocessing:
        return Preprocessing.basic(use_crop=True, crop_bbox=BoundingBox(x=x, y=20, width=100, height=50), **kwargs)

    # a crop moves the origin of an image, so the overlay only holds when both images are cropped the same way
    assert _is_pre_aligned(cropped(10, translate_x=5), cropped(10))
    assert not _is_pre_aligned(cropped(10, translate_x=5), cropped(11))
    assert not _is_pre_aligned(cropped(10, translate_x=5), plain)


def _box_project(tmp_path: Path, cache: bool = True, **kwargs) -> ElastixReg:
    """Project of a box that sits at (299.5, 119.5) in the target and at (99.5, 59.5) in the moving image."""
    target = np.zeros((400, 400), np.uint8)
    target[100:140, 270:330] = 255
    moving = np.zeros((200, 240), np.uint8)
    moving[40:80, 70:130] = 255
    tifffile.imwrite(tmp_path / "target.tiff", target)
    tifffile.imwrite(tmp_path / "moving.tiff", moving)

    obj = ElastixReg(name="manual", output_dir=tmp_path, cache=cache)
    obj.add_modality("target", tmp_path / "target.tiff", preprocessing=Preprocessing.basic())
    # the content has to move by (+200, +60); the pre-processing translation is the inverse of that shift
    obj.add_modality(
        "moving",
        tmp_path / "moving.tiff",
        preprocessing=Preprocessing.basic(translate_x=-200, translate_y=-60, **kwargs),
    )
    obj.add_registration_path("moving", "target", "rigid")
    return obj


def _box_error(obj: ElastixReg) -> float:
    """Largest distance (pixels) between where the centre of the box is mapped to and where it is."""
    transform = obj.transformations["moving"]["full-transform-seq"].final_transform
    return float(np.abs(np.subtract(transform.TransformPoint((299.5, 119.5)), (99.5, 59.5))).max())


def _transformation_file(obj: ElastixReg) -> dict:
    return json.loads((obj.transformations_dir / "moving_to_target_transformations.json").read_text())


def test_without_alignment() -> None:
    assert _without_alignment(None) is None
    assert _without_alignment(Preprocessing.basic(rotate_counter_clockwise=90, flip="h")) is None

    deferred = _without_alignment(Preprocessing.basic(translate_x=5, translate_y=-3, flip="h"))
    assert (deferred.translate_x, deferred.translate_y, deferred.flip.value) == (0, 0, "h")
    assert _without_alignment(Preprocessing.basic(affine=np.eye(3), translate_x=5)).affine is None
    # the affine matrix is applied before a flip or a rotation, so only the translation can be left out
    deferred = _without_alignment(Preprocessing.basic(affine=np.eye(3), rotate_counter_clockwise=90, translate_x=5))
    assert deferred.affine is not None and deferred.translate_x == 0
    assert _without_alignment(Preprocessing.basic(affine=np.eye(3), flip="v")) is None

    # a crop, or a mask that is not transformed with the image, is defined in the aligned frame
    crop = {"use_crop": True, "crop_bbox": BoundingBox(x=10, y=20, width=100, height=50)}
    assert _without_alignment(Preprocessing.basic(translate_x=5, **crop)) is None
    mask = {"mask_bbox": BoundingBox(x=10, y=20, width=100, height=50)}
    assert _without_alignment(Preprocessing.basic(translate_x=5, transform_mask=False, **mask)) is None
    assert _without_alignment(Preprocessing.basic(translate_x=5, transform_mask=True, **mask)) is not None


def test_alignment_stays_in_the_image_of_a_target(tmp_path: Path) -> None:
    """Other images are registered to the aligned frame of a modality, so its alignment cannot be left out."""
    for name in ("a", "b", "c"):
        tifffile.imwrite(tmp_path / f"{name}.tiff", np.zeros((32, 32), np.uint8))
    obj = ElastixReg(name="chain", output_dir=tmp_path, cache=False)
    for name in ("a", "b", "c"):
        obj.add_modality(name, tmp_path / f"{name}.tiff", preprocessing=Preprocessing.basic(translate_x=5))
    obj.add_registration_path("b", "c", "rigid")
    obj.add_registration_path("a", "c", "rigid", through="b")

    assert obj._deferred_alignment("a").translate_x == 0
    assert obj._deferred_alignment("b") is None
    assert obj._deferred_alignment("c") is None


def test_workflow_starts_from_manual_translation(tmp_path: Path) -> None:
    """A source that was translated by hand onto the target is registered from there, without resampling it."""
    obj = _box_project(tmp_path)
    obj.register()

    assert _box_error(obj) < 2
    # the translation is the first transform of the registration instead of an initial transform of the image
    transforms = _transformation_file(obj)
    assert list(transforms) == ["000-to-target"]
    assert [float(v) for v in transforms["000-to-target"][0]["TransformParameters"]] == [0, -200, -60]
    assert transforms["000-to-target"][0]["Size"] == ["400", "400"]
    cached = [sitk.ReadImage(str(path)).GetSize() for path in obj.cache_dir.glob("moving_hash=*.tiff")]
    assert cached == [(240, 200)]

    # and the registered project is restored as it was saved
    loaded = ElastixReg.from_path(obj.project_dir)
    assert _box_error(loaded) == pytest.approx(_box_error(obj))
    loaded.save_transformations()
    assert _transformation_file(loaded) == transforms


def test_workflow_starts_from_manual_affine(rotated_pair, tmp_path: Path) -> None:
    """An affine matrix (yx, moving to target) starts the registration, however far it moves the image."""
    fixed, moving = rotated_pair
    tifffile.imwrite(tmp_path / "target.tiff", sitk.GetArrayFromImage(fixed))
    tifffile.imwrite(tmp_path / "moving.tiff", sitk.GetArrayFromImage(moving))
    # a manual fit that is close but clearly off, as a matrix in (y, x) order
    manual = sitk.Euler2DTransform(CENTER, np.radians(66), (112.0, -84.0)).GetInverse()
    matrix, offset = np.array(manual.GetMatrix()).reshape(2, 2), np.array(manual.GetTranslation())
    offset = offset + np.array(manual.GetCenter()) - matrix @ np.array(manual.GetCenter())
    affine = np.eye(3)
    affine[:2, :2], affine[:2, 2] = matrix[::-1, ::-1], offset[::-1]

    obj = ElastixReg(name="affine", output_dir=tmp_path, cache=False)
    obj.add_modality("target", tmp_path / "target.tiff", pixel_size=SPACING, preprocessing=Preprocessing.basic())
    obj.add_modality(
        "moving", tmp_path / "moving.tiff", pixel_size=SPACING, preprocessing=Preprocessing.basic(affine=affine)
    )
    obj.add_registration_path("moving", "target", "rigid")
    obj.register()

    transforms = obj.transformations["moving"]
    assert transforms["initial-moving"] is None
    maps = [transform.elastix_transform for transform in transforms["000-to-target"].transforms]
    assert [m["Transform"][0] for m in maps] == ["AffineTransform", "EulerTransform"]
    assert _max_error(maps[:1]) > 20
    assert _max_error(maps) < 2


@pytest.fixture
def resampled_alignment(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Resample the manual alignment into the image, which is what every project did before."""
    monkeypatch.setattr(elastix_workflow, "_without_alignment", lambda preprocessing: None)
    return monkeypatch


def test_project_with_resampled_alignment_is_restored(resampled_alignment, tmp_path: Path) -> None:
    obj = _box_project(tmp_path)
    obj.register()
    transforms = _transformation_file(obj)
    assert list(transforms) == ["initial-moving-00", "000-to-target"]
    error = _box_error(obj)
    assert error < 2
    resampled_alignment.undo()

    loaded = ElastixReg.from_path(obj.project_dir)
    assert loaded.is_registered
    assert _box_error(loaded) == pytest.approx(error)
    assert len(loaded.transformations["moving"]["initial-moving"].transforms) == 1
    # nothing is registered again and the transformations are written back as they were read
    loaded.register()
    loaded.save_transformations()
    assert _transformation_file(loaded) == transforms


def test_cache_with_resampled_alignment_is_not_reused(resampled_alignment, tmp_path: Path) -> None:
    """The alignment must not be applied twice when the cache holds an image it was resampled into."""
    obj = _box_project(tmp_path)
    obj.save()
    obj.preprocess()
    assert [sitk.ReadImage(str(p)).GetSize() for p in obj.cache_dir.glob("moving_hash=*.tiff")] == [(440, 260)]
    resampled_alignment.undo()

    loaded = ElastixReg.from_path(obj.project_dir)
    loaded.register()
    assert _box_error(loaded) < 2
    assert list(_transformation_file(loaded)) == ["000-to-target"]


def test_workflow_keeps_alignment_of_a_cropped_image(tmp_path: Path) -> None:
    """A crop is defined in the aligned frame, so the translation stays in the image and is still the start."""
    crop = {"use_crop": True, "crop_bbox": BoundingBox(x=200, y=50, width=200, height=150)}
    obj = _box_project(tmp_path, cache=False, **crop)
    obj.modalities["target"].preprocessing = Preprocessing.basic(**crop)
    obj.register()

    assert list(_transformation_file(obj)) == ["initial-moving-00", "initial-moving-01", "000-to-target"]
    # the box is at (99.5, 69.5) of the crop
    transform = obj.transformations["moving"]["full-transform-seq"].final_transform
    assert transform.TransformPoint((99.5, 69.5)) == pytest.approx((99.5, 59.5), abs=2)
