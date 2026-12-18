"""Registrations that are started from, and constrained by, landmarks marked in both images."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import SimpleITK as sitk
import tifffile

from image2image_reg.cli.elastix import add_path_runner
from image2image_reg.elastix.registration import Registration
from image2image_reg.elastix.registration_utils import _landmark_model, landmark_transform, register_2d_images
from image2image_reg.elastix.transform_sequence import TransformSequence
from image2image_reg.models import BoundingBox, Preprocessing
from image2image_reg.workflows import ElastixReg
from image2image_reg.workflows.fiducial import save_landmarks

SPACING = 2.0
CENTER = (360.0, 300.0)
# maps points of the target image to the source image: far outside the capture range of an optimizer
TRUTH = sitk.Euler2DTransform(CENTER, np.radians(70), (120.0, -90.0))
# the same landmarks in physical units of the target and (through TRUTH) of the source
TARGET_POINTS = np.array([(100.0, 100.0), (600.0, 120.0), (350.0, 500.0), (150.0, 450.0)])
SOURCE_POINTS = np.array([TRUTH.TransformPoint(point) for point in TARGET_POINTS.tolist()])
# clicks that miss the landmark by a pixel or two
CLICK_ERROR = np.array([(2.0, -4.0), (-4.0, 2.0), (2.0, 2.0), (-2.0, -2.0)])


def _blobs() -> sitk.Image:
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:300, 0:360]
    blobs = np.zeros((300, 360), np.float32)
    for _ in range(25):
        cy, cx, r = rng.uniform(30, 270), rng.uniform(30, 330), rng.uniform(5, 16)
        blobs += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
    image = sitk.GetImageFromArray((255 * blobs / blobs.max()).astype(np.uint8))
    image.SetSpacing((SPACING, SPACING))
    return image


def _moved(fixed: sitk.Image, truth: sitk.Transform) -> sitk.Image:
    """The content of `fixed` moved by `truth` on a larger canvas."""
    canvas = sitk.Image(520, 480, sitk.sitkUInt8)
    canvas.SetSpacing((SPACING, SPACING))
    return sitk.Resample(fixed, canvas, truth.GetInverse(), sitk.sitkLinear, 0)


@pytest.fixture(scope="module")
def images(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Directory with a target image, the same content rotated and shifted, and that source mirrored."""
    path = tmp_path_factory.mktemp("images")
    fixed = _blobs()
    moving = sitk.GetArrayFromImage(_moved(fixed, TRUTH))
    tifffile.imwrite(path / "target.tiff", sitk.GetArrayFromImage(fixed))
    tifffile.imwrite(path / "source.tiff", moving)
    tifffile.imwrite(path / "mirrored.tiff", moving[:, ::-1])
    return path


def _wrapper(image: sitk.Image) -> SimpleNamespace:
    return SimpleNamespace(image=image, mask=None, release_image_data=lambda: None)


def _max_error(transform: sitk.Transform, truth: sitk.Transform = TRUTH) -> float:
    """Largest distance (physical units) between a transform and the true one."""
    points = [(float(x), float(y)) for x in range(40, 700, 130) for y in range(40, 580, 110)]
    got = np.array([transform.TransformPoint(p) for p in points])
    return float(np.linalg.norm(got - np.array([truth.TransformPoint(p) for p in points]), axis=1).max())


def _final(maps: list[dict]) -> sitk.Transform:
    return TransformSequence(maps, [0] * len(maps)).final_transform


def test_landmark_transform_fits_the_model() -> None:
    for model in ("rigid", "similarity", "affine"):
        assert _max_error(_final([landmark_transform(TARGET_POINTS, SOURCE_POINTS, model)])) < 1e-6
    # two pairs are enough for a rotation, a scale and a shift
    assert _max_error(_final([landmark_transform(TARGET_POINTS[:2], SOURCE_POINTS[:2])])) < 1e-6

    # click errors become scale and shear in an affine fit, but not in a rigid one
    noisy = SOURCE_POINTS + CLICK_ERROR

    def linear(model: str) -> np.ndarray:
        parameters = landmark_transform(TARGET_POINTS, noisy, model)["TransformParameters"]
        return np.array(parameters[:4], dtype=float).reshape(2, 2)

    assert np.allclose(linear("rigid") @ linear("rigid").T, np.eye(2))
    assert not np.allclose(linear("affine") @ linear("affine").T, np.eye(2), atol=1e-4)
    assert _landmark_model([dict(Registration["rigid"].value)]) == "rigid"
    assert _landmark_model([dict(Registration["rigid"].value), dict(Registration["affine"].value)]) == "affine"
    assert _landmark_model([dict(Registration["rigid"].value), dict(Registration["nl"].value)]) == "affine"

    # three or more pairs also describe a mirrored image
    mirrored = SOURCE_POINTS * (-1, 1) + (1000, 0)
    tform = _final([landmark_transform(TARGET_POINTS, mirrored)])
    assert np.allclose([tform.TransformPoint(p) for p in TARGET_POINTS.tolist()], mirrored)

    with pytest.raises(ValueError, match="at least 2"):
        landmark_transform(TARGET_POINTS[:1], SOURCE_POINTS[:1])


def test_landmark_weight_pulls_registration_to_landmarks(tmp_path: Path) -> None:
    """Landmarks that are 20 off only set the start without a weight and pull the result with one."""
    truth = sitk.Euler2DTransform(CENTER, np.radians(8), (30.0, -24.0))
    fixed = _blobs()
    moving = _moved(fixed, truth)
    biased = np.array([truth.TransformPoint(p) for p in TARGET_POINTS.tolist()]) + np.array([20.0, 0.0])

    def register(name: str, **kwargs) -> float:
        maps = register_2d_images(
            _wrapper(moving),
            _wrapper(fixed),
            [dict(Registration["rigid"].value)],
            tmp_path / name,
            landmarks=(TARGET_POINTS, biased),
            **kwargs,
        )
        return _max_error(_final(maps), truth)

    assert register("unweighted") < 1
    assert not (tmp_path / "unweighted" / "landmarks_target.txt").exists()
    assert 5 < register("weighted", landmark_weight=10.0) < 25
    assert (tmp_path / "weighted" / "landmarks_source.txt").read_text().splitlines()[:2] == ["point", "4"]


def _project(tmp_path: Path, images: Path, source: str = "source", **kwargs) -> ElastixReg:
    obj = ElastixReg(name="landmarks", output_dir=tmp_path, cache=False)
    obj.add_modality("target", images / "target.tiff", pixel_size=SPACING, preprocessing=kwargs.pop("target", None))
    obj.add_modality("source", images / f"{source}.tiff", pixel_size=SPACING, preprocessing=kwargs.pop("pre", None))
    obj.add_registration_path("source", "target", kwargs.pop("transform", "rigid"), **kwargs)
    return obj


def test_workflow_starts_from_landmarks(tmp_path: Path, images: Path) -> None:
    """Pixel landmarks with a click error start a registration that cannot be found without them."""
    landmarks = (TARGET_POINTS / SPACING, (SOURCE_POINTS + CLICK_ERROR) / SPACING)
    obj = _project(tmp_path, images, pre=Preprocessing.basic(), target=Preprocessing.basic(), landmarks=landmarks)
    obj.register()

    transforms = obj.transformations["source"]
    assert transforms["initial-source"] is None
    maps = [transform.elastix_transform for transform in transforms["000-to-target"].transforms]
    assert [m["Transform"][0] for m in maps] == ["AffineTransform", "EulerTransform"]
    assert _max_error(_final(maps[:1])) > 2  # the fit carries the click errors
    assert _max_error(transforms["full-transform-seq"].final_transform) < 2

    # the landmarks are kept with the project
    loaded = ElastixReg.from_path(obj.project_dir)
    node = loaded.registration_nodes[0]
    assert np.allclose(node["landmarks"][0], landmarks[0])
    assert np.allclose(node["landmarks"][1], landmarks[1])
    assert node["landmark_weight"] == 0.0


def test_workflow_landmarks_follow_the_preprocessing(tmp_path: Path, images: Path) -> None:
    """Landmarks are marked in the images as they are, also when those are flipped or cropped before registering."""
    crop = BoundingBox(x=40, y=20, width=640, height=560)
    mirrored = SOURCE_POINTS * (-1, 1) + ((520 - 1) * SPACING, 0)  # where the landmarks are in the mirrored file
    obj = _project(
        tmp_path,
        images,
        source="mirrored",
        pre=Preprocessing.basic(flip="h"),
        target=Preprocessing.basic(use_crop=True, crop_bbox=crop),
        transform=["rigid", "affine"],
        landmarks=(TARGET_POINTS / SPACING, (mirrored + CLICK_ERROR) / SPACING),
        landmark_weight=0.1,
    )
    obj.register()

    # the complete transform maps the cropped target onto the mirrored file
    final = obj.transformations["source"]["full-transform-seq"].final_transform
    points = np.array([(float(x), float(y)) for x in range(60, 640, 130) for y in range(40, 560, 110)])
    truth = np.array([TRUTH.TransformPoint(p) for p in (points + np.array([crop.x[0], crop.y[0]])).tolist()])
    truth = truth * (-1, 1) + ((520 - 1) * SPACING, 0)
    got = np.array([final.TransformPoint(p) for p in points.tolist()])
    assert np.linalg.norm(got - truth, axis=1).max() < 2

    loaded = ElastixReg.from_path(obj.project_dir)
    assert loaded.registration_nodes[0]["landmark_weight"] == 0.1


def test_landmarks_replace_manual_translation(tmp_path: Path, images: Path) -> None:
    """A manual translation that is far off is not used when the path has landmarks."""
    obj = _project(
        tmp_path,
        images,
        pre=Preprocessing.basic(translate_x=400, translate_y=-300),
        target=Preprocessing.basic(),
        landmarks=(TARGET_POINTS / SPACING, SOURCE_POINTS / SPACING),
    )
    obj.register()
    assert _max_error(obj.transformations["source"]["full-transform-seq"].final_transform) < 2


def test_invalid_landmarks_are_rejected(tmp_path: Path, images: Path) -> None:
    obj = _project(tmp_path, images)
    with pytest.raises(ValueError, match="paired"):
        obj.add_registration_path("source", "target", "rigid", landmarks=(TARGET_POINTS, SOURCE_POINTS[:3]))
    with pytest.raises(ValueError, match="at least 2"):
        obj.add_registration_path("source", "target", "rigid", landmarks=(TARGET_POINTS[:1], SOURCE_POINTS[:1]))
    with pytest.raises(ValueError, match="collinear"):
        line = np.array([(0.0, 0.0), (10.0, 10.0), (20.0, 20.0)])
        obj.add_registration_path("source", "target", "rigid", landmarks=(line, line))
    with pytest.raises(ValueError, match="negative"):
        obj.add_registration_path(
            "source", "target", "rigid", landmarks=(TARGET_POINTS, SOURCE_POINTS), landmark_weight=-1
        )
    # a failed update leaves the path as it was
    assert obj.registration_nodes[0]["landmarks"] is None

    # updating a path without landmarks removes them
    obj.add_registration_path("source", "target", "rigid", landmarks=(TARGET_POINTS, SOURCE_POINTS))
    assert len(obj.registration_nodes[0]["landmarks"][0]) == 4
    obj.update_registration_path("source", "target", "rigid")
    assert obj.registration_nodes[0]["landmarks"] is None


def test_cli_adds_path_with_landmarks(tmp_path: Path, images: Path) -> None:
    obj = _project(tmp_path, images)
    obj.save()
    path = save_landmarks(tmp_path / "landmarks.csv", TARGET_POINTS / SPACING, SOURCE_POINTS / SPACING)

    add_path_runner(str(obj.project_dir), "source", "target", None, ["rigid"], landmarks=str(path), landmark_weight=0.2)

    node = ElastixReg.from_path(obj.project_dir).registration_nodes[0]
    assert np.allclose(node["landmarks"][1], SOURCE_POINTS / SPACING)
    assert node["landmark_weight"] == 0.2
