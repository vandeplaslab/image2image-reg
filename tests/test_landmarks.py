"""Registrations that are started from, and constrained by, landmarks marked in both images."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import SimpleITK as sitk
import tifffile

from image2image_reg.cli.elastix import add_path_runner, export_runner, register_runner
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


@pytest.fixture
def initialization_only_parameters(tmp_path: Path) -> Path:
    """Keep the starting transform so the final mapping depends only on the landmarks."""
    params = tmp_path / "initialization-only.txt"
    pmap = {**Registration.rigid_test.value, "MaximumNumberOfIterations": ["0"]}
    params.write_text("\n".join(f'({key} "' + '" "'.join(values) + '")' for key, values in pmap.items()))
    return params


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
    # an equal weight ends within a few units of the landmarks; a much larger one can overshoot them
    assert 10 < register("weighted", landmark_weight=1.0) < 30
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
        obj.add_registration_path("source", "target", ["rigid", "affine"], landmarks=(line, line))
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


@pytest.mark.parametrize("model", ["rigid", "similarity"])
def test_linear_path_accepts_collinear_landmarks(tmp_path: Path, images: Path, model: str) -> None:
    target = np.array([(40.0, 40.0), (80.0, 80.0), (120.0, 120.0)])
    source = np.array([TRUTH.TransformPoint(point) for point in (target * SPACING).tolist()]) / SPACING
    obj = _project(tmp_path, images, transform=model, landmarks=(target, source))
    obj.register(preprocess_first=False)

    assert _max_error(obj.get_resampling_transform("source")) < 2


def test_cli_adds_path_with_landmarks(tmp_path: Path, images: Path) -> None:
    obj = _project(tmp_path, images)
    obj.save()
    path = save_landmarks(tmp_path / "landmarks.csv", TARGET_POINTS / SPACING, SOURCE_POINTS / SPACING)

    add_path_runner(str(obj.project_dir), "source", "target", None, ["rigid"], landmarks=str(path), landmark_weight=0.2)

    node = ElastixReg.from_path(obj.project_dir).registration_nodes[0]
    assert np.allclose(node["landmarks"][1], SOURCE_POINTS / SPACING)
    assert node["landmark_weight"] == 0.2


def test_edited_landmarks_invalidate_saved_registration_chain(
    tmp_path: Path, images: Path, initialization_only_parameters: Path
) -> None:
    obj = _project(tmp_path, images)
    for name in ("through", "independent"):
        obj.add_modality(name, images / "target.tiff", pixel_size=SPACING)
    params = initialization_only_parameters
    obj.add_registration_path("source", "target", params, through="through")
    obj.add_registration_path("independent", "target", params)
    points = TARGET_POINTS / SPACING
    obj.add_registration_path("through", "target", params)
    obj.register(preprocess_first=False, retry=False)

    def mapped(project: ElastixReg) -> tuple[float, float]:
        return project.get_resampling_transform("source").TransformPoint((200.0, 200.0))

    before = mapped(obj)
    obj.update_registration_path("through", "target", params, landmarks=(points, points + (4, -3)))
    assert obj.registration_pending
    assert "source" not in obj.transformations
    obj.save()

    reloaded = ElastixReg.from_path(obj.project_dir)
    assert reloaded.registration_pending
    assert set(reloaded.transformations) == {"independent"}
    reloaded.register(preprocess_first=False, retry=False)
    assert mapped(reloaded) == pytest.approx((before[0] + 8, before[1] - 6))
    assert mapped(ElastixReg.from_path(obj.project_dir)) == pytest.approx(mapped(reloaded))

    # Weight-only changes and removal of landmarks also invalidate the saved result.
    reloaded.update_registration_path(
        "through", "target", params, landmarks=(points, points + (4, -3)), landmark_weight=0.25
    )
    reloaded.rename_modality("through", "renamed")
    reloaded.save()
    assert ElastixReg.from_path(obj.project_dir).registration_pending
    reloaded.update_registration_path("renamed", "target", params)
    reloaded.save()
    assert ElastixReg.from_path(obj.project_dir).registration_pending


@pytest.mark.parametrize("delay_export", [False, True])
def test_cli_refreshes_outputs_after_landmark_edit(
    tmp_path: Path, images: Path, initialization_only_parameters: Path, delay_export: bool
) -> None:
    points = TARGET_POINTS / SPACING
    obj = _project(
        tmp_path, images, transform=initialization_only_parameters, landmarks=(points, SOURCE_POINTS / SPACING)
    )
    obj.save()
    paths = [str(obj.project_dir)]
    options = dict(write_not_registered=False, write_attached=False, write_merged=False)
    register_runner(paths, **options)
    preview = obj.overlap_dir / "overlap_source_to_target.png"
    (output,) = obj.image_dir.glob("*.ome.tiff")
    old_preview = preview.read_bytes()
    old_image = tifffile.imread(output)

    obj.update_registration_path(
        "source", "target", initialization_only_parameters, landmarks=(points, SOURCE_POINTS / SPACING + (14, 0))
    )
    obj.save()
    register_runner(paths, write_images=not delay_export, **options)
    assert preview.read_bytes() != old_preview
    if delay_export:
        np.testing.assert_array_equal(tifffile.imread(output), old_image)
        export_runner(paths, **options)
    assert not np.array_equal(tifffile.imread(output), old_image)

    output_times = (preview.stat().st_mtime_ns, output.stat().st_mtime_ns)
    register_runner(paths, **options)
    assert (preview.stat().st_mtime_ns, output.stat().st_mtime_ns) == output_times

    register_runner(paths, write_images=False, overwrite=True, **options)
    assert preview.stat().st_mtime_ns > output_times[0]
