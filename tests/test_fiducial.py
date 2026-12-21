"""Exercise fiducial registration through its Python and command-line entry points."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest
import tifffile
from click.testing import CliRunner

from image2image_reg.cli import cli
from image2image_reg.fiducial import _fit_spline
from image2image_reg.workflows.fiducial import (
    FiducialImage,
    FiducialTransform,
    LandmarkFit,
    _Grid,
    _temporary_path,
    detect_landmarks,
    fit_landmarks,
    load_landmarks,
    register_fiducial,
    save_landmarks,
)

if TYPE_CHECKING:
    from image2image_reg.fiducial import Detector, LinearModel, Matcher, NonlinearModel, Selection


def _pyramid(path: Path, image: np.ndarray) -> None:
    with tifffile.TiffWriter(path, ome=True) as writer:
        writer.write(image, tile=(64, 64), subifds=1, metadata={"axes": "YX"})
        writer.write(
            cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), tile=(64, 64), subfiletype=1
        )


@pytest.fixture
def slides(tmp_path: Path) -> tuple[Path, Path, Path, np.ndarray]:
    rng = np.random.default_rng(42)
    image = np.full((384, 512), 28, dtype=np.uint8)
    for x, y, radius, value in rng.integers([20, 20, 2, 45], [492, 364, 13, 255], size=(700, 4)):
        cv2.circle(image, (int(x), int(y)), int(radius), int(value), -1)
    image = cv2.GaussianBlur(image, (3, 3), 0.6)
    matrix = cv2.getRotationMatrix2D((256, 192), 12, 0.87)
    matrix[:, 2] += [15, -12]
    reference, moving, blank = (tmp_path / f"{name}.ome.tif" for name in ("reference", "moving", "blank"))
    _pyramid(reference, image)
    _pyramid(moving, cv2.warpAffine(image, matrix, (512, 384)))
    _pyramid(blank, np.zeros_like(image))
    return reference, moving, blank, matrix


@pytest.mark.parametrize(
    ("detector", "matcher", "selection", "model"),
    [
        ("sift", "ratio", "neighborhood", "affine"),
        ("orb", "mutual", "ransac", "similarity"),
    ],
)
def test_fiducial_batch(
    slides: tuple[Path, Path, Path, np.ndarray],
    tmp_path: Path,
    detector: Detector,
    matcher: Matcher,
    selection: Selection,
    model: LinearModel,
) -> None:
    reference, moving, blank, matrix = slides
    output = tmp_path / "registration"
    results = register_fiducial(
        FiducialImage(reference, spacing=(0.6, 0.6)),
        [blank, FiducialImage(moving, spacing=(0.47, 0.47)), FiducialImage(moving, spacing=(0.47, 0.47))],
        output,
        detector=detector,
        matcher=matcher,
        selection=selection,
        model=model,
        max_side=256,
        export=True,
        tile_size=64,
    )
    assert results[0].error and results[0].transform is None
    assert all(result.error is None for result in results[1:])
    assert results[1].transform != results[2].transform
    report = json.loads((output / "fiducial-report.json").read_text())
    assert report["reference_seconds"] > 0
    assert len(report["results"]) == 3
    transform = FiducialTransform.load(results[1].transform)
    points = np.array([[75, 58], [70, 260], [375, 221], [443, 119], [400, 310]])
    np.testing.assert_allclose(
        transform.map_reference_points(points), points @ matrix[:, :2].T + matrix[:, 2], atol=1.5
    )
    exported = tifffile.imread(results[1].registered_image)
    original = tifffile.imread(reference)
    np.testing.assert_equal(exported.shape, original.shape)
    assert np.abs(exported[45:-45, 70:-70].astype(float) - original[45:-45, 70:-70]).mean() < 12
    assert "fine" in results[1].landmarks.read_text()
    second = tmp_path / "second.ome.tif"
    cli_result = CliRunner().invoke(
        cli,
        [
            "fiducial",
            "apply",
            str(moving),
            "--transform",
            str(results[1].transform),
            "--output",
            str(second),
            "--tile_size",
            "64",
        ],
    )
    assert cli_result.exit_code == 0, cli_result.output
    np.testing.assert_array_equal(tifffile.imread(second), exported)


@pytest.mark.parametrize("model", ["bspline", "tps"])
def test_fiducial_spline_improves_held_out_error_and_roundtrips(tmp_path: Path, model: NonlinearModel) -> None:
    from image2image_reg.fiducial import _ThinPlateSpline

    rng = np.random.default_rng(16)
    extent = np.array([400.0, 330.0])
    affine = np.array([[1.1, 0.03, 30.0], [-0.05, 0.96, -8.0]])

    def deform(points: np.ndarray) -> np.ndarray:
        uv = points / extent
        displacement = np.column_stack((15 * np.sin(uv[:, 1] * np.pi), 12 * np.sin(uv[:, 0] * np.pi)))
        return (points + displacement) @ affine[:, :2].T + affine[:, 2]

    points = rng.uniform([0, 0], extent, size=(240, 2))
    spline, reason = _fit_spline(points, deform(points), affine, extent, model)
    assert spline is not None, reason
    grid = _Grid((401, 331), (1.0, 1.0))
    if isinstance(spline, _ThinPlateSpline):
        assert model == "tps"
        assert len(spline.reference) == 128
        transform = FiducialTransform("affine", grid, grid, affine, tps=spline)
    else:
        assert model == "bspline"
        transform = FiducialTransform("affine", grid, grid, affine, spline)
    control = FiducialTransform("affine", grid, grid, affine)
    unseen = rng.uniform([10, 10], extent - 10, size=(100, 2))
    restored = FiducialTransform.load(transform.save(tmp_path / "nonlinear.json"))
    fitted = restored.map_reference_points(unseen)
    np.testing.assert_allclose(fitted, transform.map_reference_points(unseen))
    if model == "bspline":
        np.testing.assert_allclose(fitted, [restored.as_sitk().TransformPoint(p) for p in unseen])
    else:
        with pytest.raises(ValueError, match="SimpleITK equivalent"):
            restored.as_sitk()
    baseline = np.linalg.norm(control.map_reference_points(unseen) - deform(unseen), axis=1)
    corrected = np.linalg.norm(fitted - deform(unseen), axis=1)
    assert np.percentile(corrected, 95) < np.percentile(baseline, 95) / 4


def test_tps_export_uses_saved_map_across_tiles(tmp_path: Path) -> None:
    from image2image_reg.fiducial import _ThinPlateSpline

    grid = _Grid((67, 55), (0.25, 0.6))
    points = np.array([[0, 0], [15, 0], [0, 30], [15, 30], [7, 15]], dtype=float)
    displacement = np.array([[0, 0], [0.3, 0.5], [0.1, 0.2], [0, 0.1], [1.0, -0.5]])
    tps = _ThinPlateSpline(points, displacement, 30, 0.001)
    transform = FiducialTransform("affine", grid, grid, np.eye(2, 3), tps=tps)
    transform_file = transform.save(tmp_path / "tps.transform.json")
    yy, xx = np.mgrid[:55, :67]
    moving = tmp_path / "source.ome.tif"
    tifffile.imwrite(moving, (xx + yy * 2).astype(np.float32), ome=True, tile=(16, 16))

    output = tmp_path / "registered.ome.tif"
    result = CliRunner().invoke(
        cli,
        [
            "fiducial",
            "apply",
            str(moving),
            "--transform",
            str(transform_file),
            "--output",
            str(output),
            "--tile_size",
            "16",
        ],
    )
    assert result.exit_code == 0, result.output
    alternate = transform.export(moving, tmp_path / "alternate.ome.tif", tile_size=64)
    image = tifffile.imread(output)
    np.testing.assert_allclose(image, tifffile.imread(alternate), atol=1e-5)
    mapped = transform.map_reference_points(np.column_stack((xx.ravel(), yy.ravel()))).reshape(55, 67, 2)
    expected = mapped[..., 0] + mapped[..., 1] * 2
    np.testing.assert_allclose(image[3:-3, 5:-5], expected[3:-3, 5:-5], atol=1e-5)


def test_fiducial_export_preserves_rgb_extra_sample_and_reference_spacing(tmp_path: Path) -> None:
    rng = np.random.default_rng(16)
    rgba = rng.integers(0, 256, (41, 47, 4), dtype=np.uint8)
    moving = tmp_path / "rgba.ome.tif"
    tifffile.imwrite(moving, rgba, ome=True, photometric="rgb", extrasamples=("unassalpha",))
    grid = _Grid((47, 41), (0.25, 0.5))
    transform = FiducialTransform("affine", grid, grid, np.eye(2, 3))
    output = transform.export(moving, tmp_path / "registered.ome.tif", tile_size=32)
    with tifffile.TiffFile(output) as image:
        np.testing.assert_array_equal(image.asarray(), rgba)
        assert image.pages[0].extrasamples == (tifffile.EXTRASAMPLE.UNASSALPHA,)
        assert 'PhysicalSizeX="0.25"' in image.ome_metadata
        assert 'PhysicalSizeY="0.5"' in image.ome_metadata


def _fit(reference: np.ndarray, moving: np.ndarray, **kwargs: object) -> LandmarkFit:
    return fit_landmarks(
        reference,
        moving,
        reference_size=(401, 331),
        reference_spacing=(0.5, 0.5),
        moving_size=(450, 380),
        moving_spacing=(0.4, 0.4),
        **kwargs,
    )


@pytest.mark.parametrize("model", ["affine", "similarity"])
def test_fit_landmarks_recovers_linear_map(model: LinearModel) -> None:
    angle = np.deg2rad(7)
    linear = 1.1 * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    if model == "affine":
        linear = linear @ np.array([[1.0, 0.1], [0.0, 0.9]])
    reference = np.array([[20, 30], [350, 40], [60, 300], [380, 310], [200, 160]], dtype=float)
    # Moving pixels from reference pixels through physical space.
    moving = ((reference * 0.5) @ linear.T + [12.0, -5.0]) / 0.4
    result = _fit(reference, moving, model=model)
    assert result.warning is None
    assert result.transform.tps is None and result.transform.spline is None
    np.testing.assert_allclose(result.errors, 0, atol=1e-6)
    np.testing.assert_allclose(
        result.transform.map_reference_points([[100, 100]]), ([[50, 50]] @ linear.T + [12, -5]) / 0.4
    )


@pytest.mark.parametrize("model", ["affine", "similarity"])
def test_fit_landmarks_linear_part_matches_i2r_estimate(model: LinearModel) -> None:
    from skimage.transform import estimate_transform

    rng = np.random.default_rng(3)
    reference = rng.uniform(0, 330, (9, 2))
    moving = reference @ [[0.9, 0.15], [-0.2, 1.1]] + [30, -20] + rng.normal(0, 4, (9, 2))
    result = _fit(reference, moving, model=model)
    # image2image projects re-estimate moving -> fixed from YX pixel landmarks with scikit-image
    expected = estimate_transform(model, moving[:, ::-1], reference[:, ::-1])
    mapped = result.transform.map_reference_points(reference)
    np.testing.assert_allclose(expected(mapped[:, ::-1])[:, ::-1], reference, atol=1e-8)


def test_fit_landmarks_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="paired"):
        _fit(np.zeros((3, 2)), np.zeros((4, 2)))
    with pytest.raises(ValueError, match="at least 3"):
        _fit(np.array([[0, 0], [10, 0]]), np.array([[0, 0], [10, 0]]))
    collinear = np.array([[0, 0], [10, 10], [20, 20], [30, 30]], dtype=float)
    with pytest.raises(ValueError, match="degenerate"):
        _fit(collinear, collinear)


def test_fit_landmarks_tps_corrects_local_deformation(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    reference = rng.uniform([10, 10], [390, 320], size=(20, 2))
    moving = (reference * 0.5 + [5, 3]) / 0.4
    moving[7] += [6, -4]  # one locally displaced landmark
    linear = _fit(reference, moving)
    warped = _fit(reference, moving, nonlinear_model="tps")
    assert warped.transform.tps is not None
    assert warped.errors.max() < 0.5
    assert linear.errors.max() > 3
    restored = FiducialTransform.load(warped.transform.save(tmp_path / "tps.json"))
    np.testing.assert_allclose(
        restored.map_reference_points(reference), warped.transform.map_reference_points(reference)
    )


def test_fit_landmarks_needs_enough_pairs_for_nonlinear() -> None:
    reference = np.array([[20, 30], [350, 40], [60, 300], [380, 310]], dtype=float)
    result = _fit(reference, reference, nonlinear_model="bspline")
    assert result.transform.spline is None
    assert "at least 24" in result.warning


def test_landmark_csv_roundtrip_and_workflow_output(
    slides: tuple[Path, Path, Path, np.ndarray], tmp_path: Path
) -> None:
    reference_px = np.array([[1.5, 2.0], [30.0, 4.0], [7.0, 50.25]])
    moving_px = reference_px + 1
    path = save_landmarks(tmp_path / "edited.landmarks.csv", reference_px, moving_px, errors=[0.1, 0.2, 0.3])
    loaded_reference, loaded_moving = load_landmarks(path)
    np.testing.assert_array_equal(loaded_reference, reference_px)
    np.testing.assert_array_equal(loaded_moving, moving_px)

    reference, moving, _, matrix = slides
    (result,) = register_fiducial(reference, [moving], tmp_path / "batch", max_side=256)
    loaded_reference, loaded_moving = load_landmarks(result.landmarks)
    assert len(loaded_reference) >= 3
    np.testing.assert_allclose(loaded_moving, loaded_reference @ matrix[:, :2].T + matrix[:, 2], atol=3)
    other = tmp_path / "other.csv"
    other.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="not a landmarks CSV"):
        load_landmarks(other)


def test_detect_landmarks_returns_matched_pixel_pairs(slides: tuple[Path, Path, Path, np.ndarray]) -> None:
    reference, moving, _, matrix = slides
    reference_px, moving_px = detect_landmarks(reference, moving, max_side=256, max_landmarks=40)
    assert 3 <= len(reference_px) <= 40
    np.testing.assert_allclose(moving_px, reference_px @ matrix[:, :2].T + matrix[:, 2], atol=3)
    fit = fit_landmarks(
        reference_px,
        moving_px,
        reference_size=(512, 384),
        reference_spacing=(1.0, 1.0),
        moving_size=(512, 384),
        moving_spacing=(1.0, 1.0),
        nonlinear_model="tps",
    )
    assert fit.transform.tps is not None


def test_temporary_path_is_a_file_next_to_target_and_is_removed(tmp_path: Path) -> None:
    target = tmp_path / "out.landmarks.csv"
    with pytest.raises(RuntimeError), _temporary_path(target) as temporary:
        temporary.write_text("partial", encoding="utf-8")
        raise RuntimeError
    assert temporary.parent == tmp_path
    assert temporary.name.endswith(target.name)
    assert not list(tmp_path.iterdir())

    save_landmarks(target, [[0.0, 0.0]], [[1.0, 1.0]])
    assert [p.name for p in tmp_path.iterdir()] == [target.name]
