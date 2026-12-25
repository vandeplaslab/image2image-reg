"""Test the headless registration of serial sections."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
import tifffile
from loguru import logger
from scipy.ndimage import gaussian_filter, map_coordinates

from image2image_reg.elastix.tiles import resample_region
from image2image_reg.models import Preprocessing
from image2image_reg.workflows.serial import (
    SerialSection,
    _invert_deformable,
    load_serial_transform,
    read_serial_manifest,
    register_serial_sections,
    serial_registration_paths,
)

# side of the square tissue area, in um
EXTENT = 512.0
# positions in the reference, away from the borders of all sections
POINTS = np.stack(np.meshgrid([130.0, 256.0, 380.0], [150.0, 240.0, 370.0]), axis=-1).reshape(-1, 2)


@pytest.mark.parametrize(
    ("numbers", "reference", "leaves", "expected"),
    [
        ([4, 1, 3, 2], 2, (), {1: None, 3: None, 4: 3}),
        ([1, 2, 3], 1, (), {2: None, 3: 2}),
        ([1, 2, 3], 3, (), {1: 2, 2: None}),
        # section 5 skips the leaf next to the reference
        ([1, 2, 3, 4, 5], 3, (4,), {1: 2, 2: None, 4: None, 5: None}),
        # equally near links: the one on the side of the reference
        ([1, 3, 4, 5], 1, (4,), {3: None, 4: 3, 5: 3}),
        ([3, 4, 5, 8], 8, (4,), {3: 5, 4: 5, 5: None}),
        # the nearest link wins over the side of the reference
        ([1, 2, 6, 7], 1, (6,), {2: None, 6: 7, 7: 2}),
        # neighbouring leaves and leaves at the end of the stack
        ([1, 2, 3, 4, 5], 3, (1, 2, 5), {1: None, 2: None, 4: None, 5: 4}),
        ([1, 2, 3], 2, (1, 2, 3), {1: None, 3: None}),
    ],
)
def test_registration_paths(numbers, reference, leaves, expected):
    paths = serial_registration_paths(numbers, reference, leaves)
    assert {source: through for source, _, through in paths} == expected
    assert len(paths) == len(numbers) - 1
    assert {target for _, target, _ in paths} == {reference}


@pytest.mark.parametrize(
    ("numbers", "reference", "leaves", "message"),
    [
        ([1, 2, 3], 2, (2,), "cannot be a leaf"),
        ([1, 2, 3], 4, (), "not in the stack"),
        ([1, 2, 3], 2, (5,), "not in the stack"),
        ([1, 2, 2], 1, (), "unique"),
        ([0, 1], 1, (), "positive"),
    ],
)
def test_registration_paths_rejects_invalid_stack(numbers, reference, leaves, message):
    with pytest.raises(ValueError, match=message):
        serial_registration_paths(numbers, reference, leaves)


def _make_tissue(size: int = 512) -> np.ndarray:
    """Return an asymmetric, textured piece of tissue on a dark background, with one pixel per um."""
    y, x = np.mgrid[:size, :size] / size
    tissue = (((x - 0.45) / 0.3) ** 2 + ((y - 0.5) / 0.22) ** 2 < 1) | (
        ((x - 0.7) / 0.12) ** 2 + ((y - 0.3) / 0.1) ** 2 < 1
    )
    texture = gaussian_filter(np.random.default_rng(0).random((size, size)), 10)
    texture = (texture - texture.min()) / np.ptp(texture)
    return gaussian_filter(np.where(tissue, 0.4 + 0.6 * texture, 0.02), 1.5)


TISSUE = _make_tissue()


def _tissue(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the intensity (0-1) of the tissue at positions in um."""
    return map_coordinates(TISSUE, [y, x], order=1, mode="nearest")


def _rigid(angle: float, x: float, y: float) -> sitk.Euler2DTransform:
    """Return the true output-to-source transform of a section."""
    return sitk.Euler2DTransform((EXTENT / 2, EXTENT / 2), angle, (x, y))


def _render(transform: sitk.Transform, pixel_size: float) -> np.ndarray:
    """Return the section image that `transform` registers to the tissue."""
    size = int(EXTENT / pixel_size)
    y, x = np.mgrid[:size, :size] * pixel_size
    inverse = transform.GetInverse()
    points = np.array([inverse.TransformPoint(point) for point in np.c_[x.ravel(), y.ravel()].tolist()])
    return _tissue(points[:, 0], points[:, 1]).reshape(size, size)


def _apply(transform: sitk.Transform, points: np.ndarray) -> np.ndarray:
    return np.array([transform.TransformPoint(point) for point in points.tolist()])


def _error(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.linalg.norm(first - second, axis=1).max())


TRUTH = {
    1: _rigid(0.06, 22, -14),
    2: _rigid(0.03, 12, -6),
    3: _rigid(0.0, 0, 0),
    4: _rigid(-0.04, -10, 9),
    5: _rigid(-0.05, -16, 12),
}


@pytest.fixture(scope="module")
def sections(tmp_path_factory) -> list[SerialSection]:
    """Return uint8 and uint16, single and multi-channel, and RGB sections and an inverted, coarser float leaf."""
    directory = tmp_path_factory.mktemp("sections")
    sections = []
    for number, truth in TRUTH.items():
        pixel_size = 8.0 if number == 4 else 2.0
        image = _render(truth, pixel_size)
        path = directory / f"image_{number}.tiff"
        if number == 4:
            image = (1 - image).astype(np.float32) * 1e-3
        elif number == 5:
            image = np.repeat((255 - image * 200).astype(np.uint8)[..., None], 3, axis=-1)
        elif number == 1:
            image = np.stack([np.zeros_like(image), image * 40_000]).astype(np.uint16)
        else:
            image = (image * 255).astype(np.uint8)
        tifffile.imwrite(path, image, photometric="rgb" if number == 5 else "minisblack")
        sections.append(
            SerialSection(
                number,
                path,
                pixel_size=pixel_size,
                leaf=number == 4,
                channel=1 if number == 1 else 0,
                preprocessing=Preprocessing.basic(invert_intensity=True) if number == 4 else None,
            )
        )
    return sections


@pytest.fixture(scope="module")
def run_dir(sections, tmp_path_factory) -> Path:
    # the order of the sections does not matter
    return register_serial_sections(sections[::-1], tmp_path_factory.mktemp("run"), reference=3)


def test_transforms_match_known_offsets(run_dir):
    # largest error over the points: a pixel of the microscopy sections (2 um) and half a pixel of the leaf (8 um)
    for number, tolerance in ((1, 2.0), (2, 2.0), (3, 1e-9), (4, 4.0), (5, 2.0)):
        transform = load_serial_transform(run_dir, number)
        assert _error(_apply(transform, POINTS), _apply(TRUTH[number], POINTS)) < tolerance, number


def test_inverse_returns_points(run_dir):
    for number in TRUTH:
        section_points = _apply(load_serial_transform(run_dir, number), POINTS)
        returned = _apply(load_serial_transform(run_dir, number, inverse=True), section_points)
        np.testing.assert_allclose(returned, POINTS, atol=1e-6)


def test_manifest(run_dir, sections):
    manifest = read_serial_manifest(run_dir)
    raw = json.loads((run_dir / "transforms.json").read_text())
    assert raw["transforms"] == {str(number): f"section_{number}.h5" for number in TRUTH}
    assert raw["fingerprint"] == manifest.fingerprint

    assert manifest.version == 1
    assert manifest.reference == 3
    assert (manifest.preset, manifest.leaf_preset) == ("rigid", "affine")
    assert sorted(manifest.paths) == [(1, 3, 2), (2, 3, None), (4, 3, None), (5, 3, None)]
    assert manifest.canvas_xywh == (0.0, 0.0, EXTENT, EXTENT)
    assert manifest.inverse_transforms == {}
    assert manifest.sections[4] == {"path": str(sections[3].path), "pixel_size": 8.0, "leaf": True, "shape": [64, 64]}
    assert set(manifest.sections) == set(TRUTH)
    assert set(manifest.quality) == {1, 2, 4, 5}
    assert {quality["status"] for quality in manifest.quality.values()} == {"pass"}


def test_transform_is_usable_for_resampling(run_dir, sections):
    from image2image_io.readers import get_simple_reader

    reader = get_simple_reader(sections[1].path, init_pyramid=False, auto_pyramid=False)
    reader.resolution = 2.0
    image = resample_region(
        reader, load_serial_transform(run_dir, 2), 0, origin=(0, 0), spacing=(2, 2), region=(50, 50, 150, 150)
    )
    y, x = np.mgrid[50:200, 50:200] * 2.0
    assert np.abs(image - _tissue(x, y) * 255).mean() < 3


def test_failed_run_has_no_manifest(sections, tmp_path, monkeypatch):
    def fail(*_args, **_kwargs):
        raise RuntimeError("no transform")

    monkeypatch.setattr("image2image_reg.workflows.serial.ElastixReg.get_resampling_transform", fail)
    with pytest.raises(RuntimeError, match="no transform"):
        register_serial_sections(sections[1:3], tmp_path)
    assert not list(tmp_path.iterdir())


def _log_sinks() -> int:
    return len(logger._core.handlers)


def test_run_keeps_its_log_file_and_removes_the_sink(sections, tmp_path):
    before = _log_sinks()
    run_dir = register_serial_sections(sections[1:3], tmp_path)
    assert _log_sinks() == before
    assert (run_dir / "transforms.json").is_file()
    (log_file,) = run_dir.rglob("*_log.txt")
    logger.info("logged after the run")
    text = log_file.read_text()
    assert "Setup logging to file" in text
    assert "logged after the run" not in text


@pytest.mark.parametrize("call", [1, 2])
def test_interrupted_run_is_removed(sections, tmp_path, call):
    """The first call of `progress` is before the registration, the second one after it."""
    calls = []
    interrupt = InterruptedError("cancelled")

    def progress(message: str) -> None:
        calls.append(message)
        if len(calls) == call:
            raise interrupt

    before = _log_sinks()
    with pytest.raises(InterruptedError) as error:
        register_serial_sections(sections[1:3], tmp_path, progress=progress)
    assert error.value is interrupt
    assert _log_sinks() == before
    assert not list(tmp_path.iterdir())


def test_default_reference_and_prepared_sections(sections, tmp_path):
    """The default reference is the middle link, and its preparation is part of its transform and the canvas."""
    rotated = Preprocessing.fluorescence(rotate_counter_clockwise=90)
    moved = Preprocessing.fluorescence(rotate_counter_clockwise=90, translate_x=-20, translate_y=30)
    stack = [
        replace(sections[1], number=1, leaf=True, preprocessing=rotated),
        replace(sections[2], number=2, preprocessing=moved),
        replace(sections[1], number=3, preprocessing=rotated),
    ]
    run_dir = register_serial_sections(stack, tmp_path)
    manifest = read_serial_manifest(run_dir)
    assert manifest.reference == 2
    assert manifest.canvas_xywh == (0.0, 0.0, EXTENT + 20, EXTENT - 30)
    # the caller's pre-processing is not changed
    assert moved.channel_indices is None

    centre = np.array([[255.0, 255.0]])
    output = _apply(load_serial_transform(run_dir, 2, inverse=True), centre)
    np.testing.assert_allclose(output, centre + np.array([20, -30]), atol=1.5)
    # the tissue position that both images show ends up in the same place
    for number in (1, 3):
        assert _error(_apply(load_serial_transform(run_dir, number), output), _apply(TRUTH[2], centre)) < 3.0


def test_deformable_inverse_is_accurate():
    """The inverse of a chain of strong deformations returns points to within a small fraction of a pixel."""
    pixel_size, shape = 2.0, (400, 512)
    domain = sitk.Image([shape[1], shape[0]], sitk.sitkFloat64)
    domain.SetSpacing((pixel_size, pixel_size))
    transform = sitk.CompositeTransform(2)
    rng = np.random.default_rng(0)
    for angle in (0.2, 0.1):
        spline = sitk.BSplineTransformInitializer(domain, [10, 8])
        spline.SetParameters(rng.normal(0, 10, len(spline.GetParameters())).tolist())
        transform.AddTransform(sitk.Euler2DTransform((500, 400), angle, (15, -20)))
        transform.AddTransform(spline)
    points = rng.uniform((150, 150), (870, 650), (500, 2))
    source_points = _apply(transform, points)

    inverse = _invert_deformable(transform, (1024, 800), shape, pixel_size)
    assert _error(source_points, points) > 50
    assert _error(_apply(inverse, source_points), points) < 0.01


def test_deformable_run_stores_inverse(sections, tmp_path):
    run_dir = register_serial_sections(sections[1:4], tmp_path, reference=3, preset="deformable")
    manifest = read_serial_manifest(run_dir)
    assert manifest.inverse_transforms == {2: "section_2_inverse.h5"}

    transform = load_serial_transform(run_dir, 2)
    assert not transform.IsLinear()
    assert _error(_apply(transform, POINTS), _apply(TRUTH[2], POINTS)) < 4.0
    returned = _apply(load_serial_transform(run_dir, 2, inverse=True), _apply(transform, POINTS))
    assert _error(returned, POINTS) < 0.05


def test_reads_manifest_with_transforms_only(tmp_path):
    """The image2image app writes only the fingerprint and the transforms."""
    linear = _rigid(0.1, 5, 6)
    spline = sitk.BSplineTransformInitializer(sitk.Image([64, 64], sitk.sitkFloat64), [4, 4])
    sitk.WriteTransform(linear, str(tmp_path / "section_1.h5"))
    sitk.WriteTransform(spline, str(tmp_path / "section_2.h5"))
    (tmp_path / "transforms.json").write_text(
        json.dumps({"fingerprint": "abc", "transforms": {"1": "section_1.h5", "2": "section_2.h5"}})
    )

    manifest = read_serial_manifest(tmp_path)
    assert (manifest.fingerprint, manifest.transforms) == ("abc", {1: "section_1.h5", 2: "section_2.h5"})
    assert manifest.version is manifest.reference is manifest.preset is manifest.canvas_xywh is None
    assert manifest.paths == []
    assert manifest.sections == manifest.quality == {}

    section_points = _apply(load_serial_transform(tmp_path, 1), POINTS)
    np.testing.assert_allclose(section_points, _apply(linear, POINTS))
    np.testing.assert_allclose(_apply(load_serial_transform(tmp_path, 1, inverse=True), section_points), POINTS)
    assert not load_serial_transform(tmp_path, 2).IsLinear()
    with pytest.raises(ValueError, match="deformable"):
        load_serial_transform(tmp_path, 2, inverse=True)
    with pytest.raises(ValueError, match="not in the run"):
        load_serial_transform(tmp_path, 3)


def test_canvas_and_shape_of_non_square_sections(tmp_path):
    # 96 rows by 128 columns of 4 um pixels: (height, width) and (width, height) must not be swapped
    image = (TISSUE[::4, ::4][:96] * 255).astype(np.uint8)
    sections = []
    for number in (1, 2):
        path = tmp_path / f"image_{number}.tiff"
        tifffile.imwrite(path, image)
        sections.append(SerialSection(number, path, pixel_size=4.0))
    manifest = read_serial_manifest(register_serial_sections(sections, tmp_path / "run", reference=1))
    assert manifest.canvas_xywh == (0.0, 0.0, 512.0, 384.0)
    assert manifest.sections[2]["shape"] == [96, 128]


def test_manifest_quality_is_strict_json():
    from image2image_reg.workflows.serial import _finite

    quality = {"status": "fail", "reasons": ["scale"], "scale": float("inf"), "nmi": float("nan"), "tissue_iou": 0.5}
    finite = _finite(quality)
    assert finite == {"status": "fail", "reasons": ["scale"], "scale": None, "nmi": None, "tissue_iou": 0.5}
    json.dumps(finite, allow_nan=False)
    assert _finite(None) is None
