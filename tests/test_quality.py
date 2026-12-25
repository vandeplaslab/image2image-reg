"""Test the numeric quality checks of registrations."""

from __future__ import annotations

import numpy as np
import pytest
import SimpleITK as sitk
from koyo.json import read_json_data, write_json_data

from image2image_reg.elastix.quality import (
    describe_quality,
    format_quality,
    quality_thumbnail,
    registration_quality,
)
from image2image_reg.models import Preprocessing
from image2image_reg.workflows import ElastixReg

SPACING = 2.0


def _tissue(size: int = 256) -> np.ndarray:
    """Return an asymmetric, textured blob of tissue on a dark background."""
    y, x = np.mgrid[:size, :size] / size
    tissue = (((x - 0.45) / 0.3) ** 2 + ((y - 0.5) / 0.22) ** 2 < 1) | (
        ((x - 0.7) / 0.12) ** 2 + ((y - 0.3) / 0.1) ** 2 < 1
    )
    texture = sitk.GetArrayFromImage(
        sitk.SmoothingRecursiveGaussian(sitk.GetImageFromArray(np.random.default_rng(0).random((size, size))), 3.0)
    )
    texture = (texture - texture.min()) / np.ptp(texture)
    return np.where(tissue, 0.4 + 0.6 * texture, 0.02).astype(np.float32)


def _image(array: np.ndarray) -> sitk.Image:
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((SPACING, SPACING))
    return image


def _affine(matrix: tuple[float, float, float, float], translation: tuple[float, float] = (0, 0)) -> sitk.Transform:
    """Return an affine transform about the centre of the test images."""
    centre = 128 * SPACING
    return sitk.AffineTransform(matrix, translation, (centre, centre))


def _moved(image: sitk.Image, transform: sitk.Transform) -> sitk.Image:
    """Return the source image that `transform` registers onto `image`."""
    return sitk.Resample(image, image, transform.GetInverse(), sitk.sitkLinear, 0.02)


@pytest.fixture
def target() -> sitk.Image:
    return _image(_tissue())


def test_identical_images_pass(target):
    quality = registration_quality(target, target, None, sitk.Transform(2, sitk.sitkIdentity))
    assert quality["status"] == "pass", quality["reasons"]
    assert quality["tissue_iou"] == pytest.approx(1.0)
    assert quality["scale"] == pytest.approx(1.0)
    assert quality["anisotropy"] == pytest.approx(1.0)
    assert quality["folded_fraction"] == 0


def test_registration_that_finds_the_shift_passes(target):
    shift = sitk.TranslationTransform(2, (60.0, -40.0))
    source = _moved(target, shift)
    quality = registration_quality(source, target, None, shift)
    assert quality["status"] == "pass", quality["reasons"]
    assert quality["tissue_iou"] > 0.95
    assert quality["tissue_iou_start"] < quality["tissue_iou"]
    assert quality["nmi_start"] < quality["nmi"]


def test_registration_that_misses_fails(target):
    shift = sitk.TranslationTransform(2, (60.0, -40.0))
    source = _moved(target, shift)
    quality = registration_quality(source, target, shift, sitk.Transform(2, sitk.sitkIdentity))
    assert quality["status"] == "fail"
    assert any("tissue overlap" in reason for reason in quality["reasons"])
    assert any("dropped" in reason for reason in quality["reasons"])


def test_registration_that_is_slightly_off_is_reported(target):
    # off by 10 pixels: the tissue still overlaps well, but its texture no longer lines up
    shift = sitk.TranslationTransform(2, (60.0, -40.0))
    source = _moved(target, shift)
    quality = registration_quality(source, target, None, sitk.TranslationTransform(2, (80.0, -40.0)))
    assert quality["tissue_iou"] > 0.8
    assert quality["nmi_peak"] < 0.1
    assert quality["status"] == "warn"
    assert any("does not peak" in reason for reason in quality["reasons"])

    aligned = registration_quality(source, target, None, shift)
    assert aligned["nmi_peak"] > 0.3


def test_registration_without_peak_and_low_overlap_fails(target):
    # off by 20 pixels: the overlap alone would only be a warning
    shift = sitk.TranslationTransform(2, (60.0, -40.0))
    quality = registration_quality(_moved(target, shift), target, None, sitk.TranslationTransform(2, (100.0, -40.0)))
    assert 0.64 < quality["tissue_iou"] < 0.8
    assert quality["status"] == "fail"
    assert any("does not peak" in reason and "overlap is low" in reason for reason in quality["reasons"])


def test_mirrored_registration_is_not_folded(target):
    mirror = _affine((-1, 0, 0, 1))
    source = _moved(target, mirror)
    quality = registration_quality(source, target, None, mirror)
    assert quality["status"] == "pass", quality["reasons"]
    assert quality["folded_fraction"] == 0
    # without the mirror the asymmetric tissue does not overlap as well
    assert quality["tissue_iou_start"] < quality["tissue_iou"]


def test_implausible_scale_fails(target):
    scaled = _affine((1.4, 0, 0, 1.4))
    source = _moved(target, scaled)
    quality = registration_quality(source, target, None, scaled)
    assert quality["scale"] == pytest.approx(1.4, rel=1e-3)
    assert quality["status"] == "fail"
    assert any("scale" in reason for reason in quality["reasons"])


def test_shear_is_reported(target):
    sheared = _affine((1, 0.15, 0, 1))
    quality = registration_quality(_moved(target, sheared), target, None, sheared)
    assert quality["anisotropy"] > 1.1
    assert any("anisotropy" in reason for reason in quality["reasons"])


def test_folding_transform_fails(target):
    # a displacement along x whose slope is below -1 in places folds the image
    size = target.GetSize()
    x = np.arange(size[0]) * SPACING
    displacement = np.zeros((size[1], size[0], 2))
    displacement[..., 0] = 30 * np.sin(2 * np.pi * x / 60)[None, :]
    field = sitk.GetImageFromArray(displacement, isVector=True)
    field.CopyInformation(target)
    folding = sitk.DisplacementFieldTransform(sitk.Cast(field, sitk.sitkVectorFloat64))
    quality = registration_quality(target, target, None, folding)
    assert quality["folded_fraction"] > 0.1
    assert quality["status"] == "fail"


def test_missing_tissue_is_a_warning(target):
    empty = _image(np.zeros((256, 256), dtype=np.float32))
    quality = registration_quality(empty, target, None, sitk.Transform(2, sitk.sitkIdentity))
    assert quality["tissue_iou"] is None
    assert "tissue overlap could not be measured" in quality["reasons"]


def _centred_tissue(n_pixels: int) -> sitk.Image:
    """Return the same physical tissue, centred on a square canvas of `n_pixels` at the test spacing."""
    centre = n_pixels * SPACING / 2
    y, x = np.mgrid[:n_pixels, :n_pixels] * SPACING
    tissue = ((x - centre) / 400) ** 2 + ((y - centre) / 250) ** 2 < 1
    texture = np.random.default_rng(0).random(tissue.shape)
    image = _image(np.where(tissue, 0.5 + 0.5 * texture, 0.02).astype(np.float32))
    image.SetOrigin((-centre, -centre))
    return image


@pytest.mark.parametrize("target_pixels", [500, 1000, 2000])
def test_overlap_does_not_depend_on_the_extent_of_the_images(target_pixels):
    # the source holds only the tissue, the target up to four times its extent
    source, target = _centred_tissue(500), quality_thumbnail(_centred_tissue(target_pixels))
    quality = registration_quality(source, target, None, sitk.Transform(2, sitk.sitkIdentity))
    assert quality["tissue_iou"] > 0.95
    assert quality["status"] == "pass", quality["reasons"]

    shifted = registration_quality(source, target, None, sitk.TranslationTransform(2, (300.0, 0.0)))
    assert shifted["status"] == "fail"


def test_tissue_that_fills_the_image_passes():
    rng = np.random.default_rng(0)
    smoothed = sitk.SmoothingRecursiveGaussian(sitk.GetImageFromArray(rng.random((256, 256)).astype(np.float32)), 4.0)
    image = _image(sitk.GetArrayFromImage(smoothed))
    quality = registration_quality(image, image, None, sitk.Transform(2, sitk.sitkIdentity))
    assert quality["tissue_iou"] == pytest.approx(1.0)
    assert quality["status"] == "pass", quality["reasons"]


def test_thumbnail_keeps_physical_extent():
    image = _image(np.zeros((300, 5000), dtype=np.uint8))
    thumbnail = quality_thumbnail(image, size=1000)
    assert thumbnail.GetSize() == (1000, 60)
    assert thumbnail.GetPixelID() == sitk.sitkFloat32
    extent = [n * s for n, s in zip(thumbnail.GetSize(), thumbnail.GetSpacing(), strict=False)]
    assert extent == pytest.approx([5000 * SPACING, 300 * SPACING])


def test_format_quality(target):
    quality = registration_quality(target, target, None, sitk.Transform(2, sitk.sitkIdentity))
    text = format_quality(quality)
    assert text.startswith("pass (tissue IoU 1.00 -> 1.00")
    assert "folded 0.0%" in text


@pytest.mark.parametrize(("pre_aligned", "status"), [(True, "pass"), (False, "fail")])
def test_quality_is_stored_with_the_registration(tmp_path, pre_aligned, status):
    from image2image_reg.utils._test import get_test_file

    # the ellipses are too far apart for a rigid registration to find them without a manual pre-alignment
    source_preprocessing = Preprocessing.basic()
    if pre_aligned:
        source_preprocessing.affine = np.asarray([[1, 0, 550], [0, 1, 500], [0, 0, 1]])
    obj = ElastixReg(name="quality", output_dir=tmp_path, cache=False)
    obj.add_modality("source", get_test_file("ellipse_moving.tiff"), preprocessing=source_preprocessing)
    obj.add_modality("target", get_test_file("ellipse_target.tiff"), preprocessing=Preprocessing.basic())
    obj.add_registration_path("source", "target", transform=["rigid"])
    obj.register(retry=False)

    quality = obj.registration_nodes[0]["quality"]
    assert quality is not None
    assert quality["status"] == status, quality["reasons"]
    config = read_json_data(obj.project_dir / obj.REGISTERED_CONFIG_NAME)
    assert config["registration_graph_edges"][0]["quality"] == quality

    loaded = ElastixReg.from_path(obj.project_dir)
    assert loaded.registration_nodes[0]["quality"] == quality
    assert ElastixReg.read_quality(obj.project_dir) == [("source", "target", quality)]


def test_read_quality_of_project_that_was_not_registered(tmp_path):
    assert ElastixReg.read_quality(tmp_path) == []


_STATUS_ORDER = {None: 0, "pass": 0, "warn": 1, "fail": 2}


@pytest.mark.parametrize(
    "case",
    ["identical", "missed", "slightly_off", "scaled", "folded", "empty"],
)
def test_describe_quality_agrees_with_status(target, case):
    shift = sitk.TranslationTransform(2, (60.0, -40.0))
    identity = sitk.Transform(2, sitk.sitkIdentity)
    if case == "identical":
        quality = registration_quality(target, target, None, identity)
    elif case == "missed":
        quality = registration_quality(_moved(target, shift), target, shift, identity)
    elif case == "slightly_off":
        quality = registration_quality(_moved(target, shift), target, None, sitk.TranslationTransform(2, (80.0, -40.0)))
    elif case == "scaled":
        scaled = _affine((1.4, 0, 0, 1.4))
        quality = registration_quality(_moved(target, scaled), target, None, scaled)
    elif case == "folded":
        size = target.GetSize()
        displacement = np.zeros((size[1], size[0], 2))
        displacement[..., 0] = 30 * np.sin(2 * np.pi * np.arange(size[0]) * SPACING / 60)[None, :]
        field = sitk.GetImageFromArray(displacement, isVector=True)
        field.CopyInformation(target)
        quality = registration_quality(
            target, target, None, sitk.DisplacementFieldTransform(sitk.Cast(field, sitk.sitkVectorFloat64))
        )
    else:
        quality = registration_quality(_image(np.zeros((256, 256), dtype=np.float32)), target, None, identity)

    rows = describe_quality(quality)
    assert [row["key"] for row in rows] == [
        "tissue_iou",
        "nmi",
        "nmi_peak",
        "scale",
        "anisotropy",
        "folded_fraction",
        "jacobian_std",
    ]
    worst = max(rows, key=lambda row: _STATUS_ORDER[row["status"]])["status"]
    assert (worst or "pass") == quality["status"], (rows, quality["reasons"])
    assert all(row["interpretation"] and row["description"] for row in rows)


def test_describe_quality_before_and_after(target):
    shift = sitk.TranslationTransform(2, (60.0, -40.0))
    quality = registration_quality(_moved(target, shift), target, None, shift)
    rows = {row["key"]: row for row in describe_quality(quality)}
    iou = rows["tissue_iou"]
    assert iou["improved"] is True
    assert iou["change"] == pytest.approx(iou["after"] - iou["before"])
    assert rows["nmi"]["improved"] is True
    # measures only taken after the registration have nothing to compare with
    for key in ("nmi_peak", "scale", "anisotropy", "folded_fraction", "jacobian_std"):
        assert rows[key]["before"] is None
        assert rows[key]["change"] is None
        assert rows[key]["improved"] is None


@pytest.mark.parametrize("pre_aligned", [True, False])
def test_measure_quality_of_registered_project(tmp_path, pre_aligned):
    from image2image_reg.cli.elastix import quality_runner
    from image2image_reg.utils._test import get_test_file

    source_preprocessing = Preprocessing.basic()
    if pre_aligned:
        source_preprocessing.affine = np.asarray([[1, 0, 550], [0, 1, 500], [0, 0, 1]])
    obj = ElastixReg(name="quality", output_dir=tmp_path, cache=False)
    obj.add_modality("source", get_test_file("ellipse_moving.tiff"), preprocessing=source_preprocessing)
    obj.add_modality("target", get_test_file("ellipse_target.tiff"), preprocessing=Preprocessing.basic())
    obj.add_registration_path("source", "target", transform=["rigid"])
    obj.register()
    expected = obj.registration_nodes[0]["quality"]

    # a project registered before the quality was measured
    config_path = obj.project_dir / obj.REGISTERED_CONFIG_NAME
    config = read_json_data(config_path)
    config["registration_graph_edges"][0]["quality"] = None
    write_json_data(config_path, config)
    assert ElastixReg.read_quality(obj.project_dir) == [("source", "target", None)]

    results = ElastixReg.from_path(obj.project_dir).measure_quality()
    ((source, target, quality),) = results
    assert (source, target) == ("source", "target")
    # measured from the saved transforms, including the manual pre-alignment the registration started from
    assert quality["status"] == expected["status"]
    for key in ("tissue_iou", "tissue_iou_start", "nmi", "nmi_start", "scale", "folded_fraction"):
        assert quality[key] == pytest.approx(expected[key], abs=1e-3), key
    stored = read_json_data(config_path)
    assert stored["registration_graph_edges"][0]["quality"] == quality
    # only the quality changed
    stored["registration_graph_edges"][0]["quality"] = None
    assert stored == config

    # the command line does the same
    config["registration_graph_edges"][0]["quality"] = None
    write_json_data(config_path, config)
    quality_runner([str(obj.project_dir)])
    assert ElastixReg.read_quality(obj.project_dir)[0][2]["status"] == expected["status"]


def test_measure_quality_of_project_that_was_not_registered(tmp_path):
    obj = ElastixReg(name="quality", output_dir=tmp_path, cache=False)
    with pytest.raises(ValueError, match="not been registered"):
        obj.measure_quality()


def _register_pre_aligned(tmp_path, cache: bool = False, **kwargs) -> ElastixReg:
    """Register the ellipses from their manual pre-alignment, which passes."""
    from image2image_reg.utils._test import get_test_file

    source_preprocessing = Preprocessing.basic()
    source_preprocessing.affine = np.asarray([[1, 0, 550], [0, 1, 500], [0, 0, 1]])
    obj = ElastixReg(name="quality", output_dir=tmp_path, cache=cache)
    obj.add_modality("source", get_test_file("ellipse_moving.tiff"), preprocessing=source_preprocessing)
    obj.add_modality("target", get_test_file("ellipse_target.tiff"), preprocessing=Preprocessing.basic())
    obj.add_registration_path("source", "target", transform=["rigid"])
    obj.register(**kwargs)
    return obj


def test_measure_quality_skips_registration_whose_preprocessing_changed(tmp_path):
    obj = _register_pre_aligned(tmp_path)
    expected = obj.registration_nodes[0]["quality"]
    assert expected["status"] == "pass"

    # the source is rotated in the project, but not registered again: its transforms no longer fit it
    project = ElastixReg.from_path(obj.project_dir)
    project.modalities["source"].preprocessing.rotate_counter_clockwise = 90
    project.save()
    with pytest.raises(ValueError, match="pre-processing changed"):
        ElastixReg.from_path(obj.project_dir).measure_quality()
    assert ElastixReg.read_quality(obj.project_dir) == [("source", "target", expected)]


def test_measure_quality_uses_the_registration_settings(tmp_path):
    # the images are capped during the registration, and cached with that cap
    obj = _register_pre_aligned(tmp_path, cache=True, max_registration_pixels=1_000_000)
    expected = obj.registration_nodes[0]["quality"]
    cached = sorted(path.name for path in obj.cache_dir.iterdir())

    # measured from the same cached images, without being told the cap
    ((_, _, quality),) = ElastixReg.from_path(obj.project_dir).measure_quality()
    assert sorted(path.name for path in obj.cache_dir.iterdir()) == cached
    assert quality["tissue_iou"] == pytest.approx(expected["tissue_iou"], abs=1e-3)
