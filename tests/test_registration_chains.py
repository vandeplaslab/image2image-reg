"""Tests for chained (through-modality) registration paths and the opt-in registration robustness settings."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import itk
import numpy as np
import pytest
import SimpleITK as sitk
import tifffile
from koyo.secret import hash_parameters

from image2image_reg.elastix.registration_utils import register_2d_images
from image2image_reg.elastix.transform_sequence import TransformSequence
from image2image_reg.models import Preprocessing
from image2image_reg.utils._test import get_test_file
from image2image_reg.utils.preprocessing import scale_to_uint8_range
from image2image_reg.workflows import ElastixReg
from image2image_reg.wrapper import ImageWrapper


@pytest.fixture
def project(tmp_path: Path) -> ElastixReg:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    obj = ElastixReg(name="test", output_dir=tmp_path, cache=False)
    for name in "abcd":
        path = data_dir / f"{name}.tiff"
        tifffile.imwrite(path, np.zeros((32, 32), dtype=np.uint8))
        obj.add_modality(name, path, preprocessing=Preprocessing.basic())
    return obj


def _set_transforms(obj: ElastixReg, registered: dict[tuple[str, str], bool]) -> None:
    for node in obj.registration_nodes:
        key = (node["modalities"]["source"], node["modalities"]["target"])
        if registered.get(key):
            node["transforms"] = {"registration": TransformSequence(), "initial": None}


def test_adding_second_path_from_source_replaces_node(project):
    project.add_registration_path("a", "b", "rigid")
    project.add_registration_path("a", "c", "rigid")

    assert [n["modalities"] for n in project.registration_nodes] == [{"source": "a", "target": "c"}]
    assert project.transform_path_map["a"] == [{"source": "a", "target": "c"}]


def test_chain_stops_at_final_target(project):
    project.add_registration_path("a", "c", "rigid", through="b")
    project.add_registration_path("b", "c", "rigid")
    project.add_registration_path("c", "d", "rigid")

    assert project.transform_path_map["a"] == [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}]
    assert project.transform_path_map["c"] == [{"source": "c", "target": "d"}]


def test_register_rejects_through_modality_without_path(project):
    project.add_registration_path("a", "c", "rigid", through="b")

    with pytest.raises(ValueError, match="Through modality 'b'"):
        project.register()


def test_validate_rejects_through_modality_without_path(project):
    # the GUI and the batch runner check projects with these arguments before queueing them
    project.add_registration_path("a", "c", "rigid", through="b")

    valid, errors = project.validate(require_paths=True)
    assert not valid
    assert any("Through modality 'b'" in error for error in errors)


def test_through_modality_registered_elsewhere_is_rejected(project):
    project.add_registration_path("a", "c", "rigid", through="b")
    project.add_registration_path("b", "d", "rigid")
    project.add_registration_path("c", "d", "rigid")

    for valid, errors in (project.validate_paths(log=False), project.validate(require_paths=True)):
        assert not valid
        assert any("does not reach 'c'" in error for error in errors)
    with pytest.raises(ValueError, match="does not reach 'c'"):
        project.register()


def test_through_modality_reaching_target_via_others_is_accepted(project):
    project.add_registration_path("a", "c", "rigid", through="b")
    project.add_registration_path("b", "c", "rigid", through="d")
    project.add_registration_path("d", "c", "rigid")

    assert project.transform_path_map["a"][-1] == {"source": "d", "target": "c"}
    assert project._check_through_modalities() == []


def test_register_rejects_intermediate_with_different_frame(project):
    project.add_registration_path("a", "c", "rigid", through="b")
    project.add_registration_path(
        "b", "c", "rigid", preprocessing={"source": Preprocessing.basic(flip="h"), "target": None}
    )

    valid, errors = project.validate_paths(log=False)
    assert not valid
    assert any("Modality 'b'" in error for error in errors)
    with pytest.raises(ValueError, match="Modality 'b'"):
        project.register()


def test_intermediate_frame_ignores_intensity_and_downsampling(project):
    project.add_registration_path("a", "c", "rigid", through="b")
    project.add_registration_path(
        "b",
        "c",
        "rigid",
        preprocessing={"source": Preprocessing.basic(invert_intensity=True, downsample=2), "target": None},
    )

    assert project._check_chain_spatial_frames() == []


def test_collate_never_returns_shorter_chain(project):
    project.add_registration_path("a", "c", "rigid", through="b")
    project.add_registration_path("b", "c", "rigid")
    _set_transforms(project, {("a", "b"): True, ("b", "c"): False})

    with pytest.raises(ValueError, match="No registration data"):
        project._collate_transformations(strict=True)
    assert "a" not in project._collate_transformations()

    _set_transforms(project, {("b", "c"): True})
    assert list(project._collate_transformations()["a"]) == [
        "initial-a",
        "000-to-b",
        "001-to-c",
        "full-transform-seq",
    ]


def test_register_through_chain_composes_both_hops(tmp_path):
    obj = ElastixReg(name="chain", output_dir=tmp_path, cache=False)
    obj.add_modality("a", get_test_file("ellipse_moving.tiff"), preprocessing=Preprocessing.basic())
    obj.add_modality("b", get_test_file("ellipse_target.tiff"), preprocessing=Preprocessing.basic())
    obj.add_modality("c", get_test_file("ellipse_target.tiff"), preprocessing=Preprocessing.basic())
    obj.add_registration_path("a", "c", "rigid", through="b")
    obj.add_registration_path("b", "c", "rigid")
    obj.register()

    a_to_b = obj.transformations["a"]["000-to-b"]
    b_to_c = obj.transformations["a"]["001-to-c"]
    assert obj.transformations["a"]["full-transform-seq"].n_transforms == a_to_b.n_transforms + b_to_c.n_transforms


def test_reloaded_chain_keeps_every_hop(tmp_path):
    """A registered chain is loaded with all its hops, so saving it again does not shorten the transformations."""
    obj = ElastixReg(name="chain", output_dir=tmp_path, cache=False)
    obj.add_modality("a", get_test_file("ellipse_moving.tiff"), preprocessing=Preprocessing.basic(flip="h"))
    obj.add_modality("b", get_test_file("ellipse_target.tiff"), preprocessing=Preprocessing.basic())
    obj.add_modality("c", get_test_file("ellipse_target.tiff"), preprocessing=Preprocessing.basic())
    obj.add_registration_path("a", "c", "rigid", through="b")
    obj.add_registration_path("b", "c", "rigid")
    obj.register()
    files = {path.name: path.read_text() for path in obj.transformations_dir.glob("*.json")}
    assert list(json.loads(files["a_to_c_transformations.json"])) == ["initial-a-00", "000-to-b", "001-to-c"]

    loaded = ElastixReg.from_path(obj.project_dir)
    assert list(loaded.transformations["a"]) == list(obj.transformations["a"])
    for key, transforms in obj.transformations["a"].items():
        assert loaded.transformations["a"][key].n_transforms == transforms.n_transforms
    loaded.save_transformations()
    assert {path.name: path.read_text() for path in loaded.transformations_dir.glob("*.json")} == files


def test_scale_to_uint8_range_clips_bright_outliers():
    rng = np.random.default_rng(0)
    image = rng.integers(100, 1000, size=(64, 64)).astype(np.uint16)
    image[0, 0] = 65535  # one saturated debris pixel

    minmax = scale_to_uint8_range(image)
    clipped = scale_to_uint8_range(image, 99.0)

    assert minmax.dtype == np.uint16  # default keeps the previous behaviour
    assert np.ptp(minmax[1:, 1:]) <= 4  # tissue squeezed into a handful of grey levels
    assert clipped.dtype == np.uint8
    assert clipped.max() == 255
    assert np.ptp(clipped[1:, 1:]) > 200
    np.testing.assert_array_equal(scale_to_uint8_range(image, 100), minmax)
    np.testing.assert_array_equal(scale_to_uint8_range(np.full((8, 8), 7), 99.0), np.zeros((8, 8), np.uint8))


def test_clip_percentile_validation_and_serialization():
    with pytest.raises(ValueError):
        Preprocessing(clip_percentile=0)
    with pytest.raises(ValueError):
        Preprocessing(clip_percentile=101)
    assert "clip_percentile" not in Preprocessing.basic().to_dict()
    assert Preprocessing(**Preprocessing.basic(clip_percentile=99.5).to_dict()).clip_percentile == 99.5


def test_clip_percentile_keeps_existing_cache_hash(project):
    modality = project.modalities["a"]
    preprocessing = Preprocessing.basic()
    params = preprocessing.dict()
    params.pop("clip_percentile")

    assert ImageWrapper.preprocessing_hash(modality, preprocessing) == hash_parameters(n_in_hash=6, **params)
    assert ImageWrapper.preprocessing_hash(modality, preprocessing) != ImageWrapper.preprocessing_hash(
        modality, Preprocessing.basic(clip_percentile=99.5)
    )


def _initial_translation(tmp_path: Path, initialize_with_mask: bool) -> tuple[float, float]:
    """Return the translation elastix starts from when the target has a mask over one of two blobs."""
    target = np.zeros((200, 200), np.uint8)
    target[20:60, 20:60] = 255
    target[140:180, 140:180] = 255
    moving = np.zeros((200, 200), np.uint8)
    moving[90:130, 90:130] = 255
    mask = np.zeros((200, 200), np.uint8)
    mask[10:70, 10:70] = 1

    def wrapper(array: np.ndarray, mask_array: np.ndarray | None = None) -> SimpleNamespace:
        return SimpleNamespace(
            image=sitk.GetImageFromArray(array),
            mask=sitk.GetImageFromArray(mask_array) if mask_array is not None else None,
            release_image_data=lambda: None,
        )

    pmap = itk.ParameterObject.New().GetDefaultParameterMap("translation", 1)
    pmap["MaximumNumberOfIterations"] = ["0"]
    tform = register_2d_images(
        wrapper(moving),
        wrapper(target, mask),
        [{key: list(value) for key, value in pmap.items()}],
        tmp_path / ("init" if initialize_with_mask else "no-init"),
        initialize_with_mask=initialize_with_mask,
    )
    return tuple(float(v) for v in tform[0]["TransformParameters"])


def test_initialize_with_mask_centres_on_target_mask(tmp_path):
    assert _initial_translation(tmp_path, initialize_with_mask=False) == (0.0, 0.0)
    tx, ty = _initial_translation(tmp_path, initialize_with_mask=True)
    assert tx == pytest.approx(60, abs=1) and ty == pytest.approx(60, abs=1)
