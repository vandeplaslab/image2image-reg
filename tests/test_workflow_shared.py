"""Tests for helpers shared between workflows (de-duplication refactor)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile
from koyo.json import read_json_data

from image2image_reg.elastix.transform_sequence import TransformSequence
from image2image_reg.elastix.transform_utils import identity_elx_transform
from image2image_reg.models import Preprocessing
from image2image_reg.utils._test import get_test_file
from image2image_reg.utils.utilities import pixel_size_is_specified
from image2image_reg.workflows import ElastixReg
from image2image_reg.workflows.elastix import _original_size_transform_sequence, _to_transform_sequence


@pytest.fixture
def images(tmp_path: Path) -> list[Path]:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    paths = []
    for i in range(3):
        path = data_dir / f"image_{i}.tiff"
        tifffile.imwrite(path, np.full((64, 80), 10 * (i + 1), dtype=np.uint8))
        paths.append(path)
    return paths


@pytest.fixture
def points(tmp_path: Path) -> Path:
    path = tmp_path / "data" / "points.csv"
    path.write_text("x,y\n10,20\n30,40\n")
    return path


def _make_project(tmp_path: Path, images: list[Path]) -> ElastixReg:
    obj = ElastixReg(name="test", output_dir=tmp_path, cache=True, merge=True)
    obj.add_modality("a", images[0], preprocessing=Preprocessing.basic())
    obj.add_modality("b", images[1], preprocessing=Preprocessing.basic())
    return obj


@pytest.mark.parametrize(("pixel_size", "expected"), [(1.0, False), (1, False), (0.5, True), (2.0, True)])
def test_pixel_size_is_specified(pixel_size: float, expected: bool) -> None:
    assert pixel_size_is_specified(pixel_size) is expected


def test_save_and_from_path_round_trip(tmp_path, images, points):
    obj = _make_project(tmp_path, images)
    obj.add_registration_path("a", "b", "rigid")
    obj.add_attachment_images("b", "c", images[2])
    obj.add_attachment_geojson("a", "shapes", get_test_file("polygons.geojson"))
    obj.add_attachment_points("a", "points", points, pixel_size=0.5)
    obj.add_merge_modalities("merged", ["a", "b"])

    path = obj.save()
    assert path == obj.project_dir / ElastixReg.CONFIG_NAME
    config = read_json_data(path)
    assert list(config) == [
        "schema_version",
        "name",
        "cache_images",
        "pairwise",
        "modalities",
        "registration_paths",
        "registration_graph_edges",
        "original_size_transforms",
        "registration_image_spacing",
        "registration_image_sizes",
        "registration_pixel_cap_factors",
        "registration_cache_extras",
        "attachment_shapes",
        "attachment_points",
        "attachment_images",
        "merge",
        "merge_images",
    ]
    assert config["attachment_points"]["points"]["files"] == [str(points.resolve())]

    for source in (obj.project_dir, path):
        loaded = ElastixReg.from_path(source)
        assert isinstance(loaded, ElastixReg)
        assert set(loaded.modalities) == {"a", "b", "c"}
        assert loaded.attachment_images == {"c": "b"}
        assert loaded.attachment_shapes == obj.attachment_shapes
        assert loaded.attachment_points == obj.attachment_points
        assert loaded.merge_modalities == {"merged": ["a", "b"]}
        assert loaded.registration_paths == {"a": ["b"]}


def test_save_registered_and_auto_filenames(tmp_path, images):
    obj = _make_project(tmp_path, images)
    assert obj.save(registered=True) == obj.project_dir / ElastixReg.REGISTERED_CONFIG_NAME
    auto = obj.save(auto=True)
    assert auto.name.endswith("-test-configuration-setup.json")
    assert auto.exists()


@pytest.mark.parametrize("suffix", [".elastix", ".wsireg"])
def test_project_directory_round_trip(tmp_path: Path, suffix: str) -> None:
    """Read, update and save projects in both supported folder formats."""
    project_dir = tmp_path / f"sample.v1{suffix}"
    project = ElastixReg(project_dir=project_dir)
    assert project.project_dir == project_dir
    assert project.name == "sample.v1"
    config_path = project.save()

    config = ElastixReg.read_config(project_dir)
    config["pairwise"] = True
    ElastixReg.write_config(project_dir, config)

    loaded = ElastixReg.from_path(project_dir)
    assert loaded.pairwise
    loaded.output_dir = tmp_path
    assert loaded.save() == config_path
    assert set(tmp_path.iterdir()) == {project_dir}


def test_empty_attachment_and_merge_config_is_none(tmp_path, images):
    obj = _make_project(tmp_path, images)
    obj.merge_images = False
    assert obj._get_attachment_and_merge_config() == {
        "attachment_shapes": None,
        "attachment_points": None,
        "attachment_images": None,
        "merge": False,
        "merge_images": None,
    }


def test_from_path_rejects_non_project_directory(tmp_path):
    directory = tmp_path / "not-a-project"
    directory.mkdir()
    with pytest.raises(ValueError, match="not a valid"):
        ElastixReg.from_path(directory)


def test_update_config_on_load_fills_legacy_keys(tmp_path):
    config = ElastixReg._update_config_on_load({"attachment_geojsons": {"s": {}}}, tmp_path / "project.wsireg")
    assert config == {"name": "project", "pairwise": False, "attachment_shapes": {"s": {}}}


def test_attachment_points_are_stored_as_str(tmp_path, images, points):
    obj = _make_project(tmp_path, images)
    obj.add_attachment_points("a", "points", [points])
    assert obj.attachment_points["points"]["files"] == [str(points.resolve())]
    assert obj.attachment_points["points"]["pixel_size"] == obj.modalities["a"].pixel_size
    with pytest.raises(ValueError, match="Points set with name 'points' already exists"):
        obj.add_attachment_points("a", "points", [points])


def test_attachment_validation(tmp_path, images, points):
    obj = _make_project(tmp_path, images)
    with pytest.raises(ValueError, match="Attachment must be in Points format"):
        obj.add_attachment_points("a", "points", images[0])
    with pytest.raises(ValueError, match="Attachment must be in GeoJSON format"):
        obj.add_attachment_geojson("a", "shapes", points)
    with pytest.raises(ValueError, match="before adding attachment objects"):
        obj.add_attachment_points("missing", "points", points)
    with pytest.raises(ValueError, match="before adding attachment shapes"):
        obj.add_attachment_geojson("missing", "shapes", get_test_file("polygons.geojson"))
    with pytest.raises(ValueError, match="Attachment must be in GeoJSON format"):
        obj.auto_add_attachment_geojson("a", "shapes", images[0])
    with pytest.raises(ValueError, match="Modality does not exist"):
        obj.auto_add_attachment_images("missing", "c", images[2])

    obj.auto_add_attachment_geojson("a", "shapes", get_test_file("polygons.geojson"))
    assert obj.attachment_shapes["shapes"]["attach_to"] == "a"


def test_print_summary_includes_attachments(tmp_path, images, points):
    obj = _make_project(tmp_path, images)
    obj.add_attachment_points("a", "points", points)
    obj.add_merge_modalities("merged", ["a", "b"])
    lines: list[str] = []
    obj.print_summary(lines.append)
    assert lines[:4] == [
        "Project name: test",
        f"Project directory: {obj.project_dir}",
        "Merging images: True",
        "Pairwise registration: False",
    ]
    assert "Number of attachment points: 1" in lines
    assert f"    └──File: {points.resolve()}" in lines
    assert lines[-1] == " └──merged (['a', 'b'])"


def test_validate_reports_missing_paths_and_modalities(tmp_path, images):
    obj = _make_project(tmp_path, images)
    obj.add_registration_path("a", "b", "rigid")
    assert obj.validate() == (True, [])

    obj.registration_paths["a"] = ["missing"]
    is_valid, errors = obj.validate()
    assert not is_valid
    assert errors == ["❌ Target modality 'missing' does not exist.", "❌ Project configuration is invalid."]

    is_valid, errors = obj.validate_paths(log=False)
    assert not is_valid
    assert "❌ Target modality 'missing' does not exist." in errors


def test_check_if_all_registered_warns(tmp_path, images):
    obj = _make_project(tmp_path, images)
    obj.add_registration_path("a", "b", "rigid")
    assert not obj.is_registered
    with pytest.warns(UserWarning, match="Registration has not been executed"):
        assert obj._check_if_all_registered() is False
    obj.registration_nodes[0]["registered"] = True
    assert obj.is_registered
    assert obj._check_if_all_registered() is True


def test_clear_removes_directories(tmp_path, images):
    obj = _make_project(tmp_path, images)
    (obj.image_dir / "file.txt").write_text("x")
    (obj.cache_dir / "file.txt").write_text("x")
    obj.save(registered=True)
    obj.clear(image=True, transformations=True)
    assert not (obj.project_dir / "Images").exists()
    assert not (obj.project_dir / "Transformations").exists()
    assert not (obj.project_dir / ElastixReg.REGISTERED_CONFIG_NAME).exists()
    assert (obj.project_dir / "Cache" / "file.txt").exists()


def test_transform_sequence_helpers():
    transform = identity_elx_transform((10, 20), (1.0, 1.0))
    assert _to_transform_sequence(None) is None
    assert _to_transform_sequence([]) is None
    seq = _to_transform_sequence([transform, transform])
    assert isinstance(seq, TransformSequence)
    assert len(seq.transforms) == 2
    assert seq.transform_sequence_index == [0, 1]

    for value in (transform, [transform]):
        seq = _original_size_transform_sequence(value)
        assert len(seq.transforms) == 1
        assert seq.transform_sequence_index == [0]


@pytest.mark.parametrize(
    ("kind", "func"),
    [("shapes", "transform_attached_shape"), ("points", "transform_attached_point")],
)
def test_export_attachment_files_catches_key_and_value_errors(tmp_path, images, points, kind, func):
    obj = _make_project(tmp_path, images)
    obj.add_attachment_geojson("a", "shapes", get_test_file("polygons.geojson"))
    obj.add_attachment_points("a", "points", points)
    transform_seq = _to_transform_sequence([identity_elx_transform((80, 64), (1.0, 1.0))])
    export = obj._export_attachment_shapes if kind == "shapes" else obj._export_attachment_points
    with (
        patch.object(obj, "_prepare_transform", return_value=(None, transform_seq, None)),
        patch(f"image2image_reg.elastix.transform.{func}", side_effect=ValueError("bad")),
    ):
        assert export() == []
