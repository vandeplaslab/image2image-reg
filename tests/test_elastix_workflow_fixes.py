"""Regression tests for ElastixReg / Workflow / merge / wrapper fixes."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import tifffile

from image2image_reg.elastix.transform import transform_attached_point
from image2image_reg.elastix.transform_sequence import TransformSequence
from image2image_reg.elastix.transform_utils import identity_elx_transform
from image2image_reg.models import Export, Preprocessing
from image2image_reg.utils._test import get_test_file
from image2image_reg.workflows import ElastixReg
from image2image_reg.workflows.elastix import _to_transform_sequence
from image2image_reg.wrapper import ImageWrapper


def _write_image(path: Path, center: tuple[int, int] = (70, 60), shape: tuple[int, int] = (128, 160)) -> Path:
    y, x = np.mgrid[: shape[0], : shape[1]]
    image = (255 * np.exp(-((x - center[0]) ** 2 + (y - center[1]) ** 2) / 800)).astype(np.uint8)
    tifffile.imwrite(path, image)
    return path


@pytest.fixture
def images(tmp_path: Path) -> list[Path]:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    return [_write_image(data_dir / f"image_{i}.tiff", center=(60 + 5 * i, 60)) for i in range(3)]


def _make_project(tmp_path: Path, images: list[Path]) -> ElastixReg:
    obj = ElastixReg(name="test", output_dir=tmp_path, cache=True, merge=True)
    obj.add_modality("a", images[0], preprocessing=Preprocessing.basic())
    obj.add_modality("b", images[1], preprocessing=Preprocessing.basic())
    return obj


def _mark_registered(obj: ElastixReg) -> None:
    for node in obj.registration_nodes:
        node["registered"] = True
    for source in obj.registration_paths:
        obj.transformations[source] = {"full-transform-seq": TransformSequence()}


def _patch_merge_writer():
    writer = MagicMock(return_value=Path("merged.ome.tiff"))
    return (
        patch("image2image_reg.workflows.elastix._write_tiled_merge", writer),
        patch("image2image_io.models.merge.MergeImages", MagicMock()),
        writer,
    )


def test_merge_with_attachment_image_uses_attach_to_transform(tmp_path, images):
    """B1: attachment images in a merge group must use the transform of the modality they are attached to."""
    obj = _make_project(tmp_path, images)
    obj.add_attachment_images("a", "c", images[2])
    obj.add_merge_modalities("merged", ["a", "b", "c"])

    patch_writer, patch_merge, _ = _patch_merge_writer()
    with patch_writer, patch_merge, patch.object(obj, "_prepare_transform", wraps=obj._prepare_transform) as spy:
        paths = obj._transform_write_merge_images()
    assert paths == [Path("merged.ome.tiff")]
    spy.assert_any_call("a", attachment=True, attachment_modality=obj.modalities["c"], to_original_size=True)


def test_merge_channel_ids_and_as_uint8_aligned_with_images(tmp_path, images):
    """B3: channel ids must stay aligned with merged images and as_uint8 must default to None."""
    obj = _make_project(tmp_path, images)
    obj.add_modality("c", images[2], preprocessing=Preprocessing.basic())
    obj.add_merge_modalities("merged", ["a", "b", "c"])

    patch_writer, patch_merge, writer = _patch_merge_writer()
    with patch_writer, patch_merge:
        obj._transform_write_merge_images()
    kwargs = writer.call_args.kwargs
    assert kwargs["channel_ids"] == [None, None, None]
    assert kwargs["as_uint8"] is None

    obj.modalities["b"].export = Export(channel_ids=[0], as_uint8=True)
    patch_writer, patch_merge, writer = _patch_merge_writer()
    with patch_writer, patch_merge:
        obj._transform_write_merge_images()
    kwargs = writer.call_args.kwargs
    assert kwargs["channel_ids"] == [None, [0], None]
    assert kwargs["as_uint8"] is True


def test_write_extends_merge_paths(tmp_path, images):
    """B4: merged paths are added to the returned list, not nested."""
    obj = _make_project(tmp_path, images)
    obj.add_merge_modalities("merged", ["a", "b"])
    with patch.object(obj, "_transform_write_merge_images", return_value=[Path("merged.ome.tiff")]):
        paths = obj.write(write_registered=False, write_not_registered=False)
    assert paths == [Path("merged.ome.tiff")]


@pytest.mark.parametrize("fmt", ["sitk", "ome-zarr", "ome-tiff-by-tile"])
def test_write_rejects_unsupported_format(tmp_path, images, fmt):
    obj = _make_project(tmp_path, images)
    with (
        patch.object(obj, "_export_not_registered_images") as export,
        pytest.raises(ValueError, match="Unsupported format"),
    ):
        obj.write(fmt=fmt)
    export.assert_not_called()


def test_write_passes_fmt_to_attachment_images(tmp_path, images):
    obj = _make_project(tmp_path, images)
    with patch.object(obj, "_export_attachment_images", return_value=[]) as export:
        obj.write(
            fmt="ome-tiff-by-plane",
            write_registered=False,
            write_not_registered=False,
            write_attached_images=True,
            write_merged=False,
        )
    assert export.call_args.kwargs["fmt"] == "ome-tiff-by-plane"


def test_outdated_caches_are_rebuilt_before_registering_again(tmp_path, images):
    """An outdated cache is only kept while a registration depends on it."""
    obj = _make_project(tmp_path, images)
    obj.add_registration_path("a", "b", "rigid")
    obj.modalities["b"].preprocessing = Preprocessing.basic(downsample=2, rotate_counter_clockwise=90)
    obj.preprocess(max_registration_pixels=None)
    (source,) = obj.cache_dir.glob("b_*_source.json")
    (initial,) = obj.cache_dir.glob("b_*_initial.json")
    current = source.read_text(), initial.read_text()

    def _make_outdated() -> None:
        source.write_text(json.dumps({"file": images[1].name, "pixel_size": obj.modalities["b"].pixel_size}))
        initial.write_text(initial.read_text().replace("AffineTransform", "Outdated").replace("Euler", "Outdated"))

    _make_outdated()
    outdated = initial.read_text()
    assert outdated != current[1]
    obj.registration_nodes[0]["registered"] = True
    obj.preprocess(max_registration_pixels=None)
    assert initial.read_text() == outdated

    def _coregister(*args, **kwargs):
        raise RuntimeError("stop before elastix")

    with patch.object(obj, "_coregister_images", _coregister), pytest.raises(RuntimeError, match="stop before"):
        obj.register(overwrite=True, preprocess_first=False, max_registration_pixels=None, retry=False)
    assert (source.read_text(), initial.read_text()) == current


def test_register_without_registration_paths_raises(tmp_path, images):
    """B5: the 'no registration paths' error must be reachable."""
    obj = _make_project(tmp_path, images)
    with pytest.raises(ValueError, match="No registration paths"):
        obj.register()


def test_export_attachment_shapes_and_points_without_transform(tmp_path, images):
    """B6: shapes/points attached to a not-transformed modality are copied and returned."""
    obj = _make_project(tmp_path, images)
    geojson = get_test_file("polygons.geojson")
    obj.add_attachment_geojson("a", "shapes", geojson)
    points = tmp_path / "data" / "points.csv"
    points.write_text("x,y\n10,20\n30,40\n")
    obj.add_attachment_points("a", "points", points)

    paths = obj._export_attachment_shapes()
    assert paths == [obj.image_dir / geojson.name]
    assert paths[0].read_bytes() == geojson.read_bytes()

    paths = obj._export_attachment_points()
    assert paths == [obj.image_dir / points.name]
    assert paths[0].read_bytes() == points.read_bytes()


def test_export_overwrite_replaces_attachments_made_with_other_clip(tmp_path, images):
    """Points exported again with another clip setting replace the earlier export only with `overwrite`."""
    obj = _make_project(tmp_path, images)
    points = tmp_path / "data" / "points.csv"
    points.write_text("cell,x,y\n1,10,20\n2,5000,5000\n")
    obj.add_attachment_points("a", "points", points)
    transform_seq = _to_transform_sequence([identity_elx_transform((160, 128), (1.0, 1.0))])

    with patch.object(obj, "_prepare_transform", return_value=(None, transform_seq, None)):
        (path,) = obj._export_attachment_points(clip="ignore")
        assert len(path.read_text().splitlines()) == 3
        assert obj._export_attachment_points(clip="part-remove") == []
        assert obj._export_attachment_points(clip="part-remove", overwrite=True) == [path]
    assert len(path.read_text().splitlines()) == 2


@pytest.mark.parametrize(
    ("columns", "clip", "expected"),
    [
        ("x,y", "ignore", "aaaaabb"),
        ("x,y", "remove", "aaaabb"),
        ("x,y", "part-remove", "aaaabb"),
        ("vertex_x,vertex_y", "remove", ""),
        ("vertex_x,vertex_y", "part-remove", "aaaa"),
    ],
)
def test_clip_groups_only_vertices(tmp_path, columns, clip, expected):
    """Points labelled with a cell (e.g. transcripts) are clipped one by one, vertices as shapes."""
    points = tmp_path / "points.csv"
    rows = ["a,10,20", "a,20,20", "a,20,30", "a,10,30", "a,5000,30", "b,10,20", "b,20,20"]
    points.write_text("\n".join([f"cell_id,{columns}", *rows]))
    transform_seq = _to_transform_sequence([identity_elx_transform((160, 128), (1.0, 1.0))])
    output = transform_attached_point(transform_seq, points, 1.0, tmp_path / "output.csv", clip=clip)
    assert "".join(line[0] for line in output.read_text().splitlines()[1:]) == expected


def test_export_never_overwrites_source_files(tmp_path, images):
    """Images and attachments located in the output directory are kept, even with `overwrite`."""
    obj = ElastixReg(name="test", output_dir=tmp_path, cache=True, merge=True)
    image = _write_image(obj.image_dir / "image.ome.tiff")
    points = obj.image_dir / "points.csv"
    points.write_text("x,y\n10,20\n")
    obj.add_modality("a", image, preprocessing=Preprocessing.basic())
    obj.add_modality("b", images[1], preprocessing=Preprocessing.basic())
    obj.add_attachment_points("a", "points", points)
    before = image.read_bytes(), points.read_bytes()

    transform_seq = _to_transform_sequence([identity_elx_transform((160, 128), (1.0, 1.0))])
    with patch.object(obj, "_prepare_transform", return_value=(obj.modalities["a"], transform_seq, image)):
        assert obj._export_registered_images(["a"], overwrite=True) == []
        assert obj._export_not_registered_images(["a"], overwrite=True) == []
        assert obj._export_attachment_points(overwrite=True) == []
    assert (image.read_bytes(), points.read_bytes()) == before


def test_load_registered_transform_with_unknown_edge(tmp_path, images):
    obj = _make_project(tmp_path, images)
    edge = {"modalities": {"source": "a", "target": "b"}}
    assert obj._find_edge_by_edge(edge) == (None, None)
    assert obj._load_registered_transform(edge, "b") is None


def test_add_registration_path_accepts_single_transform_name(tmp_path, images):
    obj = _make_project(tmp_path, images)
    obj.add_registration_path("a", "b", transform="rigid")
    assert obj.registration_nodes[0]["params"] == ["rigid"]


def test_rename_modality_updates_merge_and_caches(tmp_path, images):
    obj = _make_project(tmp_path, images)
    obj.add_registration_path("a", "b", transform=["rigid"])
    obj.add_merge_modalities("merged", ["a", "b"])
    obj.transformations = {"a": {"full-transform-seq": TransformSequence()}}
    obj.original_size_transforms = {"b": [{"Size": ["1", "1"]}]}
    obj.preprocessed_cache["image_sizes"] = {"a": (1, 1), "b": (2, 2)}

    obj.rename_modality("a", "source")
    obj.rename_modality("b", "target")
    assert obj.merge_modalities == {"merged": ["source", "target"]}
    assert list(obj.transformations) == ["source"]
    assert list(obj.original_size_transforms) == ["target"]
    assert obj.preprocessed_cache["image_sizes"] == {"source": (1, 1), "target": (2, 2)}
    assert obj.registration_paths == {"source": ["target"]}


def test_remove_modality_updates_merge_and_transform_path_map(tmp_path, images):
    obj = _make_project(tmp_path, images)
    obj.add_modality("c", images[2], preprocessing=Preprocessing.basic())
    obj.add_registration_path("a", "b", transform=["rigid"])
    obj.add_registration_path("c", "b", transform=["rigid"])
    obj.add_merge_modalities("merged", ["a", "c"])
    obj.add_merge_modalities("only-a", ["a"])
    assert set(obj.transform_path_map) == {"a", "c"}

    obj.remove_modality("a")
    assert obj.merge_modalities == {"merged": ["c"]}
    assert set(obj.transform_path_map) == {"c"}


def test_add_modality_respects_explicit_transform_mask(tmp_path, images):
    obj = _make_project(tmp_path, images)
    # explicit value on preprocessing wins
    modality = obj.add_modality("c", images[2], preprocessing=Preprocessing(transform_mask=False), overwrite=True)
    assert modality.preprocessing.transform_mask is False
    # otherwise the argument (default True) is applied
    modality = obj.add_modality("c", images[2], preprocessing=Preprocessing.basic(), overwrite=True)
    assert modality.preprocessing.transform_mask is True
    modality = obj.add_modality(
        "c", images[2], preprocessing=Preprocessing.basic(), transform_mask=False, overwrite=True
    )
    assert modality.preprocessing.transform_mask is False


def test_has_attachments_returns_bool(tmp_path, images):
    obj = _make_project(tmp_path, images)
    assert obj.has_attachments("a") is False
    obj.add_attachment_images("a", "c", images[2])
    assert obj.has_attachments("a") is True


def test_export_transforms_writes_not_registered(tmp_path, images):
    """`export_transforms` must not gate not-registered modalities on the registered list."""
    obj = ElastixReg(name="test", output_dir=tmp_path, cache=True)
    obj.add_modality("a", images[0], preprocessing=Preprocessing.basic(), output_pixel_size=2.0)
    obj.export_transforms(write_registered=False)
    assert (obj.final_transformations_dir / "image_0.elastix.json").exists()


def test_prepare_transform_does_not_hide_missing_cache(tmp_path, images):
    """A registered modality with missing preprocessed cache must raise, not export as not-registered."""
    obj = _make_project(tmp_path, images)
    obj.modalities["b"].preprocessing.downsample = 2
    obj.add_registration_path("a", "b", transform=["rigid"])
    _mark_registered(obj)
    with pytest.raises(KeyError):
        obj._prepare_transform("a")


@pytest.mark.parametrize("kind", ["bbox", "polygon"])
def test_prepare_not_registered_transform_applies_original_size_once(tmp_path, images, kind):
    """B2: cropped not-registered modality must only get the original-size transform once."""
    obj = _make_project(tmp_path, images)
    modality = obj.modalities["b"]
    modality.preprocessing.use_crop = True
    if kind == "bbox":
        modality.preprocessing.crop_bbox = (20, 10, 80, 60)
    else:
        # a polygon crops to its bounding box, here the same as the bbox above
        modality.preprocessing.crop_polygon = [np.array([[20, 10], [100, 10], [20, 70]])]
    wrapper = obj._preprocess_image(modality, max_registration_pixels=None)
    # registration stores the original-size transform of the target
    obj.original_size_transforms["b"] = wrapper.original_size_transform

    _, transform_seq, _ = obj._prepare_not_registered_transform("b")
    assert transform_seq.n_transforms == 2  # crop + original size
    # crop followed by the original-size transform is an identity mapping in the original image space
    np.testing.assert_allclose(transform_seq.final_transform.TransformPoint((50.0, 40.0)), (50.0, 40.0))


def test_merge_returns_output_and_honours_overwrite(tmp_path, images):
    from image2image_reg.workflows.merge import merge

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    path = merge("test", images[:2], output_dir, None)
    assert path == output_dir / "test_merged-registered.ome.tiff"
    assert path.exists()

    mtime = path.stat().st_mtime_ns
    assert merge("test", images[:2], output_dir, None) == path
    assert path.stat().st_mtime_ns == mtime
    merge("test", images[:2], output_dir, None, overwrite=True)
    assert path.stat().st_mtime_ns != mtime


def test_merge_rejects_unsupported_format(tmp_path, images):
    from image2image_reg.workflows.merge import merge

    with pytest.raises(ValueError, match="Unsupported format"):
        merge("test", images[:2], tmp_path, None, fmt="ome-zarr")


def test_load_cache_keeps_override_preprocessing(tmp_path, images):
    """`load_cache` must not replace the edge-override preprocessing with the modality-level one."""
    obj = _make_project(tmp_path, images)
    modality = obj.modalities["a"]
    override = Preprocessing.basic()
    override.invert_intensity = True

    wrapper = ImageWrapper(modality, override)
    wrapper.preprocess(max_registration_pixels=None)
    wrapper.save_cache(obj.cache_dir)

    wrapper = ImageWrapper(modality, override)
    wrapper.load_cache(obj.cache_dir)
    assert wrapper.preprocessing is override


def test_load_from_i2reg_accepts_legacy_config(tmp_path, images):
    """O3: configs written before `pairwise` / `attachment_shapes` existed must still load."""
    import json

    obj = _make_project(tmp_path, images)
    obj.add_registration_path("a", "b", transform=["rigid"])
    obj.pairwise = True
    obj.save()
    config_path = obj.project_dir / ElastixReg.CONFIG_NAME
    config = json.loads(config_path.read_text())
    del config["pairwise"]
    config["attachment_geojsons"] = config.pop("attachment_shapes", None)
    config_path.write_text(json.dumps(config))

    loaded = ElastixReg(project_dir=obj.project_dir, pairwise=True)
    loaded.load_from_i2reg()
    assert loaded.pairwise is False
    assert loaded.registration_paths == {"a": ["b"]}


def test_not_registered_edge_only_crop_is_exported_untransformed(tmp_path, images):
    """O6: a crop that only exists in the edge override must not shift the not-registered target."""
    obj = _make_project(tmp_path, images)
    crop = Preprocessing.basic()
    crop.use_crop = True
    crop.crop_bbox = (20, 10, 80, 60)
    wrapper = obj._preprocess_image(obj.modalities["b"], crop, max_registration_pixels=None)
    assert wrapper.original_size_transform
    obj.original_size_transforms["b"] = wrapper.original_size_transform

    _, transform_seq, _ = obj._prepare_not_registered_transform("b")
    assert transform_seq is None
    assert obj.original_size_transforms["b"] == wrapper.original_size_transform


def test_not_registered_missing_cache_keeps_stored_original_size(tmp_path, images):
    """O6: a missing cache must not erase the original-size transform stored during registration."""
    obj = _make_project(tmp_path, images)
    modality = obj.modalities["b"]
    modality.preprocessing.use_crop = True
    modality.preprocessing.crop_bbox = (20, 10, 80, 60)
    stored = [{"Size": ["1", "1"]}]
    obj.original_size_transforms["b"] = stored

    _, transform_seq, _ = obj._prepare_not_registered_transform("b")
    assert transform_seq is None  # no crop transform, so the original-size transform is not applied on its own
    assert obj.original_size_transforms["b"] is stored


def test_is_registered_requires_registration_paths(tmp_path, images):
    """O7: a project without registration paths is not registered, but nothing is pending either."""
    obj = _make_project(tmp_path, images)
    assert obj.is_registered is False
    assert obj.registration_pending is False

    obj.add_registration_path("a", "b", transform=["rigid"])
    assert obj.is_registered is False
    assert obj.registration_pending is True

    _mark_registered(obj)
    assert obj.is_registered is True
    assert obj.registration_pending is False


def test_rename_registered_modality_reloads_transforms(tmp_path, images):
    """O4: renaming registered modalities and saving must keep the transforms loadable."""
    obj = ElastixReg(name="test", output_dir=tmp_path, cache=True)
    obj.add_modality("a", get_test_file("ellipse_moving.tiff"), preprocessing=Preprocessing.basic())
    obj.add_modality("b", get_test_file("ellipse_target.tiff"), preprocessing=Preprocessing.basic())
    obj.add_registration_path("a", "b", transform=["rigid", "affine"])
    obj.register()
    point = (50.0, 40.0)
    expected = obj.transformations["a"]["full-transform-seq"].final_transform.TransformPoint(point)

    obj.rename_modality("a", "source")
    obj.rename_modality("b", "target")
    assert list(obj.transformations["source"])[:2] == ["initial-source", "000-to-target"]
    obj.save()

    names = {p.name for p in obj.transformations_dir.iterdir()}
    assert names == {"source_to_target_transformations.json"}
    assert not [p for p in obj.cache_dir.iterdir() if p.name.startswith(("a_hash=", "b_hash="))]
    assert [p for p in obj.cache_dir.iterdir() if p.name.startswith("source_hash=")]

    loaded = ElastixReg.from_path(obj.project_dir)
    assert loaded.is_registered
    sequence = loaded.transformations["source"]["full-transform-seq"]
    np.testing.assert_allclose(sequence.final_transform.TransformPoint(point), expected)


def test_rename_swap_moves_files_without_overwriting(tmp_path):
    from image2image_reg.workflows.elastix import _compose_renames, _move_files

    assert _compose_renames([("a", "tmp"), ("b", "a"), ("tmp", "b")]) == {"a": "b", "b": "a"}
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "b.txt").write_text("b")
    _move_files([(tmp_path / "a.txt", tmp_path / "b.txt"), (tmp_path / "b.txt", tmp_path / "a.txt")])
    assert (tmp_path / "a.txt").read_text() == "b"
    assert (tmp_path / "b.txt").read_text() == "a"


def test_prepare_transform_without_loaded_transforms_raises_clear_error(tmp_path, images):
    """A registration path whose transforms were never loaded (quick load / not run) must say so."""
    obj = _make_project(tmp_path, images)
    obj.add_registration_path("a", "b", transform=["rigid"])
    with pytest.raises(ValueError, match="No registration transforms for 'a'"):
        obj._prepare_transform("a")


def test_write_image_with_full_channel_names_and_subset_of_ids(tmp_path):
    """Export names given for every channel must be reduced to the exported channel ids before writing."""
    path = tmp_path / "multi.tiff"
    tifffile.imwrite(path, np.random.default_rng(0).integers(0, 255, (3, 64, 64), dtype=np.uint8))
    obj = ElastixReg(name="test", output_dir=tmp_path, cache=True)
    obj.add_modality("m", path, preprocessing=Preprocessing.basic())
    obj.modalities["m"].export = Export(channel_ids=[0, 2], channel_names=["DAPI", "CD3", "CD8"])

    output = obj._transform_write_image("m", None, obj.image_dir / "m")
    with tifffile.TiffFile(output) as tif:
        assert tif.series[0].shape[0] == 2
        assert 'Name="DAPI"' in tif.ome_metadata
        assert 'Name="CD8"' in tif.ome_metadata
        assert 'Name="CD3"' not in tif.ome_metadata


def test_add_registration_path_stores_presets_by_name(tmp_path, images):
    """Enum members must be stored by name so that the saved config reloads."""
    from image2image_reg.elastix.registration import Registration

    obj = _make_project(tmp_path, images)
    obj.add_registration_path("a", "b", transform=[Registration.rigid, "nl-reduced"])
    assert obj.registration_nodes[0]["params"] == ["rigid", "nl-reduced"]
    obj.save()
    assert ElastixReg.from_path(obj.project_dir).registration_nodes[0]["params"] == ["rigid", "nl-reduced"]
