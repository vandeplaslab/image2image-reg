"""Tiled image export must write the same images as the plane-by-plane `OmeTiffWriter`."""

from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

pytest.importorskip("image2image_io.writers.tiff_tile_writer")

import tifffile
from click.testing import CliRunner
from image2image_io.models.merge import MergeImages
from image2image_io.readers import ArrayImageReader, get_simple_reader
from image2image_io.writers import OmeTiffTileWriter, OmeTiffWriter, write_ome_tiff_from_array
from image2image_io.writers.merge_tiff_writer import MergeOmeTiffWriter

from image2image_reg.cli import cli
from image2image_reg.elastix.tiles import TransformedImageArray, resample_region
from image2image_reg.elastix.transform_sequence import Transform, TransformSequence
from image2image_reg.elastix.transformation_map import BASE_AFFINE_TRANSFORM
from image2image_reg.workflows.elastix import _write_tiled_image, _write_tiled_merge
from image2image_reg.workflows.transform import transform_elastix

RESOLUTION = 0.5
SHAPE = (520, 610)


def _smooth(rng: np.random.Generator, n: int) -> np.ndarray:
    yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]]
    out = []
    for i in range(n):
        image = np.sin(yy / (17 + 3 * i)) * np.cos(xx / (23 + 5 * i)) + rng.normal(0, 0.1, SHAPE)
        out.append(image)
    return np.stack(out)


@pytest.fixture(scope="module")
def images(tmp_path_factory) -> dict[str, str]:
    rng = np.random.default_rng(42)
    path = tmp_path_factory.mktemp("source")
    data = _smooth(rng, 3)
    multi = ((data - data.min()) / np.ptp(data) * 60000).astype(np.uint16)
    rgb = np.moveaxis(((data - data.min()) / np.ptp(data) * 255).astype(np.uint8), 0, -1)
    gray = data[:1].astype(np.float32)
    paths = {}
    for name, array, names in [
        ("multi", multi, ["A", "B", "C"]),
        ("rgb", rgb, None),
        ("gray", gray, ["G"]),
    ]:
        paths[name] = str(
            write_ome_tiff_from_array(path / f"{name}.ome.tiff", None, array, RESOLUTION, channel_names=names)
        )
    return paths


def _affine_sequence(
    matrix: list[float],
    translation: tuple[float, float],
    size: tuple[int, int] = (SHAPE[1], SHAPE[0]),
    spacing: float = RESOLUTION,
    interpolator: str = "FinalLinearInterpolator",
) -> TransformSequence:
    transform = deepcopy(BASE_AFFINE_TRANSFORM)
    transform["TransformParameters"] = [str(i) for i in [*matrix, *translation]]
    transform["CenterOfRotationPoint"] = ["150", "130"]
    transform["Size"] = [str(i) for i in size]
    transform["Spacing"] = [str(spacing), str(spacing)]
    transform["ResampleInterpolator"] = [interpolator]
    return TransformSequence([Transform(transform)], transform_sequence_index=[0])


def _deformable_sequence() -> TransformSequence:
    sequence = _affine_sequence([1, 0, 0, 1], (0, 0), interpolator="FinalBSplineInterpolator")
    image = sitk.Image([SHAPE[1], SHAPE[0]], sitk.sitkFloat64)
    image.SetSpacing((RESOLUTION, RESOLUTION))
    bspline = sitk.BSplineTransformInitializer(image, [5, 5])
    params = np.asarray(bspline.GetParameters())
    params[:] = np.sin(np.arange(len(params)) / 3) * 6
    bspline.SetParameters(params)
    sequence._composite_transform = bspline
    sequence.resampler = None
    return sequence


def _read(path) -> tuple[list[np.ndarray], str]:
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        return [level.asarray() for level in series.levels], tif.ome_metadata


def _write_both(tmp_path, reader, sequence, monkeypatch, **kwargs) -> tuple[list[np.ndarray], list[np.ndarray]]:
    # a tiny block budget makes every tile a separate (resampled) block
    monkeypatch.setattr(OmeTiffTileWriter, "max_block_bytes", 256 * 256 * 3)
    old = OmeTiffWriter(reader, transformer=sequence).write(
        "old",
        output_dir=tmp_path,
        tile_size=256,
        overwrite=True,
        **kwargs,
    )
    new = _write_tiled_image(reader, sequence, "new", tmp_path, tile_size=256, **kwargs)
    (old_levels, old_xml), (new_levels, new_xml) = _read(old), _read(new)

    def _normalize(xml: str) -> str:
        return re.sub(r'UUID="urn:uuid:[^"]+"', "", xml).replace('Name="old', 'Name="new')

    assert _normalize(old_xml) == _normalize(new_xml)
    assert [a.shape for a in old_levels] == [a.shape for a in new_levels]
    assert [a.dtype for a in old_levels] == [a.dtype for a in new_levels]
    return old_levels, new_levels


def _assert_same_pixels(expected: np.ndarray, actual: np.ndarray) -> None:
    """Pixels must match, up to rounding: a block's physical origin is computed as `origin + x * spacing` rather than
    stepped to from the image origin, so an integer value that lands on a .5 boundary may round the other way."""
    if np.issubdtype(expected.dtype, np.floating):
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        return
    diff = np.abs(expected.astype(np.int64) - actual.astype(np.int64))
    assert diff.max() <= 1
    assert np.count_nonzero(diff) / diff.size < 1e-3


def _assert_same_warp(expected: np.ndarray, actual: np.ndarray) -> None:
    """A non-linear transform is accurate to about 0.01 source pixels, so pixels differ by a fraction of the noise of
    the image; a pixel on the border of the source may fall on its other side."""
    diff = np.abs(expected.astype(np.float64) - actual)
    assert np.count_nonzero(diff > 0.01) / diff.size < 1e-5


ROTATION = [np.cos(0.2), -np.sin(0.2), np.sin(0.2), np.cos(0.2)]


@pytest.mark.parametrize(
    ("kind", "sequence", "kwargs"),
    [
        ("multi", None, {}),
        ("multi", lambda: _affine_sequence(ROTATION, (12.5, -7.25)), {}),
        ("multi", lambda: _affine_sequence([1.1, 0.15, -0.05, 0.9], (3, 4), size=(300, 280), spacing=1.1), {}),
        (
            "multi",
            lambda: _affine_sequence(ROTATION, (5, 5), interpolator="FinalNearestNeighborInterpolator"),
            {"channel_ids": [2, 0], "channel_names": ["C", "A"]},
        ),
        (
            "multi",
            lambda: _affine_sequence(ROTATION, (5, 5)),
            {"channel_ids": [(0, 1), 2], "channel_names": ["mip", "C"], "as_uint8": True},
        ),
        ("rgb", None, {}),
        ("rgb", lambda: _affine_sequence(ROTATION, (-20, 11), interpolator="FinalNearestNeighborInterpolator"), {}),
        ("rgb", lambda: _affine_sequence(ROTATION, (-20, 11)), {"channel_ids": [2, 1, 0]}),
        ("gray", lambda: _affine_sequence(ROTATION, (8, 3)), {"as_uint8": True}),
    ],
)
def test_tiled_export_matches_plane_writer(tmp_path, monkeypatch, images, kind, sequence, kwargs) -> None:
    reader = get_simple_reader(images[kind])
    old, new = _write_both(tmp_path, reader, sequence() if sequence else None, monkeypatch, **kwargs)
    _assert_same_pixels(old[0], new[0])
    # level 1 uses the same 2x2 area kernel in both writers
    if len(old) > 1:
        np.testing.assert_allclose(old[1].astype(float), new[1].astype(float), atol=1)


def test_tiled_export_deformable_bspline(tmp_path, monkeypatch, images) -> None:
    reader = get_simple_reader(images["gray"])
    old, new = _write_both(tmp_path, reader, _deformable_sequence(), monkeypatch)
    _assert_same_warp(old[0], new[0])


@pytest.mark.parametrize("inverse", [False, True])
def test_apply_writes_the_same_image_as_the_plane_writer(tmp_path, images, inverse: bool) -> None:
    sequence = _affine_sequence(ROTATION, (12.5, -7.25))
    transform_file = sequence.to_json(tmp_path / "transform.elastix.json")
    source = images["multi"]
    (path,) = transform_elastix([source], transform_file, tmp_path / "apply", inverse=inverse)
    assert Path(path).name == "multi_transformed.ome.tiff"

    sequence.set_inverse(inverse)
    old = OmeTiffWriter(get_simple_reader(source), transformer=sequence).write("old", output_dir=tmp_path)
    _assert_same_pixels(_read(old)[0][0], _read(path)[0][0])


def test_apply_reports_files_it_cannot_transform(tmp_path, images) -> None:
    transform_file = _affine_sequence(ROTATION, (12.5, -7.25)).to_json(tmp_path / "transform.elastix.json")
    unreadable = tmp_path / "notes.xyz"
    unreadable.write_text("not an image")
    (tmp_path / "out").mkdir()
    args = ["elastix", "apply", "-t", str(transform_file), "-o", str(tmp_path / "out")]
    result = CliRunner().invoke(cli, [*args, "-f", str(unreadable), "-f", images["gray"]])
    assert result.exit_code == 1, result.output
    assert [path.name for path in (tmp_path / "out").iterdir()] == ["gray_transformed.ome.tiff"]


def test_apply_does_not_replace_the_image(tmp_path, images) -> None:
    transform_file = _affine_sequence(ROTATION, (12.5, -7.25)).to_json(tmp_path / "transform.elastix.json")
    source = Path(images["gray"])
    before = source.read_bytes()
    with pytest.raises(ValueError, match="would overwrite"):
        transform_elastix([source], transform_file, source.parent, suffix="")
    assert source.read_bytes() == before


def test_transformed_image_array_reads_bounded_regions(images) -> None:
    reader = get_simple_reader(images["multi"])
    array = TransformedImageArray(reader, _affine_sequence(ROTATION, (12.5, -7.25)), max_source_bytes=64 * 64 * 2 * 2)
    assert array.shape == (3, *SHAPE)
    block = array[1, 100:164, 200:264]
    assert block.shape == (64, 64)
    assert block.dtype == np.uint16


def test_transformed_image_array_rejects_rotated_direction(images) -> None:
    reader = get_simple_reader(images["multi"])
    sequence = _affine_sequence(ROTATION, (0, 0))
    sequence.output_direction = (0.0, 1.0, -1.0, 0.0)
    with pytest.raises(ValueError, match="identity output direction"):
        TransformedImageArray(reader, sequence)


@pytest.mark.parametrize("sequence", [lambda: _affine_sequence(ROTATION, (-20, 11)), _deformable_sequence])
def test_transformed_rgb_reads_samples_at_once(images, sequence) -> None:
    """Resampling the interleaved RGB crop at once gives exactly the per-sample result, also when the crop is split."""
    reader = get_simple_reader(images["rgb"])
    sequence = sequence()
    array = TransformedImageArray(reader, sequence, max_source_bytes=96 * 96 * 3 * 2)
    block = array[130:260, 200:370]
    per_sample = np.stack(
        [
            resample_region(
                reader,
                array.transform,
                channel,
                origin=array.origin,
                spacing=array.spacing,
                region=(130, 200, 130, 170),
                max_source_bytes=96 * 96 * 2,
                interpolator=array.interpolator,
            )
            for channel in range(3)
        ],
        axis=-1,
    )
    assert block.shape == (130, 170, 3)
    np.testing.assert_array_equal(block, per_sample)


def _merge(images, kinds, names) -> MergeImages:
    return MergeImages([images[kind] for kind in kinds], [RESOLUTION] * len(kinds), channel_names=names)


@pytest.mark.parametrize(
    ("kinds", "names", "sequences", "channel_ids", "as_uint8"),
    [
        (["multi", "gray"], [["A", "B", "C"], ["G"]], [None, None], [None, None], None),
        (
            ["multi", "gray"],
            [["A", "B", "C"], ["G"]],
            [lambda: _affine_sequence(ROTATION, (12.5, -7.25)), None],
            [[2, 0], None],
            None,
        ),
        (
            ["multi", "rgb"],
            [["A", "B", "C"], ["R", "G", "B"]],
            [None, lambda: _affine_sequence(ROTATION, (-20, 11))],
            [[1], [2, 0]],
            True,
        ),
        (["multi", "gray"], [["A", "B", "C"], ["G"]], [None, _deformable_sequence], [None, None], None),
        # an RGB image named as one channel, as when its reader does not split RGB, keeps the names of its samples
        (["multi", "rgb"], [["A", "B", "C"], ["RGB"]], [None, None], [None, None], None),
    ],
)
def test_tiled_merge_matches_merge_writer(
    tmp_path, monkeypatch, images, kinds, names, sequences, channel_ids, as_uint8
) -> None:
    monkeypatch.setattr(OmeTiffTileWriter, "max_block_bytes", 256 * 256 * 3)
    transformations = [sequence() if sequence else None for sequence in sequences]
    old = MergeOmeTiffWriter(_merge(images, kinds, names), transformers=transformations).write(
        "old", kinds, output_dir=tmp_path, tile_size=256, as_uint8=as_uint8, channel_ids=channel_ids
    )
    new = _write_tiled_merge(
        _merge(images, kinds, names),
        transformations,
        kinds,
        "new",
        tmp_path,
        channel_ids=channel_ids,
        as_uint8=as_uint8,
        tile_size=256,
    )
    new_levels, new_xml = _read(new)
    old_levels, old_xml = _read(old)
    old_image = old_levels[0]

    def _normalize(xml: str) -> str:
        return re.sub(r'UUID="urn:uuid:[^"]+"', "", xml).replace('Name="old', 'Name="new')

    assert _normalize(old_xml) == _normalize(new_xml)
    assert f'SizeX="{SHAPE[1]}" SizeY="{SHAPE[0]}"' in new_xml
    assert len(old_levels) == len(new_levels)
    assert old_image.shape == new_levels[0].shape
    assert old_image.dtype == new_levels[0].dtype
    # integer channels are resampled before they are cast to the merged type, so they keep the rounding tolerance
    if _deformable_sequence in sequences:
        _assert_same_warp(old_image, new_levels[0])
    else:
        diff = np.abs(old_image.astype(np.float64) - new_levels[0])
        assert diff.max() <= 1
        assert np.count_nonzero(diff > 1e-4) / diff.size < 1e-3
    # every sub-resolution halves the full-resolution grid
    height, width = new_levels[0].shape[-2:]
    assert [level.shape[-2:] for level in new_levels] == [(height >> k, width >> k) for k in range(len(new_levels))]


def test_tiled_merge_keeps_uint8_values_with_as_uint8(tmp_path) -> None:
    # unlike `MergeOmeTiffWriter`, uint8 channels are not stretched to 0-255, as in the export of a single image
    array = np.random.default_rng(0).integers(20, 200, (2, 300, 400), dtype=np.uint8)
    merge = MergeImages([ArrayImageReader(tmp_path, array), ArrayImageReader(tmp_path, array)], [1, 1])
    path = _write_tiled_merge(
        merge, [None, None], ["a", "b"], "new", tmp_path, channel_ids=[None, None], as_uint8=True, tile_size=256
    )
    levels, _ = _read(path)
    assert levels[0].dtype == np.uint8
    np.testing.assert_array_equal(levels[0], np.concatenate([array, array]))
