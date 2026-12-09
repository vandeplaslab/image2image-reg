"""Regression tests for follow-up fixes found during batch 2."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import tifffile
from click.testing import CliRunner

from image2image_reg.elastix.transform import (
    _transform_geojson_features_as_df,
    remove_invalid_points,
    transform_points_as_image,
)
from image2image_reg.elastix.transform_sequence import Transform, TransformSequence
from image2image_reg.elastix.transformation_map import BASE_TRANSLATION_TRANSFORM
from image2image_reg.models import Preprocessing
from image2image_reg.workflows import ElastixReg

ELASTIX_PARAMS = """// custom parameter file
(Transform "EulerTransform")
(NumberOfResolutions 2)
(MaximumNumberOfIterations 10 20)
"""


def _translation(tx: float, ty: float, size: tuple[int, int] = (100, 100), spacing: float = 1.0) -> dict:
    tform = deepcopy(BASE_TRANSLATION_TRANSFORM)
    tform["TransformParameters"] = [str(tx), str(ty)]
    tform["Size"] = [str(size[0]), str(size[1])]
    tform["Spacing"] = [str(spacing), str(spacing)]
    return tform


def _feature(geometry_type: str, coordinates: list, props: dict) -> dict:
    return {"type": "Feature", "geometry": {"type": geometry_type, "coordinates": coordinates}, "properties": props}


def _square(x0: float, y0: float, size: float) -> list[list[float]]:
    return [[x0, y0], [x0 + size, y0], [x0 + size, y0 + size], [x0, y0 + size], [x0, y0]]


def _transform_as_df(features: list[dict], clip: str = "ignore") -> list[dict]:
    seq = TransformSequence([Transform(_translation(0, 0))], [0])
    return _transform_geojson_features_as_df(deepcopy(features), seq, is_px=False, as_px=False, clip=clip)


# 1. `_renumber_props` attached properties to the wrong geometry
def test_geojson_as_df_keeps_properties_with_their_geometry() -> None:
    features = [_feature("Polygon", [_square(10 * i, 10 * i, 5)], {"name": f"shape-{i}"}) for i in range(3)]
    result = _transform_as_df(features)
    assert len(result) == 3
    for i, feature in enumerate(result):
        assert feature["properties"] == {"name": f"shape-{i}"}
        np.testing.assert_allclose(np.asarray(feature["geometry"]["coordinates"][0]).min(axis=0), [10 * i, 10 * i])


def test_geojson_as_df_keeps_properties_when_a_feature_is_removed() -> None:
    features = [
        _feature("Polygon", [_square(10, 10, 5)], {"name": "first"}),
        _feature("Polygon", [_square(500, 500, 5)], {"name": "outside"}),
        _feature("Polygon", [_square(30, 30, 5)], {"name": "last"}),
    ]
    result = _transform_as_df(features, clip="remove")
    assert [feature["properties"]["name"] for feature in result] == ["first", "last"]
    np.testing.assert_allclose(np.asarray(result[1]["geometry"]["coordinates"][0]).min(axis=0), [30, 30])


# 3. `remove_invalid_points` dropped Point features
def test_geojson_as_df_keeps_points() -> None:
    features = [
        _feature("Point", [20.0, 25.0], {"name": "point"}),
        _feature("Polygon", [_square(10, 10, 5)], {"name": "polygon"}),
        _feature("MultiPoint", [[1.0, 2.0], [3.0, 4.0]], {"name": "multipoint"}),
    ]
    result = _transform_as_df(features)
    assert [feature["properties"]["name"] for feature in result] == ["point", "polygon", "multipoint"]
    assert result[0]["geometry"]["coordinates"] == [20.0, 25.0]


def test_remove_invalid_points_with_type_key_only_filters_polygons() -> None:
    df = pl.DataFrame(
        {
            "unique_index": [1, 2, 2, 3, 3, 4, 4, 4],
            "type": ["pt", "mpt", "mpt", "pg", "pg", "pg", "pg", "pg"],
            "x": np.arange(8, dtype=float),
            "y": np.arange(8, dtype=float),
        }
    )
    assert remove_invalid_points(df, "unique_index", type_key="type")["unique_index"].unique().to_list() == [1, 2, 4]
    # without the type key every short group is dropped (CSV path behaviour is unchanged)
    assert remove_invalid_points(df, "unique_index")["unique_index"].unique().to_list() == [4]


# 2. `transform_points_as_image` raised IndexError when the first pass transformed nothing
def test_transform_points_as_image_handles_nothing_transformed() -> None:
    # translation moves every point far outside the 20x20 output grid
    seq = TransformSequence([Transform(_translation(-1000, -1000, size=(20, 20)))], [0])
    x = np.array([5.0, 10.0])
    y = np.array([5.0, 10.0])
    tx, ty = transform_points_as_image(seq, x, y, 20, 20, df=None, in_px=True, as_px=True, silent=True)
    assert tx.shape == x.shape
    assert ty.shape == y.shape
    assert np.isnan(tx).all()
    assert np.isnan(ty).all()


# 4. module-level `transform_points` mutated the caller's input
@pytest.mark.parametrize("is_px", [False, True])
def test_transform_points_does_not_mutate_input(is_px: bool) -> None:
    seq = TransformSequence([Transform(_translation(5, 0))], [0])
    points = np.array([[20.0, 20.0], [30.0, 40.0]])
    original = points.copy()
    transformed = seq.transform_points(points, is_px=is_px, as_px=is_px)
    np.testing.assert_allclose(points, original)
    np.testing.assert_allclose(transformed, original - [5, 0])


# 5. custom elastix parameter files in `add_registration_path`
def _write_image(path: Path) -> Path:
    y, x = np.mgrid[:64, :64]
    tifffile.imwrite(path, (255 * np.exp(-((x - 30) ** 2 + (y - 30) ** 2) / 200)).astype(np.uint8))
    return path


@pytest.mark.parametrize("as_path", [False, True])
def test_add_registration_path_accepts_parameter_file(tmp_path: Path, as_path: bool) -> None:
    param_file = tmp_path / "custom-params.txt"
    param_file.write_text(ELASTIX_PARAMS)
    obj = ElastixReg(name="test", output_dir=tmp_path, cache=True, merge=False)
    obj.add_modality("a", _write_image(tmp_path / "a.tiff"), preprocessing=Preprocessing.basic())
    obj.add_modality("b", _write_image(tmp_path / "b.tiff"), preprocessing=Preprocessing.basic())
    transform = param_file if as_path else str(param_file)
    obj.add_registration_path("a", "b", transform=["rigid", transform])
    assert obj.registration_nodes[0]["params"] == ["rigid", str(param_file)]

    obj.save()
    reloaded = ElastixReg.from_path(obj.project_dir)
    assert reloaded.registration_nodes[0]["params"] == ["rigid", str(param_file)]


def test_add_registration_path_rejects_unknown_method(tmp_path: Path) -> None:
    obj = ElastixReg(name="test", output_dir=tmp_path, cache=True, merge=False)
    obj.add_modality("a", _write_image(tmp_path / "a.tiff"), preprocessing=Preprocessing.basic())
    obj.add_modality("b", _write_image(tmp_path / "b.tiff"), preprocessing=Preprocessing.basic())
    with pytest.raises(ValueError):
        obj.add_registration_path("a", "b", transform=["rigid", str(tmp_path / "missing.txt")])


# 6. merge CLI only offers formats that `merge()` supports
def test_merge_cli_rejects_ome_zarr(tmp_path: Path) -> None:
    from image2image_reg.cli.merge import merge

    result = CliRunner().invoke(merge, ["-n", "x", "-p", str(tmp_path), "-o", str(tmp_path), "-f", "ome-zarr"])
    assert result.exit_code == 2
    assert "ome-zarr" in result.output


def test_merge_cli_offers_supported_formats() -> None:
    from image2image_reg.cli.merge import merge
    from image2image_reg.workflows.merge import SUPPORTED_MERGE_FORMATS

    fmt = next(param for param in merge.params if param.name == "fmt")
    assert tuple(fmt.type.choices) == SUPPORTED_MERGE_FORMATS
