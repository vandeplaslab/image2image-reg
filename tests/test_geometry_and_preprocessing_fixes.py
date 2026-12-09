"""Regression tests for geometry (transform utils) and preprocessing fixes."""

from copy import deepcopy

import numpy as np
import pytest
import SimpleITK as sitk
from shapely.geometry import shape

from image2image_reg.elastix.transform_sequence import Transform, TransformSequence
from image2image_reg.elastix.transformation_map import BASE_TRANSLATION_TRANSFORM
from image2image_reg.models import Preprocessing
from image2image_reg.utils.preprocessing import preprocess
from image2image_reg.utils.transform_utils import (
    _cleanup_transform_coordinate_image,
    _convert_df_to_geojson,
    _convert_geojson_to_df,
    _prepare_transform_coordinate_image,
)
from image2image_reg.utils.utilities import make_new_name, update_kwargs_on_channel_names

X = np.array([5.0, 10.0, 30.0, 55.0])
Y = np.array([3.0, 20.0, 35.0, 1.0])
HEIGHT, WIDTH = 40, 60


def _feature(geometry: dict, name: str) -> dict:
    return {"type": "Feature", "id": name, "geometry": geometry, "properties": {"name": name}}


def _round_trip(features: list[dict]) -> list[dict]:
    df, n_to_prop = _convert_geojson_to_df(features, is_px=True)
    return _convert_df_to_geojson(df, as_px=True, target_pixel_size=1.0, n_to_prop=n_to_prop)


def test_cleanup_coordinate_image_round_trip_is_exact():
    """B13: reading back the coordinate image must not shift or jitter coordinates."""
    image, index, _, _ = _prepare_transform_coordinate_image(HEIGHT, WIDTH, X.copy(), Y.copy())
    for _ in range(2):  # deterministic between calls
        new_x, new_y, failed = _cleanup_transform_coordinate_image(image, index)
        np.testing.assert_array_equal(new_x, X)
        np.testing.assert_array_equal(new_y, Y)
        assert not failed.any()


def test_cleanup_coordinate_image_identity_transform_sequence():
    """B13: identity transform through SimpleITK resampling returns the input coordinates."""
    transform = deepcopy(BASE_TRANSLATION_TRANSFORM)
    transform["Spacing"] = ["1", "1"]
    transform["Size"] = [str(WIDTH), str(HEIGHT)]
    seq = TransformSequence([Transform(transform)], transform_sequence_index=[0])

    image, index, _, _ = _prepare_transform_coordinate_image(HEIGHT, WIDTH, X.copy(), Y.copy())
    image = sitk.GetImageFromArray(image)
    image.SetSpacing((1, 1))
    transformed = sitk.GetArrayFromImage(seq(image))
    new_x, new_y, failed = _cleanup_transform_coordinate_image(transformed, index)
    np.testing.assert_array_equal(new_x, X)
    np.testing.assert_array_equal(new_y, Y)
    assert not failed.any()


def test_cleanup_coordinate_image_failed_mask_when_nothing_survives():
    """B17: failed mask has one entry per input coordinate even when no coordinate survives."""
    _, index, _, _ = _prepare_transform_coordinate_image(HEIGHT, WIDTH, X.copy(), Y.copy())
    new_x, new_y, failed = _cleanup_transform_coordinate_image(np.zeros((HEIGHT, WIDTH), dtype=np.int32), index)
    assert new_x.size == 0 and new_y.size == 0
    assert failed.shape == (len(X),)
    assert failed.all()


def test_geojson_multipolygon_does_not_merge_with_next_feature():
    """B14: each MultiPolygon gets its own index, so following features keep their own geometry/properties."""
    square = [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]
    other = [[20, 20], [30, 20], [30, 30], [20, 30], [20, 20]]
    features = [
        _feature({"type": "MultiPolygon", "coordinates": [[square], [other]]}, "mp"),
        _feature({"type": "Point", "coordinates": [5.0, 5.0]}, "pt"),
        _feature({"type": "Polygon", "coordinates": [other]}, "pg"),
    ]
    result = _round_trip(features)
    assert [f["properties"]["name"] for f in result] == ["mp", "pt", "pg"]
    assert [f["id"] for f in result] == ["mp", "pt", "pg"]
    for before, after in zip(features, result, strict=True):
        assert shape(after["geometry"]).equals(shape(before["geometry"]))


def test_geojson_polygon_with_hole_round_trip():
    """B15: a polygon with a hole is kept as one feature with its hole."""
    exterior = [[0, 0], [20, 0], [20, 20], [0, 20], [0, 0]]
    hole = [[5, 5], [15, 5], [15, 15], [5, 15], [5, 5]]
    features = [
        _feature({"type": "Polygon", "coordinates": [exterior, hole]}, "holey"),
        _feature({"type": "Polygon", "coordinates": [exterior]}, "plain"),
    ]
    result = _round_trip(features)
    assert [f["properties"]["name"] for f in result] == ["holey", "plain"]
    polygon = shape(result[0]["geometry"])
    assert len(polygon.interiors) == 1
    assert polygon.equals(shape(features[0]["geometry"]))
    assert polygon.area == 400 - 100


def test_geojson_invalid_polygon_fixed_when_points_present():
    """B16: points no longer disable make_valid for the polygons in the same collection."""
    bowtie = [[0, 0], [10, 10], [10, 0], [0, 10], [0, 0]]
    features = [
        _feature({"type": "Point", "coordinates": [1.0, 2.0]}, "pt"),
        _feature({"type": "Polygon", "coordinates": [bowtie]}, "bowtie"),
    ]
    assert not shape(features[1]["geometry"]).is_valid
    result = _round_trip(features)
    assert [f["properties"]["name"] for f in result] == ["pt", "bowtie"]
    assert result[0]["geometry"] == {"type": "Point", "coordinates": [1.0, 2.0]}
    assert shape(result[1]["geometry"]).is_valid


def test_update_kwargs_on_channel_names_exclude_reports_change():
    """B18: excluding channels reports a change so that the preset settings are applied."""
    changed, kwargs = update_kwargs_on_channel_names(
        ["bright", "brightfield"], _exclude=True, channel_names=["DAPI", "Brightfield", "EGFP"]
    )
    assert changed
    assert kwargs["channel_indices"] == [0, 2]

    pre = Preprocessing.postaf(which="exclude_brightfield", channel_names=["DAPI", "Brightfield", "EGFP"])
    assert pre.channel_indices == [0, 2]
    assert pre.equalize_histogram


def test_estimate_k_finds_clusters():
    """B20: estimate_k used an unimported module and silently skipped every k."""
    from image2image_reg.preprocessing.utilities import estimate_k

    rng = np.random.default_rng(0)
    centers = rng.normal(0, 10, (4, 3))
    x = np.vstack([center + rng.normal(0, 0.3, (200, 3)) for center in centers])
    k, model = estimate_k(x, max_k=10)
    assert k == 4
    assert model.n_clusters == 4


def test_preprocess_does_not_mutate_preprocessing():
    """`preprocess` must not modify the caller's preprocessing (e.g. GUI state on preview)."""
    pre = Preprocessing(as_uint8=False, image_type="light", max_intensity_projection=True, contrast_enhance=True)
    before = pre.model_dump()
    image = sitk.GetImageFromArray(np.random.default_rng(0).integers(0, 4000, (32, 40), dtype=np.uint16))
    out, *_ = preprocess(image, None, pre, 1.0, is_rgb=True, transforms=[], check=True)
    assert out.GetPixelID() == sitk.sitkUInt8
    assert pre.model_dump() == before


def test_preprocess_mean_projection_returns_uint8():
    """Multichannel image without MIP is still returned as uint8 after removing the duplicated steps."""
    pre = Preprocessing(max_intensity_projection=False)
    image = sitk.GetImageFromArray(np.random.default_rng(0).integers(0, 4000, (3, 32, 40), dtype=np.uint16))
    out, *_ = preprocess(image, None, pre, 1.0, is_rgb=False, transforms=[])
    assert out.GetPixelID() == sitk.sitkUInt8
    assert out.GetDimension() == 2


@pytest.mark.parametrize(
    ("src_name", "ref_name", "expected"),
    [
        ("HE2", "HE", "HE2_to_HE_registered.ome.tiff"),
        ("IMS", "HE", "IMS_to_HE_registered.ome.tiff"),
        ("HE", "HE", "HE_registered.ome.tiff"),
        ("HE_to_IMS", "HE", "IMS_to_HE_registered.ome.tiff"),
        ("HE_registered", "HE", "HE_registered.ome.tiff"),
        ("PAS", None, "PAS_registered.ome.tiff"),
    ],
)
def test_make_new_name(src_name: str, ref_name: str | None, expected: str):
    """The reference name is only stripped when it is a whole token at the start/end of the source name."""
    assert make_new_name(src_name, ref_name) == expected


def test_blend_colors_compiles_once_and_matches_python() -> None:
    from image2image_reg.utils.visuals import _blend_colors, _compiled_blend_colors, blend_colors

    img = np.random.default_rng(0).random((8, 8, 3))
    colors = np.eye(3)
    np.testing.assert_allclose(blend_colors(img, colors, "image"), _blend_colors(img, colors, "image"))
    assert _compiled_blend_colors() is _compiled_blend_colors()


def test_geojson_clipped_exterior_is_dropped_and_others_still_fixed():
    """Clipping that removes a polygon's exterior must not disable fixing of the other shapes."""
    import polars as pl

    square = [[0, 0], [20, 0], [20, 20], [0, 20], [0, 0]]
    hole = [[5, 5], [10, 5], [10, 10], [5, 10], [5, 5]]
    bowtie = [[0, 0], [10, 10], [10, 0], [0, 10], [0, 0]]
    features = [
        _feature({"type": "Polygon", "coordinates": [square, hole]}, "clipped"),
        _feature({"type": "Polygon", "coordinates": [[[0, 0], [1, 1], [0, 0]]]}, "degenerate"),
        _feature({"type": "Polygon", "coordinates": [bowtie]}, "bowtie"),
    ]
    df, n_to_prop = _convert_geojson_to_df(features, is_px=True)
    # simulate clipping: the exterior of the first polygon lies outside of the image
    first = df["unique_index"].min()
    df = df.filter(~((pl.col("unique_index") == first) & (pl.col("outer") == 0)))
    result = _convert_df_to_geojson(df, as_px=True, target_pixel_size=1.0, n_to_prop=n_to_prop)
    assert [f["properties"]["name"] for f in result] == ["bowtie"]
    assert shape(result[0]["geometry"]).is_valid
