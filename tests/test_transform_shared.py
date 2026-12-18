"""Tests for helpers shared between the elastix transform modules."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import SimpleITK as sitk

from image2image_reg.elastix.registration import _elx_lineparser
from image2image_reg.elastix.transform import _transform_groups_df
from image2image_reg.elastix.transform_sequence import (
    Transform,
    TransformSequence,
    build_resampler,
    compose_itk_transforms,
)
from image2image_reg.elastix.transform_utils import _spaced_bounds, make_composite_itk
from image2image_reg.elastix.transformation_map import BASE_AFFINE_TRANSFORM, BASE_TRANSLATION_TRANSFORM
from image2image_reg.utils.transform_utils import _clip_noop, _get_clip_func


def _translation(tx: float, ty: float, size: tuple[int, int] = (20, 20)) -> dict:
    tform = deepcopy(BASE_TRANSLATION_TRANSFORM)
    tform["TransformParameters"] = [str(tx), str(ty)]
    tform["Size"] = [str(size[0]), str(size[1])]
    tform["Spacing"] = ["1", "1"]
    return tform


def test_compose_itk_transforms_keeps_order() -> None:
    t1, t2 = sitk.TranslationTransform(2, (1.0, 0.0)), sitk.TranslationTransform(2, (0.0, 2.0))
    composite = compose_itk_transforms([t1, t2])
    assert composite.GetNumberOfTransforms() == 2
    assert composite.TransformPoint((0.0, 0.0)) == (1.0, 2.0)


def test_make_composite_itk_matches_sequence_composite() -> None:
    transforms = [Transform(_translation(1, 2)), Transform(_translation(3, -1))]
    seq = TransformSequence(transforms)
    composite = make_composite_itk(transforms)
    assert composite.TransformPoint((5.0, 5.0)) == seq.composite_transform.TransformPoint((5.0, 5.0))


def test_build_resampler_uses_reference_grid() -> None:
    tform = Transform(_translation(2, 3, size=(15, 25)))
    resampler = build_resampler(tform)
    assert resampler.GetSize() == (15, 25)
    assert resampler.GetOutputSpacing() == (1.0, 1.0)
    assert resampler.GetInterpolator() == sitk.sitkNearestNeighbor
    # without a transform the resampler keeps its identity transform
    image = sitk.GetImageFromArray(np.arange(375, dtype=np.float32).reshape(25, 15))
    np.testing.assert_array_equal(sitk.GetArrayFromImage(resampler.Execute(image)), sitk.GetArrayFromImage(image))


def test_build_resampler_matches_transform_call() -> None:
    tform = Transform(_translation(2, 3))
    image = sitk.GetImageFromArray(np.arange(400, dtype=np.float32).reshape(20, 20))
    expected = sitk.GetArrayFromImage(tform(image))
    result = sitk.GetArrayFromImage(build_resampler(tform, tform.final_transform).Execute(image))
    np.testing.assert_array_equal(result, expected)


def test_spaced_bounds_restores_spacing() -> None:
    image = sitk.Image(10, 6, sitk.sitkUInt8)
    image.SetSpacing((0.3, 0.3))
    with _spaced_bounds(image, 2.0, BASE_AFFINE_TRANSFORM) as (tform, bound_w, bound_h, center):
        assert image.GetSpacing() == (2.0, 2.0)
        assert tform["Spacing"] == ["2.0", "2.0"]
        assert (bound_w, bound_h) == pytest.approx((10, 6))
        assert center == pytest.approx((4.5 * 2.0, 2.5 * 2.0))
    assert image.GetSpacing() == (0.3, 0.3)
    assert BASE_AFFINE_TRANSFORM["Spacing"] != ["2.0", "2.0"]  # template is not modified


def test_spaced_bounds_restores_spacing_on_error() -> None:
    image = sitk.Image(10, 6, sitk.sitkUInt8)
    image.SetSpacing((0.3, 0.3))
    with pytest.raises(RuntimeError), _spaced_bounds(image, 2.0, BASE_AFFINE_TRANSFORM):
        raise RuntimeError("boom")
    assert image.GetSpacing() == (0.3, 0.3)


def _groups_df() -> pl.DataFrame:
    # group 0 is a triangle, group 1 only has 2 points (too few to form a shape)
    return pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0],
            "y": [1.0, 2.0, 1.0, 4.0, 5.0],
            "group": [0, 0, 0, 1, 1],
            "type": ["pg", "pg", "pg", "pt", "pt"],
        }
    )


def test_transform_groups_df_removes_small_groups() -> None:
    seq = TransformSequence([Transform(_translation(0, 0))])
    kws = {"in_px": False, "as_px": False, "source_pixel_size": 1.0, "clip_func": _clip_noop}
    df = _transform_groups_df(seq, _groups_df(), "group", **kws)
    assert df is not None
    assert df["group"].unique().to_list() == [0]
    # with a type column, non-polygon groups are kept
    df = _transform_groups_df(seq, _groups_df(), "group", type_key="type", **kws)
    assert df["group"].unique().to_list() == [0, 1]


def test_transform_groups_df_returns_none_when_all_groups_removed() -> None:
    seq = TransformSequence([Transform(_translation(0, 0))])
    df = _groups_df().with_columns(pl.col("x") + 1000)
    clip_func = _get_clip_func(seq, "remove", as_px=False)
    assert (
        _transform_groups_df(seq, df, "group", in_px=False, as_px=False, source_pixel_size=1.0, clip_func=clip_func)
        is None
    )


def test_elx_lineparser_strict_rejects_non_parameter_lines() -> None:
    assert _elx_lineparser("malformed") == (None, None)
    assert _elx_lineparser("// comment", strict=True) == (None, None)
    with pytest.raises(ValueError, match="Malformed Elastix parameter line"):
        _elx_lineparser("malformed", strict=True)


def test_read_elastix_intermediate_transform_data_joins_values(tmp_path: Path) -> None:
    from image2image_reg.elastix.figures import read_elastix_intermediate_transform_data

    path = tmp_path / "TransformParameters.0.R0.txt"
    path.write_text('// header\n(Transform "EulerTransform")\n\n(TransformParameters 0.1 -2 3.5)\n(Size 10 20)\n')
    assert read_elastix_intermediate_transform_data(path) == {
        "Transform": "EulerTransform",
        "TransformParameters": "0.1 -2 3.5",
        "Size": "10 20",
    }


def test_resample_mask_to_image_is_shared() -> None:
    from image2image_reg.elastix import registration_utils
    from image2image_reg.wrapper import _resample_mask_to_image

    assert registration_utils._resample_mask_to_image is _resample_mask_to_image
    image = sitk.Image(8, 8, sitk.sitkUInt8)
    mask = sitk.Image(4, 4, sitk.sitkUInt8)
    assert _resample_mask_to_image(mask, image).GetSize() == (8, 8)
    assert _resample_mask_to_image(None, image) is None


def test_resize_image_2d_matches_cv2_area_resize() -> None:
    import cv2

    from image2image_reg.utils.preprocessing import resize_image

    array = np.random.default_rng(0).integers(0, 255, (300, 120), dtype=np.uint16)
    resized, resolution = resize_image(array, 0.5, max_size=100)
    np.testing.assert_array_equal(resized, cv2.resize(array, (40, 100), interpolation=cv2.INTER_AREA))
    assert resized.dtype == np.uint16
    assert resolution == pytest.approx(1.5)


@pytest.mark.parametrize("shape", [(300, 120), (120, 300), (2, 120, 300)])
def test_resize_image_sitk_keeps_orientation(shape: tuple[int, ...]) -> None:
    from image2image_reg.utils.preprocessing import resize_image

    array = np.random.default_rng(0).integers(0, 255, shape, dtype=np.uint8)
    resized, resolution = resize_image(sitk.GetImageFromArray(array), 0.5, max_size=100, as_sitk=True)
    out_shape = sitk.GetArrayFromImage(resized).shape
    # the longest side becomes 100 px and the aspect ratio (rows x columns) is kept
    assert out_shape[-2:] == ((100, 40) if shape[-2] > shape[-1] else (40, 100))
    assert out_shape[:-2] == shape[:-2]
    assert resolution == pytest.approx(1.5)
