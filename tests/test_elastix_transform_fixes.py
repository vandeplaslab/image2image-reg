"""Regression tests for fixes in image2image_reg.elastix (registration, transforms, visuals, figures)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest
import SimpleITK as sitk

from image2image_reg.elastix.registration import Registration
from image2image_reg.elastix.registration_utils import _prepare_reg_models
from image2image_reg.elastix.transform import (
    _transform_coordinate_image,
    _transform_geojson_features,
    transform_points_as_image,
)
from image2image_reg.elastix.transform_sequence import Transform, TransformSequence
from image2image_reg.elastix.transform_utils import (
    compute_affine_bound,
    compute_rotation_bounds,
    generate_affine_flip_transform,
    generate_rigid_rotation_transform,
    generate_rigid_translation_transform,
    generate_rigid_translation_transform_alt,
    prepare_wsireg_transform_data,
)
from image2image_reg.elastix.transformation_map import BASE_RIGID_TRANSFORM, BASE_TRANSLATION_TRANSFORM

matplotlib.use("Agg")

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


def _rigid(angle: float, tx: float, ty: float, size: tuple[int, int] = (100, 100)) -> dict:
    tform = deepcopy(BASE_RIGID_TRANSFORM)
    tform["TransformParameters"] = [str(angle), str(tx), str(ty)]
    tform["CenterOfRotationPoint"] = ["50", "50"]
    tform["Size"] = [str(size[0]), str(size[1])]
    tform["Spacing"] = ["1", "1"]
    return tform


# B11 - custom elastix parameter files
@pytest.fixture
def param_file(tmp_path: Path) -> Path:
    path = tmp_path / "my-custom-params.txt"
    path.write_text(ELASTIX_PARAMS)
    return path


def test_registration_getitem_reads_path_with_dash(param_file: Path) -> None:
    params = Registration[str(param_file)]
    assert params["Transform"] == ["EulerTransform"]
    assert params["MaximumNumberOfIterations"] == ["10", "20"]


def test_registration_getitem_still_normalises_member_names() -> None:
    assert Registration["nl-reduced"] is Registration.nl_reduced


@pytest.mark.parametrize("as_path", [False, True])
def test_prepare_reg_models_accepts_parameter_files(param_file: Path, as_path: bool) -> None:
    rp = param_file if as_path else str(param_file)
    prepared = _prepare_reg_models(["rigid", Registration.affine, rp, {"Transform": ["X"]}])
    assert len(prepared) == 4
    assert prepared[0] == Registration.rigid.value
    assert prepared[1] == Registration.affine.value
    assert prepared[2]["Transform"] == ["EulerTransform"]
    assert prepared[3] == {"Transform": ["X"]}


def test_prepare_reg_models_rejects_unknown_type() -> None:
    with pytest.raises(TypeError):
        _prepare_reg_models([1])


# B12 - geojson features with clip="remove"
def _feature(geometry_type: str, coordinates: list) -> dict:
    return {"type": "Feature", "geometry": {"type": geometry_type, "coordinates": coordinates}, "properties": {}}


def _square(x0: float, y0: float, size: float) -> list[list[float]]:
    return [[x0, y0], [x0 + size, y0], [x0 + size, y0 + size], [x0, y0 + size], [x0, y0]]


def _transform_features(features: list[dict]) -> list[dict]:
    seq = TransformSequence([Transform(_translation(5, 0))], [0])
    return _transform_geojson_features(deepcopy(features), seq, in_px=False, as_px=False, clip="remove")


def test_geojson_remove_drops_point_outside_image() -> None:
    result = _transform_features([_feature("Point", [500.0, 500.0]), _feature("Point", [20.0, 20.0])])
    assert len(result) == 1
    assert result[0]["geometry"]["coordinates"] == [15.0, 20.0]


def test_geojson_remove_drops_polygon_with_exterior_outside_image() -> None:
    result = _transform_features([_feature("Polygon", [_square(500, 500, 10)])])
    assert result == []


def test_geojson_remove_drops_hole_outside_image_but_keeps_exterior() -> None:
    exterior = _square(10, 10, 50)
    hole_inside = _square(20, 20, 5)
    hole_outside = _square(-200, -200, 5)  # not a valid hole, but exercises the ring removal
    result = _transform_features([_feature("Polygon", [exterior, hole_outside, hole_inside])])
    assert len(result) == 1
    rings = result[0]["geometry"]["coordinates"]
    assert len(rings) == 2
    np.testing.assert_allclose(rings[0], np.asarray(exterior) - [5, 0])
    np.testing.assert_allclose(rings[1], np.asarray(hole_inside) - [5, 0])


def test_geojson_remove_multipolygon_drops_outside_polygons() -> None:
    inside = [_square(10, 10, 20)]
    outside = [_square(500, 500, 20)]
    result = _transform_features([_feature("MultiPolygon", [outside, inside]), _feature("MultiPolygon", [outside])])
    assert len(result) == 1
    polygons = result[0]["geometry"]["coordinates"]
    assert len(polygons) == 1
    np.testing.assert_allclose(polygons[0][0], np.asarray(inside[0]) - [5, 0])


def test_geojson_remove_drops_multipoint_outside_image() -> None:
    result = _transform_features([_feature("MultiPoint", [[500.0, 500.0], [600.0, 600.0]])])
    assert result == []


# TransformSequence
def test_transform_sequence_without_index() -> None:
    assert TransformSequence([Transform(_translation(1, 0))]).transform_sequence_index == [0]
    assert TransformSequence(Transform(_translation(1, 0))).transform_sequence_index == [0]
    seq = TransformSequence([Transform(_translation(1, 0)), Transform(_translation(2, 0))])
    assert seq.transform_sequence_index == [0, 1]


def test_transform_sequence_index_setter_replaces() -> None:
    seq = TransformSequence([Transform(_translation(1, 0)), Transform(_translation(2, 0))], [0, 1])
    seq.transform_sequence_index = [0, 0]
    assert seq.transform_sequence_index == [0, 0]
    with pytest.raises(ValueError):
        seq.transform_sequence_index = [0]


def test_transform_sequence_append_invalidates_cached_composites() -> None:
    seq = TransformSequence([Transform(_translation(5, 0))], [0])
    points = np.array([[20.0, 20.0]])
    # NOTE: `transform_points` modifies float64 input in place, hence the copies
    np.testing.assert_allclose(seq.transform_points(points.copy(), is_px=False, as_px=False), [[15.0, 20.0]])
    assert seq.reverse_final_transform.GetNumberOfTransforms() == 1
    assert seq.reverse_inverse_final_transform.GetNumberOfTransforms() == 1

    seq.append(TransformSequence([Transform(_translation(0, 3))], [0]))
    np.testing.assert_allclose(seq.transform_points(points.copy(), is_px=False, as_px=False), [[15.0, 17.0]])
    assert seq.reverse_final_transform.GetNumberOfTransforms() == 2
    assert seq.reverse_inverse_final_transform.GetNumberOfTransforms() == 2

    seq.insert(TransformSequence([Transform(_translation(1, 0))], [0]))
    np.testing.assert_allclose(seq.transform_points(points.copy(), is_px=False, as_px=False), [[14.0, 17.0]])


@pytest.mark.parametrize("method", ["spacing", "size"])
def test_set_output_keeps_inverse(method: str) -> None:
    seq = TransformSequence([Transform(_translation(5, 0))], [0])
    seq.set_inverse(True)
    if method == "spacing":
        seq.set_output_spacing((2.0, 2.0))
    else:
        seq.set_output_size((50, 50))
    # inverse of translation by +5 maps (20, 20) -> (15, 20)
    assert seq.resampler.GetTransform().TransformPoint((20.0, 20.0)) == pytest.approx((15.0, 20.0))


def test_set_output_spacing_does_not_mutate_caller_dict() -> None:
    tform = _translation(5, 0)
    seq = TransformSequence([Transform(tform)], [0])
    seq.set_output_spacing((2.0, 2.0))
    assert tform["Spacing"] == ["1.0", "1.0"]
    assert tform["Size"] == ["100", "100"]
    assert seq.transforms[-1].elastix_transform["Spacing"] == ["2.0", "2.0"]


def test_transform_points_inverse_round_trip() -> None:
    seq = TransformSequence([Transform(_rigid(0.3, 4, -2)), Transform(_translation(5, 1))], [0, 1])
    points = np.array([[10.0, 20.0], [70.0, 35.0]])
    moved = seq.transform_points(points.copy(), is_px=False, as_px=False)
    back = seq.transform_points(moved.copy(), is_px=False, as_px=False, inverse=True)
    np.testing.assert_allclose(back, points, atol=1e-6)


def test_as_array_composite_raises() -> None:
    seq = TransformSequence([Transform(_translation(5, 0))], [0])
    with pytest.raises(NotImplementedError):
        seq.as_array()
    matrix = Transform(_translation(5, 3)).as_array(yx=True)
    np.testing.assert_allclose(matrix[:2, 2], [3, 5])


# elastix/transform.py
def test_transform_coordinate_image_does_not_mutate_sequence() -> None:
    seq = TransformSequence([Transform(_translation(0, 0, size=(20, 20), spacing=0.5))], [0])
    image = np.zeros((40, 40), dtype=np.int32)
    _transform_coordinate_image(seq, image, scale=(0.25, 0.25))
    assert seq.output_spacing == [0.5, 0.5]
    assert seq.output_size == [20, 20]


def test_transform_points_as_image_uses_pixel_sizes() -> None:
    # source image: 40x40 px at 0.5 um; target grid: 20x20 px at 1 um; identity transform
    seq = TransformSequence([Transform(_translation(0, 0, size=(20, 20), spacing=1.0))], [0])
    x = np.array([10.0, 30.0])
    y = np.array([20.0, 6.0])
    tx, ty = transform_points_as_image(
        seq, x, y, 40, 40, df=None, in_px=True, as_px=True, source_pixel_size=0.5, silent=True
    )
    # source px * 0.5 um/px = target px (+- rounding/jitter of the coordinate image readback)
    np.testing.assert_allclose(tx, x * 0.5, atol=1.5)
    np.testing.assert_allclose(ty, y * 0.5, atol=1.5)
    assert seq.output_spacing == [1.0, 1.0]


# elastix/transform_utils.py
def test_compute_affine_bound_non_square_rotation() -> None:
    rotate_90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    (width, height), _ = compute_affine_bound((100, 50), rotate_90)  # (width, height)
    assert width == pytest.approx(100)
    assert height == pytest.approx(100)

    (width, height), _ = compute_affine_bound((100, 50), np.eye(3))
    assert (width, height) == pytest.approx((100, 50))


@pytest.mark.parametrize("angle", [0, 30, 90])
def test_compute_affine_bound_square_unchanged(angle: float) -> None:
    theta = np.radians(angle)
    affine = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    (width, height), _ = compute_affine_bound((64, 64), affine)
    bound = max(64, compute_rotation_bounds((64, 64), angle)[0])
    assert (width, height) == pytest.approx((bound, bound))


def test_generate_affine_flip_transform_invalid() -> None:
    with pytest.raises(ValueError, match="flip"):
        generate_affine_flip_transform(sitk.Image(10, 10, sitk.sitkUInt8), 1.0, flip="x")


def test_prepare_wsireg_transform_data_none() -> None:
    with pytest.raises(ValueError):
        prepare_wsireg_transform_data(None)


@pytest.mark.parametrize(
    "func",
    [
        lambda image: generate_rigid_rotation_transform(image, 0.5, 30),
        lambda image: generate_rigid_translation_transform(image, 0.5, 2, 3, 10, 10),
        lambda image: generate_rigid_translation_transform_alt(image, 0.5, 2, 3),
        lambda image: generate_affine_flip_transform(image, 0.5, "h"),
    ],
)
def test_transform_generators_do_not_change_image_spacing(func) -> None:
    image = sitk.Image(30, 20, sitk.sitkUInt8)
    image.SetSpacing((2.0, 2.0))
    tform = func(image)
    assert image.GetSpacing() == (2.0, 2.0)
    # result matches the one computed for an image that already had the requested spacing
    reference = sitk.Image(30, 20, sitk.sitkUInt8)
    reference.SetSpacing((0.5, 0.5))
    assert func(reference) == tform


# elastix/visuals.py
def test_draw_workflow_through_arrows_for_every_path() -> None:
    import matplotlib.pyplot as plt

    from image2image_reg.elastix.visuals import draw_workflow

    workflow = SimpleNamespace(
        get_image_modalities=lambda with_attachment: ["a", "b", "c", "d", "e"],
        attachment_images={},
        attachment_shapes={},
        attachment_points={},
        registration_paths={"a": ["b", "c"], "b": ["c"], "d": ["e", "c"], "e": ["c"]},
    )
    _fig, ax = plt.subplots()
    draw_workflow(workflow, ax=ax, layout="circular")
    dotted = [
        child
        for child in ax.texts
        if getattr(child, "arrow_patch", None) is not None and child.arrow_patch.get_linestyle() in (":", "dotted")
    ]
    assert len(dotted) == 2
    plt.close("all")


# elastix/figures.py
def test_read_elastix_intermediate_transform_data_logs_parse_failure(tmp_path: Path) -> None:
    from loguru import logger

    from image2image_reg.elastix.figures import read_elastix_intermediate_transform_data

    path = tmp_path / "TransformParameters.0.R0.txt"
    path.write_text('(Transform "EulerTransform")\nmalformed\n')
    messages: list[str] = []
    sink_id = logger.add(messages.append, level="WARNING")
    logger.enable("image2image_reg")
    try:
        data = read_elastix_intermediate_transform_data(path)
    finally:
        logger.disable("image2image_reg")
        logger.remove(sink_id)
    assert data == {"Transform": "EulerTransform"}
    assert any("Could not fully parse" in message for message in messages)
