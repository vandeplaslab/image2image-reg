"""Composition order of multi-map elastix registrations must match transformix."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from image2image_reg.elastix.registration import Registration
from image2image_reg.elastix.transform_sequence import TransformSequence

itk = pytest.importorskip("itk")


def _synthetic_pair() -> tuple[sitk.Image, sitk.Image]:
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:200, 0:240]
    fixed = np.zeros((200, 240), np.float32)
    for _ in range(12):
        cy, cx, r = rng.uniform(40, 160), rng.uniform(40, 200), rng.uniform(6, 18)
        fixed += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
    fixed_image = sitk.GetImageFromArray(fixed)
    affine = sitk.AffineTransform(2)
    affine.SetCenter((120, 100))
    affine.SetMatrix((0.95, 0.12, -0.08, 1.05))
    affine.SetTranslation((6, -4))
    rigid = sitk.Euler2DTransform((120, 100), 0.2, (3, 2))
    moving_image = sitk.Resample(fixed_image, fixed_image, sitk.CompositeTransform([rigid, affine]), sitk.sitkLinear, 0)
    return fixed_image, moving_image


def _to_itk(image: sitk.Image) -> itk.Image:
    out = itk.GetImageFromArray(sitk.GetArrayFromImage(image))
    out.SetSpacing(image.GetSpacing())
    return out


@pytest.fixture(scope="module")
def rigid_affine_maps() -> tuple[list[dict], sitk.Image, np.ndarray]:
    """Run a two-map elastix registration and return its maps, the moving image and the transformix result."""
    fixed_image, moving_image = _synthetic_pair()
    parameter_object = itk.ParameterObject.New()
    for index, name in enumerate(["rigid", "affine"]):
        pmap = dict(Registration[name].value)
        pmap["NumberOfResolutions"] = ["2"]
        pmap["MaximumNumberOfIterations"] = ["200"]
        pmap["AutomaticTransformInitialization"] = ["true" if index == 0 else "false"]
        pmap["ResampleInterpolator"] = ["FinalLinearInterpolator"]
        pmap.pop("FixedImagePyramidSchedule", None)
        pmap.pop("MovingImagePyramidSchedule", None)
        parameter_object.AddParameterMap(pmap)
    registration = itk.ElastixRegistrationMethod.New(_to_itk(fixed_image), _to_itk(moving_image))
    registration.SetParameterObject(parameter_object)
    registration.SetLogToConsole(False)
    registration.UpdateLargestPossibleRegion()
    result = registration.GetTransformParameterObject()
    maps = [
        {k: list(v) for k, v in result.GetParameterMap(i).items()} for i in range(result.GetNumberOfParameterMaps())
    ]

    transformix = itk.TransformixFilter.New(Input=_to_itk(moving_image), TransformParameterObject=result)
    transformix.UpdateLargestPossibleRegion()
    return maps, moving_image, itk.GetArrayFromImage(transformix.GetOutput())


def _resample(sequence: TransformSequence, moving_image: sitk.Image) -> np.ndarray:
    return sitk.GetArrayFromImage(
        sitk.Resample(moving_image, moving_image, sequence.composite_transform, sitk.sitkLinear, 0)
    )


def test_grouped_maps_match_transformix(rigid_affine_maps) -> None:
    maps, moving_image, expected = rigid_affine_maps
    sequence = TransformSequence(maps, [0, 0])
    np.testing.assert_allclose(_resample(sequence, moving_image), expected, atol=1e-3)


def test_project_file_round_trip_matches_transformix(rigid_affine_maps, tmp_path: Path) -> None:
    maps, moving_image, expected = rigid_affine_maps
    path = tmp_path / "a_to_b_transformations.json"
    path.write_text(json.dumps({"000-to-b": maps}))
    sequence = TransformSequence.from_path(path)
    assert sequence.transform_sequence_index == [0, 0]
    np.testing.assert_allclose(_resample(sequence, moving_image), expected, atol=1e-3)


def test_final_export_round_trip_keeps_composition(rigid_affine_maps, tmp_path: Path) -> None:
    maps, moving_image, expected = rigid_affine_maps
    sequence = TransformSequence(maps, [0, 0])
    path = sequence.to_json(tmp_path / "final.elastix.json")
    reloaded = TransformSequence.from_final(path)
    np.testing.assert_allclose(_resample(reloaded, moving_image), expected, atol=1e-3)


def test_insert_keeps_groups_of_inserted_sequence(rigid_affine_maps) -> None:
    maps, _, _ = rigid_affine_maps
    sequence = TransformSequence(maps[:1], [0])
    sequence.insert(TransformSequence(maps, [0, 0]))
    assert sequence.transform_sequence_index == [0, 0, 1]
    ids = [id(t) for t in sequence.transforms]
    assert [ids.index(id(t)) for t in sequence.transform_iterator()] == [1, 0, 2]
    assert [ids.index(id(t)) for t in sequence.transform_iterator(reverse=True)] == [2, 0, 1]
