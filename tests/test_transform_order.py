"""Composition order of multi-map elastix registrations must match transformix."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
import tifffile

from image2image_reg.elastix.convert import convert_to_itk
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
        # the presets' step lengths (100, 75) make the optimizer diverge on this small image, and then the result
        # (or a 'too many samples outside the moving image' failure) depends on the global elastix RNG state
        pmap["MaximumStepLength"] = ["2.0"]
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


def _grid_points() -> list[tuple[float, float]]:
    return [(float(x), float(y)) for x in range(10, 230, 37) for y in range(10, 190, 31)]


def _assert_same_mapping(a: sitk.Transform, b: sitk.Transform, atol: float = 1e-6) -> None:
    points = _grid_points()
    np.testing.assert_allclose([a.TransformPoint(p) for p in points], [b.TransformPoint(p) for p in points], atol=atol)


def test_final_export_keeps_output_grid_override(rigid_affine_maps, tmp_path: Path) -> None:
    """The output grid set on the sequence must survive the flat export, also when it is written in reverse."""
    maps, _, _ = rigid_affine_maps
    sequence = TransformSequence(maps, [0, 0])
    original_size = list(sequence.output_size)
    sequence.set_output_spacing((0.5, 0.5))
    path = sequence.to_json(tmp_path / "final.elastix.json")
    reloaded = TransformSequence.from_final(path)

    assert list(reloaded.output_spacing) == [0.5, 0.5]
    assert list(reloaded.output_size) == [2 * s for s in original_size]
    assert list(reloaded.output_origin) == list(sequence.output_origin)
    assert reloaded.resample_interpolator == sequence.resample_interpolator
    _assert_same_mapping(reloaded.final_transform, sequence.final_transform)
    # exporting must not modify the transforms of the sequence itself
    assert sequence.transforms[0].elastix_transform["Spacing"] == maps[0]["Spacing"]


def test_inverse_composition_undoes_forward(rigid_affine_maps) -> None:
    """Inverse composites must apply the inverse maps in the opposite order of the forward composite."""
    maps, _, _ = rigid_affine_maps
    # two registrations: [rigid, affine] followed by [rigid]
    sequence = TransformSequence([*maps, maps[0]], [0, 0, 1])
    forward, inverse = sequence.final_transform, sequence.inverse_transform
    points = _grid_points()
    round_trip = [inverse.TransformPoint(forward.TransformPoint(p)) for p in points]
    np.testing.assert_allclose(round_trip, points, atol=1e-6)


def test_appended_registrations_compose_in_path_order(rigid_affine_maps) -> None:
    """Registration A then B: points in B's fixed space go through B's maps first, then A's (A1(A0(B0(x))))."""
    maps, _, _ = rigid_affine_maps
    a0, a1 = (convert_to_itk(m) for m in maps)
    b0 = convert_to_itk(maps[0])
    sequence = TransformSequence(maps, [0, 0])
    sequence.append(TransformSequence(maps[:1], [0]))
    assert sequence.transform_sequence_index == [0, 0, 1]
    for p in _grid_points():
        expected = a1.TransformPoint(a0.TransformPoint(b0.TransformPoint(p)))
        np.testing.assert_allclose(sequence.final_transform.TransformPoint(p), expected, atol=1e-6)


def test_workflow_registration_matches_reload_and_export(tmp_path: Path) -> None:
    """In-session, reloaded and exported transforms of a multi-map registration must be identical."""
    from image2image_reg.models import Preprocessing
    from image2image_reg.workflows import ElastixReg

    # the images overlap at the start, otherwise elastix can fail as its random samples are all outside of the image
    for name, image in zip(("b", "a"), _synthetic_pair(), strict=True):
        array = sitk.GetArrayFromImage(image)
        tifffile.imwrite(tmp_path / f"{name}.tiff", (255 * array / array.max()).astype(np.uint8))

    obj = ElastixReg(name="test", output_dir=tmp_path, cache=True)
    obj.add_modality("a", tmp_path / "a.tiff", preprocessing=Preprocessing.basic())
    obj.add_modality("b", tmp_path / "b.tiff", preprocessing=Preprocessing.basic())
    obj.add_registration_path("a", "b", transform=["rigid", "affine"])
    obj.register(retry=False)

    registration = obj.registration_nodes[0]["transforms"]["registration"]
    assert registration.transform_sequence_index == [0, 0]
    maps = [t.elastix_transform for t in registration.transforms]
    expected = convert_to_itk(maps[1])
    expected = sitk.CompositeTransform([expected, convert_to_itk(maps[0])])  # affine(rigid(x)), like transformix
    in_session = obj.transformations["a"]["full-transform-seq"]
    _assert_same_mapping(in_session.final_transform, expected)

    reloaded = ElastixReg.from_path(obj.project_dir).transformations["a"]["full-transform-seq"]
    _assert_same_mapping(reloaded.final_transform, in_session.final_transform)

    obj.export_transforms(write_not_registered=False)
    (path,) = obj.final_transformations_dir.glob("*.elastix.json")
    _, exported_seq, _ = obj._prepare_transform("a")
    exported = TransformSequence.from_final(path)
    _assert_same_mapping(exported.final_transform, exported_seq.final_transform)
    assert list(exported.output_size) == list(exported_seq.output_size)
    assert list(exported.output_spacing) == list(exported_seq.output_spacing)
