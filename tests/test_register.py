"""Test registration."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import itk
import numpy as np
import pytest
import SimpleITK as sitk

from image2image_reg.constants import DEFAULT_MINIMUM_PYRAMID_SIZE
from image2image_reg.elastix.registration import Registration, _elx_lineparser
from image2image_reg.elastix.registration_utils import register_2d_images
from image2image_reg.elastix.transform_sequence import Transform, TransformSequence
from image2image_reg.elastix.transformation_map import BASE_TRANSLATION_TRANSFORM
from image2image_reg.models import Modality, Preprocessing
from image2image_reg.utils._test import get_test_file
from image2image_reg.workflows import ElastixReg
from image2image_reg.wrapper import ImageWrapper


def _make_ellipse_project(
    tmp_path: Path,
    with_mask: bool = False,
    with_initial: bool = False,
    with_bbox: bool = False,
    with_through: bool = False,
) -> ElastixReg:
    source = get_test_file("ellipse_moving.tiff")
    target = get_test_file("ellipse_target.tiff")
    mask = get_test_file("ellipse_mask.tiff") if with_mask else None

    obj = ElastixReg(name="test.wsireg", output_dir=tmp_path, cache=True, merge=True)
    obj.set_logger()
    pre = Preprocessing.basic()
    if with_initial:
        pre.affine = np.asarray([[1, 0, 550], [0, 1, 500], [0, 0, 1]])
    mask_bbox = None
    if with_bbox:
        mask_bbox = (500, 500, 2000, 2000)
    obj.add_modality("source", source, preprocessing=pre)
    obj.add_modality("target", target, mask=mask, preprocessing=Preprocessing.basic(), mask_bbox=mask_bbox)
    if with_through:
        obj.add_modality("through", source, preprocessing=Preprocessing.basic())
    if with_through:
        obj.add_registration_path("through", "target", transform=["rigid"])
        obj.add_registration_path("source", "target", through="through", transform=["rigid"])
    else:
        obj.add_registration_path("source", "target", transform=["rigid"])
    return obj


def _make_registration_wrapper(name: str, array: np.ndarray) -> ImageWrapper:
    wrapper = MagicMock(spec=ImageWrapper)
    wrapper.name = name
    wrapper.image = sitk.GetImageFromArray(array)
    wrapper.image.SetSpacing((1.0, 1.0))  # type: ignore[union-attr]
    wrapper.mask = None
    return wrapper


def _make_translated_registration_images() -> tuple[np.ndarray, np.ndarray]:
    size = 96
    y, x = np.mgrid[:size, :size]
    target = (
        180 * np.exp(-(((x - 45) ** 2) / (2 * 12**2) + ((y - 52) ** 2) / (2 * 10**2)))
        + 80 * np.exp(-(((x - 65) ** 2) / (2 * 5**2) + ((y - 28) ** 2) / (2 * 6**2)))
    )
    target = (target / target.max() * 255).astype(np.uint8)
    source = np.zeros_like(target)
    source[: size - 5, 8:size] = target[5:size, : size - 8]
    return source, target


def _translation_registration_parameters() -> dict[str, list[str]]:
    parameter_map = {
        key: list(value)
        for key, value in itk.ParameterObject.New().GetDefaultParameterMap("translation").items()
    }
    parameter_map.update(
        {
            "AutomaticTransformInitialization": ["false"],
            "ImageSampler": ["Full"],
            "MaximumNumberOfIterations": ["80"],
            "NewSamplesEveryIteration": ["false"],
            "NumberOfResolutions": ["2"],
            "WriteTransformParametersEachResolution": ["false"],
        },
    )
    return parameter_map


def _translation_from_transform(transform: dict[str, list[str]]) -> np.ndarray:
    return np.asarray(transform["TransformParameters"], dtype=float)


def _mean_absolute_registration_error(
    moving: np.ndarray,
    fixed: np.ndarray,
    translation: np.ndarray,
) -> float:
    moving_image = sitk.GetImageFromArray(moving)
    fixed_image = sitk.GetImageFromArray(fixed)
    moving_image.SetSpacing((1.0, 1.0))
    fixed_image.SetSpacing((1.0, 1.0))
    transform = sitk.TranslationTransform(2, translation.tolist())
    resampled = sitk.Resample(moving_image, fixed_image, transform, sitk.sitkLinear, 0, moving_image.GetPixelID())
    return float(np.mean(np.abs(sitk.GetArrayFromImage(resampled).astype(float) - fixed.astype(float))))


def test_preprocess(tmp_path):
    obj = _make_ellipse_project(tmp_path)
    obj.preprocess()
    assert not obj.is_registered, "Registration failed."
    assert len(list(obj.cache_dir.glob("*.tiff"))) != 0, "No images written."


def test_preprocess_with_mask(tmp_path):
    obj = _make_ellipse_project(tmp_path, True)
    obj.preprocess()
    assert not obj.is_registered, "Registration failed."
    assert len(list(obj.cache_dir.glob("*.tiff"))) != 0, "No images written."


def test_register(tmp_path):
    obj = _make_ellipse_project(tmp_path)
    obj.register()
    assert obj.is_registered, "Registration failed."
    obj.write()
    assert len(list(obj.image_dir.glob("*.tiff"))) != 0, "No images written."


def test_register_with_registration_pixel_cap(tmp_path):
    obj = _make_ellipse_project(tmp_path)
    obj.register(max_registration_pixels=1_000_000)
    assert obj.is_registered, "Registration failed."
    width, height = obj.preprocessed_cache["image_sizes"]["source"]
    assert width * height <= 1_000_000
    assert (width, height) != (2048, 2048)
    config = obj._get_config(registered=True)
    assert config["registration_image_sizes"]["source"] == obj.preprocessed_cache["image_sizes"]["source"]
    assert config["registration_pixel_cap_factors"]["source"] > 1


def test_preprocess_includes_targets(tmp_path):
    obj = _make_ellipse_project(tmp_path)
    obj.preprocess()
    assert list(obj.cache_dir.glob("target_hash=*.tiff")), "The registration target was not pre-processed."


def test_capped_target_with_spatial_preprocessing_finds_its_cached_transforms(tmp_path):
    obj = _make_ellipse_project(tmp_path)
    obj.modalities["target"].preprocessing.flip = "h"
    # register and export from the project on disk, as the CLI does
    obj.save()
    obj = ElastixReg.from_path(obj.project_dir)
    obj.register(max_registration_pixels=1_000_000)
    assert obj.preprocessed_cache["registration_cache_extras"]["target"] == "regpx=1000000"

    # a project loaded from disk knows the cache key too, so the exported target keeps its flip
    loaded = ElastixReg.from_path(obj.project_dir)
    assert loaded.preprocessed_cache["registration_cache_extras"]["target"] == "regpx=1000000"
    _, transform_seq, _ = loaded._prepare_not_registered_transform("target")
    assert transform_seq is not None
    # without the key the transforms are looked up in the (uncapped) cache that does not exist
    loaded.preprocessed_cache["registration_cache_extras"] = {}
    _, transform_seq, _ = loaded._prepare_not_registered_transform("target")
    assert transform_seq is None


def test_preprocessing_hash_survives_saving_the_project(tmp_path):
    obj = _make_ellipse_project(tmp_path)
    obj.save()
    loaded = ElastixReg.from_path(obj.project_dir)
    for name, modality in obj.modalities.items():
        assert ImageWrapper.preprocessing_hash(modality) == ImageWrapper.preprocessing_hash(loaded.modalities[name])


def _make_transform_sequence(spacing: float = 4.0, size: int = 5) -> TransformSequence:
    transform = deepcopy(BASE_TRANSLATION_TRANSFORM)
    transform["TransformParameters"] = ["8", "-5"]
    transform["Spacing"] = [str(spacing), str(spacing)]
    transform["Size"] = [str(size), str(size)]
    return TransformSequence([Transform(transform)], transform_sequence_index=[0])


def test_prepare_registered_transform_removes_registration_pixel_cap(tmp_path):
    obj = ElastixReg(name="test.wsireg", output_dir=tmp_path, cache=True, merge=True)
    obj.modalities = {
        "source": Modality(name="source", path="source.tiff"),
        "target": Modality(name="target", path="target.tiff"),
    }
    obj.registration_paths = {"source": ["target"]}
    obj.transformations = {"source": {"full-transform-seq": _make_transform_sequence()}}
    obj.preprocessed_cache["image_spacing"]["target"] = (4.0, 4.0)
    obj.preprocessed_cache["image_sizes"]["target"] = (5, 5)
    obj.preprocessed_cache["registration_pixel_cap_factors"]["target"] = 4.0
    # the capped target is written on its native grid, which is not a multiple of the capped grid
    reader = MagicMock()
    reader.resolution = 1.0
    reader.image_shape = (19, 21)

    with patch("image2image_reg.wrapper.ImageWrapper") as wrapper_cls:
        wrapper_cls.return_value.reader = reader
        _, transform_seq, _ = obj._prepare_registered_transform("source")
    transform = transform_seq.transforms[-1].elastix_transform

    assert transform["Spacing"] == ["1.0", "1.0"]
    assert transform["Size"] == ["21", "19"]
    assert transform["TransformParameters"] == ["8", "-5"]
    cached_transform = obj.transformations["source"]["full-transform-seq"].transforms[-1].elastix_transform
    assert cached_transform["Spacing"] == ["4.0", "4.0"]
    assert cached_transform["Size"] == ["5", "5"]


def test_prepare_registered_transform_keeps_output_pixel_size_precedence(tmp_path):
    obj = ElastixReg(name="test.wsireg", output_dir=tmp_path, cache=True, merge=True)
    obj.modalities = {
        "source": Modality(name="source", path="source.tiff", output_pixel_size=(2.0, 2.0)),
        "target": Modality(name="target", path="target.tiff"),
    }
    obj.registration_paths = {"source": ["target"]}
    obj.transformations = {"source": {"full-transform-seq": _make_transform_sequence()}}
    obj.preprocessed_cache["image_spacing"]["target"] = (4.0, 4.0)
    obj.preprocessed_cache["image_sizes"]["target"] = (5, 5)
    obj.preprocessed_cache["registration_pixel_cap_factors"]["target"] = 4.0

    _, transform_seq, _ = obj._prepare_registered_transform("source")
    transform = transform_seq.transforms[-1].elastix_transform

    assert transform["Spacing"] == ["2.0", "2.0"]
    assert transform["Size"] == ["10", "10"]
    assert transform["TransformParameters"] == ["8", "-5"]


def test_prepare_not_registered_transform_passes_capped_image_through(tmp_path):
    obj = ElastixReg(name="test.wsireg", output_dir=tmp_path, cache=True, merge=True)
    obj.modalities = {"target": Modality(name="target", path="target.tiff")}
    obj.preprocessed_cache["image_spacing"]["target"] = (4.0, 4.0)
    obj.preprocessed_cache["image_sizes"]["target"] = (5, 5)
    obj.preprocessed_cache["registration_pixel_cap_factors"]["target"] = 4.0

    # the registration-only cap does not change the exported image: it is written as it is, without resampling
    _, transform_seq, _ = obj._prepare_not_registered_transform("target")
    assert transform_seq is None


def test_prepare_native_resolution_transform_preserves_target_extent():
    modality = Modality(name="HE", path="HE.ome.tiff", pixel_size=0.22)
    transform_seq = _make_transform_sequence(spacing=0.65, size=100)
    reader = MagicMock()
    reader.resolution = 0.22

    with patch("image2image_reg.wrapper.ImageWrapper") as wrapper_cls:
        wrapper_cls.return_value.reader = reader
        native_transform = ElastixReg._prepare_native_resolution_transform(modality, transform_seq)

    assert native_transform is not None
    assert native_transform.output_spacing == (0.22, 0.22)
    assert native_transform.output_size == (296, 296)
    assert transform_seq.output_spacing == [0.65, 0.65]
    assert transform_seq.output_size == [100, 100]
    original_extent = transform_seq.output_size[0] * transform_seq.output_spacing[0]
    native_extent = native_transform.output_size[0] * native_transform.output_spacing[0]
    assert original_extent <= native_extent < original_extent + native_transform.output_spacing[0]


def test_prepare_native_resolution_transform_skips_matching_grid():
    modality = Modality(name="HE", path="HE.ome.tiff", pixel_size=0.65)
    transform_seq = _make_transform_sequence(spacing=0.65, size=100)
    reader = MagicMock()
    reader.resolution = 0.65

    with patch("image2image_reg.wrapper.ImageWrapper") as wrapper_cls:
        wrapper_cls.return_value.reader = reader
        native_transform = ElastixReg._prepare_native_resolution_transform(modality, transform_seq)

    assert native_transform is None


def test_export_registered_images_writes_standard_and_native_variants(tmp_path):
    obj = ElastixReg(name="test.wsireg", output_dir=tmp_path, cache=True, merge=True)
    modality = Modality(name="HE", path="HE.ome.tiff", pixel_size=0.22)
    standard_transform = _make_transform_sequence(spacing=0.65, size=100)
    native_transform = standard_transform.copy()
    native_transform.set_output_spacing((0.22, 0.22))
    output_path = obj.image_dir / "HE.ome.tiff"

    with (
        patch.object(obj, "_prepare_transform", return_value=(modality, standard_transform, output_path)),
        patch.object(obj, "_prepare_native_resolution_transform", return_value=native_transform),
        patch.object(obj, "_transform_write_image", side_effect=lambda *args: args[2]) as write_image,
    ):
        paths = obj._export_registered_images(["HE"], write_native_resolution=True)

    assert paths == [output_path, obj.image_dir / "HE_native"]
    assert write_image.call_count == 2
    assert write_image.call_args_list[0].args[1] is standard_transform
    assert write_image.call_args_list[1].args[1] is native_transform


def test_export_registered_images_checks_variant_outputs_independently(tmp_path):
    obj = ElastixReg(name="test.wsireg", output_dir=tmp_path, cache=True, merge=True)
    modality = Modality(name="HE", path="HE.ome.tiff", pixel_size=0.22)
    standard_transform = _make_transform_sequence(spacing=0.65, size=100)
    native_transform = standard_transform.copy()
    native_transform.set_output_spacing((0.22, 0.22))
    output_path = obj.image_dir / "HE.ome.tiff"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(b"existing")

    with (
        patch.object(obj, "_prepare_transform", return_value=(modality, standard_transform, output_path)),
        patch.object(obj, "_prepare_native_resolution_transform", return_value=native_transform),
        patch.object(obj, "_transform_write_image", side_effect=lambda *args: args[2]) as write_image,
    ):
        paths = obj._export_registered_images(["HE"], write_native_resolution=True)

    assert paths == [obj.image_dir / "HE_native"]
    write_image.assert_called_once()


def test_register_through(tmp_path):
    obj = _make_ellipse_project(tmp_path, with_through=True)
    obj.register()
    assert obj.is_registered, "Registration failed."
    obj.write()
    assert len(list(obj.image_dir.glob("*.tiff"))) != 0, "No images written."


def test_register_with_initial(tmp_path):
    obj = _make_ellipse_project(tmp_path, with_initial=True)
    obj.register()
    assert obj.is_registered, "Registration failed."
    obj.write()
    assert len(list(obj.image_dir.glob("*.tiff"))) != 0, "No images written."


def test_register_with_mask(tmp_path):
    obj = _make_ellipse_project(tmp_path, with_mask=True)
    obj.register()
    assert obj.is_registered, "Registration failed."
    obj.write()
    assert len(list(obj.image_dir.glob("*.tiff"))) == 2, "No images written."


def test_register_with_bbox_mask(tmp_path):
    obj = _make_ellipse_project(tmp_path, with_bbox=True)
    obj.register()
    assert obj.is_registered, "Registration failed."
    obj.write()
    assert len(list(obj.image_dir.glob("*.tiff"))) == 2, "No images written."


def test_register_with_initial_with_mask(tmp_path):
    obj = _make_ellipse_project(tmp_path, with_mask=True, with_initial=True)
    obj.register()
    assert obj.is_registered, "Registration failed."
    obj.write()
    assert len(list(obj.image_dir.glob("*.tiff"))) == 2, "No images written."


def test_register_through_with_initial(tmp_path):
    obj = _make_ellipse_project(tmp_path, with_through=True, with_initial=True)
    obj.register()
    assert obj.is_registered, "Registration failed."
    obj.write()
    assert len(list(obj.image_dir.glob("*.tiff"))) != 0, "No images written."


def test_register_with_initial_with_bbox_mask(tmp_path):
    obj = _make_ellipse_project(tmp_path, with_bbox=True, with_initial=True)
    obj.register()
    assert obj.is_registered, "Registration failed."
    obj.write()
    assert len(list(obj.image_dir.glob("*.tiff"))) != 0, "No images written."


def test_add_modality_rejects_mask_conflicts(tmp_path):
    source = get_test_file("ellipse_moving.tiff")
    mask = get_test_file("ellipse_mask.tiff")
    obj = ElastixReg(name="test.wsireg", output_dir=tmp_path, cache=True, merge=True)

    with pytest.raises(ValueError, match="Mask can only be specified"):
        obj.add_modality("source", source, preprocessing=Preprocessing.basic(), mask=mask, mask_bbox=(0, 0, 10, 10))


def test_auto_add_modality_rejects_preprocessing_mask_conflicts(tmp_path):
    source = get_test_file("ellipse_moving.tiff")
    mask = get_test_file("ellipse_mask.tiff")
    preprocessing = Preprocessing(mask_polygon=[[0, 0], [0, 10], [10, 10], [10, 0]])
    obj = ElastixReg(name="test.wsireg", output_dir=tmp_path, cache=True, merge=True)

    with pytest.raises(ValueError, match="Mask can only be specified"):
        obj.auto_add_modality("source", source, preprocessing=preprocessing, mask=mask)


def test_elastix_parameter_line_parser_skips_blank_and_comment_lines():
    assert _elx_lineparser("") == (None, None)
    assert _elx_lineparser("# comment") == (None, None)
    assert _elx_lineparser("// comment") == (None, None)


def test_elastix_parameter_line_parser_parses_values():
    assert _elx_lineparser('(Transform "EulerTransform")') == ("Transform", ["EulerTransform"])
    assert _elx_lineparser("(NumberOfResolutions 4)") == ("NumberOfResolutions", ["4"])


def test_elastix_parameter_line_parser_rejects_malformed_lines():
    with pytest.raises(ValueError, match="Malformed Elastix parameter line"):
        _elx_lineparser("(Transform)")


def test_register_2d_images_releases_wrapper_image_data(tmp_path):
    source = _make_registration_wrapper("source", np.ones((8, 8), dtype=np.uint8))
    target = _make_registration_wrapper("target", np.ones((8, 8), dtype=np.uint8))

    transform_parameters = MagicMock()
    transform_parameters.GetNumberOfParameterMaps.return_value = 1
    transform_parameters.GetParameterMap.return_value = {"Transform": ["EulerTransform"]}
    registrar = MagicMock()
    registrar.GetTransformParameterObject.return_value = transform_parameters
    parameter_object = MagicMock()

    with (
        patch("image2image_reg.elastix.registration_utils.sitk_image_to_itk_image", side_effect=["moving", "fixed"]),
        patch("image2image_reg.elastix.registration_utils.itk") as itk_mock,
    ):
        itk_mock.ElastixRegistrationMethod.New.return_value = registrar
        itk_mock.ParameterObject.New.return_value = parameter_object

        transforms = register_2d_images(
            source,
            target,
            [{"Transform": ["EulerTransform"]}],
            tmp_path,
            max_registration_pixels=100,
        )

    assert transforms == [{"Transform": ["EulerTransform"]}]
    source.release_image_data.assert_called_once_with()
    target.release_image_data.assert_called_once_with()
    itk_mock.ElastixRegistrationMethod.New.assert_called_once_with("fixed", "moving")
    registrar.SetMovingImage.assert_not_called()
    registrar.SetFixedImage.assert_not_called()


def test_register_2d_images_preserves_moving_fixed_direction_with_cap(tmp_path):
    source_image, target_image = _make_translated_registration_images()
    parameters = _translation_registration_parameters()

    # Keep both configured resolutions in each run so only the pixel cap differs.
    uncapped = register_2d_images(
        _make_registration_wrapper("source", source_image),
        _make_registration_wrapper("target", target_image),
        [parameters],
        tmp_path / "uncapped",
        max_registration_pixels=0,
        minimum_pyramid_size=1,
    )
    capped = register_2d_images(
        _make_registration_wrapper("source", source_image),
        _make_registration_wrapper("target", target_image),
        [parameters],
        tmp_path / "capped",
        max_registration_pixels=1_000,
        minimum_pyramid_size=1,
    )

    uncapped_translation = _translation_from_transform(uncapped[-1])
    capped_translation = _translation_from_transform(capped[-1])

    assert uncapped_translation == pytest.approx([8, -5], abs=0.75)
    assert capped_translation == pytest.approx([8, -5], abs=1.25)
    assert np.sign(capped_translation).tolist() == np.sign(uncapped_translation).tolist()

    unregistered_error = float(np.mean(np.abs(source_image.astype(float) - target_image.astype(float))))
    uncapped_error = _mean_absolute_registration_error(source_image, target_image, uncapped_translation)
    capped_error = _mean_absolute_registration_error(source_image, target_image, capped_translation)
    assert uncapped_error < unregistered_error * 0.5
    assert capped_error < unregistered_error * 0.6


def test_coregister_images_keeps_source_as_moving_and_target_as_fixed(tmp_path):
    obj = ElastixReg(name="test.wsireg", output_dir=tmp_path, cache=True, merge=True)
    source = MagicMock(spec=ImageWrapper)
    source.name = "source"
    source.initial_transforms = []
    source.preprocessing = Preprocessing.basic()
    target = MagicMock(spec=ImageWrapper)
    target.name = "target"
    target.original_size_transform = None
    target.preprocessing = Preprocessing.basic()
    transform = deepcopy(BASE_TRANSLATION_TRANSFORM)
    transform["TransformParameters"] = ["8", "-5"]
    transform["Size"] = ["96", "96"]
    transform["Spacing"] = ["1", "1"]

    with patch("image2image_reg.elastix.registration_utils.register_2d_images", return_value=[transform]) as register:
        obj._coregister_images(
            source,
            target,
            ["rigid"],
            tmp_path,
            max_registration_pixels=1_000,
    )

    assert register.call_args.args[:2] == (source, target)
    assert register.call_args.kwargs["max_registration_pixels"] is None
    assert register.call_args.kwargs["pre_aligned"] is False


def _maps_sent_to_elastix(
    tmp_path: Path, size: tuple[int, int], names: list[str], **kwargs
) -> list[dict[str, list[str]]]:
    """Return the parameter maps that `register_2d_images` gives elastix for images of `size` pixels of 2 um."""
    image = SimpleNamespace(
        GetSize=lambda: size,
        GetSpacing=lambda: (2.0, 2.0),
        GetOrigin=lambda: (0.0, 0.0),
        GetDirection=lambda: (1.0, 0.0, 0.0, 1.0),
        GetPixelID=lambda: sitk.sitkUInt8,
    )
    wrapper = SimpleNamespace(image=image, mask=None, release_image_data=lambda: None)
    parameter_object = MagicMock()
    with (
        patch("image2image_reg.elastix.registration_utils.sitk_image_to_itk_image"),
        patch("image2image_reg.elastix.registration_utils.itk") as itk_mock,
    ):
        itk_mock.ParameterObject.New.return_value = parameter_object
        registrar = itk_mock.ElastixRegistrationMethod.New.return_value
        registrar.GetTransformParameterObject.return_value.GetNumberOfParameterMaps.return_value = 0
        reg_params = [deepcopy(dict(Registration[name].value)) for name in names]
        register_2d_images(wrapper, wrapper, reg_params, tmp_path, max_registration_pixels=0, **kwargs)
    return [call.args[0] for call in parameter_object.AddParameterMap.call_args_list]


def _changed(pmap: dict[str, list[str]], name: str) -> set[str]:
    """Return the keys in which a parameter map differs from a preset."""
    preset = Registration[name].value
    return {key for key in {*pmap, *preset} if pmap.get(key) != preset.get(key)}


def test_large_images_get_the_preset_maps(tmp_path):
    # the coarsest of the ten preset levels is exactly as large as the limit
    side = DEFAULT_MINIMUM_PYRAMID_SIZE * 2**9
    rigid, affine, nl = _maps_sent_to_elastix(tmp_path, (side, side + 100), ["rigid", "affine", "nl"])

    assert rigid == Registration["rigid"].value
    assert affine == {**Registration["affine"].value, "AutomaticTransformInitialization": ["false"]}
    assert nl == Registration["nl"].value


def test_small_images_drop_coarse_levels(tmp_path):
    assert DEFAULT_MINIMUM_PYRAMID_SIZE == 16
    # 800 / 2**5 = 25 pixels on the coarsest level kept, 12.5 on the next one
    rigid, nl = _maps_sent_to_elastix(tmp_path, (1000, 800), ["rigid", "nl"])

    assert rigid["NumberOfResolutions"] == ["6"]
    # one pixel of each level, as the large preset steps belong to the dropped levels
    assert rigid["MaximumStepLength"] == ["64.0", "32.0", "16.0", "8.0", "4.0", "2.0"]
    assert _changed(rigid, "rigid") == {"NumberOfResolutions", "MaximumStepLength"}

    assert nl["NumberOfResolutions"] == ["6"]
    assert nl["GridSpacingSchedule"] == Registration["nl"].value["GridSpacingSchedule"][-12:]
    # elastix's default step length (one pixel of the image) is used instead of the whole-slide steps
    assert "MaximumStepLength" not in nl
    assert _changed(nl, "nl") == {"NumberOfResolutions", "GridSpacingSchedule", "MaximumStepLength"}


def test_minimum_pyramid_size_overrides_the_limit(tmp_path):
    (rigid,) = _maps_sent_to_elastix(tmp_path / "64", (1000, 800), ["rigid"], minimum_pyramid_size=64)
    assert rigid["NumberOfResolutions"] == ["4"]
    assert rigid["MaximumStepLength"] == ["16.0", "8.0", "4.0", "2.0"]

    # a limit of one pixel keeps the whole preset pyramid of an image that is at least 512 pixels wide
    (rigid,) = _maps_sent_to_elastix(tmp_path / "1", (1000, 800), ["rigid"], minimum_pyramid_size=1)
    assert rigid == Registration["rigid"].value


def test_shortened_custom_pyramid_keeps_image_similarity(tmp_path: Path) -> None:
    yy, xx = np.mgrid[:28, :28]
    target = (
        220 * np.exp(-((xx - 9) ** 2 + (yy - 8) ** 2) / 20) + 60 * np.exp(-((xx - 17) ** 2 + (yy - 22) ** 2) / 10)
    ).astype(np.uint8)
    source = np.roll(target, (2, 1), axis=(0, 1))
    settings = {
        **Registration.nl.value,
        "Registration": ["MultiMetricMultiResolutionRegistration"],
        "Metric": ["AdvancedMeanSquares", "TransformBendingEnergyPenalty"],
        "Metric0Weight": ["0.95", "0.9"],
        "Metric1Weight": ["0.05", "0.1"],
        "NumberOfResolutions": ["2"],
        "GridSpacingSchedule": ["2", "2", "1", "1"],
        "ImageSampler": ["Full"],
        "NewSamplesEveryIteration": ["false"],
        "MaximumNumberOfIterations": ["0", "25"],
    }
    moving = _make_registration_wrapper("source", source)
    fixed = _make_registration_wrapper("target", target)
    moving.image.SetSpacing((10.0, 10.0))
    fixed.image.SetSpacing((10.0, 10.0))
    transforms = register_2d_images(moving, fixed, [settings], tmp_path)
    transform = TransformSequence.from_list(transforms).final_transform
    error = np.linalg.norm(np.asarray(transform.TransformPoint((90.0, 80.0))) - (100, 100))
    assert error < 10


def test_shortened_custom_pyramid_checks_sample_count_at_fine_level(tmp_path: Path) -> None:
    yy, xx = np.mgrid[:30, :64]
    target = (
        240 * np.exp(-((xx - 22) ** 2 + (yy - 18) ** 2) / 35) + 180 * np.exp(-((xx - 61) ** 2 + (yy - 6) ** 2) / 90)
    ).astype(np.uint8)
    moving = _make_registration_wrapper("source", target[:, :48].copy())
    fixed = _make_registration_wrapper("target", target)
    # A target mask keeps the start at identity. The moving image covers only part of the target.
    fixed.mask = sitk.GetImageFromArray(np.ones_like(target))
    settings = {
        **Registration.rigid_test.value,
        "NumberOfResolutions": ["2"],
        "MaximumNumberOfIterations": ["0", "1"],
        "ImageSampler": ["Full"],
        "ErodeMask": ["false"],
        "RequiredRatioOfValidSamples": ["1.0"],
        "CheckNumberOfSamples": ["false", "true"],
    }

    with pytest.raises(RuntimeError, match="Internal elastix error"):
        register_2d_images(moving, fixed, [settings], tmp_path)

    log = (tmp_path / "elastix.log").read_text()
    assert "Resolution: 0" in log
    assert "Resolution: 1" not in log
    assert "Too many samples map outside moving image buffer" in log


@pytest.mark.parametrize("option", ["linear_pixel_size", "nonlinear_pixel_size"])
@pytest.mark.parametrize("narrow_image", ["source", "target"])
def test_working_pixel_size_must_fit_both_images(tmp_path: Path, option: str, narrow_image: str) -> None:
    arrays = {
        name: np.zeros((96 if name == narrow_image else 160, 200), dtype=np.uint8) for name in ("source", "target")
    }
    name = "rigid" if option == "linear_pixel_size" else "nl"
    with pytest.raises(ValueError, match=rf"128.*{narrow_image}.*96"):
        register_2d_images(
            _make_registration_wrapper("source", arrays["source"]),
            _make_registration_wrapper("target", arrays["target"]),
            [dict(Registration[name].value)],
            tmp_path,
            **{option: 128.0},
        )


@pytest.mark.parametrize("names", [["nl"], ["rigid", "affine"], ["rigid", "nl"]], ids="+".join)
def test_small_image_registers(tmp_path, names):
    # elastix could fail on the levels of a few pixels of the preset pyramid of a small image
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:300, 0:360]
    blobs = np.zeros((300, 360), np.float32)
    for _ in range(25):
        cy, cx, r = rng.uniform(30, 270), rng.uniform(30, 330), rng.uniform(5, 16)
        blobs += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
    target = (255 * blobs / blobs.max()).astype(np.uint8)
    source = np.roll(target, (6, -9), axis=(0, 1))

    for repeat in range(3):
        transforms = register_2d_images(
            _make_registration_wrapper("source", source),
            _make_registration_wrapper("target", target),
            [deepcopy(dict(Registration[name].value)) for name in names],
            tmp_path / str(repeat),
        )
        assert len(transforms) == len(names)
