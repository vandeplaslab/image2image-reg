"""Tests for the de-duplicated registration/transform presets and preprocessing factories."""

from __future__ import annotations

import hashlib
import json

import pytest

from image2image_reg.cli._common import get_preprocessing
from image2image_reg.elastix.registration import Registration
from image2image_reg.elastix.registration_map import AVAILABLE_REGISTRATIONS, DEFAULT_REGISTRATION_PARAMETERS_MAP
from image2image_reg.elastix.transformation_map import (
    BASE_AFFINE_TRANSFORM,
    BASE_RIGID_TRANSFORM,
    BASE_TRANSLATION_TRANSFORM,
)
from image2image_reg.enums import ImageType
from image2image_reg.models import Preprocessing
from image2image_reg.models.export import Export
from image2image_reg.models.preprocessing import IMAGE_TYPE_ALIASES

FACTORIES = ["basic", "fluorescence", "postaf", "dapi", "brightfield", "he", "pas"]


def _sha256(data: object) -> str:
    # json.dumps keeps insertion order, so the hash also covers key order
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (DEFAULT_REGISTRATION_PARAMETERS_MAP, "7794760d4d84c924f2ceeffbef6e5c06265b1fec145951bb4af6fd5486029a3b"),
        (AVAILABLE_REGISTRATIONS, "cbcbd0f1dd0608325a8acfaf5c953ce743d110b20f0411a40a7c43f7ff7f3ac1"),
        (BASE_RIGID_TRANSFORM, "c73f3ee0f9d75c461f91b411ab3f25059bd9c42137ea496352df33c1e9e49632"),
        (BASE_TRANSLATION_TRANSFORM, "e4dca12112b7025a948d0ae2e510b7379bd8e372cc31159f4e4bbb7d8145248f"),
        (BASE_AFFINE_TRANSFORM, "ffac8aa14a59ef76562788ac5f269449cb63539f332b99e173fba5e95ff70a43"),
    ],
)
def test_presets_match_original_values(data: object, expected: str) -> None:
    """Hashes were taken from the hand-written maps before de-duplication (values and key order)."""
    assert _sha256(data) == expected


def test_registration_presets_do_not_share_lists() -> None:
    seen: dict[int, str] = {}
    for name, pmap in DEFAULT_REGISTRATION_PARAMETERS_MAP.items():
        for key, value in pmap.items():
            assert id(value) not in seen, f"{name}.{key} shares a list with {seen[id(value)]}"
            seen[id(value)] = f"{name}.{key}"


def test_registration_derived_presets() -> None:
    rigid = DEFAULT_REGISTRATION_PARAMETERS_MAP["rigid"]
    rigid_ams = DEFAULT_REGISTRATION_PARAMETERS_MAP["rigid_ams"]
    assert list(rigid_ams) == list(rigid)
    assert rigid_ams["Metric"] == ["AdvancedMeanSquares"]
    assert rigid["Metric"] == ["AdvancedMattesMutualInformation"]
    assert DEFAULT_REGISTRATION_PARAMETERS_MAP["nl_anc"]["Metric"] == ["AdvancedNormalizedCorrelation"]
    assert DEFAULT_REGISTRATION_PARAMETERS_MAP["affine_test"]["MaximumNumberOfIterations"] == ["10"]
    assert not any(name.endswith("_test") for name in AVAILABLE_REGISTRATIONS)
    for pmap in DEFAULT_REGISTRATION_PARAMETERS_MAP.values():
        assert list(pmap) == sorted(pmap)


def test_transform_maps_do_not_share_lists() -> None:
    maps = [BASE_RIGID_TRANSFORM, BASE_TRANSLATION_TRANSFORM, BASE_AFFINE_TRANSFORM]
    ids = [id(value) for tform in maps for value in tform.values()]
    assert len(ids) == len(set(ids))
    assert BASE_RIGID_TRANSFORM["Spacing"] == ["", ""]
    assert BASE_TRANSLATION_TRANSFORM["Spacing"] == ["", ""]
    assert BASE_AFFINE_TRANSFORM["Spacing"] == ["0", "0"]


@pytest.mark.parametrize("valis", [False, True])
@pytest.mark.parametrize("name", FACTORIES)
def test_preprocessing_factory_method(name: str, valis: bool) -> None:
    pre = getattr(Preprocessing, name)(valis=valis)
    assert pre.method == ("I2RegPreprocessor" if valis else None)


@pytest.mark.parametrize("valis", [False, True])
def test_preprocessing_he_is_brightfield(valis: bool) -> None:
    assert Preprocessing.he(valis=valis).model_dump() == Preprocessing.brightfield(valis=valis).model_dump()
    kws = {"channel_names": ["a", "b"], "equalize_histogram": True}
    assert (
        Preprocessing.he(valis=valis, **kws).model_dump() == Preprocessing.brightfield(valis=valis, **kws).model_dump()
    )


def test_preprocessing_factory_rejects_method_kwarg() -> None:
    with pytest.raises(TypeError):
        Preprocessing.basic(method="mip")


@pytest.mark.parametrize("alias", list(IMAGE_TYPE_ALIASES))
def test_image_type_aliases_shared(alias: str) -> None:
    expected = IMAGE_TYPE_ALIASES[alias]
    assert Preprocessing(image_type=alias).image_type == expected
    assert Preprocessing(image_type=alias.upper()).image_type == expected
    pre = get_preprocessing(alias, method="auto")
    assert pre is not None
    assert pre.image_type == expected
    assert pre.method == ("MaxIntensityProjection" if expected == ImageType.DARK else "ColorfulStandardizer")


def test_export_channel_list_validator() -> None:
    export = Export(channel_ids=["1", 2], channel_names=[1, "b"], channel_colors=["#fff", 3])
    assert export.channel_ids == [1, 2]
    assert export.channel_names == ["1", "b"]
    assert export.channel_colors == ["#fff", "3"]
    assert Export(channel_ids=None).channel_ids is None


@pytest.mark.parametrize("name", ["nl-reduced", "nl_reduced"])
def test_registration_from_name_accepts_hyphenated_names(name: str) -> None:
    """O5: `from_name` must accept the same names as `Registration[...]`."""
    assert Registration.from_name(name) is Registration["nl-reduced"]


@pytest.mark.parametrize("name", ["from_name", "value", "unknown", 1])
def test_registration_from_name_rejects_non_members(name) -> None:
    with pytest.raises(ValueError):
        Registration.from_name(name)
