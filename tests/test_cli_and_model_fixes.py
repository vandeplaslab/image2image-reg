"""Regression tests for CLI and model fixes."""

from __future__ import annotations

import sys
import types
import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

import click
import numpy as np
import pytest
from click.testing import CliRunner
from koyo.logging import get_loguru_level
from loguru import logger
from pydantic import ValidationError

from image2image_reg.cli import cli
from image2image_reg.cli._common import get_preprocessing
from image2image_reg.cli.elastix import (
    _export,
    add_attachment_runner,
    add_modality_runner,
    add_shape_runner,
    clear_runner,
    elastix,
    export_runner,
    open_in_viewer,
    preprocess_runner,
    update_runner,
)
from image2image_reg.enums import ImageType
from image2image_reg.models import Export, Modality, Polygon, Preprocessing
from image2image_reg.models.bbox import _transform_to_polygon
from image2image_reg.utils._test import get_test_file
from image2image_reg.workflows import ElastixReg, ValisReg

TRIANGLE = [[10, 10], [50, 10], [30, 40]]


# CLI - verbosity
@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], "INFO"),
        (["-q"], "ERROR"),
        (["-v"], "DEBUG"),
        (["-vv"], "TRACE"),
        (["-vvv"], "TRACE"),
        (["--debug"], "TRACE"),
    ],
)
def test_cli_verbosity_mapping(args: list[str], expected: str) -> None:
    """Map -q/-v/-vv/--debug to the expected loguru level."""
    levels = []
    with patch("image2image_reg.cli.set_logger", side_effect=lambda verbosity, *_: levels.append(verbosity)):
        result = CliRunner().invoke(cli, [*args, "elastix", "--help"])
    assert result.exit_code == 0, result.output
    assert len(levels) == 1
    assert get_loguru_level(levels[0] * 10) == expected


# CLI - option declarations
def _iter_commands(group: click.Group) -> list[click.Command]:
    commands = []
    for command in group.commands.values():
        if isinstance(command, click.Group):
            commands.extend(_iter_commands(command))
        else:
            commands.append(command)
    return commands


@pytest.mark.parametrize("command", _iter_commands(elastix), ids=lambda command: command.name)
def test_cli_elastix_options_are_unique(command: click.Command) -> None:
    """Each short/long flag (e.g. -O, -n/--name) must be declared only once per command."""
    flags = []
    for param in command.params:
        if isinstance(param, click.Option):
            flags.extend(param.opts + param.secondary_opts)
    duplicates = {flag for flag in flags if flags.count(flag) > 1}
    assert not duplicates, f"Duplicate flags in '{command.name}': {duplicates}"


def test_cli_final_has_no_unused_gzip_parameter() -> None:
    """The `final` command does not expose a `gzip` parameter it cannot receive."""
    command = elastix.commands["final"]
    assert "gzip" not in [param.name for param in command.params]
    with patch("image2image_reg.cli.elastix.final_runner") as runner:
        result = CliRunner().invoke(command, ["-p", "."])
    assert result.exit_code == 0, result.output
    assert runner.called


# CLI - pre-processing method resolution
def test_get_preprocessing_none_with_method() -> None:
    """No pre-processing with a method set must not raise AttributeError."""
    assert get_preprocessing(None, method="auto") is None
    assert get_preprocessing("none", method="MaxIntensityProjection") is None


@pytest.mark.parametrize(
    ("preprocessing", "expected"),
    [("dark", "MaxIntensityProjection"), ("light", "ColorfulStandardizer"), ("basic", "I2RegPreprocessor")],
)
def test_get_preprocessing_resolves_auto(preprocessing: str, expected: str) -> None:
    """The 'auto' method is resolved to a real pre-processor."""
    assert get_preprocessing(preprocessing, method="auto").method == expected


@pytest.mark.parametrize(
    ("valis", "methods", "expected"),
    [(True, ["auto"], "MaxIntensityProjection"), (False, None, None)],
)
def test_add_modality_runner_keeps_resolved_method(valis: bool, methods: list[str] | None, expected: str) -> None:
    """The resolved method must be stored instead of the raw 'auto' value."""
    obj = MagicMock()
    klass = ValisReg if valis else ElastixReg
    with patch.object(klass, "from_path", return_value=obj):
        add_modality_runner("project", ["name"], ["image.tiff"], preprocessings=["dark"], methods=methods, valis=valis)
    kwargs = obj.auto_add_modality.call_args.kwargs
    assert kwargs["method"] == expected
    assert kwargs["preprocessing"].method == expected


# CLI - runners
def test_add_shape_runner_passes_pixel_size() -> None:
    """The `attach-shape -s` pixel size is forwarded."""
    obj = MagicMock()
    with patch.object(ElastixReg, "from_path", return_value=obj):
        add_shape_runner("project", "attach", "shapes", ["shapes.geojson"], 0.5)
    obj.add_attachment_geojson.assert_called_once_with("attach", "shapes", ["shapes.geojson"], 0.5)


def test_add_attachment_runner_wraps_single_name() -> None:
    """A single name is not split into characters."""
    obj = MagicMock()
    with patch.object(ElastixReg, "from_path", return_value=obj):
        add_attachment_runner("project", "attach", "name", ["image.tiff"])
    obj.auto_add_attachment_images.assert_called_once_with("attach", "name", "image.tiff")


def test_preprocess_runner_outer_uses_single_inner_worker() -> None:
    """Outer parallel mode must not give every worker the full n_parallel."""
    pool = MagicMock()
    pool.__enter__.return_value = pool
    pool.imap.return_value = iter([])
    with patch("mpire.WorkerPool", return_value=pool):
        preprocess_runner(["a", "b"], n_parallel=4, parallel_mode="outer")
    args = pool.imap.call_args.args[1]
    assert [arg[1] for arg in args] == [1, 1]


def test_export_collects_any_error() -> None:
    """A non-ValueError in one project is reported, not raised."""
    with patch.object(ElastixReg, "from_path", side_effect=RuntimeError("boom")):
        assert _export("project", "ome-tiff", True, False, None, None, None, False, False, True, None) == (
            "project",
            False,
        )


def test_export_reraises_in_dev_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """With DEV_MODE=1 the export error surfaces instead of being swallowed."""
    monkeypatch.setenv("DEV_MODE", "1")
    with patch.object(ElastixReg, "from_path", side_effect=RuntimeError("boom")), pytest.raises(RuntimeError):
        _export("project", "ome-tiff", True, False, None, None, None, False, False, True, None)


def test_export_runner_continues_and_exits_non_zero() -> None:
    """One failing project does not abort the batch and the command exits with an error."""
    obj = MagicMock()
    obj.is_registered = True
    obj.registration_pending = False

    def from_path(path: str) -> MagicMock:
        if path == "bad":
            raise RuntimeError("boom")
        return obj

    with patch.object(ElastixReg, "from_path", side_effect=from_path), pytest.raises(SystemExit) as exc:
        export_runner(["bad", "good"])
    assert exc.value.code == 1
    assert obj.write.called


def test_update_runner_logs_validation_failure() -> None:
    """Failure to load/validate after updating paths is logged rather than hidden."""
    messages: list[str] = []
    logger.enable("image2image_reg")
    sink = logger.add(lambda message: messages.append(str(message)), level="ERROR")
    try:
        with (
            patch.object(ElastixReg, "update_paths"),
            patch.object(ElastixReg, "from_path", side_effect=ValueError("bad project")),
        ):
            update_runner(["project"], ["source"])
    finally:
        logger.remove(sink)
        logger.disable("image2image_reg")
    assert any("Failed to validate project" in message for message in messages)


def test_clear_all_includes_final_and_overlap() -> None:
    """`clear --all` clears everything."""
    obj = MagicMock()
    with patch.object(ElastixReg, "from_path", return_value=obj):
        clear_runner(["project"], all_=True)
    obj.clear.assert_called_once_with(
        cache=True,
        image=True,
        transformations=True,
        final=True,
        progress=True,
        overlap=True,
    )


@pytest.mark.parametrize(("filename", "opened"), [("image.ome.tiff", True), (None, False)])
def test_open_in_viewer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    filename: str | None,
    opened: bool,
) -> None:
    """Only open the viewer when the Images directory has OME-TIFF files."""
    run = MagicMock()
    package = types.ModuleType("image2image")
    module = types.ModuleType("image2image.main")
    module.run = run  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "image2image", package)
    monkeypatch.setitem(sys.modules, "image2image.main", module)
    # `image2image_reg.cli.elastix` resolves to the click group, so patch the module directly
    monkeypatch.setattr(sys.modules["image2image_reg.cli.elastix"], "has_i2i", True)

    image_dir = tmp_path / "Images"
    image_dir.mkdir()
    if filename:
        (image_dir / filename).touch()
    open_in_viewer(tmp_path)
    assert run.called is opened


# Models - Preprocessing
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("dark", ImageType.DARK),
        ("fluorescence", ImageType.DARK),
        ("FL", ImageType.DARK),
        ("light", ImageType.LIGHT),
        ("Brightfield", ImageType.LIGHT),
        ("bf", ImageType.LIGHT),
    ],
)
def test_preprocessing_image_type_aliases(value: str, expected: ImageType) -> None:
    """Aliases map onto existing enum values."""
    assert Preprocessing(image_type=value).image_type == expected


def test_preprocessing_dump_has_no_serializer_warnings() -> None:
    """Bounding boxes (dict) and polygons (list) serialize without pydantic warnings."""
    preprocessing = Preprocessing(mask_bbox=[0, 0, 10, 10], crop_polygon=TRIANGLE, use_crop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data = preprocessing.model_dump()
    assert data["mask_bbox"] == {"x": [0], "y": [0], "width": [10], "height": [10]}
    assert data["crop_polygon"] == [TRIANGLE]


def test_preprocessing_select_channel_without_channel_names() -> None:
    """Selecting channels when channel names are unknown does not raise."""
    preprocessing = Preprocessing(channel_indices=[0, 1])
    preprocessing.select_channel(channel_name="dapi")
    preprocessing.select_channels(["dapi"])
    assert preprocessing.channel_indices == [0, 1]
    preprocessing.select_channel(channel_id=1)
    assert preprocessing.channel_indices == [1]


@pytest.mark.parametrize(
    ("value", "expected"),
    [(-90, -90), (-360, 0), (-450, -90), (-720, 0), (360, 0), (450, 90), (90, 90)],
)
def test_preprocessing_rotation_normalized(value: float, expected: float) -> None:
    """Rotation is kept within (-360, 360)."""
    assert Preprocessing(rotate_counter_clockwise=value).rotate_counter_clockwise == expected


# Models - Polygon
def test_polygon_from_single_point_list() -> None:
    """A single polygon given as a list of points stays one polygon."""
    polygon = _transform_to_polygon(TRIANGLE)
    assert len(polygon.xy) == 1
    assert polygon.xy[0].shape == (3, 2)


def test_polygon_from_list_of_polygons_round_trip() -> None:
    """A list of polygons (the serialized format) loads back unchanged."""
    polygons = [TRIANGLE, [[60, 60], [90, 60], [90, 90], [60, 90]]]
    polygon = _transform_to_polygon(polygons)
    assert [xy.shape for xy in polygon.xy] == [(3, 2), (4, 2)]
    assert _transform_to_polygon(polygon.to_dict()).to_dict() == polygons


def test_polygon_to_mask_respects_dtype_and_value() -> None:
    """The requested dtype/value are used."""
    polygon = Polygon(np.asarray(TRIANGLE))
    mask = polygon.to_mask((100, 100))
    assert mask.dtype == bool
    assert mask.max()
    mask = polygon.to_mask((100, 100), dtype=np.uint16, value=7)
    assert mask.dtype == np.uint16
    assert set(np.unique(mask)) == {0, 7}
    # xy order: x=30 (column), y=20 (row) is inside the triangle
    assert mask[20, 30] == 7


# Models - Modality / Export
@pytest.mark.parametrize("pixel_size", [0, -1.0])
def test_modality_rejects_non_positive_pixel_size(pixel_size: float) -> None:
    """Pixel size must be positive."""
    with pytest.raises(ValidationError):
        Modality(name="test", path="image.tiff", pixel_size=pixel_size)


def test_modality_output_pixel_size_validation() -> None:
    """Valid values are normalized and invalid values raise."""
    assert Modality(name="test", path="image.tiff", output_pixel_size=None).output_pixel_size is None
    assert Modality(name="test", path="image.tiff", output_pixel_size=0.5).output_pixel_size == (0.5, 0.5)
    assert Modality(name="test", path="image.tiff", output_pixel_size=[1, 2]).output_pixel_size == (1.0, 2.0)
    with pytest.raises(ValidationError):
        Modality(name="test", path="image.tiff", output_pixel_size="abc")


@pytest.mark.parametrize("key", ["channel_names", "channel_colors"])
def test_export_length_mismatch(key: str) -> None:
    """Names/colors must match channel ids."""
    with pytest.raises(ValidationError):
        Export(channel_ids=[0, 1], **{key: ["a"]})
    with pytest.raises(ValidationError):
        Export(channel_ids=[0, 3], **{key: ["a", "b", "c"]})


@pytest.mark.parametrize("key", ["channel_names", "channel_colors"])
def test_export_accepts_full_per_image_lists(key: str) -> None:
    """Older configs store names/colors for every channel of the image together with a subset of channel ids."""
    export = Export(channel_ids=[0, 2], **{key: ["a", "b", "c"]})
    assert getattr(export, key) == ["a", "b", "c"]


def test_export_to_dict_has_no_deprecation_warning() -> None:
    """`to_dict` uses the pydantic v2 API."""
    export = Export(as_uint8=True, channel_ids=[0], channel_names=["dapi"], channel_colors=["red"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data = export.to_dict()
    assert data == {"as_uint8": True, "channel_ids": [0], "channel_names": ["dapi"], "channel_colors": ["red"]}


def test_project_round_trip_with_polygon_and_export(tmp_path: Path) -> None:
    """Project JSON with mask polygon and export settings still loads."""
    obj = ElastixReg(name="test", output_dir=tmp_path)
    obj.add_modality(
        "source",
        get_test_file("ellipse_moving.tiff"),
        preprocessing=Preprocessing(mask_polygon=TRIANGLE, image_type="dark", rotate_counter_clockwise=-450),
        export=Export(channel_ids=[0], channel_names=["c0"]),
        output_pixel_size=0.5,
    )
    obj.save()

    loaded = ElastixReg.from_path(obj.project_dir)
    modality = loaded.modalities["source"]
    assert [xy.tolist() for xy in modality.preprocessing.mask_polygon.xy] == [TRIANGLE]
    assert modality.preprocessing.image_type == ImageType.DARK
    assert modality.preprocessing.rotate_counter_clockwise == -90
    assert modality.export.channel_ids == [0]
    assert modality.output_pixel_size == (0.5, 0.5)


@pytest.mark.parametrize("original_size", [True, False])
def test_final_runner_passes_original_size(original_size: bool) -> None:
    """`final` must forward the original-size flag instead of only printing it."""
    from image2image_reg.cli.elastix import final_runner

    with patch("image2image_reg.workflows.ElastixReg.from_path") as from_path:
        final_runner(["project.wsireg"], original_size)
    assert from_path.return_value.export_transforms.call_args.kwargs["to_original_size"] is original_size
