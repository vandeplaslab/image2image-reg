"""Tests of setting up projects and of running, repeating and resuming their registrations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile
from click.testing import CliRunner
from koyo.json import read_json_data, write_json_data

from image2image_reg.cli import cli
from image2image_reg.elastix.quality import is_better_quality, is_misaligned
from image2image_reg.models import Preprocessing
from image2image_reg.utils._test import get_test_file
from image2image_reg.workflows.elastix import ElastixReg
from image2image_reg.workflows.report import collect_quality, write_quality_report

FAST = {"max_registration_pixels": 10_000}


@pytest.fixture
def images(tmp_path: Path) -> dict[str, Path]:
    """Three images of the same square, each shifted by a few pixels, whose names do not sort in this order."""
    paths = {}
    for name, filename, shift in (("he", "z_he.tif", 0), ("af", "a_af.tif", 6), ("ihc", "m_ihc.tif", 12)):
        image = np.zeros((256, 256), dtype=np.uint8)
        image[60 + shift : 160 + shift, 80:200] = 200
        image[90 + shift : 120 + shift, 100:130] = 80
        paths[name] = tmp_path / filename
        tifffile.imwrite(paths[name], image)
    return paths


def _invoke(*args: object) -> int:
    return CliRunner().invoke(cli, ["elastix", *(str(arg) for arg in args)]).exit_code


def _chain(tmp_path: Path, images: dict[str, Path], transform: str = "rigid") -> ElastixReg:
    """Project that registers `ihc` through `af` to `he`; the hop that starts the path is added last."""
    obj = ElastixReg(name="chain", output_dir=tmp_path)
    for name, path in images.items():
        obj.add_modality(name, path, pixel_size=1.0, preprocessing=Preprocessing.basic())
    obj.add_registration_path("af", "he", transform)
    obj.add_registration_path("ihc", "he", transform, through="af")
    return obj


def _map(obj: ElastixReg, name: str) -> tuple[float, float]:
    """Position in an image of a point of the final target."""
    return obj.transformations[name]["full-transform-seq"].final_transform.TransformPoint((100.0, 100.0))


def _registered(obj: ElastixReg) -> dict[str, bool]:
    return {node["modalities"]["source"]: node["registered"] for node in obj.registration_nodes}


def test_cli_pairs_names_and_images_in_order(tmp_path, images):
    assert _invoke("new", "-n", "test", "-o", tmp_path) == 0
    project = tmp_path / "test.elastix"
    args = ["-p", project, "-n", "he", "-n", "af", "-i", images["he"], "-i", images["af"]]
    assert _invoke("add-image", *args, "-s", 0.5, "-s", 2) == 0
    obj = ElastixReg.from_path(project)
    assert {name: Path(modality.path).name for name, modality in obj.modalities.items()} == {
        "he": "z_he.tif",
        "af": "a_af.tif",
    }
    # the pixel sizes are paired the same way, and are used instead of the one of the image
    assert {name: modality.pixel_size for name, modality in obj.modalities.items()} == {"he": 0.5, "af": 2.0}
    assert obj.modalities["he"].to_wrapper().reader.resolution == 0.5
    # one pixel size is used for all images
    assert _invoke("add-image", *args, "-s", 3, "-O") == 0
    assert {modality.pixel_size for modality in ElastixReg.from_path(project).modalities.values()} == {3.0}


def test_cli_new_keeps_existing_project(tmp_path, images):
    assert _invoke("new", "-n", "test", "-o", tmp_path) == 0
    project = tmp_path / "test.elastix"
    assert _invoke("add-image", "-p", project, "-n", "he", "-i", images["he"]) == 0
    assert _invoke("new", "-n", "test", "-o", tmp_path) != 0
    assert list(ElastixReg.from_path(project).modalities) == ["he"]
    assert _invoke("new", "-n", "test", "-o", tmp_path, "--overwrite") == 0
    assert not ElastixReg.from_path(project).modalities


def test_cli_validate_exit_code(tmp_path, images):
    obj = ElastixReg(name="empty", output_dir=tmp_path)
    obj.save()
    chain = _chain(tmp_path, images)
    chain.save()
    assert _invoke("validate", "-p", chain.project_dir) == 0
    assert _invoke("validate", "-p", chain.project_dir, "-p", obj.project_dir) != 0


def test_register_saves_each_registration(tmp_path, images, monkeypatch):
    obj = _chain(tmp_path, images)
    register_edge = ElastixReg._register_edge

    def _interrupt(self, edge, **kwargs):
        if edge["modalities"]["source"] == "ihc":
            raise KeyboardInterrupt
        register_edge(self, edge, **kwargs)

    monkeypatch.setattr(ElastixReg, "_register_edge", _interrupt)
    with pytest.raises(KeyboardInterrupt):
        obj.register(**FAST)
    monkeypatch.undo()

    # the finished registration is used by the next run
    loaded = ElastixReg.from_path(obj.project_dir)
    assert _registered(loaded) == {"af": True, "ihc": False}
    first = _map(loaded, "af")
    loaded.register(**FAST)
    loaded = ElastixReg.from_path(obj.project_dir)
    assert loaded.is_registered
    assert _map(loaded, "af") == pytest.approx(first)
    # `ihc` is moved by 12 pixels, half of it by the registration it goes through
    assert _map(loaded, "ihc") == pytest.approx((100, 112), abs=1.5)


def test_register_continues_after_failure(tmp_path, images, monkeypatch):
    obj = _chain(tmp_path, images)
    obj.add_modality("extra", images["ihc"], pixel_size=1.0, preprocessing=Preprocessing.basic())
    obj.add_registration_path("extra", "he", "rigid")
    register_edge = ElastixReg._register_edge

    def _fail(self, edge, **kwargs):
        if edge["modalities"]["source"] == "af":
            raise ValueError("broken")  # noqa: TRY003
        register_edge(self, edge, **kwargs)

    monkeypatch.setattr(ElastixReg, "_register_edge", _fail)
    with pytest.raises(RuntimeError, match="Registration of af, ihc failed: broken"):
        obj.register(**FAST)
    assert _registered(ElastixReg.from_path(obj.project_dir)) == {"af": False, "ihc": False, "extra": True}
    assert _invoke("register", "-p", obj.project_dir, "--no_write") != 0


@pytest.mark.parametrize("change", ["transform", "preprocessing", "pixel_size", "image"])
def test_changed_settings_are_registered_again(tmp_path, images, change):
    obj = _chain(tmp_path, images)
    obj.register(**FAST)
    assert ElastixReg.from_path(obj.project_dir).is_registered

    if change == "transform":
        obj.update_registration_path("af", "he", ["rigid", "affine"])
    elif change == "preprocessing":
        obj.modalities["af"].preprocessing.rotate_counter_clockwise = 90
    elif change == "pixel_size":
        obj.modalities["af"].pixel_size = 2.0
    else:
        obj.modalities["af"].path = images["ihc"]
    obj.save()
    loaded = ElastixReg.from_path(obj.project_dir)
    # the path that goes through `af` is also out of date
    assert _registered(loaded) == {"af": False, "ihc": False}
    if change == "pixel_size":
        # the cached image has the previous pixel size
        loaded.preprocess(max_registration_pixels=FAST["max_registration_pixels"])
        assert loaded.preprocessed_cache["image_spacing"]["af"][0] == pytest.approx(
            2 * loaded.preprocessed_cache["image_spacing"]["he"][0]
        )
    if change == "transform":
        loaded.register(**FAST)
        loaded = ElastixReg.from_path(obj.project_dir)
        assert loaded.is_registered
        assert len(loaded.transformations["af"]["full-transform-seq"].transforms) == 2


def test_unchanged_and_moved_projects_stay_registered(tmp_path, images):
    obj = _chain(tmp_path, images)
    obj.modalities["af"].preprocessing.affine = np.eye(3)
    obj.register(**FAST)
    obj.save()
    moved = tmp_path / "moved"
    moved.mkdir()
    for path in images.values():
        path.rename(moved / path.name)
    ElastixReg.update_paths(obj.project_dir, moved)
    assert ElastixReg.from_path(obj.project_dir).is_registered


def test_register_overwrite(tmp_path, images, monkeypatch):
    obj = _chain(tmp_path, images)
    obj.register(**FAST)
    calls = []
    register_edge = ElastixReg._register_edge
    monkeypatch.setattr(
        ElastixReg,
        "_register_edge",
        lambda self, edge, **kwargs: (calls.append(edge["modalities"]["source"]), register_edge(self, edge, **kwargs)),
    )
    obj.register(**FAST)
    assert calls == []
    obj.register(overwrite=True, **FAST)
    assert calls == ["af", "ihc"]
    assert obj.is_registered


@pytest.mark.parametrize("stored", [True, False])
@pytest.mark.parametrize("max_registration_pixels", [None, 40_000])
def test_resume_with_another_pixel_cap_keeps_the_output_grid(tmp_path, images, stored, max_registration_pixels):
    obj = _chain(tmp_path, images)
    obj.register(**FAST)
    if not stored:
        # projects saved by previous versions have it only for each image
        path = obj.project_dir / obj.REGISTERED_CONFIG_NAME
        config = read_json_data(path)
        for edge in config["registration_graph_edges"]:
            assert edge.pop("target_pixel_cap_factor") == 3
        write_json_data(path, config)

    loaded = ElastixReg.from_path(obj.project_dir)
    loaded.add_modality("extra", images["ihc"], pixel_size=1.0, preprocessing=Preprocessing.basic())
    loaded.add_registration_path("extra", "he", "rigid")
    loaded.register(max_registration_pixels=max_registration_pixels)
    # in the session, and once the project is loaded and saved again
    reloaded = ElastixReg.from_path(obj.project_dir)
    reloaded.save(registered=True)
    for project in (loaded, reloaded, ElastixReg.from_path(obj.project_dir)):
        for name in ("af", "ihc", "extra"):
            _, transform, _ = project._prepare_transform(name)
            assert (tuple(transform.output_size), tuple(transform.output_spacing)) == ((256, 256), (1.0, 1.0)), name


def test_previews_of_previous_registration_are_deleted(tmp_path, images, monkeypatch):
    obj = _chain(tmp_path, images)
    obj.add_modality("extra", images["ihc"], pixel_size=1.0, preprocessing=Preprocessing.basic())
    obj.add_registration_path("extra", "he", "rigid")
    obj.register(**FAST)
    obj.preview(zoom=True, zoom_rois=[(50, 50, 80, 80)])
    names = {path.name.split("_")[1] for path in obj.zoom_dir.glob("*.png")}
    assert names == {"af", "ihc", "extra"}

    # `ihc` goes through `af`, whose registration changes; that of `ihc` then fails
    obj = ElastixReg.from_path(obj.project_dir)
    obj.update_registration_path("af", "he", ["rigid", "affine"])
    obj.save()
    obj = ElastixReg.from_path(obj.project_dir)
    register_edge = ElastixReg._register_edge

    def _fail(self, edge, **kwargs):
        if edge["modalities"]["source"] == "ihc":
            raise ValueError("broken")  # noqa: TRY003
        register_edge(self, edge, **kwargs)

    monkeypatch.setattr(ElastixReg, "_register_edge", _fail)
    with pytest.raises(RuntimeError, match="broken"):
        obj.register(**FAST)
    assert {path.name.split("_")[1] for path in obj.zoom_dir.glob("*.png")} == {"extra"}
    assert [path.name for path in obj.overlap_dir.glob("overlap_*_to_*.png")] == ["overlap_extra_to_he.png"]
    statuses = {row["source"]: row["status"] for row in collect_quality([obj.project_dir])}
    assert statuses == {"af": "pass", "ihc": "not registered", "extra": "pass"}
    write_quality_report([obj.project_dir], tmp_path / "report.html")
    page = (tmp_path / "report.html").read_text()
    assert "Overlay of chain: extra to he" in page
    assert "Overlay of chain: af to he" not in page


def test_failed_overwrite_discards_the_previous_result(tmp_path, images, monkeypatch):
    obj = _chain(tmp_path, images)
    obj.register(**FAST)

    def _fail(self, edge, **kwargs):
        raise ValueError("broken")  # noqa: TRY003

    monkeypatch.setattr(ElastixReg, "_register_edge", _fail)
    with pytest.raises(RuntimeError, match="broken"):
        obj.register(overwrite=True, **FAST)
    assert _registered(ElastixReg.from_path(obj.project_dir)) == {"af": False, "ihc": False}
    assert ElastixReg.read_quality(obj.project_dir) == []


def test_registration_is_kept_when_its_figures_fail(tmp_path, images, monkeypatch):
    obj = _chain(tmp_path, images)

    def _fail(*_args):
        raise OSError("No space left on device")  # noqa: TRY003

    monkeypatch.setattr(ElastixReg, "_generate_figures", _fail)
    obj.register(**FAST)
    assert ElastixReg.from_path(obj.project_dir).is_registered


def _ellipses(tmp_path: Path) -> ElastixReg:
    # the ellipses are too far apart for a rigid registration to find them
    obj = ElastixReg(name="ellipses", output_dir=tmp_path)
    for name, filename in (("source", "ellipse_moving.tiff"), ("target", "ellipse_target.tiff")):
        obj.add_modality(name, get_test_file(filename), preprocessing=Preprocessing.basic())
    obj.add_registration_path("source", "target", "rigid")
    return obj


def test_failed_registration_is_retried(tmp_path):
    obj = _ellipses(tmp_path)
    obj.register()
    assert obj.registration_nodes[0]["quality"]["status"] == "pass"
    config = read_json_data(obj.project_dir / obj.REGISTERED_CONFIG_NAME)
    assert config["registration_graph_edges"][0]["quality"]["status"] == "pass"


def test_failed_retry_keeps_first_registration(tmp_path, images, monkeypatch):
    obj = _chain(tmp_path, images)
    obj.remove_registration_path("ihc", "he", through="af")
    coregister = ElastixReg._coregister_images
    starts = []

    def _fail_retry(self, *args, auto_initialize, **kwargs):
        starts.append(auto_initialize)
        if auto_initialize:
            raise ValueError("broken")  # noqa: TRY003
        return coregister(self, *args, auto_initialize=auto_initialize, **kwargs)

    monkeypatch.setattr(ElastixReg, "_coregister_images", _fail_retry)
    # images that are really misaligned can also make elastix fail, which leaves no first registration to keep
    monkeypatch.setattr("image2image_reg.workflows.elastix.is_misaligned", lambda _quality: True)
    obj.register(**FAST)
    assert starts == [False, True]
    assert obj.is_registered
    assert _map(obj, "af") == pytest.approx((100, 106), abs=1.5)


def test_elastix_error_is_retried(tmp_path, images, monkeypatch):
    obj = _chain(tmp_path, images)
    obj.remove_registration_path("ihc", "he", through="af")
    coregister = ElastixReg._coregister_images

    def _fail_first(self, *args, auto_initialize, **kwargs):
        if not auto_initialize:
            raise RuntimeError("elastix")
        return coregister(self, *args, auto_initialize=auto_initialize, **kwargs)

    monkeypatch.setattr(ElastixReg, "_coregister_images", _fail_first)
    with pytest.raises(RuntimeError, match="Registration of af failed: elastix"):
        obj.register(retry=False, **FAST)
    obj.register(**FAST)
    assert obj.is_registered
    assert _map(obj, "af") == pytest.approx((100, 106), abs=1.5)


def test_is_better_quality():
    passed, warned = {"status": "pass", "nmi": 1.1}, {"status": "warn", "nmi": 1.3}
    assert is_better_quality(passed, warned)
    assert not is_better_quality(warned, passed)
    assert is_better_quality({"status": "warn", "nmi": 1.4}, warned)
    assert not is_better_quality({"status": "warn", "nmi": None}, warned)
    assert not is_better_quality(None, warned)
    assert is_better_quality(warned, None)


def test_is_misaligned():
    assert is_misaligned({"status": "fail", "nmi_peak": 0.5})
    # tissue registered upside down still overlaps, which is only a warning
    assert is_misaligned({"status": "warn", "nmi_peak": 0.01})
    assert not is_misaligned({"status": "warn", "nmi_peak": 0.5})
    assert not is_misaligned({"status": "warn", "nmi_peak": None})
    assert not is_misaligned(None)
