"""Tests of registering images in one step, of reporting on many projects and of reusing a project as a template."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import tifffile
from click.testing import CliRunner
from image2image_io.writers import write_ome_tiff_from_array
from koyo.json import read_json_data, write_json_data

from image2image_reg.cli import cli
from image2image_reg.cli._common import has_light_background
from image2image_reg.enums import ImageType
from image2image_reg.models import Preprocessing
from image2image_reg.workflows.elastix import ElastixReg
from image2image_reg.workflows.report import collect_quality, write_quality_report
from image2image_reg.workflows.template import create_from_template


def _invoke(*args: object) -> int:
    result = CliRunner().invoke(cli, ["elastix", *(str(arg) for arg in args)])
    print(result.output)
    return result.exit_code


def _tissue(shift: int = 0) -> np.ndarray:
    image = np.zeros((300, 300), dtype=np.uint8)
    image[60 + shift : 160 + shift, 80:200] = 200
    image[90 + shift : 120 + shift, 100:130] = 80
    return image


def _write(path: Path, image: np.ndarray, channel_names: list[str] | None = None, pixel_size: float = 2.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = image if image.ndim == 3 else image[None]
    write_ome_tiff_from_array(path, None, array, pixel_size, channel_names=channel_names)
    return path


@pytest.fixture
def slides(tmp_path: Path) -> tuple[Path, Path]:
    """Brightfield reference and a fluorescence image of the same tissue, shifted by a few pixels."""
    reference = tmp_path / "slide.1_he.ome.tiff"
    _write(reference, np.stack([255 - _tissue()] * 3, axis=-1))
    return reference, _write(tmp_path / "slide.1_af.ome.tiff", _tissue(6), ["AF"])


# --- quick


def test_quick_registers_exports_and_reports(tmp_path, slides):
    reference, moving = slides
    args = ("quick", moving, "--reference", reference, "-o", tmp_path, "-R", "rigid")
    assert _invoke(*args) == 0
    # named after the reference, also when its name contains dots
    project = tmp_path / "slide.1_he.elastix"
    obj = ElastixReg.from_path(project)
    assert obj.is_registered
    assert obj.modalities["slide.1_he"].preprocessing.image_type == ImageType.LIGHT
    assert obj.modalities["slide.1_af"].preprocessing.image_type == ImageType.DARK

    # only the moving image is exported, on the grid of the reference
    (exported,) = obj.image_dir.glob("*.tiff")
    assert exported.name.startswith("slide.1_af")
    assert np.abs(tifffile.imread(exported).squeeze().astype(float) - _tissue()).mean() < 5
    page = (project / "registration-quality.html").read_text()
    assert "slide.1_af to slide.1_he" in page
    assert "Overlay of slide.1_he" in page

    before = (project / ElastixReg.REGISTERED_CONFIG_NAME).read_bytes()
    assert _invoke(*args) == 1
    assert (project / ElastixReg.REGISTERED_CONFIG_NAME).read_bytes() == before
    assert _invoke(*args, "--no_write", "--overwrite") == 0


def test_quick_leaves_no_project_when_the_inputs_are_wrong(tmp_path, slides):
    reference, moving = slides
    same_name = _write(tmp_path / "other" / moving.name, _tissue(3))
    assert _invoke("quick", moving, same_name, "-r", reference, "-o", tmp_path) == 1
    unsupported = tmp_path / "notes.docx"
    unsupported.write_text("not an image")
    assert _invoke("quick", unsupported, "-r", reference, "-o", tmp_path) != 0
    assert not list(tmp_path.glob("*.elastix"))


def test_light_background_is_detected(tmp_path, slides):
    reference, moving = slides
    assert has_light_background(reference)
    assert not has_light_background(moving)
    # RGB alone does not make it brightfield
    assert not has_light_background(_write(tmp_path / "rgb.ome.tiff", np.stack([_tissue()] * 3, axis=-1)))


# --- report


def _project(tmp_path: Path, name: str, qualities: dict[str, dict | None]) -> Path:
    """Project with one path per source, registered with the given quality; "missing" was not registered."""
    obj = ElastixReg(name=name, output_dir=tmp_path)
    obj.add_modality("target", _write(tmp_path / "target.ome.tiff", _tissue()))
    for source in qualities:
        obj.add_modality(source, _write(tmp_path / f"{source}.ome.tiff", _tissue(3)))
        obj.add_registration_path(source, "target", "rigid")
    obj.save()
    config = obj._get_config(registered=True)
    for edge in config["registration_graph_edges"]:
        source = edge["modalities"]["source"]
        edge["registered"] = source != "missing"
        edge["quality"] = qualities[source]
    write_json_data(obj.project_dir / obj.REGISTERED_CONFIG_NAME, config)
    return obj.project_dir


def _quality(status: str, iou: float, reasons: list[str] | None = None) -> dict:
    return {
        "status": status,
        "reasons": reasons or [],
        "tissue_iou_start": 0.5,
        "tissue_iou": iou,
        "nmi_start": 1.1,
        "nmi": 1.2,
        "nmi_peak": 0.3,
        "scale": 1.0,
        "anisotropy": 1.0,
        "folded_fraction": 0.0,
        "jacobian_std": 0.0,
    }


def test_report_lists_the_worst_registrations_first(tmp_path):
    first = _project(tmp_path, "first", {"good": _quality("pass", 0.9), "missing": None, "old": None})
    second = _project(
        tmp_path, "second", {"bad": _quality("fail", 0.4, ["low <overlap>"]), "worse": _quality("fail", 0.2)}
    )
    (tmp_path / "empty.elastix").mkdir()
    overlay = first / "Overlap" / "overlap_good_to_target.png"
    overlay.parent.mkdir(exist_ok=True)
    import cv2

    cv2.imwrite(str(overlay), np.dstack([_tissue()] * 3))

    output = tmp_path / "out" / "report.html"
    assert _invoke("report", "-p", tmp_path / "*.elastix", "-o", output) == 1  # one project cannot be read
    with open(output.with_suffix(".csv"), newline="") as file:
        rows = list(csv.DictReader(file))
    assert [(row["source"], row["status"]) for row in rows] == [
        ("", "error"),
        ("worse", "fail"),
        ("bad", "fail"),
        ("missing", "not registered"),
        ("old", "not measured"),
        ("good", "pass"),
    ]
    assert rows[1]["tissue_iou"] == "0.2"
    assert rows[1]["project"] == str(second.resolve())
    page = output.read_text()
    assert "low &lt;overlap&gt;" in page
    assert page.count("<img") == 1
    assert [page.index(f"{name} to target") for name in ("worse", "bad", "missing", "old", "good")] == sorted(
        page.index(f"{name} to target") for name in ("worse", "bad", "missing", "old", "good")
    )
    assert _invoke("report", "-p", first, "-p", second, "-o", output) == 0
    assert _invoke("report", "-p", first, "-o", tmp_path / "report.csv") == 1
    assert not (tmp_path / "report.csv").exists()


def test_report_uses_the_direct_target_of_a_chain(tmp_path):
    obj = ElastixReg(name="chain", output_dir=tmp_path)
    for name in ("a", "b", "c"):
        obj.add_modality(name, _write(tmp_path / f"{name}.ome.tiff", _tissue()))
    obj.add_registration_path("b", "c", "rigid")
    obj.add_registration_path("a", "c", "rigid", through="b")
    obj.save()
    rows = write_quality_report([obj.project_dir], tmp_path / "report.html")
    assert {(row["source"], row["target"], row["status"]) for row in rows} == {
        ("b", "c", "not registered"),
        ("a", "b", "not registered"),
    }
    assert collect_quality([obj.project_dir]) == rows


def test_report_lists_changed_registrations_as_not_registered(tmp_path):
    project = _project(tmp_path, "changed", {"af": _quality("pass", 0.9), "ihc": _quality("pass", 0.8)})
    # the images are not needed
    for path in tmp_path.glob("*.tiff"):
        path.unlink()
    assert [row["status"] for row in collect_quality([project])] == ["pass", "pass"]

    config = read_json_data(project / ElastixReg.CONFIG_NAME)
    path = next(path for path in config["registration_paths"].values() if path["source"] == "af")
    path["reg_params"] = ["affine"]
    write_json_data(project / ElastixReg.CONFIG_NAME, config)
    rows = collect_quality([project])
    assert [(row["source"], row["status"]) for row in rows] == [("af", "not registered"), ("ihc", "pass")]
    assert "changed" in rows[0]["reasons"][0]
    assert rows[0]["quality"] is None

    # a project that cannot be loaded keeps its measures, with a note
    config["modalities"]["ihc"]["mask"] = str(tmp_path / "missing.tiff")
    write_json_data(project / ElastixReg.CONFIG_NAME, config)
    rows = collect_quality([project])
    assert [row["status"] for row in rows] == ["pass", "pass"]
    assert all("Could not check" in row["reasons"][0] for row in rows)


# --- template


@pytest.fixture
def template(tmp_path: Path) -> ElastixReg:
    """Tuned project of three images, with settings that fit only its own images."""
    folder = tmp_path / "tuned"
    channels = np.stack([_tissue(), _tissue(2)])
    he = _write(folder / "tuned_he.ome.tiff", _tissue())
    af = _write(folder / "tuned_af.ome.tiff", channels, ["DAPI", "EGFP"])
    ihc = _write(folder / "ihc.ome.tiff", _tissue(8))
    obj = ElastixReg(name="tuned", output_dir=tmp_path)
    obj.auto_add_modality("he", he, Preprocessing.brightfield(clip_percentile=99.0))
    obj.auto_add_modality(
        "af",
        af,
        Preprocessing.fluorescence(flip="h", rotate_counter_clockwise=90, translate_x=50),
        mask_bbox=(1, 1, 9, 9),
    )
    obj.modalities["af"].preprocessing.channel_indices = [1]
    obj.auto_add_modality("ihc", ihc, Preprocessing.basic(rotate_counter_clockwise=12.5), export={"as_uint8": True})
    obj.add_registration_path("af", "he", ["rigid", "affine"], landmarks=([[1, 1], [9, 9], [1, 9]],) * 2)
    obj.add_registration_path(
        "ihc", "he", "rigid", through="af", preprocessing={"source": Preprocessing.dapi(translate_y=4), "target": None}
    )
    obj.add_merge_modalities("merged", ["he", "af"])
    obj.save()
    return obj


def _sample(folder: Path, channel_names: list[str]) -> Path:
    _write(folder / f"{folder.name}_he.ome.tiff", _tissue(), pixel_size=0.5)
    _write(folder / f"{folder.name}_af.ome.tiff", np.stack([_tissue()] * len(channel_names)), channel_names)
    _write(folder / "ihc.ome.tiff", _tissue(8))
    return folder


def test_template_is_applied_to_samples(tmp_path, template):
    # the images of the template are not needed
    for path in (tmp_path / "tuned").iterdir():
        path.unlink()
    samples = [_sample(tmp_path / "samples" / name, ["EGFP", "DAPI"]) for name in ("s.1", "s.2")]
    (tmp_path / "projects").mkdir()
    args = ("from-template", "-t", template.project_dir, "-o", tmp_path / "projects")
    args = (*args, "-f", "he=*_he.ome.tiff", "-f", "af=*_af.ome.tiff", *samples)
    assert _invoke(*args) == 0
    assert sorted(path.name for path in (tmp_path / "projects").iterdir()) == ["s.1.elastix", "s.2.elastix"]

    obj = ElastixReg.from_path(tmp_path / "projects" / "s.2.elastix")
    assert Path(obj.modalities["he"].path) == (samples[1] / "s.2_he.ome.tiff").resolve()
    assert obj.modalities["he"].pixel_size == 0.5
    assert obj.modalities["he"].preprocessing.clip_percentile == 99.0
    assert obj.modalities["ihc"].export.as_uint8
    af = obj.modalities["af"].preprocessing
    # the same channel, which is at another position in this image
    assert (af.channel_indices, af.channel_names) == ([0], ["EGFP", "DAPI"])
    # kept: how the slides are mounted; left out: what was aligned or drawn by hand
    assert (af.flip.value, af.rotate_counter_clockwise) == ("h", 90)
    assert af.translate_x == 0
    assert af.mask_bbox is None
    assert obj.modalities["ihc"].preprocessing.rotate_counter_clockwise == 0

    assert obj.registration_paths == template.registration_paths
    assert [node["params"] for node in obj.registration_nodes] == [["rigid", "affine"], ["rigid"]]
    assert all(node.get("landmarks") is None for node in obj.registration_nodes)
    override = obj.registration_nodes[1]["source_preprocessing"]
    assert override.equalize_histogram
    assert override.translate_y == 0
    assert obj.merge_modalities == {"merged": ["he", "af"]}
    # the template itself is not changed
    assert (
        ElastixReg.from_path(template.project_dir, on_error="ignore").modalities["af"].preprocessing.translate_x == 50
    )

    # existing projects are kept
    assert _invoke(*args) == 1
    assert _invoke(*args, "-O") == 0


def test_template_pixel_size_of_one(tmp_path, template):
    sample = _sample(tmp_path / "samples" / "one", ["DAPI", "EGFP"])
    # an existing file is not replaced
    (sample / "one_he.ome.tiff").unlink()
    _write(sample / "one_he.ome.tiff", _tissue(), pixel_size=1.0)
    args = ("from-template", "-t", template.project_dir, "-o", tmp_path, "-f", "he=*_he.ome.tiff")
    args = (*args, "-f", "af=*_af.ome.tiff", sample, "-O")
    # cannot be told from an image without a pixel size
    assert _invoke(*args) == 0
    assert ElastixReg.from_path(tmp_path / "one.elastix").modalities["he"].pixel_size == 2.0
    assert _invoke(*args, "-s", "he=1") == 0
    obj = ElastixReg.from_path(tmp_path / "one.elastix")
    assert [obj.modalities[name].pixel_size for name in ("he", "af", "ihc")] == [1.0, 2.0, 2.0]
    for value in ("he", "he=x", "he=0", "=1"):
        assert _invoke(*args, "-s", value) == 2
    assert _invoke(*args, "-s", "pas=1") == 1


def test_template_reports_samples_it_does_not_fit(tmp_path, template):
    good = _sample(tmp_path / "samples" / "good", ["DAPI", "EGFP"])
    ambiguous = _sample(tmp_path / "samples" / "ambiguous", ["DAPI", "EGFP"])
    _write(ambiguous / "second_he.ome.tiff", _tissue())
    other_channels = _sample(tmp_path / "samples" / "channels", ["A", "B", "C"])
    patterns = {"he": "*_he.ome.tiff", "af": "*_af.ome.tiff"}
    with pytest.raises(ValueError, match="2 files"):
        create_from_template(template, ambiguous, tmp_path, patterns)
    with pytest.raises(ValueError, match="no file"):
        create_from_template(template, good, tmp_path)
    with pytest.raises(ValueError, match="no channel 'EGFP'"):
        create_from_template(template, other_channels, tmp_path, patterns)
    with pytest.raises(ValueError, match="no image named"):
        create_from_template(template, good, tmp_path, {"pas": "*.tiff"})

    # the other samples are still set up, and nothing is left of those that failed
    options = [arg for name, pattern in patterns.items() for arg in ("-f", f"{name}={pattern}")]
    args = ["from-template", "-t", template.project_dir, "-o", tmp_path, *options]
    assert _invoke(*args, ambiguous, good, other_channels) == 1
    assert sorted(path.name for path in tmp_path.glob("*.elastix")) == ["good.elastix", "tuned.elastix"]
    assert read_json_data(tmp_path / "good.elastix" / ElastixReg.CONFIG_NAME)["name"] == "good"
    assert _invoke("from-template", "-t", template.project_dir, "-o", tmp_path, "-f", "he", good) == 2
