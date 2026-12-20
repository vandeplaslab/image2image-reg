"""Tests for the methods-section describers."""

from __future__ import annotations

import pytest

pytest.importorskip("imspy_core.provenance")

from imspy_core.provenance import EnvironmentSnapshot, Step, new_step_id  # noqa: E402
from imspy_core.provenance.methods import MethodContext, resolve_command  # noqa: E402

from image2image_reg.provenance_methods import METHODS  # noqa: E402

ENV = EnvironmentSnapshot(
    python="3.12.0",
    implementation="CPython",
    platform="macOS-15",
    machine="arm64",
    cpu_count=8,
    frozen=False,
    packages={"image2image-reg": "2026.11.1", "itk-elastix": "0.19.2"},
)
PROJECT = "<external>/sample.wsireg"


def _describe(target: list[str]) -> str | None:
    step = Step(
        step_id=new_step_id(),
        kind="cli",
        target=target,
        started="2026-11-20T09:00:00",
        finished="2026-11-20T09:01:00",
        status="finished",
        replayable=True,
        env_id=ENV.env_id,
        application="ionglow 2026.11.1",
    )
    return METHODS["i2reg elastix"](MethodContext(step, ENV))


@pytest.mark.parametrize("key", list(METHODS))
def test_cli_keys_resolve(key: str) -> None:
    command = resolve_command(key.split())
    assert command is not None
    assert command.name == key.split()[-1]


def test_add_path() -> None:
    text = _describe(
        ["i2reg", "elastix", "add-path", "--project_dir", PROJECT, "--source", "IMS", "--target", "HE",
         "--through", "DAPI", "--registration", "rigid", "--registration", "nl", "--source_preprocessing", "basic"]
    )  # fmt: skip
    assert text.startswith("The 'IMS' image was registered to the 'HE' image through the intermediate image 'DAPI'")
    assert "with the elastix parameter maps 'rigid'" in text
    assert "applied in sequence" in text
    assert "'rigid' (rigid (Euler) transform, Mattes mutual information metric, 10 resolution levels" in text
    assert "'nl' (B-spline transform" in text
    assert "the 'basic' pre-processing preset for 'IMS'" in text
    assert text.endswith("using image2image-reg 2026.11.1 (itk-elastix 0.19.2).")


def test_add_path_requires_registration() -> None:
    target = ["i2reg", "elastix", "add-path", "--project_dir", PROJECT, "--source", "IMS", "--target", "HE"]
    assert _describe(target) is None


@pytest.mark.parametrize("command", ["register", "run"])
def test_register(command: str) -> None:
    text = _describe(
        ["i2reg", "elastix", command, "--project_dir", PROJECT, "--no_write", "--histogram_match",
         "--max_registration_pixels", "100M"]
    )  # fmt: skip
    assert text.startswith("Images of the registration project 'sample.wsireg' were co-registered with elastix")
    assert "image histograms were matched before registration" in text
    assert "limited to 100M pixels" in text
    assert "pixel size of at most" not in text
    assert "<external>" not in text


def test_register_pixel_size() -> None:
    text = _describe(["i2reg", "elastix", "register", "--project_dir", PROJECT, "--registration_pixel_size", "2"])
    assert "each registration input was read at a pixel size of at most 2 um" in text


def test_other_subcommands_fall_back() -> None:
    assert _describe(["i2reg", "elastix", "preprocess", "--project_dir", PROJECT]) is None
