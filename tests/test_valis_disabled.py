"""Valis support is available only when `image2image-valis` is installed."""

from __future__ import annotations

import pytest

from image2image_reg.workflows import valis


def test_valis_enabled_follows_installation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(valis, "HAS_VALIS", False)
    assert not valis.is_valis_enabled()
    monkeypatch.setattr(valis, "HAS_VALIS", True)
    assert valis.is_valis_enabled()


def test_valis_reg_raises_without_image2image_valis(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(valis, "HAS_VALIS", False)
    with pytest.raises(ImportError, match="image2image-valis"):
        valis.ValisReg(name="test", output_dir=tmp_path)


def test_valis_reg_can_be_created_when_installed(tmp_path) -> None:
    pytest.importorskip("image2image_valis")
    obj = valis.ValisReg(name="test", output_dir=tmp_path, non_rigid_method="raft")
    assert obj.project_dir.exists()
    obj.save()
    assert valis.ValisReg.from_path(obj.project_dir).non_rigid_method == "raft"


def test_valis_commands_registered_when_installed() -> None:
    pytest.importorskip("image2image_valis")
    from image2image_reg.cli import cli

    assert "valis" in cli.commands
    assert "simple-valis" in cli.commands
    assert "elastix" in cli.commands
