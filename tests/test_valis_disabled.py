"""Valis support is disabled unless explicitly enabled."""

from __future__ import annotations

import pytest

from image2image_reg.workflows.valis import VALIS_ENV_VAR, ValisReg, is_valis_enabled


def test_valis_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(VALIS_ENV_VAR, raising=False)
    assert not is_valis_enabled()


def test_valis_enabled_with_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(VALIS_ENV_VAR, "1")
    assert is_valis_enabled()


def test_valis_reg_raises_when_disabled(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.delenv(VALIS_ENV_VAR, raising=False)
    with pytest.raises(RuntimeError, match=VALIS_ENV_VAR):
        ValisReg(name="test", output_dir=tmp_path)


def test_valis_reg_can_be_created_when_enabled(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv(VALIS_ENV_VAR, "1")
    obj = ValisReg(name="test", output_dir=tmp_path)
    assert obj.project_dir.exists()


def test_valis_commands_hidden_when_disabled() -> None:
    from image2image_reg.cli import cli

    if is_valis_enabled():
        pytest.skip(f"{VALIS_ENV_VAR} is set in this environment")
    assert "valis" not in cli.commands
    assert "simple-valis" not in cli.commands
    assert "elastix" in cli.commands
