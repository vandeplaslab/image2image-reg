"""Tests for shared CLI helpers in `image2image_reg.cli._common`."""

from __future__ import annotations

import json
import sys
from functools import partial
from pathlib import Path

import pytest
from click.testing import CliRunner

from image2image_reg.cli._common import normalize_write_attached, open_in_viewer, run_per_project
from image2image_reg.cli.elastix import elastix


def _record_worker(
    path: str,
    out_dir: str,
    first: int,
    second: str,
    third: bool = False,
    n_parallel: int = 1,
) -> str:
    """Write received arguments to `<out_dir>/<path>.json`; fail for paths starting with 'bad'."""
    if path.startswith("bad"):
        raise RuntimeError(f"boom {path}")
    data = {"first": first, "second": second, "third": third, "n_parallel": n_parallel}
    (Path(out_dir) / f"{path}.json").write_text(json.dumps(data))
    return path


def _false_worker(path: str, n_parallel: int = 1) -> bool:
    """Signal failure by returning False instead of raising."""
    return path != "bad"


def _read(out_dir: Path, path: str) -> dict:
    return json.loads((out_dir / f"{path}.json").read_text())


@pytest.mark.parametrize(
    ("n_parallel", "parallel_mode", "expected_inner"),
    [(3, "inner", 3), (1, "outer", 1), (2, "outer", 1)],
    ids=["serial-inner", "serial-single-worker", "outer-parallel"],
)
def test_run_per_project_passes_keyword_arguments(
    tmp_path: Path,
    n_parallel: int,
    parallel_mode: str,
    expected_inner: int,
) -> None:
    """Bound keyword arguments reach every worker unshifted; outer-parallel workers get n_parallel=1."""
    worker = partial(_record_worker, out_dir=str(tmp_path), first=7, second="two", third=True)
    failed = run_per_project(worker, ["a", "b", "c"], n_parallel, parallel_mode, "test")
    assert failed == []
    for path in ["a", "b", "c"]:
        assert _read(tmp_path, path) == {"first": 7, "second": "two", "third": True, "n_parallel": expected_inner}


@pytest.mark.parametrize(("n_parallel", "parallel_mode"), [(1, "outer"), (2, "outer")], ids=["serial", "outer"])
def test_run_per_project_collects_errors(tmp_path: Path, n_parallel: int, parallel_mode: str) -> None:
    """A raising project is collected and does not stop the remaining projects."""
    worker = partial(_record_worker, out_dir=str(tmp_path), first=1, second="x")
    failed = run_per_project(worker, ["bad1", "good1", "bad2", "good2"], n_parallel, parallel_mode, "test")
    assert sorted(failed) == ["bad1", "bad2"]
    assert (tmp_path / "good1.json").exists()
    assert (tmp_path / "good2.json").exists()


def test_run_per_project_false_return_is_failure() -> None:
    """A worker returning False counts as failed."""
    assert run_per_project(_false_worker, ["good", "bad"], 1, "outer", "test") == ["bad"]


def test_run_per_project_reraises_in_dev_mode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """With DEV_MODE=1 the first error is re-raised, like the old serial register branch."""
    monkeypatch.setenv("DEV_MODE", "1")
    worker = partial(_record_worker, out_dir=str(tmp_path), first=1, second="x")
    with pytest.raises(RuntimeError, match="boom bad"):
        run_per_project(worker, ["bad", "good"], 1, "outer", "test")


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ((True, None, None, None), (True, True, True, True)),
        ((False, None, None, None), (False, None, None, None)),
        ((True, False, None, None), (False, False, None, None)),
        ((True, None, True, None), (False, None, True, None)),
        ((False, None, None, True), (False, None, None, True)),
    ],
)
def test_normalize_write_attached(args: tuple, expected: tuple) -> None:
    """Per-kind flags override `write_attached`; `write_attached` alone enables all kinds."""
    assert normalize_write_attached(*args) == expected


def test_open_in_viewer_without_image2image(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A missing image2image install only warns."""
    monkeypatch.setitem(sys.modules, "image2image.main", None)
    open_in_viewer(tmp_path)


def test_cli_attach_points_help_mentions_points() -> None:
    """`attach-points -f` no longer claims to take GeoJSON files."""
    result = CliRunner().invoke(elastix.commands["attach-points"], ["--help"])
    assert result.exit_code == 0
    assert "Path to points file" in result.output
    assert "GeoJSON" not in result.output
