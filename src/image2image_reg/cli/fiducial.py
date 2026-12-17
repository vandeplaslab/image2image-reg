"""Command-line entry points for fiducial registration."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

import click

if TYPE_CHECKING:
    from image2image_reg.fiducial import Detector, LinearModel, Matcher, NonlinearModel, Preprocessing, Selection

_T = TypeVar("_T")

_IMAGE_PATH = click.Path(exists=True, path_type=Path)
_PREPROCESS = click.Choice(["intensity", "invert", "hematoxylin"])


@click.group()
def fiducial() -> None:
    """Register whole-slide images using natural landmarks."""


@fiducial.command("register")
@click.argument("moving", nargs=-1, required=True, type=_IMAGE_PATH)
@click.option("--reference", required=True, type=_IMAGE_PATH, help="Reference image defining the output grid.")
@click.option("--output_dir", "-o", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--detector", type=click.Choice(["sift", "orb"]), default="sift", show_default=True)
@click.option("--matcher", type=click.Choice(["ratio", "mutual"]), default="ratio", show_default=True)
@click.option("--selection", type=click.Choice(["neighborhood", "ransac"]), default="neighborhood", show_default=True)
@click.option("--model", type=click.Choice(["similarity", "affine"]), default="affine", show_default=True)
@click.option("--nonlinear", is_flag=True, help="Attempt a landmark-based B-spline in addition to the linear fit.")
@click.option("--nonlinear_model", type=click.Choice(["bspline", "tps"]), help="Enable the selected nonlinear fit.")
@click.option("--reference_channel", help="Channel name or zero-based index. RGB uses grayscale by default.")
@click.option(
    "--moving_channel", multiple=True, help="Channel for all moving images or one per image. Use 'auto' to omit."
)
@click.option("--reference_preprocessing", type=_PREPROCESS, default="intensity", show_default=True)
@click.option(
    "--moving_preprocessing", multiple=True, type=_PREPROCESS, help="One value for all moving images or one per image."
)
@click.option("--reference_spacing", type=(float, float), help="Override reference X and Y pixel sizes in micrometers.")
@click.option(
    "--moving_spacing", multiple=True, type=(float, float), help="Override XY pixel sizes for all or each moving image."
)
@click.option(
    "--max_side", type=click.IntRange(min=64), default=2048, show_default=True, help="Maximum preview side in pixels."
)
@click.option("--max_features", type=click.IntRange(min=3), default=5000, show_default=True)
@click.option(
    "--refine_tiles",
    type=click.IntRange(min=1),
    default=6,
    show_default=True,
    help="Maximum refinement windows per axis.",
)
@click.option("--ratio", type=click.FloatRange(0, 1, min_open=True, max_open=True), default=0.8, show_default=True)
@click.option(
    "--ransac_threshold",
    type=click.FloatRange(min=0, min_open=True),
    default=4.0,
    show_default=True,
    help="Inlier distance in moving preview pixels.",
)
@click.option("--min_inliers", type=click.IntRange(min=3), default=10, show_default=True)
@click.option("--export", is_flag=True, help="Also export registered images as tiled OME-TIFF files.")
@click.option("--tile_size", type=click.IntRange(min=16), default=512, show_default=True)
@click.option("--overwrite", is_flag=True, help="Replace existing output files.")
def register(
    moving: tuple[Path, ...],
    reference: Path,
    output_dir: Path,
    detector: Detector,
    matcher: Matcher,
    selection: Selection,
    model: LinearModel,
    nonlinear: bool,
    nonlinear_model: NonlinearModel | None,
    reference_channel: str | None,
    moving_channel: tuple[str, ...],
    reference_preprocessing: Preprocessing,
    moving_preprocessing: tuple[Preprocessing, ...],
    reference_spacing: tuple[float, float] | None,
    moving_spacing: tuple[tuple[float, float], ...],
    max_side: int,
    max_features: int,
    refine_tiles: int,
    ratio: float,
    ransac_threshold: float,
    min_inliers: int,
    export: bool,
    tile_size: int,
    overwrite: bool,
) -> None:
    """Fit one transform per MOVING image, using a common reference."""
    from image2image_reg.workflows.fiducial import FiducialImage, register_fiducial

    def channel(value: str | None) -> str | int | None:
        if value is None or value == "auto":
            return None
        return int(value) if value.isdecimal() else value

    def options(values: tuple[_T, ...], default: _T, option: str) -> tuple[_T, ...]:
        if len(values) <= 1:
            return (values or (default,)) * len(moving)
        if len(values) != len(moving):
            msg = "Specify one value or one per moving image."
            raise click.BadParameter(msg, param_hint=option)
        return values

    try:
        ref = FiducialImage(reference, channel(reference_channel), reference_preprocessing, reference_spacing)
        images = [
            FiducialImage(path, channel(ch), preprocessing, spacing)
            for path, ch, preprocessing, spacing in zip(
                moving,
                options(moving_channel, None, "--moving_channel"),
                options(moving_preprocessing, "intensity", "--moving_preprocessing"),
                options(moving_spacing, None, "--moving_spacing"),
                strict=True,
            )
        ]
        results = register_fiducial(
            ref,
            images,
            output_dir,
            detector=detector,
            matcher=matcher,
            selection=selection,
            model=model,
            nonlinear=nonlinear,
            nonlinear_model=nonlinear_model,
            max_side=max_side,
            max_features=max_features,
            refine_tiles=refine_tiles,
            ratio=ratio,
            ransac_threshold=ransac_threshold,
            min_inliers=min_inliers,
            export=export,
            tile_size=tile_size,
            overwrite=overwrite,
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    for result in results:
        if result.transform:
            click.echo(f"{result.moving.name}: {result.transform}")
        if result.nonlinear_skip_reason:
            click.echo(f"{result.moving.name}: {result.nonlinear_skip_reason}", err=True)
        if result.error:
            click.echo(f"{result.moving.name}: {result.error}", err=True)
    failures = sum(result.error is not None for result in results)
    if failures:
        msg = f"{failures} of {len(results)} images failed. See {output_dir / 'fiducial-report.json'}."
        raise click.ClickException(msg)


@fiducial.command("apply")
@click.argument("moving", type=_IMAGE_PATH)
@click.option(
    "--transform", "transform_path", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option("--output", "-o", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--tile_size", type=click.IntRange(min=16), default=512, show_default=True)
@click.option("--overwrite", is_flag=True, help="Replace an existing output file.")
def apply(moving: Path, transform_path: Path, output: Path, tile_size: int, overwrite: bool) -> None:
    """Apply a saved fiducial transform and write a tiled OME-TIFF."""
    from image2image_reg.workflows.fiducial import FiducialTransform

    try:
        transform = FiducialTransform.load(transform_path)
        click.echo(transform.export(moving, output, tile_size=tile_size, overwrite=overwrite))
    except (OSError, RuntimeError, ValueError) as error:
        raise click.ClickException(str(error)) from error
