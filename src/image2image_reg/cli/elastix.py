"""I2Reg command line interface."""

from __future__ import annotations

import re
import typing as ty
from functools import partial
from pathlib import Path

import click
from click_groups import GroupedGroup
from koyo.click import Parameter, exit_with_error, info_msg, print_parameters, warning_msg
from koyo.timer import MeasureTimer
from koyo.typing import PathLike
from loguru import logger

from image2image_reg.cli._common import (
    ALLOW_EXTRA_ARGS,
    add_pixel_size_,
    arg_split_bbox,
    as_uint8_,
    attach_image_,
    attach_points_,
    attach_shapes_,
    attach_to_,
    auto_,
    cache_,
    cli_parse_paths_in_order,
    clip_,
    files_,
    fmt_,
    get_preprocessing,
    has_i2i,
    has_light_background,
    image_,
    merge_,
    merge_modality_,
    modality_multi_,
    modality_single_,
    n_parallel_,
    native_resolution_,
    normalize_write_attached,
    open_in_viewer,
    original_size_,
    output_dir_,
    output_dir_current_,
    overwrite_,
    parallel_mode_,
    pixel_size_opt_,
    preprocessing_,
    project_path_multi_,
    project_path_single_,
    recursive_,
    remove_merged_,
    rename_,
    run_per_project,
    suffix_,
    viewer_,
    write_,
    write_attached_,
    write_attached_images_,
    write_attached_points_,
    write_attached_shapes_,
    write_merged_,
    write_not_registered_,
    write_registered_,
)
from image2image_reg.constants import (
    DEFAULT_MAX_REGISTRATION_PIXELS,
    DEFAULT_MINIMUM_PYRAMID_SIZE,
    DEFAULT_REGISTRATION_PIXEL_SIZE,
)
from image2image_reg.elastix.registration_map import AVAILABLE_REGISTRATIONS
from image2image_reg.enums import PreprocessingOptionsWithNone, WriterMode

if ty.TYPE_CHECKING:
    from image2image_reg.workflows import ElastixReg, ValisReg

final_ = click.option(
    "--final/--no_final",
    help="Export final transformations (include all pre-processing and post-processing transformations).",
    is_flag=True,
    default=False,
    show_default=True,
)


def parse_max_registration_pixels(ctx: click.Context, param: click.Parameter, value: str | int | None) -> int:
    """Parse a registration pixel cap from an integer or K/M/B suffix."""
    if value is None:
        return DEFAULT_MAX_REGISTRATION_PIXELS
    if isinstance(value, int):
        if value < 0:
            raise click.BadParameter("Value must be greater than or equal to 0.", ctx=ctx, param=param)  # noqa: TRY003
        return value

    value = value.strip()
    if value.lower() in {"none", "off", "uncapped"}:
        return 0

    match = re.fullmatch(r"(?i)(\d+(?:\.\d+)?)\s*([kmb])?(?:\s*(?:p|px|pixels?))?", value)
    if match is None:
        raise click.BadParameter(  # noqa: TRY003
            "Use a non-negative integer, or a K/M/B suffix like 100M or 1B.",
            ctx=ctx,
            param=param,
        )

    number = float(match.group(1))
    suffix = (match.group(2) or "").lower()
    multiplier = {"": 1, "k": 1_000, "m": 1_000_000, "b": 1_000_000_000}[suffix]
    pixels = int(number * multiplier)
    if pixels < 0:
        raise click.BadParameter("Value must be greater than or equal to 0.", ctx=ctx, param=param)  # noqa: TRY003
    return pixels


def _load_project(path: PathLike, valis: bool = False) -> ElastixReg | ValisReg:
    """Load an elastix (or valis) project."""
    from image2image_reg.workflows import ElastixReg, ValisReg

    return (ValisReg if valis else ElastixReg).from_path(path)


zoom_ = click.option(
    "--zoom/--no_zoom",
    help="Also export full-resolution, zoomed-in crops of each registration path to 'Overlap/zoom'.",
    is_flag=True,
    default=False,
    show_default=True,
)


# noinspection PyUnusedLocal
def arg_split_patterns(ctx: click.Context, param: click.Parameter, value: ty.Sequence[str]) -> dict[str, str]:
    """Parse repeated 'name=pattern' values."""
    patterns = {}
    for item in value:
        name, _, pattern = item.partition("=")
        if not name or not pattern:
            raise click.BadParameter(f"'{item}' must be '<name>=<pattern>'.", ctx=ctx, param=param)
        patterns[name] = pattern
    return patterns


def arg_split_pixel_sizes(ctx: click.Context, param: click.Parameter, value: ty.Sequence[str]) -> dict[str, float]:
    """Parse repeated 'name=pixel size' values."""
    pixel_sizes = {}
    for item in value:
        name, _, size = item.partition("=")
        try:
            pixel_sizes[name] = float(size)
        except ValueError:
            pixel_sizes[name] = 0.0
        if not name or not 0 < pixel_sizes[name] < float("inf"):
            raise click.BadParameter(f"'{item}' must be '<name>=<pixel size in um>'.", ctx=ctx, param=param)
    return pixel_sizes


# noinspection PyUnusedLocal
def arg_split_zoom_rois(
    ctx: click.Context, param: click.Parameter, value: ty.Sequence[str] | None
) -> list[tuple[float, float, float, float]] | None:
    """Parse repeated 'x,y,width,height' zoom regions (in um)."""
    if not value:
        return None
    rois = []
    for item in value:
        try:
            x, y, width, height = (float(arg.strip()) for arg in item.split(","))
        except ValueError:
            message = f"Zoom region '{item}' must be 'x,y,width,height'."
            raise click.BadParameter(message, ctx=ctx, param=param) from None
        if width <= 0 or height <= 0:
            message = f"Zoom region '{item}' must have positive size."
            raise click.BadParameter(message, ctx=ctx, param=param)
        rois.append((x, y, width, height))
    return rois


@click.group("elastix", cls=GroupedGroup)
def elastix() -> None:
    """Elastix whole-slide image registration."""


@overwrite_
@merge_
@cache_
@click.option(
    "-n",
    "--name",
    help="Name to be given to the project.",
    type=click.STRING,
    show_default=True,
    multiple=False,
    required=True,
)
@output_dir_
@elastix.command("new", help_group="Project")
def new_cmd(output_dir: str, name: str, cache: bool, merge: bool, overwrite: bool) -> None:
    """Create a project in an .elastix directory by default.

    To create a legacy project directory, end the name in .wsireg. An existing project is only replaced by an empty
    one when --overwrite is set.
    """
    new_runner(output_dir, name, cache, merge, overwrite=overwrite)


def new_runner(
    output_dir: str,
    name: str,
    cache: bool,
    merge: bool,
    # valis
    valis: bool = False,
    check_for_reflections: bool = False,
    non_rigid_registration: bool = False,
    micro_registration: bool = True,
    micro_registration_fraction: float = 0.125,
    feature_detector: str = "sensitive_vgg",
    feature_matcher: str = "RANSAC",
    non_rigid_method: str = "deepflow",
    overwrite: bool = False,
) -> None:
    """Create a new project."""
    from image2image_reg.workflows import ElastixReg, ValisReg

    print_parameters(
        Parameter("Output directory", "-o/--output_dir", output_dir),
        Parameter("Name", "-n/--name", name),
        Parameter("Cache", "--cache/--no_cache", cache),
        Parameter("Merge", "--merge/--no_merge", merge),
        Parameter("Overwrite", "-O/--overwrite", overwrite),
    )
    if not valis:
        obj = ElastixReg(name=name, output_dir=output_dir, cache=cache, merge=merge)
    else:
        obj = ValisReg(
            name=name,
            output_dir=output_dir,
            cache=cache,
            merge=merge,
            check_for_reflections=check_for_reflections,
            non_rigid_registration=non_rigid_registration,
            micro_registration=micro_registration,
            micro_registration_fraction=micro_registration_fraction,
            feature_detector=feature_detector,
            feature_matcher=feature_matcher,
            non_rigid_method=non_rigid_method,
        )
    if (obj.project_dir / obj.CONFIG_NAME).exists():
        if not overwrite:
            raise click.ClickException(
                f"Project '{obj.project_dir}' already exists. Use --overwrite to replace it with an empty project.",
            )
        # results of the previous project must not be taken for those of the new one
        if obj.REGISTERED_CONFIG_NAME:
            (obj.project_dir / obj.REGISTERED_CONFIG_NAME).unlink(missing_ok=True)
    obj.save()


@overwrite_
@click.option(
    "-s",
    "--pixel_size",
    "pixel_sizes",
    help="Pixel size (in um) of an image as '<name in the template>=<pixel size>', e.g. -s HE=1, used for every sample."
    " By default, it is read from the image, or taken from the template when it is 1 um or not stored.",
    type=click.STRING,
    callback=arg_split_pixel_sizes,
    multiple=True,
)
@click.option(
    "-f",
    "--file",
    "patterns",
    help="Filename pattern of an image as '<name in the template>=<pattern>', e.g. -f \"HE=*_HE.ome.tiff\". It must"
    " match one file in each sample directory. By default, the filename in the template is used.",
    type=click.STRING,
    callback=arg_split_patterns,
    multiple=True,
)
@output_dir_current_
@click.option(
    "-t",
    "--template",
    help="Path to the project with the settings to use.",
    type=click.Path(exists=True, resolve_path=True, file_okay=False),
    required=True,
)
@click.argument("samples", nargs=-1, required=True, type=click.Path(exists=True, resolve_path=True, file_okay=False))
@elastix.command("from-template", help_group="Project")
def from_template_cmd(
    samples: ty.Sequence[str],
    template: str,
    output_dir: str,
    patterns: dict[str, str],
    pixel_sizes: dict[str, float],
    overwrite: bool,
) -> None:
    """Create one project per SAMPLES directory, with the settings and paths of another project.

    Masks, crops, manual alignments, landmarks and attached files of the template are left out, as they fit only its own
    images. Register the new projects with 'i2reg elastix register'.
    """
    from_template_runner(samples, template, output_dir, patterns, overwrite, pixel_sizes)


def from_template_runner(
    samples: ty.Sequence[str],
    template: str,
    output_dir: str,
    patterns: dict[str, str] | None = None,
    overwrite: bool = False,
    pixel_sizes: dict[str, float] | None = None,
) -> None:
    """Create one project per sample directory from a template project."""
    from image2image_reg.workflows.elastix import ElastixReg
    from image2image_reg.workflows.template import create_from_template

    print_parameters(
        Parameter("Samples", "SAMPLES", samples),
        Parameter("Template", "-t/--template", template),
        Parameter("Output directory", "-o/--output_dir", output_dir),
        Parameter("Filename patterns", "-f/--file", patterns),
        Parameter("Pixel sizes", "-s/--pixel_size", pixel_sizes),
        Parameter("Overwrite", "-O/--overwrite", overwrite),
    )
    names = [Path(sample).name for sample in samples]
    if duplicated := sorted({name for name in names if names.count(name) > 1}):
        raise click.ClickException(
            f"Projects are named after the sample directories, but several are named {duplicated}."
        )
    loaded = ElastixReg.from_path(template, on_error="ignore", quick=True)
    failed = False
    for sample in samples:
        try:
            obj = create_from_template(
                loaded, sample, output_dir, patterns, overwrite=overwrite, pixel_sizes=pixel_sizes
            )
            logger.success(f"Created '{obj.project_dir}'.")
        except Exception as exc:  # noqa: BLE001 - create every other project
            logger.error(f"Could not create a project for '{sample}': {exc}")
            failed = True
    if failed:
        return exit_with_error()
    return None


@project_path_single_
@elastix.command("about", help_group="Project")
def about_cmd(project_dir: ty.Sequence[str]) -> None:
    """Print information about the project."""
    about_runner(project_dir)


def about_runner(project_dir: str, valis: bool = False) -> None:
    """Add images to the project."""
    obj = _load_project(project_dir, valis)
    obj.print_summary()


@project_path_multi_
@elastix.command("validate", help_group="Project", aliases=["check"])
def validate_cmd(project_dir: ty.Sequence[str]) -> None:
    """Validate project configuration. Exits with an error if any project is invalid."""
    validate_runner(project_dir)


def validate_runner(paths: ty.Sequence[str], valis: bool = False) -> None:
    """Validate projects and exit with an error if any of them is invalid."""
    invalid = [path for path in paths if not _load_project(path, valis).validate(require_paths=not valis)[0]]
    if invalid:
        exit_with_error()


@overwrite_
@click.option(
    "-A",
    "--affine",
    help="Path to affine transformation matrix. Matrix must be in JSON format and follow the yx convention."
    "It's assumed to be in physical units. The matrix will be inversed before it's applied to the image.",
    type=click.UNPROCESSED,
    show_default=True,
    multiple=True,
    callback=cli_parse_paths_in_order,
)
@preprocessing_
@click.option(
    "-b",
    "--mask_bbox",
    help="Bound box to be used for the mask. It must be supplied in the format: x,y,width,height and be in PIXEL units."
    " It will throw an error if fewer or more than 4 values are supplied.",
    type=click.UNPROCESSED,
    show_default=True,
    required=False,
    callback=arg_split_bbox,
)
@click.option(
    "-m",
    "--mask",
    help="Path to the mask(s) that should be associated with the image.",
    type=click.UNPROCESSED,
    show_default=True,
    multiple=True,
    required=False,
    callback=cli_parse_paths_in_order,
)
@add_pixel_size_
@image_
@modality_multi_
@project_path_single_
@elastix.command("add-image", help_group="Project", aliases=["ai"])
def add_modality_cmd(
    project_dir: str,
    name: ty.Sequence[str],
    image: ty.Sequence[str],
    mask: ty.Sequence[str] | None,
    mask_bbox: tuple[int, int, int, int] | None,
    preprocessing: ty.Sequence[str],
    affine: ty.Sequence[str] | None,
    pixel_size: ty.Sequence[float],
    overwrite: bool = False,
) -> None:
    """Add image(s) to project. The first name belongs to the first image, and so on."""
    add_modality_runner(
        project_dir, name, image, mask, mask_bbox, preprocessing, affine, overwrite, pixel_sizes=pixel_size
    )


def add_modality_runner(
    project_dir: str,
    names: ty.Sequence[str],
    paths: ty.Sequence[str],
    masks: ty.Sequence[str] | None = None,
    mask_bbox: tuple[int, int, int, int] | None = None,
    preprocessings: ty.Sequence[str | None] | None = None,
    affines: ty.Sequence[str] | None = None,
    overwrite: bool = False,
    methods: ty.Sequence[str] | None = None,
    valis: bool = False,
    reference: bool = False,
    pixel_sizes: ty.Sequence[float] | None = None,
) -> None:
    """Add images to the project."""

    def as_list(values: ty.Sequence | str | None) -> list:
        """Return command values as a mutable list."""
        if values is None:
            return []
        if isinstance(values, list | tuple):
            return list(values)
        return [values]

    def normalize_repeatable(
        values: ty.Sequence | str | None,
        expected_length: int,
        label: str,
        default: ty.Any = None,
        repeat_single: bool = False,
    ) -> list:
        """Normalize a repeatable CLI option to match the number of images."""
        values_list = as_list(values)
        if not values_list:
            return [default] * expected_length
        if len(values_list) == 1 and repeat_single and expected_length > 1:
            info_msg(f"Using same {label} for all images: {values_list[0]}")
            return values_list * expected_length
        if len(values_list) != expected_length:
            raise ValueError(
                f"Number of {label} values ({len(values_list)}) must match number of images ({expected_length}).",
            )
        return values_list

    names = as_list(names)
    paths = as_list(paths)
    if len(names) != len(paths):
        raise ValueError(f"Number of names ({len(names)}) must match number of images ({len(paths)}).")

    preprocessings = normalize_repeatable(preprocessings, len(paths), "pre-processing", repeat_single=True)
    masks = normalize_repeatable(masks, len(paths), "mask")
    affines = normalize_repeatable(affines, len(paths), "affine", repeat_single=True)
    methods = normalize_repeatable(methods, len(paths), "method", repeat_single=True)
    pixel_sizes = normalize_repeatable(pixel_sizes, len(paths), "pixel size", repeat_single=True)

    if mask_bbox and any(mask is not None for mask in masks):
        raise ValueError("Mask bounding box cannot be specified if mask is provided.")

    print_parameters(
        Parameter("Project directory", "-p/--project_dir", project_dir),
        Parameter("Names", "-n/--name", names),
        Parameter("Paths", "-i/--image", paths),
        Parameter("Masks", "-m/--mask", masks),
        Parameter("Mask bounding box", "-b/--mask_bbox", mask_bbox),
        Parameter("Pre-processing", "-P/--preprocessing", preprocessings),
        *([Parameter("Method", "-M/--method", methods)] if valis else []),
        Parameter("Affine", "-A/--affine", affines),
        Parameter("Pixel size", "-s/--pixel_size", pixel_sizes),
        Parameter("Overwrite", "-O/--overwrite", overwrite),
    )
    obj = _load_project(project_dir, valis)
    obj.set_logger()
    for name, path, mask, preprocessing, affine, method, pixel_size in zip(
        names, paths, masks, preprocessings, affines, methods, pixel_sizes, strict=True
    ):
        pre = get_preprocessing(preprocessing, affine, method=method if valis else None)
        obj.auto_add_modality(
            name,
            path,
            preprocessing=pre,
            mask=mask,
            mask_bbox=mask_bbox,
            overwrite=overwrite,
            # pass the resolved method (e.g. "auto" -> "MaxIntensityProjection") so it's not overwritten
            method=pre.method if pre is not None else None,
            pixel_size=pixel_size,
        )
        if reference and hasattr(obj, "set_reference"):
            obj.set_reference(path=path)
    obj.save()


@click.option(
    "--landmark_weight",
    help="Above zero, the landmarks also constrain the registration: their pull as a fraction of the pull of the"
    " image similarity. With zero they only set the start.",
    type=click.FloatRange(min=0),
    default=0.0,
    show_default=True,
    required=False,
)
@click.option(
    "-l",
    "--landmarks",
    help="Landmarks CSV with the same positions marked in the image the source is registered to (reference) and in"
    " the source (moving). The registration starts from the transform fitted to them.",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    required=False,
)
@click.option(
    "-P",
    "--target_preprocessing",
    help="Kind of pre-processing that will be applied to the specified modality - this will override modality-specific"
    " pre-processing.",
    type=click.Choice(PreprocessingOptionsWithNone, case_sensitive=False),
    default="none",
    show_default=True,
    required=False,
)
@click.option(
    "-S",
    "--source_preprocessing",
    help="Kind of pre-processing that will be applied to the specified modality - this will override modality-specific"
    " pre-processing.",
    type=click.Choice(PreprocessingOptionsWithNone, case_sensitive=False),
    default="none",
    show_default=True,
    required=False,
)
@click.option(
    "-R",
    "--registration",
    help="Registration steps to be taken. These will be stacked.",
    type=click.Choice(
        AVAILABLE_REGISTRATIONS,
        case_sensitive=False,
    ),
    default=None,
    show_default=True,
    required=True,
    multiple=True,
)
@click.option(
    "-T",
    "--through",
    help="Through modality.",
    type=click.STRING,
    show_default=True,
    required=False,
)
@click.option(
    "-t",
    "--target",
    help="Target modality.",
    type=click.STRING,
    show_default=True,
    required=True,
)
@click.option(
    "-s",
    "--source",
    help="Source modality.",
    type=click.STRING,
    show_default=True,
    required=True,
)
@project_path_single_
@elastix.command("add-path", help_group="Project", aliases=["ap"])
def add_path_cmd(
    project_dir: str,
    source: str,
    target: str,
    through: str | None,
    registration: ty.Sequence[str],
    source_preprocessing: str | None,
    target_preprocessing: str | None,
    landmarks: str | None,
    landmark_weight: float,
) -> None:
    """Create a path between the source, target (and maybe through) modalities."""
    add_path_runner(
        project_dir,
        source,
        target,
        through,
        registration,
        source_preprocessing,
        target_preprocessing,
        landmarks,
        landmark_weight,
    )


def add_path_runner(
    project_dir: str,
    source: str,
    target: str,
    through: str | None,
    registration: ty.Sequence[str],
    source_preprocessing: str | None = None,
    target_preprocessing: str | None = None,
    landmarks: str | None = None,
    landmark_weight: float = 0.0,
) -> None:
    """Add a registration path to the project, see `ElastixReg.add_registration_path`."""
    from image2image_reg.workflows.elastix import ElastixReg
    from image2image_reg.workflows.fiducial import load_landmarks

    print_parameters(
        Parameter("Project directory", "-p/--project_dir", project_dir),
        Parameter("Source", "-s/--source", source),
        Parameter("Target", "-t/--target", target),
        Parameter("Through", "-T/--through", through),
        Parameter("Registration", "-R/--registration", registration),
        Parameter("Source pre-processing", "-S/--source_preprocessing", source_preprocessing),
        Parameter("Target pre-processing", "-P/--target_preprocessing", target_preprocessing),
        Parameter("Landmarks", "-l/--landmarks", landmarks),
        Parameter("Landmark weight", "--landmark_weight", landmark_weight),
    )
    obj = ElastixReg.from_path(project_dir)
    obj.set_logger()
    obj.add_registration_path(
        source,
        target,
        list(registration),
        through,
        {"source": get_preprocessing(source_preprocessing), "target": get_preprocessing(target_preprocessing)},
        landmarks=load_landmarks(landmarks) if landmarks else None,
        landmark_weight=landmark_weight,
    )
    obj.save()


@attach_image_
@modality_multi_
@attach_to_
@project_path_single_
@elastix.command("attach-image", help_group="Project", aliases=["ati"])
def add_attachment_cmd(project_dir: str, attach_to: str, name: list[str], image: list[str]) -> None:
    """Attach image to existing image."""
    add_attachment_runner(project_dir, attach_to, name, image)


def add_attachment_runner(
    project_dir: str,
    attach_to: str,
    names: list[str],
    paths: list[str],
    valis: bool = False,
) -> None:
    """Add attachment modality."""
    if not isinstance(names, list | tuple):
        names = [names]
    if not isinstance(paths, list | tuple):
        paths = [paths]
    if len(paths) > len(names):
        raise ValueError("Number of names and paths must match.")
    if len(names) > 0 and len(paths) == 0:
        paths = [None] * len(names)
    if len(names) != len(paths):
        raise ValueError("Number of names and paths must match.")

    print_parameters(
        Parameter("Project directory", "-p/--project_dir", project_dir),
        Parameter("Attach to", "-a/--attach_to", attach_to),
        Parameter("Name", "-n/--name", names),
        Parameter("Image", "-i/--image", paths),
    )
    obj = _load_project(project_dir, valis)
    obj.set_logger()
    for name, path in zip(names, paths, strict=False):
        obj.auto_add_attachment_images(attach_to, name, path)
    obj.save()


@pixel_size_opt_
@attach_points_
@modality_single_
@attach_to_
@project_path_single_
@elastix.command("attach-points", help_group="Project", aliases=["atp"])
def add_points_cmd(
    project_dir: str,
    attach_to: str,
    name: str,
    file: list[str | Path],
    pixel_size: float | None,
) -> None:
    """Attach points (csv/tsv/txt) to existing image."""
    add_points_runner(project_dir, attach_to, name, file, pixel_size)


def add_points_runner(
    project_dir: str,
    attach_to: str,
    name: str,
    paths: list[str | Path],
    pixel_size: float | None,
    valis: bool = False,
) -> None:
    """Add attachment modality."""
    if not isinstance(paths, list | tuple):
        paths = [paths]

    print_parameters(
        Parameter("Project directory", "-p/--project_dir", project_dir),
        Parameter("Attach to", "-a/--attach_to", attach_to),
        Parameter("Name", "-n/--name", name),
        Parameter("Point Files", "-f/--file", paths),
        Parameter("Pixel size", "-s/--pixel_size", pixel_size),
    )
    obj = _load_project(project_dir, valis)
    obj.set_logger()
    obj.add_attachment_points(attach_to, name, paths, pixel_size)
    obj.save()


@pixel_size_opt_
@attach_shapes_
@modality_single_
@attach_to_
@project_path_single_
@elastix.command("attach-shape", help_group="Project", aliases=["ats"])
def add_shape_cmd(
    project_dir: str,
    attach_to: str,
    name: str,
    file: list[str | Path],
    pixel_size: float | None,
) -> None:
    """Attach shapes (GeoJSON) to existing image."""
    add_shape_runner(project_dir, attach_to, name, file, pixel_size)


def add_shape_runner(
    project_dir: str,
    attach_to: str,
    name: str,
    paths: list[str | Path],
    pixel_size: float | None,
    valis: bool = False,
) -> None:
    """Add attachment modality."""
    if not isinstance(paths, list | tuple):
        paths = [paths]

    print_parameters(
        Parameter("Project directory", "-p/--project_dir", project_dir),
        Parameter("Attach to", "-a/--attach_to", attach_to),
        Parameter("Name", "-n/--name", name),
        Parameter("Shape files", "-f/--file", paths),
        Parameter("Pixel size", "-s/--pixel_size", pixel_size),
    )
    obj = _load_project(project_dir, valis)
    obj.set_logger()
    obj.add_attachment_geojson(attach_to, name, paths, pixel_size)
    obj.save()


@auto_
@merge_modality_
@modality_single_
@project_path_multi_
@elastix.command("add-merge", help_group="Project", aliases=["am"])
def add_merge_cmd(project_dir: ty.Sequence[str], name: str, modality: ty.Iterable[str] | None, auto: bool) -> None:
    """Create image merge configuration."""
    add_merge_runner(project_dir, name, modality, auto)


def add_merge_runner(
    paths: ty.Sequence[str],
    name: str,
    modalities: ty.Iterable[str] | None,
    auto: bool = False,
    valis: bool = False,
) -> None:
    """Add attachment modality."""
    print_parameters(
        Parameter("Project directory", "-p/--project_dir", paths),
        Parameter("Name", "-n/--name", name),
        Parameter("Modalities", "-m/--modality", modalities),
    )
    for project_dir in paths:
        obj = _load_project(project_dir, valis)
        if auto:
            obj.auto_add_merge_modalities(name)
        else:
            obj.add_merge_modalities(name, list(modalities))
        obj.save()


@overwrite_
@parallel_mode_
@n_parallel_
@project_path_multi_
@elastix.command("preprocess", help_group="Execute", context_settings=ALLOW_EXTRA_ARGS, aliases=["pre"])
def preprocess_cmd(project_dir: ty.Sequence[str], n_parallel: int, parallel_mode: str, overwrite: bool) -> None:
    """Pre-process images."""
    preprocess_runner(project_dir, n_parallel, parallel_mode, overwrite)


def preprocess_runner(
    paths: ty.Sequence[str],
    n_parallel: int = 1,
    parallel_mode: str = "outer",
    overwrite: bool = False,
) -> None:
    """Register images."""
    print_parameters(
        Parameter("Project directory", "-p/--project_dir", paths),
        Parameter("Number of parallel actions", "-j/--n_parallel", n_parallel),
        Parameter("Parallel mode", "-P/--parallel_mode", parallel_mode),
        Parameter("Overwrite", "-O/--overwrite", overwrite),
    )

    with MeasureTimer() as timer:
        worker = partial(_preprocess, overwrite=overwrite)
        failed = run_per_project(worker, paths, n_parallel, parallel_mode, "pre-process")
    logger.info(f"Finished pre-processing all projects in {timer()}.")
    if failed:
        return exit_with_error()
    return None


def _preprocess(path: PathLike, n_parallel: int, overwrite: bool = False) -> PathLike:
    from image2image_reg.workflows.elastix import ElastixReg

    obj = ElastixReg.from_path(path)
    obj.set_logger()
    obj.preprocess(n_parallel, overwrite=overwrite, quick=True)
    return path


@click.option(
    "-X",
    "--max_registration_pixels",
    callback=parse_max_registration_pixels,
    help="Maximum pixels per registration input, as used for the registration, for projects registered before it was"
    " stored with the registration. Accepts K/M/B suffixes, e.g. 100M.",
    default=DEFAULT_MAX_REGISTRATION_PIXELS,
    show_default=True,
    type=click.STRING,
)
@project_path_multi_
@elastix.command("quality", help_group="Execute")
def quality_cmd(project_dir: ty.Sequence[str], max_registration_pixels: int) -> None:
    """Measure the quality of registered projects again from their saved transforms."""
    quality_runner(project_dir, max_registration_pixels)


def quality_runner(
    paths: ty.Sequence[str], max_registration_pixels: int | None = DEFAULT_MAX_REGISTRATION_PIXELS
) -> None:
    """Measure the quality of each registration of the projects and store it in their registered configuration."""
    from image2image_reg.workflows.elastix import ElastixReg

    print_parameters(
        Parameter("Project directory", "-p/--project_dir", paths),
        Parameter("Max registration pixels", "-X/--max_registration_pixels", max_registration_pixels),
    )
    failed = []
    with MeasureTimer() as timer:
        for path in paths:
            try:
                obj = ElastixReg.from_path(path)
                obj.set_logger()
                obj.measure_quality(max_registration_pixels=max_registration_pixels)
            except Exception as exc:  # noqa: BLE001 - report every project that failed
                logger.exception(f"Could not measure the quality of '{path}': {exc}")
                failed.append(path)
    logger.info(f"Finished measuring the quality of all projects in {timer()}.")
    if failed:
        return exit_with_error()
    return None


@click.option(
    "-o",
    "--output",
    help="Path of the HTML page. A CSV file with the same name is written next to it. Both are replaced.",
    type=click.Path(dir_okay=False, resolve_path=True),
    default="registration-quality.html",
    show_default=True,
)
@project_path_multi_
@elastix.command("report", help_group="Execute")
def report_cmd(project_dir: ty.Sequence[str], output: str) -> None:
    """Write one page with the quality and overlays of the registrations of all projects, worst first."""
    report_runner(project_dir, output)


def report_runner(paths: ty.Sequence[str], output: PathLike) -> None:
    """Write the quality of the registrations of the projects to an HTML page and a CSV file."""
    from image2image_reg.workflows.report import write_quality_report

    print_parameters(
        Parameter("Project directory", "-p/--project_dir", paths),
        Parameter("Output", "-o/--output", output),
    )
    output = Path(output)
    if output.suffix.lower() not in (".html", ".htm"):
        raise click.ClickException(f"The output must be an HTML file, not '{output.name}'.")
    rows = write_quality_report(paths, output)
    for row in rows:
        path = f"{row['source']} to {row['target']}" if row["source"] else ""
        log = logger.info if row["status"] == "pass" else logger.warning
        log(" ".join(filter(None, [f"{row['project'].stem}:", path, row["status"], "; ".join(row["reasons"])])))
    logger.success(f"Saved the report to '{output}'.")
    if any(row["status"] == "error" for row in rows):
        return exit_with_error()
    return None


@overwrite_
@click.option(
    "--write/--no_write",
    help="Export the registered images as OME-TIFF, on the grid of the reference.",
    is_flag=True,
    default=True,
    show_default=True,
)
@click.option(
    "-R",
    "--registration",
    help="Registration steps, in the order they are run, e.g. '-R rigid -R affine -R nl' to end with a non-linear one.",
    type=click.Choice(AVAILABLE_REGISTRATIONS, case_sensitive=False),
    default=("rigid", "affine"),
    show_default=True,
    multiple=True,
)
@click.option("-n", "--name", help="Name of the project. By default, the name of the reference.", type=click.STRING)
@output_dir_current_
@click.option(
    "-r",
    "--reference",
    help="Image that the others are registered to.",
    type=click.Path(exists=True, resolve_path=True),
    required=True,
)
@click.argument("moving", nargs=-1, required=True, type=click.Path(exists=True, resolve_path=True))
@elastix.command("quick", help_group="Execute")
def quick_cmd(
    moving: ty.Sequence[str],
    reference: str,
    output_dir: str,
    name: str | None,
    registration: ty.Sequence[str],
    write: bool,
    overwrite: bool,
) -> None:
    """Register MOVING images to a reference in one step.

    Creates a project, pre-processes RGB images on a light background as brightfield and others as fluorescence,
    registers each image to the reference, exports it and writes a quality report to the project. The project can be
    changed and registered again with the other commands.
    """
    quick_runner(moving, reference, output_dir, name, registration, write, overwrite)


def quick_runner(
    moving: ty.Sequence[str],
    reference: str,
    output_dir: str,
    name: str | None = None,
    registration: ty.Sequence[str] = ("rigid", "affine"),
    write_images: bool = True,
    overwrite: bool = False,
) -> None:
    """Create a project that registers images to a reference, run it and report its quality."""
    from image2image_reg.workflows.elastix import ElastixReg

    def _get_name(path: PathLike) -> str:
        return Path(path).stem.removesuffix(".ome")

    print_parameters(
        Parameter("Moving images", "MOVING", moving),
        Parameter("Reference", "-r/--reference", reference),
        Parameter("Output directory", "-o/--output_dir", output_dir),
        Parameter("Name", "-n/--name", name),
        Parameter("Registration", "-R/--registration", registration),
        Parameter("Write images", "--write/--no_write", write_images),
        Parameter("Overwrite", "-O/--overwrite", overwrite),
    )
    paths = [reference, *moving]
    names = [_get_name(path) for path in paths]
    if len(set(names)) != len(names):
        raise click.ClickException(f"Images are named after their files, which must have different names: {names}.")

    # with the extension, as anything after a dot in the name would be replaced by it
    project_name = f"{ElastixReg.format_project_name(name or names[0])}{ElastixReg.EXTENSION}"
    # saved once it is complete, so that a mistake in the inputs leaves no project behind
    obj = ElastixReg(name=project_name, output_dir=output_dir, init=False)
    if (obj.project_dir / obj.CONFIG_NAME).exists() and not overwrite:
        raise click.ClickException(f"Project '{obj.project_dir}' already exists. Use --overwrite to replace it.")
    try:
        for image_name, path in zip(names, paths, strict=True):
            kind = "light" if has_light_background(path) else "dark"
            logger.info(f"Pre-processing '{image_name}' as an image with a {kind} background.")
            obj.auto_add_modality(image_name, path, preprocessing=get_preprocessing(kind))
        for image_name in names[1:]:
            obj.add_registration_path(image_name, names[0], list(registration))
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    (obj.project_dir / obj.REGISTERED_CONFIG_NAME).unlink(missing_ok=True)
    obj.save()

    project_dir = str(obj.project_dir)
    try:
        register_runner(
            [project_dir],
            write_images=write_images,
            write_not_registered=False,
            as_uint8=None,
            zoom=True,
            overwrite=True,
        )
    finally:
        # also shows which images could not be registered
        report_runner([project_dir], obj.project_dir / "registration-quality.html")


@overwrite_
@viewer_
@parallel_mode_
@n_parallel_
@clip_
@rename_
@as_uint8_
@native_resolution_
@original_size_
@remove_merged_
@write_merged_
@write_attached_
@write_not_registered_
@write_registered_
@fmt_
@write_
@zoom_
@click.option(
    "--nonlinear_pixel_size",
    help="Pixel size (in um) at which non-linear models finish, e.g. 8. See --linear_pixel_size.",
    type=click.FloatRange(min=0, min_open=True),
    default=None,
    show_default=True,
)
@click.option(
    "--linear_pixel_size",
    help="Pixel size (in um) at which rigid, similarity and affine models finish, e.g. 2. The pyramid, step lengths,"
    " sampler and number of iterations are then set from the image size and pixel size. Off by default.",
    type=click.FloatRange(min=0, min_open=True),
    default=None,
    show_default=True,
)
@click.option(
    "--retry/--no_retry",
    help="Register again with --auto_initialize and --auto_mask when elastix fails or the quality check finds the"
    " images misaligned, and keep the better result. Not used for images with a manual alignment or landmarks.",
    is_flag=True,
    default=True,
    show_default=True,
)
@click.option(
    "--auto_mask/--no_auto_mask",
    help="Restrict each registration to the tissue of its target image, when that has no mask.",
    is_flag=True,
    default=False,
    show_default=True,
)
@click.option(
    "--auto_initialize/--no_auto_initialize",
    help="Search for the rotation, mirroring and shift that overlay each source image on its target and start the"
    " registration from it. Not used for images with a manual alignment or landmarks.",
    is_flag=True,
    default=False,
    show_default=True,
)
@click.option(
    "--initialize_with_mask/--no_initialize_with_mask",
    help="Keep elastix's automatic initialization when the target image has a mask. The centre of the target mask is"
    " then mapped onto the centre of the moving image (or of its mask). By default, a target mask starts the first"
    " registration from the identity.",
    is_flag=True,
    default=False,
    show_default=True,
)
@click.option(
    "--minimum_pyramid_size",
    help="Drop coarse pyramid levels whose smallest side would be below this many pixels, as elastix can fail on"
    f" levels of a few pixels. Defaults to {DEFAULT_MINIMUM_PYRAMID_SIZE}; 1 keeps (nearly) every level.",
    type=click.IntRange(min=1),
    default=None,
    show_default=True,
)
@click.option(
    "--histogram_match/--no_histogram_match",
    help="Match image histograms before co-registering - this might improve co-registration.",
    is_flag=True,
    default=False,
    show_default=True,
)
@click.option(
    "--registration_pixel_size",
    help="Pixel size (in um) of the registration inputs. Each image is read from the coarsest pyramid level whose pixel"
    " size does not exceed it, which bounds the memory used by elastix. Passing the flag without a value uses"
    f" {DEFAULT_REGISTRATION_PIXEL_SIZE:g} um. By default, images are registered at native resolution.",
    type=click.FloatRange(min=0, min_open=True),
    is_flag=False,
    flag_value=DEFAULT_REGISTRATION_PIXEL_SIZE,
    default=None,
    show_default=True,
)
@click.option(
    "-X",
    "--max_registration_pixels",
    callback=parse_max_registration_pixels,
    help="Maximum pixels per registration input. Accepts K/M/B suffixes, e.g. 100M or 1B. Use 0/off to disable.",
    default=DEFAULT_MAX_REGISTRATION_PIXELS,
    show_default=True,
    type=click.STRING,
)
@project_path_multi_
@elastix.command("register", help_group="Execute", aliases=["run"])
def register_cmd(
    project_dir: ty.Sequence[str],
    max_registration_pixels: int,
    registration_pixel_size: float | None,
    histogram_match: bool,
    minimum_pyramid_size: int | None,
    initialize_with_mask: bool,
    auto_initialize: bool,
    auto_mask: bool,
    linear_pixel_size: float | None,
    nonlinear_pixel_size: float | None,
    zoom: bool,
    write: bool,
    fmt: WriterMode,
    write_registered: bool,
    write_not_registered: bool,
    write_attached: bool,
    write_merged: bool,
    remove_merged: bool,
    original_size: bool,
    native_resolution: bool,
    as_uint8: bool | None,
    rename: bool,
    clip: str,
    n_parallel: int,
    parallel_mode: str,
    viewer: bool,
    overwrite: bool,
    retry: bool,
) -> None:
    """Register images.

    Paths that were registered before are kept, unless their transforms or images changed since or --overwrite is set.
    """
    register_runner(
        project_dir,
        histogram_match=histogram_match,
        max_registration_pixels=max_registration_pixels,
        registration_pixel_size=registration_pixel_size,
        minimum_pyramid_size=minimum_pyramid_size,
        initialize_with_mask=initialize_with_mask,
        auto_initialize=auto_initialize,
        auto_mask=auto_mask,
        linear_pixel_size=linear_pixel_size,
        nonlinear_pixel_size=nonlinear_pixel_size,
        zoom=zoom,
        write_images=write,
        fmt=fmt,
        write_registered=write_registered,
        write_not_registered=write_not_registered,
        write_attached=write_attached,
        write_merged=write_merged,
        remove_merged=remove_merged,
        original_size=original_size,
        native_resolution=native_resolution,
        as_uint8=as_uint8,
        rename=rename,
        clip=clip,
        n_parallel=n_parallel,
        parallel_mode=parallel_mode,
        viewer=viewer,
        overwrite=overwrite,
        retry=retry,
    )


def register_runner(
    paths: ty.Sequence[str],
    histogram_match: bool = False,
    max_registration_pixels: int | None = DEFAULT_MAX_REGISTRATION_PIXELS,
    write_images: bool = True,
    fmt: WriterMode = "ome-tiff",
    write_registered: bool = True,
    write_not_registered: bool = True,
    write_attached: bool = True,
    write_merged: bool = True,
    remove_merged: bool = True,
    original_size: bool = True,
    as_uint8: bool | None = False,
    rename: bool = False,
    clip: str = "ignore",
    n_parallel: int = 1,
    parallel_mode: str = "outer",
    viewer: bool = False,
    overwrite: bool = False,
    native_resolution: bool = False,
    minimum_pyramid_size: int | None = None,
    initialize_with_mask: bool = False,
    zoom: bool = False,
    auto_initialize: bool = False,
    auto_mask: bool = False,
    linear_pixel_size: float | None = None,
    nonlinear_pixel_size: float | None = None,
    registration_pixel_size: float | None = None,
    retry: bool = True,
) -> None:
    """Register images."""
    print_parameters(
        Parameter("Project directory", "-p/--project_dir", paths),
        Parameter("Max registration pixels", "--max_registration_pixels", max_registration_pixels),
        Parameter("Registration pixel size", "--registration_pixel_size", registration_pixel_size),
        Parameter("Minimum pyramid size", "--minimum_pyramid_size", minimum_pyramid_size),
        Parameter("Initialize with mask", "--initialize_with_mask/--no_initialize_with_mask", initialize_with_mask),
        Parameter("Automatic start", "--auto_initialize/--no_auto_initialize", auto_initialize),
        Parameter("Automatic tissue mask", "--auto_mask/--no_auto_mask", auto_mask),
        Parameter("Retry failed registrations", "--retry/--no_retry", retry),
        Parameter("Linear pixel size", "--linear_pixel_size", linear_pixel_size),
        Parameter("Non-linear pixel size", "--nonlinear_pixel_size", nonlinear_pixel_size),
        Parameter("Zoomed preview", "--zoom/--no_zoom", zoom),
        Parameter("Write images", "--write/--no_write", write_images),
        Parameter("Output format", "-f/--fmt", fmt),
        Parameter("Write registered images", "--write_registered/--no_write_registered", write_registered),
        Parameter(
            "Write not-registered images",
            "--write_not_registered/--no_write_not_registered",
            write_not_registered,
        ),
        Parameter("Write merged images", "--write_merged/--no_write_merged", write_merged),
        Parameter("Remove merged images", "--remove_merged/--no_remove_merged", remove_merged),
        Parameter("Write images in original size", "--original_size/--no_original_size", original_size),
        Parameter("Write native-resolution images", "--native_resolution/--no_native_resolution", native_resolution),
        Parameter("Write images as uint8", "--as_uint8/--no_as_uint8", as_uint8),
        Parameter("Rename", "--rename/--no_rename", rename),
        Parameter("Number of parallel actions", "-j/--n_parallel", n_parallel),
        Parameter("Open in viewer", "-V/--viewer", viewer),
        Parameter("Overwrite", "-O/--overwrite", overwrite),
    )

    worker = partial(
        _register,
        histogram_match=histogram_match,
        max_registration_pixels=max_registration_pixels,
        registration_pixel_size=registration_pixel_size,
        minimum_pyramid_size=minimum_pyramid_size,
        initialize_with_mask=initialize_with_mask,
        auto_initialize=auto_initialize,
        auto_mask=auto_mask,
        linear_pixel_size=linear_pixel_size,
        nonlinear_pixel_size=nonlinear_pixel_size,
        zoom=zoom,
        write_images=write_images,
        fmt=fmt,
        write_registered=write_registered,
        write_not_registered=write_not_registered,
        write_attached=write_attached,
        write_merged=write_merged,
        remove_merged=remove_merged,
        original_size=original_size,
        native_resolution=native_resolution,
        as_uint8=as_uint8,
        rename=rename,
        clip=clip,
        viewer=viewer,
        overwrite=overwrite,
        retry=retry,
    )
    with MeasureTimer() as timer:
        failed = run_per_project(worker, paths, n_parallel, parallel_mode, "register")
    logger.info(f"Finished registering all projects in {timer()}.")
    if failed:
        return exit_with_error()
    return None


def _register(
    path: PathLike,
    histogram_match: bool,
    max_registration_pixels: int | None,
    write_images: bool,
    fmt: WriterMode,
    write_registered: bool,
    write_not_registered: bool,
    write_attached: bool,
    write_merged: bool,
    remove_merged: bool,
    original_size: bool,
    as_uint8: bool | None,
    rename: bool = False,
    clip: str = "ignore",
    n_parallel: int = 1,
    viewer: bool = False,
    overwrite: bool = False,
    native_resolution: bool = False,
    minimum_pyramid_size: int | None = None,
    initialize_with_mask: bool = False,
    zoom: bool = False,
    auto_initialize: bool = False,
    auto_mask: bool = False,
    linear_pixel_size: float | None = None,
    nonlinear_pixel_size: float | None = None,
    registration_pixel_size: float | None = None,
    retry: bool = True,
) -> PathLike:
    from image2image_reg.workflows.elastix import ElastixReg

    obj = ElastixReg.from_path(path)
    obj.set_logger()
    obj.register(
        n_parallel=n_parallel,
        overwrite=overwrite,
        retry=retry,
        histogram_match=histogram_match,
        max_registration_pixels=max_registration_pixels,
        registration_pixel_size=registration_pixel_size,
        minimum_pyramid_size=minimum_pyramid_size,
        initialize_with_mask=initialize_with_mask,
        auto_initialize=auto_initialize,
        auto_mask=auto_mask,
        linear_pixel_size=linear_pixel_size,
        nonlinear_pixel_size=nonlinear_pixel_size,
    )
    obj.preview(zoom=zoom, overwrite=overwrite)
    if write_images:
        obj.write(
            fmt=fmt,
            write_registered=write_registered,
            write_not_registered=write_not_registered,
            write_attached=write_attached,
            write_merged=write_merged,
            remove_merged=remove_merged,
            to_original_size=original_size,
            write_native_resolution=native_resolution,
            as_uint8=as_uint8,
            n_parallel=n_parallel,
            overwrite=overwrite,
            rename=rename,
            clip=clip,
        )
        if has_i2i and viewer:
            open_in_viewer(obj.project_dir)
    return path


@overwrite_
@click.option(
    "-l",
    "--pyramid",
    help="Pyramid level. We will use the lowest level by default, but you can decrease it to preview higher resolution"
    " image.",
    type=click.IntRange(-3, -1, clamp=True),
    default=-1,
    show_default=True,
)
@click.option(
    "--zoom_roi",
    "zoom_rois",
    help="Zoom region as 'x,y,width,height' in um, relative to the top-left corner of the registered target image."
    " Can be specified multiple times; replaces the automatically selected regions.",
    type=click.STRING,
    callback=arg_split_zoom_rois,
    multiple=True,
)
@click.option(
    "--zoom_size",
    help="Width and height (px) of automatically selected zoom regions, at the target's native resolution.",
    type=click.IntRange(16, 2048),
    default=512,
    show_default=True,
)
@click.option(
    "--n_zoom",
    help="Number of automatically selected zoom regions per registration path.",
    type=click.IntRange(1, 64),
    default=4,
    show_default=True,
)
@zoom_
@project_path_multi_
@elastix.command("preview", help_group="Execute", context_settings=ALLOW_EXTRA_ARGS)
def preview_cmd(
    project_dir: ty.Sequence[str],
    pyramid: int,
    zoom: bool,
    n_zoom: int,
    zoom_size: int,
    zoom_rois: list[tuple[float, float, float, float]] | None,
    overwrite: bool = False,
) -> None:
    """Create preview of registered images."""
    preview_runner(project_dir, pyramid, overwrite, zoom=zoom, n_zoom=n_zoom, zoom_size=zoom_size, zoom_rois=zoom_rois)


def preview_runner(
    paths: ty.Sequence[str],
    pyramid: int,
    overwrite: bool = False,
    valis: bool = False,
    zoom: bool = False,
    n_zoom: int = 4,
    zoom_size: int = 512,
    zoom_rois: list[tuple[float, float, float, float]] | None = None,
) -> None:
    """Create preview of registered images, optionally with zoomed-in full-resolution crops."""
    zoom = zoom or bool(zoom_rois)
    print_parameters(
        Parameter("Project directory", "-p/--project_dir", paths),
        Parameter("Pyramid level", "-l/--pyramid", pyramid),
        Parameter("Zoom", "--zoom/--no_zoom", zoom),
        Parameter("Number of zoom regions", "--n_zoom", n_zoom),
        Parameter("Zoom size", "--zoom_size", zoom_size),
        Parameter("Zoom regions", "--zoom_roi", zoom_rois),
        Parameter("Overwrite", "-O/--overwrite", overwrite),
    )

    for path in paths:
        obj = _load_project(path, valis)
        obj.set_logger()
        obj.preview(pyramid, overwrite, zoom=zoom, n_zoom=n_zoom, zoom_size=zoom_size, zoom_rois=zoom_rois)


@overwrite_
@viewer_
@parallel_mode_
@n_parallel_
@final_
@clip_
@rename_
@as_uint8_
@native_resolution_
@original_size_
@remove_merged_
@write_merged_
@write_attached_points_
@write_attached_shapes_
@write_attached_images_
@write_attached_
@write_not_registered_
@write_registered_
@fmt_
@project_path_multi_
@elastix.command("write", help_group="Execute", aliases=["export"])
def export_cmd(
    project_dir: ty.Sequence[str],
    fmt: WriterMode,
    write_registered: bool,
    write_not_registered: bool,
    write_merged: bool,
    write_attached: bool,
    write_attached_images: bool | None,
    write_attached_shapes: bool | None,
    write_attached_points: bool | None,
    remove_merged: bool,
    original_size: bool,
    native_resolution: bool,
    as_uint8: bool | None,
    rename: bool,
    clip: str,
    final: bool,
    n_parallel: int,
    parallel_mode: str,
    viewer: bool,
    overwrite: bool,
) -> None:
    """Export registered images."""
    export_runner(
        project_dir,
        fmt=fmt,
        write_registered=write_registered,
        write_not_registered=write_not_registered,
        write_merged=write_merged,
        write_attached=write_attached,
        write_attached_points=write_attached_points,
        write_attached_shapes=write_attached_shapes,
        write_attached_images=write_attached_images,
        remove_merged=remove_merged,
        original_size=original_size,
        native_resolution=native_resolution,
        as_uint8=as_uint8,
        rename=rename,
        clip=clip,
        final=final,
        n_parallel=n_parallel,
        parallel_mode=parallel_mode,
        viewer=viewer,
        overwrite=overwrite,
    )


def export_runner(
    paths: ty.Sequence[str],
    fmt: WriterMode = "ome-tiff",
    write_registered: bool = True,
    write_not_registered: bool = True,
    write_attached: bool = True,
    write_attached_images: bool | None = None,
    write_attached_shapes: bool | None = None,
    write_attached_points: bool | None = None,
    write_merged: bool = True,
    remove_merged: bool = True,
    original_size: bool = True,
    as_uint8: bool | None = None,
    rename: bool = False,
    clip: str = "ignore",
    final: bool = False,
    n_parallel: int = 1,
    parallel_mode: str = "outer",
    viewer: bool = False,
    overwrite: bool = False,
    native_resolution: bool = False,
) -> None:
    """Register images."""
    if not write_merged:
        remove_merged = False
    write_attached, write_attached_images, write_attached_shapes, write_attached_points = normalize_write_attached(
        write_attached, write_attached_images, write_attached_shapes, write_attached_points
    )

    print_parameters(
        Parameter("Project directory", "-p/--project_dir", paths),
        Parameter("Number of parallel actions", "-j/--n_parallel", n_parallel),
        Parameter("Output format", "-f/--fmt", fmt),
        Parameter("Write registered images", "--write_registered/--no_write_registered", write_registered),
        Parameter(
            "Write not-registered images",
            "--write_not_registered/--no_write_not_registered",
            write_not_registered,
        ),
        Parameter("Write attached images", "--write_attached/--no_write_attached", write_attached),
        Parameter("Write merged images", "--write_merged/--no_write_merged", write_merged),
        Parameter("Remove merged images", "--remove_merged/--no_remove_merged", remove_merged),
        Parameter("Write images in original size", "--original_size/--no_original_size", original_size),
        Parameter("Write native-resolution images", "--native_resolution/--no_native_resolution", native_resolution),
        Parameter("Write images as uint8", "--as_uint8/--no_as_uint8", as_uint8),
        Parameter("Rename", "--rename/--no_rename", rename),
        Parameter("Overwrite", "-O/--overwrite", overwrite),
    )

    worker = partial(
        _export_succeeded,
        fmt=fmt,
        write_registered=write_registered,
        write_not_registered=write_not_registered,
        write_attached_images=write_attached_images,
        write_attached_shapes=write_attached_shapes,
        write_attached_points=write_attached_points,
        write_merged=write_merged,
        remove_merged=remove_merged,
        original_size=original_size,
        native_resolution=native_resolution,
        as_uint8=as_uint8,
        rename=rename,
        clip=clip,
        final=final,
        viewer=viewer,
        overwrite=overwrite,
    )
    with MeasureTimer() as timer:
        failed = run_per_project(worker, paths, n_parallel, parallel_mode, "export")
    logger.info(f"Finished exporting all projects in {timer()}.")
    if failed:
        return exit_with_error()
    return None


def _export(
    path: PathLike,
    fmt: WriterMode,
    write_registered: bool,
    write_not_registered: bool,
    write_attached_images: bool | None,
    write_attached_shapes: bool | None,
    write_attached_points: bool | None,
    write_merged: bool,
    remove_merged: bool,
    original_size: bool,
    as_uint8: bool | None,
    rename: bool = False,
    clip: str = "ignore",
    final: bool = False,
    n_parallel: int = 1,
    viewer: bool = False,
    overwrite: bool = False,
    native_resolution: bool = False,
) -> tuple[PathLike, bool]:
    from image2image_reg.workflows.elastix import ElastixReg

    try:
        obj = ElastixReg.from_path(path)
        obj.set_logger()
        if obj.registration_pending:
            obj.check_registration()
            warning_msg(f"Project {obj.name} is not registered.")
            return path, False
        obj.write(
            fmt=fmt,
            write_registered=write_registered,
            write_not_registered=write_not_registered,
            write_attached_images=write_attached_images,
            write_attached_shapes=write_attached_shapes,
            write_attached_points=write_attached_points,
            write_merged=write_merged,
            remove_merged=remove_merged,
            to_original_size=original_size,
            write_native_resolution=native_resolution,
            as_uint8=as_uint8,
            rename=rename,
            clip=clip,
            n_parallel=n_parallel,
            overwrite=overwrite,
        )
        if final:
            obj.export_transforms(
                write_registered=write_registered,
                write_not_registered=write_not_registered,
                write_attached=write_attached_images,
                to_original_size=original_size,
            )
        if has_i2i and viewer:
            open_in_viewer(obj.project_dir)
        return path, True
    except Exception as exc:
        from koyo.system import reraise_exception_if_debug

        reraise_exception_if_debug(exc, f"Failed to export {path}.")
        return path, False


def _export_succeeded(path: PathLike, **kwargs: ty.Any) -> bool:
    """Run `_export` and return only whether it succeeded (`run_per_project` worker)."""
    return _export(path, **kwargs)[1]


@write_attached_
@write_not_registered_
@write_registered_
@original_size_
@project_path_multi_
@elastix.command("final", help_group="Execute", context_settings=ALLOW_EXTRA_ARGS)
def final_cmd(
    project_dir: ty.Sequence[str],
    original_size: bool,
    write_registered: bool = True,
    write_not_registered: bool = True,
    write_attached: bool = True,
) -> None:
    """Export final transformations."""
    final_runner(project_dir, original_size, write_registered, write_not_registered, write_attached)


def final_runner(
    paths: ty.Sequence[str],
    original_size: bool,
    write_registered: bool = True,
    write_not_registered: bool = True,
    write_attached: bool = True,
    gzip: bool = True,
) -> None:
    """Register images."""
    from image2image_reg.workflows import ElastixReg

    print_parameters(
        Parameter("Project directory", "-p/--project_dir", paths),
        Parameter("Original size", "-o/--original_size/-x/--no_original_size", original_size),
        Parameter("Write registered", "--write_registered/--no_write_registered", write_registered),
        Parameter("Write not-registered", "--write_not_registered/--no_write_not_registered", write_not_registered),
        Parameter("Write attached", "--write_attached/--no_write_attached", write_attached),
    )

    if not any([write_registered, write_not_registered, write_attached]):
        warning_msg("No output specified. Nothing to do.")
        return

    for path in paths:
        obj = ElastixReg.from_path(path)
        obj.set_logger()
        obj.export_transforms(
            write_registered=write_registered,
            write_not_registered=write_not_registered,
            write_attached=write_attached,
            to_original_size=original_size,
            gzip=gzip,
        )


@suffix_
@click.option(
    "-i/-I",
    "--inverse/--no_inverse",
    help="Apply inverse transformation to the modality.",
    is_flag=True,
    default=False,
    show_default=True,
)
@clip_
@pixel_size_opt_
@as_uint8_
@output_dir_current_
@click.option(
    "-t",
    "--transform_file",
    help="Path to the final transformation file (usually ends with <file>.elastix.json",
    type=click.Path(exists=True, resolve_path=True, file_okay=True, dir_okay=False),
    show_default=True,
    required=True,
)
@files_
@elastix.command("apply", aliases=["transform"], help_group="Execute", context_settings=ALLOW_EXTRA_ARGS)
def transform(
    files: ty.Sequence[str],
    transform_file: str,
    output_dir: str,
    as_uint8: bool | None,
    pixel_size: float | None,
    clip: str,
    inverse: bool,
    suffix: str,
) -> None:
    """Transform image, mask, points or GeoJSON data using transformation file."""
    transform_runner(files, transform_file, output_dir, as_uint8, pixel_size, clip, inverse, suffix)


def transform_runner(
    files: ty.Sequence[str],
    transform_file: str,
    output_dir: str,
    as_uint8: bool | None = None,
    pixel_size: float | None = None,
    clip: str = "ignore",
    inverse: bool = False,
    suffix: str = "_transformed",
) -> None:
    """Apply transformation."""
    from image2image_reg.workflows.transform import transform_elastix

    print_parameters(
        Parameter("Files to transform", "-f/--file", files),
        Parameter("Transformation file", "-t/--transform_file", transform_file),
        Parameter("Output directory", "-o/--output_dir", output_dir),
        Parameter("Write images as uint8", "--as_uint8/--no_as_uint8", as_uint8),
        Parameter("Pixel size", "-s/--pixel_size", pixel_size),
        Parameter("Clip", "--clip", clip),
        Parameter("Inverse", "-i/--inverse/-I/--no_inverse", inverse),
        Parameter("Suffix", "-S/--suffix", suffix),
    )

    written = transform_elastix(
        files,
        transform_file,
        output_dir,
        as_uint8=as_uint8,
        pixel_size=pixel_size,
        clip=clip,
        inverse=inverse,
        suffix=suffix,
    )
    if len(written) < len(files):
        logger.error(f"Could not transform {len(files) - len(written)} of {len(files)} files.")
        exit_with_error()


@click.option(
    "--all",
    "all_",
    help="Clear all results.",
    is_flag=True,
    default=False,
    show_default=True,
)
@click.option(
    "-o/-O",
    "--overlap/--no_overlap",
    help="Clear overlap.",
    is_flag=True,
    default=False,
    show_default=True,
)
@click.option(
    "-r/-R",
    "--progress/--no_progress",
    help="Clear progress.",
    is_flag=True,
    default=False,
    show_default=True,
)
@click.option(
    "-f/-F",
    "--final/--no_final",
    help="Clear final transformations.",
    is_flag=True,
    default=False,
    show_default=True,
)
@click.option(
    "-t/-T",
    "--transformations/--no_transformations",
    help="Clear transformations.",
    is_flag=True,
    default=False,
    show_default=True,
)
@click.option("-i/-I", "--image/--no_image", help="Clear images.", is_flag=True, default=False, show_default=True)
@click.option("-c/-C", "--cache/--no_cache", help="Clear cache.", is_flag=True, default=False, show_default=True)
@project_path_multi_
@elastix.command("clear", help_group="Execute", context_settings=ALLOW_EXTRA_ARGS)
def clear_cmd(
    project_dir: ty.Sequence[str],
    cache: bool,
    image: bool,
    transformations: bool,
    final: bool,
    progress: bool,
    overlap: bool,
    all_: bool,
) -> None:
    """Clear project data (cache/images/transformations/etc...)."""
    clear_runner(project_dir, cache, image, transformations, final, progress, overlap, all_)


def clear_runner(
    paths: ty.Sequence[str],
    cache: bool = False,
    image: bool = False,
    transformations: bool = False,
    final: bool = False,
    progress: bool = False,
    overlap: bool = False,
    all_: bool = False,
) -> None:
    """Register images."""
    from image2image_reg.workflows import ElastixReg

    if all_:
        cache = image = transformations = final = progress = overlap = True

    print_parameters(
        Parameter("Project directory", "-p/--project_dir", paths),
        Parameter("Clear cache", "--cache", cache),
        Parameter("Clear images", "--image", image),
        Parameter("Clear transformations", "--transformations", transformations),
        Parameter("Clear final transformations", "--final", final),
        Parameter("Clear progress", "--progress", progress),
        Parameter("Clear overlap", "--overlap", overlap),
    )

    with MeasureTimer() as timer:
        for path in paths:
            obj = ElastixReg.from_path(path)
            obj.set_logger()
            obj.clear(
                cache=cache,
                image=image,
                transformations=transformations,
                final=final,
                progress=progress,
                overlap=overlap,
            )
            logger.info(f"Finished clearing {path} in {timer(since_last=True)}")
    logger.info(f"Finished clearing all projects in {timer()}.")


@recursive_
@click.option(
    "-s",
    "--source_dir",
    help="Source directory where images/files should be searched for.",
    type=click.Path(exists=True, resolve_path=True, file_okay=False, dir_okay=True),
    show_default=True,
    required=True,
    multiple=True,
)
@project_path_multi_
@elastix.command("update", help_group="Execute", context_settings=ALLOW_EXTRA_ARGS)
def update_cmd(project_dir: list[str], source_dir: list[str], recursive: bool) -> None:
    """Update project paths (e.g after folder move)."""
    update_runner(project_dir, source_dir, recursive, valis=False)


def update_runner(
    paths: list[PathLike],
    source_dirs: list[PathLike],
    recursive: bool = False,
    valis: bool = False,
) -> None:
    """Register images."""
    from image2image_reg.workflows import ElastixReg, ValisReg

    print_parameters(
        Parameter("Project directory", "-p/--project_dir", paths),
        Parameter("Source directories", "-s/--source_dir", source_dirs),
        Parameter("Recursive", "-R/--recursive", recursive),
    )

    for path in paths:
        klass = ElastixReg if not valis else ValisReg
        klass.update_paths(path, source_dirs, recursive=recursive)
        try:
            obj = klass.from_path(path)
            obj.set_logger()
            obj.validate(allow_not_registered=True, require_paths=True)
        except ValueError:
            logger.exception(f"Failed to validate {path} after updating paths.")

