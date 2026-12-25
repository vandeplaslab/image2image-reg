"""Click utilities."""

from __future__ import annotations

import typing as ty
from functools import partial
from pathlib import Path

import click
from koyo.click import cli_parse_paths_sort, cli_parse_paths_sort_auto_glob, parse_paths, warning_msg
from koyo.system import is_installed
from koyo.timer import MeasureTimer
from koyo.typing import PathLike
from loguru import logger

from image2image_reg.enums import PreprocessingOptions

if ty.TYPE_CHECKING:
    from image2image_reg.models import Preprocessing


has_i2i = is_installed("image2image")


# noinspection PyUnusedLocal
def cli_parse_paths_in_order(ctx: click.Context, param: click.Parameter, value: ty.Sequence[str]) -> list[str]:
    """Expand glob patterns, keeping the paths in the order they were given; matches of one pattern are sorted.

    Used by the options that are paired with another option by position, e.g. `--image` and `--name`.
    """
    return [path for item in value for path in parse_paths([item], sort=True)]


# declare common options
ALLOW_EXTRA_ARGS = {"help_option_names": ["-h", "--help"], "ignore_unknown_options": True, "allow_extra_args": True}
viewer_ = click.option(
    "-V",
    "--viewer",
    help="Open results in viewer.",
    is_flag=True,
    default=False,
    show_default=True,
)
overwrite_ = click.option(
    "-O",
    "--overwrite",
    help="Overwrite existing data.",
    is_flag=True,
    default=False,
    show_default=True,
)
as_uint8_ = click.option(
    "-u/-U",
    "--as_uint8/--no_as_uint8",
    help="Downcast the image data format to uint8 which will substantially reduce the size of the files (unless it's"
    " already in uint8...).",
    is_flag=True,
    default=None,
    show_default=True,
)
native_resolution_ = click.option(
    "--native_resolution/--no_native_resolution",
    help="Also write registered source images at their native resolution.",
    is_flag=True,
    default=False,
    show_default=True,
)
original_size_ = click.option(
    "-o/-x",
    "--original_size/--no_original_size",
    help="Write images in their original size after applying transformations.",
    is_flag=True,
    default=True,
    show_default=True,
)
remove_merged_ = click.option(
    "-g/-G",
    "--remove_merged/--no_remove_merged",
    help="Remove written images that have been merged.",
    is_flag=True,
    default=True,
    show_default=True,
)
write_merged_ = click.option(
    "-m/-M",
    "--write_merged/--no_write_merged",
    help="Write merge images. Nothing will happen if merge modalities have not been specified.",
    is_flag=True,
    default=True,
    show_default=True,
)
write_not_registered_ = click.option(
    "-n/-N",
    "--write_not_registered/--no_write_not_registered",
    help="Write not-registered images.",
    is_flag=True,
    default=False,
    show_default=True,
)
write_attached_ = click.option(
    "-a/-A",
    "--write_attached/--no_write_attached",
    help="Write attached modalities.",
    is_flag=True,
    default=False,
    show_default=True,
)
write_attached_shapes_ = click.option(
    "write_attached_shapes",
    "--was/--no_was",
    help="Write attached shapes. If the argument is used, it will overwrite the `write_attached` option.",
    is_flag=True,
    default=None,
    show_default=True,
)
write_attached_points_ = click.option(
    "write_attached_points",
    "--wap/--no_wap",
    help="Write attached points. If the argument is used, it will overwrite the `write_attached` option.",
    is_flag=True,
    default=None,
    show_default=True,
)
write_attached_images_ = click.option(
    "write_attached_images",
    "--wai/--no_wai",
    help="Write attached images. If the argument is used, it will overwrite the `write_attached` option.",
    is_flag=True,
    default=None,
    show_default=True,
)
write_registered_ = click.option(
    "-r/-R",
    "--write_registered/--no_write_registered",
    help="Write registered images.",
    is_flag=True,
    default=False,
    show_default=True,
)
write_ = click.option(
    "-w/-W",
    "--write/--no_write",
    help="Write images to disk.",
    is_flag=True,
    default=True,
    show_default=True,
)
rename_ = click.option(
    "--rename/--no_rename",
    help="Rename modalities (e.g. imageA -> imageA_to_imageB).",
    is_flag=True,
    default=False,
    show_default=True,
)
clip_ = click.option(
    "--clip",
    help="Clip points/shapes outside of the image area.",
    type=click.Choice(["ignore", "clip", "part-remove", "remove"], case_sensitive=False),
    default="ignore",
    show_default=True,
    required=False,
)
fmt_ = click.option(
    "-f",
    "--fmt",
    help="Output format.",
    type=click.Choice(["ome-tiff"], case_sensitive=False),
    default="ome-tiff",
    show_default=True,
    required=False,
)
n_parallel_ = click.option(
    "-j",
    "--n_parallel",
    help="How many actions should be taken simultaneously.",
    type=click.IntRange(1, 24, clamp=True),
    show_default=True,
    default=1,
)
parallel_mode_ = click.option(
    "-P",
    "--parallel_mode",
    help="Parallel mode.",
    type=click.Choice(["inner", "outer"], case_sensitive=False),
    default="outer",
    show_default=True,
    required=False,
)
project_path_single_ = click.option(
    "-p",
    "--project_dir",
    help="Path to the registration project directory.",
    type=click.Path(exists=True, resolve_path=True, file_okay=False, dir_okay=True),
    show_default=True,
    required=True,
)
project_path_multi_ = click.option(
    "-p",
    "--project_dir",
    help="Path to the registration project directory.",
    type=click.UNPROCESSED,
    show_default=True,
    required=True,
    multiple=True,
    callback=cli_parse_paths_sort,
)
modality_multi_ = click.option(
    "-n",
    "--name",
    help="Name to be given to the specified image (modality).",
    type=click.STRING,
    show_default=True,
    multiple=True,
    required=True,
)
modality_single_ = click.option(
    "-n",
    "--name",
    help="Name of the image (modality).",
    type=click.STRING,
    show_default=True,
    required=True,
)
image_ = click.option(
    "-i",
    "--image",
    help="Path to the image(s) that should be co-registered.",
    type=click.UNPROCESSED,
    show_default=True,
    multiple=True,
    required=True,
    callback=cli_parse_paths_in_order,
)
files_ = click.option(
    "-f",
    "--files",
    help="Path to the image, shape (e.g. GeoJSON) or point files.",
    type=click.UNPROCESSED,
    show_default=True,
    multiple=True,
    required=True,
    callback=cli_parse_paths_sort_auto_glob,
)
_output_dir = partial(
    click.option,
    "-o",
    "--output_dir",
    help="Output directory where the project should be saved to.",
    type=click.Path(exists=True, resolve_path=True, file_okay=False, dir_okay=True),
    show_default=True,
    required=True,
)
output_dir_ = _output_dir()
output_dir_current_ = _output_dir(default=".")
pixel_size_opt_ = click.option(
    "-s",
    "--pixel_size",
    help="Pixel size in micrometers.",
    type=click.FLOAT,
    show_default=True,
    required=False,
    default=None,
)
add_pixel_size_ = click.option(
    "-s",
    "--pixel_size",
    help="Pixel size in micrometers, used instead of the one stored in the image. Give one for all images or one per"
    " image.",
    type=click.FloatRange(min=0, min_open=True),
    show_default=True,
    multiple=True,
    required=False,
)
attach_to_ = click.option(
    "-a",
    "--attach_to",
    help="Name of the modality to which the attachment should be added.",
    type=click.STRING,
    show_default=True,
    multiple=False,
    required=True,
)
attach_image_ = click.option(
    "-i",
    "--image",
    help="Path to image file that should be attached to the <attach_to> modality.",
    type=click.UNPROCESSED,
    show_default=True,
    multiple=True,
    required=True,
    callback=cli_parse_paths_in_order,
)
_attach_file = partial(
    click.option,
    "-f",
    "--file",
    type=click.UNPROCESSED,
    show_default=True,
    multiple=True,
    required=True,
    callback=cli_parse_paths_sort,
)
attach_points_ = _attach_file(
    help="Path to points file (csv/tsv/txt) that should be attached to the <attach_to> modality.",
)
attach_shapes_ = _attach_file(help="Path to GeoJSON file that should be attached to the <attach_to> modality.")
merge_ = click.option(
    "--merge/--no_merge",
    help="Merge modalities once co-registered.",
    is_flag=True,
    default=True,
    show_default=True,
)
cache_ = click.option(
    "--cache/--no_cache",
    help="Cache pre-processed images to speed things up in case you must redo something.",
    is_flag=True,
    default=True,
    show_default=True,
)
auto_ = click.option(
    "--auto",
    help="Automatically add all modalities inside a project.",
    is_flag=True,
    default=None,
    show_default=True,
)
merge_modality_ = click.option(
    "-m",
    "--modality",
    help="Name of the modality that should be merged.",
    type=click.STRING,
    show_default=True,
    multiple=True,
    required=False,
    default=None,
)
preprocessing_ = click.option(
    "-P",
    "--preprocessing",
    help="Kind of pre-processing that will be applied to the specified modality.",
    type=click.Choice(PreprocessingOptions, case_sensitive=False),
    default=["basic"],
    show_default=True,
    required=False,
    multiple=True,
)
suffix_ = click.option(
    "-S",
    "--suffix",
    help="Suffix appended to the filename.",
    type=click.STRING,
    show_default=True,
    default="_transformed",
    multiple=False,
    required=True,
)
recursive_ = click.option(
    "-R",
    "--recursive",
    help="Recursively search for paths.",
    is_flag=True,
    default=False,
    show_default=True,
)


# noinspection PyUnusedLocal
def arg_split_bbox(ctx, param, value):
    """Split arguments."""
    if value is None:
        return None
    args = [int(arg.strip()) for arg in value.split(",")]
    if len(args) != 4:
        raise click.BadParameter("Bounding box must have 4 values", ctx=ctx, param=param)
    return args


def has_light_background(path: PathLike) -> bool:
    """Return whether an image is an RGB image with a light background, such as a brightfield slide."""
    import numpy as np
    from image2image_io.readers import get_simple_reader

    reader = get_simple_reader(path)
    if not reader.is_rgb:
        return False
    pixels = np.asarray(reader.pyramid[-1])
    limit = np.iinfo(pixels.dtype).max if np.issubdtype(pixels.dtype, np.integer) else pixels.max()
    # most of a slide is background, or tissue that is nearly as light
    return bool(np.median(pixels) > limit / 2)


def get_preprocessing(
    preprocessing: str | None,
    affine: str | None = None,
    method: str | None = None,
) -> Preprocessing | None:
    """Get a pre-processing object."""
    from image2image_reg.enums import ImageType
    from image2image_reg.models.preprocessing import IMAGE_TYPE_ALIASES, Preprocessing

    image_type = IMAGE_TYPE_ALIASES.get(preprocessing) if preprocessing else None
    if image_type == ImageType.DARK:
        pre = Preprocessing.fluorescence()
    elif image_type == ImageType.LIGHT:
        pre = Preprocessing.brightfield()
    elif preprocessing == "basic":
        pre = Preprocessing.basic()
    elif preprocessing == "postaf":
        pre = Preprocessing.postaf()
    elif preprocessing == "pas":
        pre = Preprocessing.pas()
    elif preprocessing == "he":
        pre = Preprocessing.he()
    elif preprocessing == "mip":
        pre = Preprocessing.dapi()
    else:
        pre = None
    if pre and affine:
        if affine and not Path(affine).suffix == ".json":
            raise ValueError("Affine must be a JSON file.")
        # will be automatically converted to a numpy array
        pre.affine = affine  # type: ignore[assignment]
    if pre is None:
        return None
    if method == "auto":
        if image_type == ImageType.DARK:
            pre.method = "MaxIntensityProjection"
        elif image_type == ImageType.LIGHT:
            pre.method = "ColorfulStandardizer"
        else:
            pre.method = "I2RegPreprocessor"
    elif method is not None:
        pre.method = method
    return pre


def set_logger(verbosity: float, no_color: bool, log: PathLike | None = None) -> None:
    """Setup logger."""
    from koyo.logging import get_loguru_config, set_loguru_env, set_loguru_log

    level = verbosity * 10
    level, fmt, colorize, enqueue = get_loguru_config(level, no_color=no_color)  # type: ignore[assignment]
    set_loguru_env(fmt, level, colorize, enqueue)  # type: ignore[arg-type]
    set_loguru_log(level=level.upper(), no_color=no_color, logger=logger)  # type: ignore[attr-defined]
    [logger.enable(module) for module in ["koyo", "image2image_reg", "image2image_io"]]
    logger.debug(f"Activated logger with level '{level}'.")
    if log:
        set_loguru_log(
            log,
            level=level.upper(),  # type: ignore[attr-defined]
            enqueue=enqueue,
            colorize=False,
            no_color=True,
            catch=True,
            diagnose=True,
            logger=logger,
            remove=False,
        )


def normalize_write_attached(
    write_attached: bool,
    write_attached_images: bool | None = None,
    write_attached_shapes: bool | None = None,
    write_attached_points: bool | None = None,
) -> tuple[bool, bool | None, bool | None, bool | None]:
    """Resolve `--write_attached` against the per-kind `--wai/--was/--wap` flags.

    Any explicit per-kind flag disables `write_attached`; otherwise `write_attached` turns all kinds on.

    Returns
    -------
    tuple
        `(write_attached, write_attached_images, write_attached_shapes, write_attached_points)`.
    """
    if any(v is not None for v in [write_attached_images, write_attached_shapes, write_attached_points]):
        write_attached = False
    if write_attached:
        write_attached_images = write_attached_shapes = write_attached_points = True
    return write_attached, write_attached_images, write_attached_shapes, write_attached_points


def _run_project(worker: ty.Callable[..., ty.Any], path: PathLike, n_parallel: int) -> tuple[PathLike, bool]:
    """Run `worker` on one project; a raised exception or a `False` return value counts as failure."""
    from koyo.system import reraise_exception_if_debug

    try:
        return path, worker(path, n_parallel=n_parallel) is not False
    except Exception as exc:
        reraise_exception_if_debug(exc, f"Failed to process {path}.")
        return path, False


def run_per_project(
    worker: ty.Callable[..., ty.Any],
    paths: ty.Sequence[PathLike],
    n_parallel: int,
    parallel_mode: str,
    action: str,
) -> list[PathLike]:
    """Run `worker` once per project, either serially or in outer-parallel mode.

    Parameters
    ----------
    worker : Callable
        Called as `worker(path, n_parallel=...)`; bind any other arguments by keyword with `functools.partial`.
        It fails by raising or by returning `False`.
    paths : Sequence[PathLike]
        Project paths.
    n_parallel : int
        Number of parallel actions. In outer-parallel mode each worker gets `n_parallel=1`.
    parallel_mode : str
        `"outer"` runs projects in parallel (when there is more than one), anything else runs them serially.
    action : str
        Verb used in the failure summary, e.g. "register".

    Returns
    -------
    list[PathLike]
        Projects that failed. One failing project does not stop the others.
    """
    from koyo.system import IS_MAC
    from mpire import WorkerPool
    from mpire.context import DEFAULT_START_METHOD

    failed: list[PathLike] = []
    with MeasureTimer() as timer:

        def _collect(path: PathLike, success: bool) -> None:
            log_func = logger.info if success else logger.error
            log_func(f"Finished processing {path} in {timer(since_last=True)}")
            if not success:
                failed.append(path)

        if n_parallel > 1 and len(paths) > 1 and parallel_mode == "outer":
            logger.trace(f"Running {n_parallel} actions in parallel.")
            # mpire forks by default (ignoring `set_start_method`), which crashes the workers on macOS
            with WorkerPool(n_parallel, start_method="spawn" if IS_MAC else DEFAULT_START_METHOD) as pool:
                # each job is only (path, n_parallel); everything else is bound to `worker` by keyword
                jobs = [(path, 1) for path in paths]
                for path, success in pool.imap(partial(_run_project, worker), jobs):
                    _collect(path, success)
        else:
            for path in paths:
                _collect(*_run_project(worker, path, n_parallel))
    if failed:
        failed_paths = "\n- ".join(str(path) for path in failed)
        logger.error(f"Failed to {action} the following projects:\n- {failed_paths}")
    return failed


def open_in_viewer(project_dir: PathLike) -> None:
    """Open registered images in i2i-viewer."""
    try:
        from image2image.main import run
    except ImportError:
        warning_msg("image2image is not installed. Cannot open viewer.")
        return

    image_dir = Path(project_dir) / "Images"
    if not image_dir.exists() or len(list(image_dir.glob("*.ome.tiff"))) == 0:
        warning_msg(f"No images found in {image_dir}. Cannot open viewer.")
        return
    run(tool="viewer", image_dir=image_dir)
