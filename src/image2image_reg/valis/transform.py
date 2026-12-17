"""Apply a `image2image_valis` registration to images, points and shapes of an image2image-reg project.

Coordinates: image2image-reg puts the centre of pixel [r, c] at (c, r), while `image2image_valis` puts it at
(c + 0.5, r + 0.5). Points are shifted by half a pixel on the way in and out (see `transform_xy`).
"""

from __future__ import annotations

import typing as ty
from pathlib import Path

import numpy as np
from koyo.typing import PathLike
from loguru import logger
from tqdm import tqdm

from image2image_reg.enums import ValisCrop, ValisInterpolation
from image2image_reg.utils.utilities import make_new_name
from image2image_reg.valis.utilities import get_crop, get_slide_name

if ty.TYPE_CHECKING:
    from image2image_valis.project import Project

_INTERPOLATION = {"linear": "linear", "bicubic": "cubic", "cubic": "cubic", "nearest": "nearest"}


def transform_xy(
    project: Project,
    name: str,
    xy: np.ndarray,
    crop: str | bool | ValisCrop | None = None,
    non_rigid: bool = True,
) -> np.ndarray:
    """Move (N, 2) full-resolution pixel positions of a slide into the registered image.

    Both input and output use the image2image-reg convention (centre of pixel [r, c] at (c, r)); the output is in
    pixels of the registered image as written by `transform_registered_image` with the same `crop`.
    """
    from image2image_valis.pipeline import warp_points

    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    return warp_points(project, name, xy + 0.5, crop=get_crop(crop), non_rigid=non_rigid) - 0.5


def transform_points(
    project: Project,
    source_path: PathLike,
    x: np.ndarray,
    y: np.ndarray,
    crop: str | bool | ValisCrop | None = None,
    non_rigid: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform full-resolution pixel coordinates of the slide at `source_path` into the registered image."""
    xy = transform_xy(project, get_slide_name(source_path), np.c_[x, y], crop=crop, non_rigid=non_rigid)
    return xy[:, 0], xy[:, 1]


def _pixel_sizes(project: Project, name: str, source_pixel_size: float) -> tuple[bool, float, float]:
    """Return whether coordinates are in pixels and the source and target pixel sizes.

    A pixel size of 1.0 means that the coordinates are physical (um) and the pixel sizes of the slide and of the
    registered image are used to convert them; any other value means that the coordinates are in pixels.
    """
    is_px = source_pixel_size != 1.0
    if is_px:
        return True, source_pixel_size, source_pixel_size
    source = project.slide(name).pixel_size_um or 1.0
    return False, source, project.output_pixel_size_um() or source


def transform_registered_image(
    project: Project,
    output_dir: PathLike,
    interp_method: str | ValisInterpolation = "bicubic",
    crop: str | bool | ValisCrop | None = None,
    non_rigid: bool = True,
    pyramid: int = 0,
    as_uint8: bool | None = None,
    rename: bool = True,
    tile_size: int = 512,
    path_to_name_map: dict[Path, str] | None = None,
    overwrite: bool = False,
    paths: list[PathLike] | None = None,
) -> list[Path]:
    """Warp registered slides and write them as OME-TIFF files.

    Parameters
    ----------
    project : Project
        Registered `image2image_valis` project.
    output_dir : PathLike
        Output directory.
    interp_method : str
        `linear`, `bicubic` or `nearest`.
    crop : str | bool
        Crop of the registered image (`reference`, `overlap`, None or True for the project setting, False for none).
    non_rigid : bool
        Apply the non-rigid part of the registration.
    pyramid : int
        Pyramid level to warp.
    as_uint8 : bool | None
        Not supported by image2image-valis; images keep their data type (a warning is logged when True).
    rename : bool
        Name files `<modality>_to_<reference>_registered.ome.tiff` (needs `path_to_name_map`).
    tile_size : int
        Tile size of the OME-TIFF.
    path_to_name_map : dict[Path, str] | None
        Modality name by image path.
    overwrite : bool
        Overwrite existing files.
    paths : list[PathLike] | None
        Images to write; all slides of the project by default.

    Returns
    -------
    list[Path]
        Written files.
    """
    from image2image_valis.pipeline import warp_slide

    if as_uint8:
        logger.warning("Writing images as uint8 is not supported by image2image-valis; images keep their data type.")
    output_dir = Path(output_dir)
    path_to_name_map = {Path(k).resolve(): v for k, v in (path_to_name_map or {}).items()}
    sources = (
        [Path(p).resolve() for p in paths] if paths is not None else [project.slide_path(n) for n in project.order]
    )
    ref_path = project.slide_path(project.reference)
    ref_name = path_to_name_map.get(ref_path, project.reference)

    files = []
    for path in sources:
        name = get_slide_name(path)
        if rename and path_to_name_map:
            filename = make_new_name(path_to_name_map.get(path, name), ref_name)
        else:
            filename = f"{name}.ome.tiff"
        output_filename = output_dir / filename
        if output_filename.exists() and not overwrite:
            logger.trace(f"File {output_filename} already exists. Moving on...")
            continue
        logger.trace(f"Transforming {name}...")
        files.append(
            warp_slide(
                project,
                name,
                output_filename,
                level=pyramid,
                crop=get_crop(crop),
                non_rigid=non_rigid,
                interpolation=_INTERPOLATION[interp_method],
                tile_size=tile_size,
                overwrite=overwrite,
            )
        )
    return files


def transform_attached_image(
    project: Project,
    source_path: PathLike,
    paths: list[PathLike],
    output_dir: PathLike,
    interp_method: str | ValisInterpolation = "bicubic",
    crop: str | bool | ValisCrop | None = None,
    non_rigid: bool = True,
    pyramid: int = 0,
    as_uint8: bool | None = None,
    rename: bool = True,
    tile_size: int = 512,
    path_to_name_map: dict[Path, str] | None = None,
    overwrite: bool = False,
) -> list[Path]:
    """Warp images attached to the slide at `source_path` with its transform and write them as OME-TIFF files.

    The attached images must cover the same area as the slide they are attached to. Other parameters are as in
    `transform_registered_image`.
    """
    from image2image_valis.io import get_reader
    from image2image_valis.pipeline import warp_slide

    if as_uint8:
        logger.warning("Writing images as uint8 is not supported by image2image-valis; images keep their data type.")
    output_dir = Path(output_dir)
    path_to_name_map = {Path(k).resolve(): v for k, v in (path_to_name_map or {}).items()}
    name = get_slide_name(source_path)
    ref_name = path_to_name_map.get(project.slide_path(project.reference), project.reference)

    files = []
    for path in tqdm(paths, desc="Transforming attached images"):
        path = Path(path).resolve()
        attached_name = get_slide_name(path)
        if rename and path_to_name_map:
            filename = make_new_name(path_to_name_map.get(path, attached_name), ref_name)
        else:
            filename = f"{attached_name}.ome.tiff"
        output_filename = output_dir / filename
        if output_filename.exists() and not overwrite:
            logger.trace(f"File {output_filename} already exists. Moving on...")
            continue
        logger.trace(f"Transforming {path} with the transform of {name}...")
        files.append(
            warp_slide(
                project,
                name,
                output_filename,
                level=pyramid,
                crop=get_crop(crop),
                non_rigid=non_rigid,
                interpolation=_INTERPOLATION[interp_method],
                reader=get_reader(path),
                tile_size=tile_size,
                overwrite=overwrite,
            )
        )
    return files


def transform_attached_points(
    project: Project,
    attach_to: PathLike,
    paths: list[PathLike],
    output_dir: PathLike,
    source_pixel_size: float,
    crop: str | bool | ValisCrop | None = None,
    non_rigid: bool = True,
    suffix: str = "_previous",
    overwrite: bool = False,
) -> list[Path]:
    """Transform point files (csv/tsv/txt/parquet) attached to the slide at `attach_to`.

    The original coordinates are kept in columns with `suffix` appended to their name.
    """
    import polars as pl
    from image2image_io.readers.points_reader import read_points
    from image2image_io.utils.utilities import get_column_name

    from image2image_reg.utils.transform_utils import _replace_column

    name = get_slide_name(attach_to)
    is_px, source_pixel_size, target_pixel_size = _pixel_sizes(project, name, source_pixel_size)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if suffix == "_transformed":  # the suffixed columns hold the original coordinates (as in the upstream version)
        suffix = "_original"

    paths_ = []
    for path in tqdm(paths, desc=f"Transforming points attached to {name}"):
        path = Path(path)
        output_path = output_dir / path.name
        if output_path.exists() and not overwrite:
            logger.trace(f"File {output_path} already exists. Moving on...")
            continue

        df = read_points(path, return_df=True)
        x_key = get_column_name(df, ["x", "x_location", "x_centroid", "x:x", "vertex_x"])
        y_key = get_column_name(df, ["y", "y_location", "y_centroid", "y:y", "vertex_y"])
        if x_key not in df.columns or y_key not in df.columns:
            raise ValueError(f"Invalid columns: {df.columns}")
        df = df.with_columns(pl.col(x_key).cast(pl.Float64), pl.col(y_key).cast(pl.Float64))

        xy = np.c_[df[x_key].to_numpy(), df[y_key].to_numpy()]
        if not is_px:
            xy = xy / source_pixel_size
        xy = transform_xy(project, name, xy, crop=crop, non_rigid=non_rigid)
        if not is_px:
            xy = xy * target_pixel_size
        df = _replace_column(df, xy[:, 0], xy[:, 1], x_key, y_key, suffix, replace=True)

        if path.suffix in [".csv", ".txt", ".tsv"]:
            df.write_csv(output_path, separator="," if path.suffix == ".csv" else "\t")
        elif path.suffix == ".parquet":
            df.write_parquet(output_path)
        else:
            raise ValueError(f"Invalid file extension: {path.suffix}")
        paths_.append(output_path)
    return paths_


def transform_attached_shapes(
    project: Project,
    attach_to: PathLike,
    paths: list[PathLike],
    output_dir: PathLike,
    source_pixel_size: float,
    crop: str | bool | ValisCrop | None = None,
    non_rigid: bool = True,
    overwrite: bool = False,
    suffix: str = "_previous",
) -> list[Path]:
    """Transform GeoJSON files attached to the slide at `attach_to`; outputs are named `<stem><suffix><ext>`."""
    from image2image_io.readers.shapes_reader import ShapesReader
    from image2image_valis.transform import warp_geojson
    from koyo.json import write_json_data

    name = get_slide_name(attach_to)
    is_px, source_pixel_size, target_pixel_size = _pixel_sizes(project, name, source_pixel_size)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def _transform(xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float64)
        if not is_px:
            xy = xy / source_pixel_size
        xy = transform_xy(project, name, xy, crop=crop, non_rigid=non_rigid)
        return xy if is_px else xy * target_pixel_size

    paths_ = []
    for path in tqdm(paths, desc=f"Transforming shapes attached to {name}"):
        path = Path(path)
        output_path = output_dir / f"{path.stem}{suffix}{path.suffix}"
        if output_path.exists() and not overwrite:
            logger.trace(f"File {output_path} already exists. Moving on...")
            continue
        geojson_data = warp_geojson(ShapesReader(path).geojson_data, _transform)
        write_json_data(output_path, geojson_data, compress=True, check_existing=False)
        paths_.append(output_path)
    return paths_


def merge_registered_images(
    project: Project,
    output_path: PathLike,
    paths: list[PathLike],
    crop: str | bool | ValisCrop | None = None,
    non_rigid: bool = True,
    pyramid: int = 0,
    tile_size: int = 512,
    overwrite: bool = False,
) -> Path:
    """Warp registered slides and write their channels into one OME-TIFF (all must share one data type)."""
    from image2image_valis.pipeline import merge_slides

    return merge_slides(
        project,
        output_path,
        names=[get_slide_name(p) for p in paths],
        level=pyramid,
        crop=get_crop(crop),
        non_rigid=non_rigid,
        tile_size=tile_size,
        overwrite=overwrite,
    )
