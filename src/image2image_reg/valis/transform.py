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
    import polars as pl
    from image2image_valis.io import SlideReader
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


def _registered_size(project: Project, name: str, crop: str | bool | ValisCrop | None, non_rigid: bool) -> np.ndarray:
    """Return the (width, height) in pixels of the registered image of a slide."""
    height, width = project.bind(name, crop=get_crop(crop), non_rigid=non_rigid).out_shape_rc
    return np.array([width, height])


def _clip_xy(xy: np.ndarray, clip: str, size: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Clip (N, 2) registered pixel positions to an image of `size` (width, height).

    Returns the positions and, for the modes that remove points, a mask of those inside of the image (otherwise None).
    """
    if clip == "ignore":
        return xy, None
    if clip == "clip":
        return np.clip(xy, 0, size - 1), None
    if clip in ("remove", "part-remove"):
        # rounding keeps points on the image edge inside of it despite floating point errors of the transform
        rounded = np.round(xy, 6)
        return xy, ((rounded >= 0) & (rounded <= size)).all(axis=1)
    raise ValueError(f"Invalid clip value: {clip}")


def _filter_points(df: pl.DataFrame, inside: np.ndarray, clip: str, x_key: str) -> pl.DataFrame:
    """Remove the points that are not `inside` of the registered image.

    When the points outline shapes (`vertex_x` coordinates with several rows per cell/shape), `remove` drops every shape
    that is partly outside and `part-remove` drops the shapes that are left with fewer than 3 points. Other points are
    removed one by one, even if they are labelled with a cell (e.g. transcripts).
    """
    import polars as pl

    df = df.with_columns(pl.Series("__inside__", inside))
    keep = pl.col("__inside__")
    group_by = None
    if x_key == "vertex_x":
        group_by = next((key for key in ("cell", "cell_id", "shape", "shape_name") if key in df.columns), None)
    if group_by is not None and df[group_by].n_unique() != len(df):
        all_inside = keep.all().over(group_by)
        keep = all_inside if clip == "remove" else all_inside | (keep & (keep.sum().over(group_by) > 2))
    kept = df.filter(keep).drop("__inside__")
    if len(kept) != len(df):
        logger.warning(f"Removed {len(df) - len(kept):,} points outside of the image - {len(kept):,} were kept.")
    return kept


def _clip_coordinates(geometry_type: str, coordinates: list, clip: str, size: np.ndarray) -> list | None:
    """Clip coordinates of a GeoJSON geometry (in registered pixels); None when nothing valid is left."""
    if geometry_type == "Point":
        points = _clip_coordinates("MultiPoint", [coordinates], clip, size)
        return points[0] if points else None
    if geometry_type in ("MultiPolygon", "MultiLineString"):
        part_type = geometry_type.removeprefix("Multi")
        parts = [_clip_coordinates(part_type, part, clip, size) for part in coordinates]
        return [part for part in parts if part is not None] or None
    if geometry_type == "Polygon":
        rings = [_clip_coordinates("Ring", ring, clip, size) for ring in coordinates]
        if not rings or rings[0] is None:  # the exterior was removed
            return None
        return [ring for ring in rings if ring is not None]

    # MultiPoint, LineString or a polygon ring
    if not coordinates:
        return None
    xy = np.array([position[:2] for position in coordinates], dtype=np.float64)
    xy, inside = _clip_xy(xy, clip, size)
    if inside is None:
        return [[float(x), float(y), *position[2:]] for (x, y), position in zip(xy, coordinates, strict=True)]
    if inside.all():
        return coordinates
    if clip == "remove":
        return None
    kept = [position for position, keep in zip(coordinates, inside, strict=True) if keep]
    if geometry_type == "Ring":
        if kept and kept[0] != kept[-1]:
            kept.append(kept[0])
        return kept if len(kept) > 3 else None
    return kept if len(kept) >= (2 if geometry_type == "LineString" else 1) else None


def _clip_geometry(geometry: dict | None, clip: str, size: np.ndarray) -> dict | None:
    """Clip a GeoJSON geometry (in registered pixels); None when nothing valid is left."""
    if geometry is None:
        return None
    if geometry["type"] == "GeometryCollection":
        parts = [_clip_geometry(part, clip, size) for part in geometry["geometries"]]
        parts = [part for part in parts if part is not None]
        return {**geometry, "geometries": parts} if parts else None
    coordinates = _clip_coordinates(geometry["type"], geometry["coordinates"], clip, size)
    return None if coordinates is None else {**geometry, "coordinates": coordinates}


def _clip_features(features: list[dict], clip: str, size: np.ndarray) -> list[dict]:
    """Clip GeoJSON features (in registered pixels) and drop those that end up empty."""
    if clip == "ignore":
        return features
    clipped = [{**feature, "geometry": _clip_geometry(feature["geometry"], clip, size)} for feature in features]
    kept = [feature for feature in clipped if feature["geometry"] is not None]
    if len(kept) != len(features):
        logger.warning(f"Removed {len(features) - len(kept):,} shapes outside of the image - {len(kept):,} were kept.")
    return kept


class _Uint8Reader:
    """Wrap a `SlideReader` so that every channel is rescaled from its full-resolution min/max to 0-255."""

    def __init__(self, reader: SlideReader, block_size: int = 2048) -> None:
        self._reader = reader
        self.dtype = np.dtype(np.uint8)
        height, width = reader.level_shapes_rc[0]
        low, high = np.inf, -np.inf
        for y in range(0, height, block_size):
            for x in range(0, width, block_size):
                block = reader.read_region(0, x, y, min(block_size, width - x), min(block_size, height - y))
                # fmin/fmax ignore missing (NaN) values
                low = np.fmin(low, np.fmin.reduce(block, axis=(0, 1)))
                high = np.fmax(high, np.fmax.reduce(block, axis=(0, 1)))
        self._low = np.asarray(low, dtype=np.float64)
        span = np.asarray(high, dtype=np.float64) - self._low
        self._scale = np.divide(255.0, span, out=np.zeros_like(span), where=span > 0)

    def __getattr__(self, name: str) -> ty.Any:
        return getattr(self._reader, name)

    def read_region(self, level: int, x: int, y: int, width: int, height: int) -> np.ndarray:
        """Read a region of a level as uint8."""
        block = self._reader.read_region(level, x, y, width, height)
        rescaled = np.nan_to_num((block.astype(np.float64) - self._low) * self._scale)
        return np.clip(np.rint(rescaled), 0, 255).astype(np.uint8)


def _as_uint8_reader(reader: SlideReader, as_uint8: bool | None) -> SlideReader:
    """Return a reader that gives uint8 pixels if requested and the image is not uint8 already."""
    if not as_uint8 or np.dtype(reader.dtype) == np.uint8:
        return reader
    return ty.cast("SlideReader", _Uint8Reader(reader))


def _can_write(output_path: Path, source_path: PathLike, overwrite: bool, protected: ty.Collection[Path] = ()) -> bool:
    """Return whether an output should be written.

    The file it is made from and the `protected` files (resolved paths) are never overwritten.
    """
    if not output_path.exists():
        return True
    resolved = output_path.resolve()
    if resolved == Path(source_path).resolve() or resolved in protected:
        logger.warning(f"Not writing '{output_path}' as it would overwrite a source file.")
        return False
    if not overwrite:
        logger.trace(f"File {output_path} already exists. Moving on...")
    return overwrite


def _native_downsample(project: Project, name: str) -> float | None:
    """Return the pixel size of a slide relative to the registered image; None when there is nothing to write."""
    native, registered = project.slide(name).pixel_size_um, project.output_pixel_size_um()
    if not native or not registered:
        logger.warning(f"Cannot export {name} at native resolution as the pixel size is not known.")
        return None
    if np.isclose(native, registered, rtol=1e-9, atol=1e-12):
        logger.trace(f"Skipping redundant native-resolution export for {name}; pixel sizes match.")
        return None
    return native / registered


def _warp_native(
    project: Project,
    name: str,
    path: Path,
    reader: SlideReader,
    downsample: float,
    crop: str | None,
    non_rigid: bool,
    **writer_kws: ty.Any,
) -> Path:
    """Warp a slide like `warp_slide`, with an output pixel size that is `downsample` times that of the reference."""
    from image2image_valis.io import warp_and_write

    bound = project.bind(name, reader.level_shapes_rc[0], downsample=downsample, crop=crop, non_rigid=non_rigid)
    # as in `warp_slide`: white outside of brightfield images, 0 otherwise
    fill = np.iinfo(reader.dtype).max if reader.is_rgb and np.issubdtype(reader.dtype, np.integer) else 0
    pixel_size = project.output_pixel_size_um(downsample)
    return warp_and_write(reader, bound, path, fill=fill, pixel_size_um=pixel_size, **writer_kws)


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
    write_native_resolution: bool = False,
    protected: ty.Collection[Path] = (),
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
        Rescale each channel to 0-255 and write uint8 images; otherwise images keep their data type.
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
    write_native_resolution : bool
        Also write `<name>_native.ome.tiff` at the pixel size of the source image, when it is known and differs from
        the pixel size of the registered image.
    protected : Collection[Path]
        Resolved paths of files that are never overwritten, e.g. the other inputs of the project.

    Returns
    -------
    list[Path]
        Written files.
    """
    from image2image_valis.pipeline import warp_slide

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
        native_filename = output_dir / f"{filename.removesuffix('.ome.tiff')}_native.ome.tiff"
        write = _can_write(output_filename, path, overwrite, protected)
        downsample = _native_downsample(project, name) if write_native_resolution else None
        write_native = downsample is not None and _can_write(native_filename, path, overwrite, protected)
        if not write and not write_native:
            continue
        reader = _as_uint8_reader(project.open_reader(name), as_uint8)
        kws = {
            "crop": get_crop(crop),
            "non_rigid": non_rigid,
            "interpolation": _INTERPOLATION[interp_method],
            "reader": reader,
            "tile_size": tile_size,
            "overwrite": overwrite,
        }
        if write:
            logger.trace(f"Transforming {name}...")
            files.append(warp_slide(project, name, output_filename, level=pyramid, **kws))
        if write_native:
            logger.trace(f"Transforming {name}... (native resolution)")
            files.append(_warp_native(project, name, native_filename, downsample=downsample, **kws))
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
    name_suffix: str = "",
    protected: ty.Collection[Path] = (),
) -> list[Path]:
    """Warp images attached to the slide at `source_path` with its transform and write them as OME-TIFF files.

    The attached images must cover the same area as the slide they are attached to. `name_suffix` is added to the name
    of files that are not renamed. Other parameters are as in `transform_registered_image`.
    """
    from image2image_valis.io import get_reader
    from image2image_valis.pipeline import warp_slide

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
            filename = f"{attached_name}{name_suffix}.ome.tiff"
        output_filename = output_dir / filename
        if not _can_write(output_filename, path, overwrite, protected):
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
                reader=_as_uint8_reader(get_reader(path), as_uint8),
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
    clip: str = "ignore",
    name_suffix: str = "",
    protected: ty.Collection[Path] = (),
) -> list[Path]:
    """Transform point files (csv/tsv/txt/parquet) attached to the slide at `attach_to`.

    The original coordinates are kept in columns with `suffix` appended to their name; `name_suffix` is appended to the
    name of the file. `clip` (`ignore`, `clip`, `remove` or `part-remove`) sets what happens to points outside of the
    registered image. The `protected` files (resolved paths) are never overwritten.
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

    size = _registered_size(project, name, crop, non_rigid)
    paths_ = []
    for path in tqdm(paths, desc=f"Transforming points attached to {name}"):
        path = Path(path)
        output_path = output_dir / f"{path.stem}{name_suffix}{path.suffix}"
        if not _can_write(output_path, path, overwrite, protected):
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
        xy, inside = _clip_xy(xy, clip, size)
        if not is_px:
            xy = xy * target_pixel_size
        df = _replace_column(df, xy[:, 0], xy[:, 1], x_key, y_key, suffix, replace=True)
        if inside is not None:
            df = _filter_points(df, inside, clip, x_key)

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
    clip: str = "ignore",
    protected: ty.Collection[Path] = (),
) -> list[Path]:
    """Transform GeoJSON files attached to the slide at `attach_to`; outputs are named `<stem><suffix><ext>`.

    `clip` (`ignore`, `clip`, `remove` or `part-remove`) sets what happens to shapes outside of the registered image.
    The `protected` files (resolved paths) are never overwritten.
    """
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
        return transform_xy(project, name, xy, crop=crop, non_rigid=non_rigid)

    size = _registered_size(project, name, crop, non_rigid)
    paths_ = []
    for path in tqdm(paths, desc=f"Transforming shapes attached to {name}"):
        path = Path(path)
        output_path = output_dir / f"{path.stem}{suffix}{path.suffix}"
        if not _can_write(output_path, path, overwrite, protected):
            continue
        geojson_data = _clip_features(warp_geojson(ShapesReader(path).geojson_data, _transform), clip, size)
        if not is_px:
            geojson_data = warp_geojson(geojson_data, lambda xy: xy * target_pixel_size)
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
    as_uint8: bool | None = None,
) -> Path:
    """Warp registered slides and write their channels into one OME-TIFF.

    All images must share one data type, unless they are rescaled to 0-255 with `as_uint8`.
    """
    from image2image_valis.pipeline import merge_slides

    names = [get_slide_name(p) for p in paths]
    return merge_slides(
        project,
        output_path,
        names=names,
        readers={name: _as_uint8_reader(project.open_reader(name), as_uint8) for name in names},
        level=pyramid,
        crop=get_crop(crop),
        non_rigid=non_rigid,
        tile_size=tile_size,
        overwrite=overwrite,
    )
