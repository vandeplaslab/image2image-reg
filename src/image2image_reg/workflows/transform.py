"""Transform file."""

from __future__ import annotations

from pathlib import Path

from koyo.typing import PathLike
from loguru import logger

from image2image_reg.enums import ValisCrop


def transform_elastix(
    files: list[PathLike],
    transform_file: PathLike,
    output_dir: PathLike,
    suffix: str = "_transformed",
    as_uint8: bool | None = None,
    tile_size: int = 512,
    clip: str = "ignore",
    pixel_size: float | None = None,
    inverse: bool = False,
) -> list[Path]:
    """Transform images, points and shapes with an exported transformation; images are written tile by tile.

    Files that cannot be read are skipped with an error. Returns the paths of the written files.
    """
    from image2image_io.readers import get_simple_reader

    from image2image_reg.elastix.transform import transform_attached_point, transform_attached_shape
    from image2image_reg.elastix.transform_sequence import TransformSequence
    from image2image_reg.workflows.elastix import _write_tiled_image

    # load transformation
    transform_seq = TransformSequence.from_final(transform_file)
    transform_seq.set_inverse(inverse)

    # transform files
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files_ = []
    for file in files:
        file = Path(file)
        if not suffix and file.resolve().parent == output_dir.resolve():
            raise ValueError(f"Transforming '{file}' would overwrite it. Use a suffix or another output directory.")
        try:
            reader = get_simple_reader(file, init_pyramid=False, auto_pyramid=False)
        except Exception as e:
            logger.error(e)
            continue

        # export image/points/shapes
        if reader.reader_type == "image":
            name = file.stem.replace(".ome", "") + suffix
            path = _write_tiled_image(reader, transform_seq, name, output_dir, as_uint8=as_uint8, tile_size=tile_size)
            files_.append(path)
        elif reader.reader_type == "points":
            if pixel_size is None:
                logger.warning(
                    "You did not specify pixel size, using 1.0 as default. This warning can be ignored if the value"
                    " is actually 1.0.",
                )

            path = transform_attached_point(
                transform_seq,
                file,
                pixel_size or 1.0,
                output_dir / (file.stem + suffix + file.suffix),
                silent=False,
                clip=clip,
            )
            files_.append(path)
        elif reader.reader_type == "shapes":
            if pixel_size is None:
                logger.warning(
                    "You did not specify pixel size, using 1.0 as default. This warning can be ignored if the value"
                    " is actually 1.0.",
                )
            path = transform_attached_shape(
                transform_seq,
                file,
                pixel_size or 1.0,
                output_dir / (file.stem + suffix + file.suffix),
                silent=False,
                clip=clip,
            )
            files_.append(path)
        else:
            logger.error("Unknown reader type")
    return files_  # type: ignore[return-value]


def transform_valis(
    files: list[PathLike],
    project: PathLike,
    output_dir: PathLike,
    attached_to: str,
    suffix: str = "_transformed",
    as_uint8: bool | None = None,
    tile_size: int = 512,
    crop: str | bool | ValisCrop | None = None,  # None: the crop the project was exported with
    pixel_size: float | None = None,
    clip: str = "ignore",
) -> list[Path]:
    """Transform files using Valis and write them to `<output_dir>/<name><suffix><ext>`, replacing existing files."""
    from image2image_io.readers import get_simple_reader

    from image2image_reg.valis.transform import (
        transform_attached_image,
        transform_attached_points,
        transform_attached_shapes,
    )
    from image2image_reg.workflows.valis import ValisReg

    # load transformation
    project = ValisReg.from_path(project)
    if project.registrar is None:
        raise ValueError(f"Project '{project.name}' is not registered.")

    # transform files
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # get attached modality
    if attached_to not in project.modalities:
        raise ValueError(f"Modality {attached_to} not found in project")
    attached_to_modality = project.modalities[attached_to]
    protected = project._get_source_files()

    files_: list[Path] = []
    for file in files:
        file = Path(file)
        if not suffix and file.resolve().parent == output_dir.resolve():
            raise ValueError(f"Transforming '{file}' would overwrite it. Use a suffix or another output directory.")
        try:
            reader = get_simple_reader(file, init_pyramid=False, auto_pyramid=False)
        except Exception as e:
            logger.error(e)
            continue

        if reader.reader_type == "image":
            files_ += transform_attached_image(
                project.registrar,
                attached_to_modality.path,
                [file],
                output_dir=output_dir,
                crop=crop,
                non_rigid=project.non_rigid_registration,
                as_uint8=as_uint8,
                tile_size=tile_size,
                overwrite=True,
                protected=protected,
                name_suffix=suffix,
            )
        elif reader.reader_type == "points":
            if pixel_size is None:
                logger.warning(
                    "You did not specify pixel size, using 1.0 as default. This warning can be ignored if the value"
                    " is actually 1.0.",
                )
            files_ += transform_attached_points(
                project.registrar,
                attached_to_modality.path,
                [file],
                output_dir=output_dir,
                source_pixel_size=pixel_size or 1.0,
                crop=crop,
                non_rigid=project.non_rigid_registration,
                suffix=suffix or "_original",
                overwrite=True,
                protected=protected,
                clip=clip,
                name_suffix=suffix,
            )
        elif reader.reader_type == "shapes":
            if pixel_size is None:
                logger.warning(
                    "You did not specify pixel size, using 1.0 as default. This warning can be ignored if the value"
                    " is actually 1.0.",
                )
            files_ += transform_attached_shapes(
                project.registrar,
                attached_to_modality.path,
                [file],
                output_dir=output_dir,
                source_pixel_size=pixel_size or 1.0,
                crop=crop,
                non_rigid=project.non_rigid_registration,
                suffix=suffix,
                overwrite=True,
                protected=protected,
                clip=clip,
            )
        else:
            logger.error("Unknown reader type")
    return files_
