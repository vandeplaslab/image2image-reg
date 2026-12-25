"""Set up projects for many samples from one project."""

from __future__ import annotations

import typing as ty
from copy import deepcopy
from pathlib import Path

from koyo.typing import PathLike
from loguru import logger

from image2image_reg.models import Preprocessing
from image2image_reg.workflows.elastix import ElastixReg

# pre-processing that fits only the image it was made for
_SAMPLE_FIELDS = (
    "affine",
    "translate_x",
    "translate_y",
    "use_crop",
    "crop_bbox",
    "crop_polygon",
    "mask",
    "mask_bbox",
    "mask_polygon",
)


def _preprocessing_for_sample(
    preprocessing: Preprocessing | None, name: str, channel_names: list[str]
) -> Preprocessing | None:
    """Return the pre-processing of the template for another image: the same channels, without what fits one sample."""
    if preprocessing is None:
        return None
    result = deepcopy(preprocessing)
    for field in _SAMPLE_FIELDS:
        setattr(result, field, Preprocessing.model_fields[field].default)
    if result.rotate_counter_clockwise % 90:
        result.rotate_counter_clockwise = 0.0
    # find the channels by name, as they can be in another order
    if result.channel_indices and result.channel_names and result.channel_names != channel_names:
        indices = []
        for index in result.channel_indices:
            channel = result.channel_names[index] if index < len(result.channel_names) else None
            if channel in channel_names:
                index = channel_names.index(channel)
            elif len(result.channel_names) != len(channel_names):
                raise ValueError(f"The image of '{name}' has no channel '{channel}', only {channel_names}.")
            indices.append(index)
        result.channel_indices = indices
    if result.channel_names:
        result.channel_names = channel_names
    return result


def _find_image(sample_dir: Path, pattern: str, name: str) -> Path:
    """Return the only file of a sample that matches a pattern."""
    paths = sorted(sample_dir.glob(pattern))
    if len(paths) != 1:
        found = f"{len(paths)} files ({', '.join(path.name for path in paths[:5])})" if paths else "no file"
        raise ValueError(f"Found {found} for '{name}' with pattern '{pattern}' in '{sample_dir}', instead of one.")
    return paths[0]


def create_from_template(
    template: ElastixReg | PathLike,
    sample_dir: PathLike,
    output_dir: PathLike,
    patterns: ty.Mapping[str, str] | None = None,
    overwrite: bool = False,
    pixel_sizes: ty.Mapping[str, float] | None = None,
) -> ElastixReg:
    """Create a project for the images of a sample, with the settings and registration paths of another project.

    The project is named after the directory of the sample. What was made for the images of the template is left out:
    masks, crops, manual alignments (a flip and a rotation by a multiple of 90 degrees are kept), landmarks and
    attached files. The pixel sizes are read from the new images.

    Parameters
    ----------
    template : ElastixReg or PathLike
        Project to take the settings from. It does not need to be registered, nor do its images need to exist.
    sample_dir : PathLike
        Directory with the images of the sample.
    output_dir : PathLike
        Directory where the project is created.
    patterns : mapping of str to str, optional
        Filename pattern of each image, by its name in the template, e.g. `{"HE": "*_HE.tif"}`. Each must match exactly
        one file in `sample_dir`. By default, an image is expected to have the same filename as in the template.
    overwrite : bool
        Replace an existing project.
    pixel_sizes : mapping of str to float, optional
        Pixel size (in um) of images, by their name in the template, to use instead of the one read from the image. An
        image with a pixel size of exactly 1 um needs it when that of the template is different: images without a
        pixel size are also read as 1 um, and are given that of the template.

    Returns
    -------
    ElastixReg
        The project, which has been saved but not registered.
    """
    from image2image_io.readers import get_simple_reader

    if not isinstance(template, ElastixReg):
        template = ElastixReg.from_path(template, on_error="ignore", quick=True)
    names = [name for name in template.modalities if not template.is_attachment(name)]
    patterns = dict(patterns or {})
    pixel_sizes = dict(pixel_sizes or {})
    if unknown := [name for name in {**patterns, **pixel_sizes} if name not in names]:
        raise ValueError(f"Template '{template.name}' has no image named {', '.join(unknown)}, only {names}.")
    sample_dir = Path(sample_dir).resolve()

    obj = ElastixReg(
        # with the extension, as anything after a dot in the name would be replaced by it
        name=f"{sample_dir.name}{ElastixReg.EXTENSION}",
        output_dir=output_dir,
        cache=template.cache_images,
        merge=template.merge_images,
        pairwise=template.pairwise,
        init=False,
    )
    if (obj.project_dir / obj.CONFIG_NAME).exists() and not overwrite:
        raise ValueError(f"Project '{obj.project_dir}' already exists.")

    channel_names = {}
    for name in names:
        modality = template.modalities[name]
        path = _find_image(sample_dir, patterns.get(name, Path(modality.path).name), name)
        reader = get_simple_reader(path, init_pyramid=False)
        channel_names[name] = reader.channel_names
        pixel_size = pixel_sizes.get(name, reader.resolution)
        if name not in pixel_sizes and pixel_size == 1.0 and modality.pixel_size != 1.0:
            # images without a pixel size are read with 1.0
            pixel_size = modality.pixel_size
            logger.warning(
                f"The pixel size of '{path}' is 1 um or not stored. Using {pixel_size:g} um, as in the template. If it"
                f" is 1 um, create the project again with '--pixel_size {name}=1'."
            )
        obj.add_modality(
            name,
            path,
            pixel_size=pixel_size,
            channel_names=reader.channel_names,
            channel_colors=modality.channel_colors,
            preprocessing=_preprocessing_for_sample(modality.preprocessing, name, reader.channel_names),
            output_pixel_size=modality.output_pixel_size,
            export=deepcopy(modality.export),
            reader_kws=reader.reader_kws,
        )
    for edge in template.registration_nodes:
        source, target = edge["modalities"]["source"], template.registration_paths[edge["modalities"]["source"]][-1]
        through = edge["modalities"]["target"] if edge["modalities"]["target"] != target else None
        obj.add_registration_path(
            source,
            target,
            edge["params"],
            through,
            preprocessing={
                key: _preprocessing_for_sample(edge[f"{key}_preprocessing"], name, channel_names[name])
                for key, name in (("source", source), ("target", through or target))
            },
        )
    for name, modalities in template.merge_modalities.items():
        # attached images are not part of the new project
        obj.add_merge_modalities(name, [modality for modality in modalities if modality in obj.modalities])

    # results of a previous project must not be taken for those of the new one
    (obj.project_dir / obj.REGISTERED_CONFIG_NAME).unlink(missing_ok=True)
    obj.save()
    return obj
