"""Image wrapper."""

from __future__ import annotations

import math
import re
import typing as ty
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from image2image_io.readers import BaseReader, ShapesReader, get_simple_reader
from koyo.json import read_json_data, write_json_data
from koyo.secret import hash_parameters
from koyo.timer import MeasureTimer
from koyo.typing import PathLike
from loguru import logger

from image2image_reg._typing import OnError
from image2image_reg.constants import BACKGROUND_SUBTRACT_VERSION, DEFAULT_MAX_REGISTRATION_PIXELS, DOWNSAMPLE_VERSION
from image2image_reg.models import BoundingBox, Modality, Polygon, Preprocessing
from image2image_reg.preprocessing.convert import sitk_image_to_itk_image


def filename_with_suffix(filename: Path, extra: str, suffix: str) -> Path:
    """Return path that includes extra and suffix."""
    return filename.parent / f"{filename.stem.replace('.ome', '')}_{extra}{suffix}"


def normalize_max_registration_pixels(max_registration_pixels: int | None) -> int | None:
    """Normalize the maximum registration pixel count."""
    if max_registration_pixels is None or max_registration_pixels <= 0:
        return None
    return int(max_registration_pixels)


def normalize_registration_pixel_size(registration_pixel_size: float | None) -> float | None:
    """Normalize the registration pixel size, where None or a value <= 0 means native resolution."""
    if registration_pixel_size is None or registration_pixel_size <= 0:
        return None
    return float(registration_pixel_size)


def registration_cache_extra(
    max_registration_pixels: int | None, registration_pixel_size: float | None = None
) -> str | None:
    """Return cache suffix for a registration pixel cap and/or registration pixel size."""
    max_registration_pixels = normalize_max_registration_pixels(max_registration_pixels)
    registration_pixel_size = normalize_registration_pixel_size(registration_pixel_size)
    parts = []
    if max_registration_pixels is not None:
        parts.append(f"regpx={max_registration_pixels}")
    if registration_pixel_size is not None:
        parts.append(f"regum={registration_pixel_size:g}")
    return "-".join(parts) or None


def parse_registration_cache_extra(extra: str | None) -> tuple[int | None, float | None]:
    """Return the pixel cap and pixel size of a registration cache suffix, the inverse of `registration_cache_extra`."""
    pixels = re.search(r"regpx=(\d+)", extra or "")
    pixel_size = re.search(r"regum=([\d.e+-]+)$", extra or "")
    return int(pixels.group(1)) if pixels else None, float(pixel_size.group(1)) if pixel_size else None


def _reader_channel_count(reader: BaseReader) -> int | None:
    channel_names = getattr(reader, "channel_names", None)
    if isinstance(channel_names, list | tuple) and len(channel_names) > 1:
        return len(channel_names)
    n_channels = getattr(reader, "n_channels", None)
    if isinstance(n_channels, int) and n_channels > 1:
        return n_channels
    return None


def _spatial_axes_from_reader_shape(shape: tuple[int, ...], reader: BaseReader) -> tuple[int, int] | None:
    image_shape = getattr(reader, "image_shape", None)
    if not isinstance(image_shape, tuple | list) or len(image_shape) != 2:
        return None
    reference_height, reference_width = (int(image_shape[0]), int(image_shape[1]))
    if reference_height <= 0 or reference_width <= 0:
        return None

    best_axes: tuple[int, int] | None = None
    best_score = float("inf")
    for first_axis in range(len(shape)):
        for second_axis in range(first_axis + 1, len(shape)):
            height, width = shape[first_axis], shape[second_axis]
            if height <= 0 or width <= 0:
                continue
            height_scale = height / reference_height
            width_scale = width / reference_width
            score = abs(math.log(height_scale / width_scale))
            if height > reference_height * 1.1:
                score += 1.0
            if width > reference_width * 1.1:
                score += 1.0
            if score < best_score:
                best_axes = (first_axis, second_axis)
                best_score = score
    return best_axes if best_score < 0.25 else None


def _spatial_axes(array: ty.Any, reader: BaseReader) -> tuple[int, int]:
    shape = tuple(int(i) for i in array.shape)
    if len(shape) < 2:
        raise ValueError(f"Expected at least two image dimensions, got {shape}.")  # noqa: TRY003
    if len(shape) == 2:
        return 0, 1

    if len(shape) == 3:
        is_rgb = bool(reader.is_rgb)
        if is_rgb and shape[0] in (3, 4) and shape[-1] not in (3, 4):
            return 1, 2
        if is_rgb and shape[-1] in (3, 4) and shape[0] not in (3, 4):
            return 0, 1

        n_channels = _reader_channel_count(reader)
        if n_channels is not None:
            channel_axes = [idx for idx, size in enumerate(shape) if size == n_channels]
            if len(channel_axes) == 1:
                channel_axis = channel_axes[0]
                return tuple(idx for idx in range(3) if idx != channel_axis)  # type: ignore[return-value]

    reader_axes = _spatial_axes_from_reader_shape(shape, reader)
    if reader_axes is not None:
        return reader_axes

    if len(shape) == 3:
        if shape[-1] in (3, 4):
            return 0, 1
        return 1, 2
    return len(shape) - 2, len(shape) - 1


def _spatial_shape(array: ty.Any, reader: BaseReader) -> tuple[int, int]:
    shape = tuple(int(i) for i in array.shape)
    first_axis, second_axis = _spatial_axes(array, reader)
    return shape[first_axis], shape[second_axis]


def _scale_for_pyramid(reader: BaseReader, pyramid_index: int, shape: tuple[int, int]) -> float:
    if hasattr(reader, "scale_for_pyramid"):
        scale = reader.scale_for_pyramid(pyramid_index)
        if isinstance(scale, tuple | list):
            return float(scale[0])
        return float(scale)
    image_shape = tuple(int(i) for i in reader.image_shape)
    if not image_shape:
        return float(reader.resolution or 1.0)
    reference_height = image_shape[0]
    scale_factor = reference_height / shape[0]
    return float(reader.resolution or 1.0) * scale_factor


def _slice_spatial_axes(array: ty.Any, factor: int, reader: BaseReader) -> ty.Any:
    if factor <= 1:
        return array
    slices: list[slice] = [slice(None)] * array.ndim
    for axis in _spatial_axes(array, reader):
        slices[axis] = slice(None, None, factor)
    return array[tuple(slices)]


def _normalize_channel_axis_for_preprocessing(array: ty.Any, reader: BaseReader) -> ty.Any:
    if array.ndim != 3:
        return array
    spatial_axes = _spatial_axes(array, reader)
    channel_axes = [axis for axis in range(array.ndim) if axis not in spatial_axes]
    if len(channel_axes) != 1:
        return array
    channel_axis = channel_axes[0]
    target_axis = 2 if reader.is_rgb else 0
    if channel_axis == target_axis:
        return array
    return np.moveaxis(array, channel_axis, target_axis)


def _resample_mask_to_image(mask: sitk.Image | None, image: sitk.Image) -> sitk.Image | None:
    """Resample a mask onto an image grid (nearest neighbour), returning it unchanged if the sizes already match."""
    if mask is None or mask.GetSize() == image.GetSize():
        return mask
    transform = sitk.Transform(image.GetDimension(), sitk.sitkIdentity)
    return sitk.Resample(mask, image, transform, sitk.sitkNearestNeighbor, 0, mask.GetPixelID())


def _set_registration_spacing(image: sitk.Image, pixel_size: float) -> None:
    """Set registration spacing while preserving non-spatial stack spacing."""
    spacing = [float(pixel_size)] * image.GetDimension()
    if image.GetDimension() > 2:
        spacing[2:] = [1.0] * (image.GetDimension() - 2)
    image.SetSpacing(spacing)  # type: ignore[no-untyped-call]


class ImageWrapper:
    """Wrapper around the image class to add additional functionality."""

    _reader: BaseReader | None = None

    def __init__(
        self,
        modality: Modality,
        preprocessing: Preprocessing | None = None,
        preview: bool = False,
        quick: bool = False,
        quiet: bool = False,
        on_error: OnError = "raise",
    ):
        self.modality = modality
        self.preprocessing = preprocessing
        self.preview = preview
        self.quick = quick
        self.quiet = quiet
        self.on_error = on_error

        self.image: sitk.Image | None = None
        self._mask: sitk.Image | None = None
        self.initial_transforms: list[dict] = []
        self.original_size_transform: dict | None = None
        self.registration_pixel_cap_factor: float = 1.0

    @property
    def reader(self) -> BaseReader | None:
        """Lazy reader."""
        if self._reader is None:
            try:
                reader_kws = self.modality.reader_kws or {}
                self._reader: BaseReader = get_simple_reader(
                    self.modality.path,
                    init_pyramid=False,
                    quick=self.quick,
                    quiet=self.quiet,
                    scene_index=reader_kws.get("scene_index", None),
                )
                # the modality pixel size can be overridden by the user, and crops/translations are in its units
                if self.modality.pixel_size and self._reader.resolution != self.modality.pixel_size:
                    self._reader.resolution = self.modality.pixel_size
            except Exception as exc:
                if self.on_error == "raise":
                    raise
                if self.on_error == "warn":
                    logger.warning(f"Failed to initialize reader for {self.modality.name}: {exc}")
                self._reader = None
        return self._reader

    @property
    def mask(self) -> sitk.Image | None:
        """Lazy mask."""
        preprocessing = self.preprocessing
        if preprocessing is None:
            preprocessing = self.modality.preprocessing

        if self._mask is None and preprocessing and preprocessing.use_mask:
            if preprocessing.mask is not None:
                self._mask = self.read_mask(preprocessing.mask)
            elif preprocessing.mask_bbox is not None:
                self._mask = self.make_bbox_mask(preprocessing.mask_bbox)
            elif preprocessing.mask_polygon is not None:
                self._mask = self.make_bbox_mask(preprocessing.mask_polygon)
        return self._mask

    @property
    def name(self) -> str:
        """Name of the modality."""
        return self.modality.name

    def sitk_to_itk(self, inplace: bool = False) -> tuple[sitk.Image, sitk.Image | None]:
        """Convert SimpleITK image to ITK image."""
        image = sitk_image_to_itk_image(self.image)
        mask = sitk_image_to_itk_image(self.mask) if self.mask else None
        if inplace:
            self.image = image
            self._mask = mask
        return image, mask

    def release_image_data(self) -> None:
        """Release loaded image and mask data held by the wrapper."""
        self.image = None
        self._mask = None

    def _get_capped_image(
        self, max_registration_pixels: int | None, registration_pixel_size: float | None = None
    ) -> tuple[ty.Any, float]:
        """Return a registration image array and matching pixel size.

        Parameters
        ----------
        max_registration_pixels
            Maximum number of pixels (height * width) of the registration image. None or <= 0 means no limit.
        registration_pixel_size
            Target pixel size (in physical units) of the registration image. The coarsest pyramid level whose pixel
            size does not exceed it is used. None or <= 0 means native resolution. When both are set, the pixel cap
            is applied on top of the selected level.
        """
        if self.reader is None:
            raise ValueError(f"Could not initialize reader for {self.modality.name}.")
        max_registration_pixels = normalize_max_registration_pixels(max_registration_pixels)
        registration_pixel_size = normalize_registration_pixel_size(registration_pixel_size)

        image = self.reader.pyramid[0]
        image_shape = _spatial_shape(image, self.reader)
        pixel_size = float(self.reader.resolution or self.modality.pixel_size or 1.0)
        original_pixel_size = pixel_size
        self.registration_pixel_cap_factor = 1.0

        start_index = 0
        if registration_pixel_size is not None:
            for idx, candidate in enumerate(self.reader.pyramid):
                candidate_scale = _scale_for_pyramid(self.reader, idx, _spatial_shape(candidate, self.reader))
                if candidate_scale > registration_pixel_size * (1 + 1e-6):
                    break
                start_index = idx
        if max_registration_pixels is None and start_index == 0:
            return image, pixel_size

        selected_index = start_index
        selected_shape = _spatial_shape(self.reader.pyramid[start_index], self.reader)
        for idx in range(start_index, len(self.reader.pyramid)):
            candidate = self.reader.pyramid[idx]
            candidate_shape = _spatial_shape(candidate, self.reader)
            if max_registration_pixels is None or candidate_shape[0] * candidate_shape[1] <= max_registration_pixels:
                image = candidate
                selected_index = idx
                selected_shape = candidate_shape
                pixel_size = _scale_for_pyramid(self.reader, idx, candidate_shape)
                break
        else:
            image = self.reader.pyramid[-1]
            selected_index = len(self.reader.pyramid) - 1
            selected_shape = _spatial_shape(image, self.reader)
            pixel_size = _scale_for_pyramid(self.reader, selected_index, selected_shape)

        n_pixels = selected_shape[0] * selected_shape[1]
        if max_registration_pixels is not None and n_pixels > max_registration_pixels:
            factor = math.ceil(math.sqrt(n_pixels / max_registration_pixels))
            image = _slice_spatial_axes(image, factor, self.reader)
            selected_shape = _spatial_shape(image, self.reader)
            pixel_size *= factor

        if selected_index != 0 or selected_shape != image_shape:
            self.registration_pixel_cap_factor = pixel_size / original_pixel_size
            logger.info(
                f"Capped registration image for {self.modality.name} to {selected_shape} "
                f"at {pixel_size:.4f} pixel size.",
            )
        return image, pixel_size

    @staticmethod
    def preprocessing_hash(modality: Modality, preprocessing: Preprocessing | None = None) -> str:
        """Hash of the preprocessing parameters."""
        if preprocessing is None and modality.preprocessing is None:
            return hash_parameters(n_in_hash=6)
        params = (preprocessing or modality.preprocessing).dict()
        # optional fields added later are left out when unset so that existing caches keep their hash
        if params.get("clip_percentile") is None:
            params.pop("clip_percentile", None)
        if params.get("background_subtract") not in (None, "none"):
            params["background_subtract_version"] = BACKGROUND_SUBTRACT_VERSION
        return hash_parameters(n_in_hash=6, **params)

    @staticmethod
    def get_cache_path(
        modality: Modality,
        cache_dir: PathLike,
        extra: str | None = None,
        preprocessing: Preprocessing | None = None,
    ) -> Path:
        """Get the cache path."""
        cache_dir = Path(cache_dir)
        preprocessing_hash = ImageWrapper.preprocessing_hash(modality, preprocessing)
        filename = f"{modality.name}_hash={preprocessing_hash}.tiff"
        if extra:
            filename = f"{modality.name}-{extra}_hash={preprocessing_hash}.tiff"
        return cache_dir / filename

    def check_cache(
        self, cache_dir: PathLike, use_cache: bool = True, extra: str | None = None, keep_outdated: bool = True
    ) -> bool:
        """Check the image cache.

        `keep_outdated` accepts an earlier cache of a downsampled image that was also flipped, rotated, moved or
        cropped. Existing registrations end in its frame, but it does not match its own transforms exactly.
        """
        filename = self.get_cache_path(self.modality, cache_dir, extra=extra, preprocessing=self.preprocessing)
        if not use_cache or not filename.exists():
            return False
        # the file name only depends on the pre-processing; caches made before this file was added are kept
        source = filename_with_suffix(filename, "source", ".json")
        cached = read_json_data(source) if source.exists() else {}
        expected = self._cache_source()
        if any(cached.get(key, value) != value for key, value in expected.items() if key != "downsample_version"):
            return False
        if cached.get("downsample_version") == expected.get("downsample_version"):
            return True
        # earlier caches lost the offset of a downsampled image; without initial transforms no frame depends on them
        return keep_outdated and read_json_data(filename_with_suffix(filename, "initial", ".json")) is not None

    def _cache_source(self) -> dict[str, ty.Any]:
        """Return the image file and pixel size a cached image is made from, and how it was downsampled."""
        path = self.modality.path
        source: dict[str, ty.Any] = {
            "file": Path(path).name if isinstance(path, (str, Path)) else None,
            "pixel_size": self.modality.pixel_size,
        }
        preprocessing = self.preprocessing or self.modality.preprocessing
        if preprocessing and preprocessing.downsample > 1:
            source["downsample_version"] = DOWNSAMPLE_VERSION
        return source

    def save_cache(self, cache_dir: PathLike, use_cache: bool = True, extra: str | None = None) -> None:
        """Save the image to the cache."""
        # TODO: this should do partial saves (e.g. image, mask, pre-processing and initial)
        if not use_cache or not self.image:
            return
        with MeasureTimer() as timer:
            # write image
            filename = self.get_cache_path(self.modality, cache_dir, extra=extra, preprocessing=self.preprocessing)
            sitk.WriteImage(self.image, str(filename), useCompression=True)
            self.write_thumbnail(self.image, filename.with_suffix(".png"))
            # write pre-processing parameters
            write_json_data(filename_with_suffix(filename, "initial", ".json"), self.initial_transforms or None)
            if self.modality.preprocessing:
                write_json_data(
                    filename_with_suffix(filename, "preprocessing", ".json"),
                    self.modality.preprocessing.dict(),
                )
            if self.preprocessing:
                write_json_data(
                    filename_with_suffix(filename, "preprocessing_override", ".json"),
                    self.preprocessing.dict(),
                )
            if self.original_size_transform:
                write_json_data(
                    filename_with_suffix(filename, "original_size_transform", ".json"),
                    self.original_size_transform,
                )
            write_json_data(
                filename_with_suffix(filename, "registration_pixel_cap", ".json"),
                {"factor": self.registration_pixel_cap_factor},
            )
            write_json_data(filename_with_suffix(filename, "source", ".json"), self._cache_source())
            # TIFF stores the spacing as a rational number, which changes it slightly (e.g. 1.0 -> 1.000000015)
            write_json_data(filename_with_suffix(filename, "spacing", ".json"), list(self.image.GetSpacing()))
            # write mask
            if self.mask is not None:
                sitk.WriteImage(self.mask, str(filename_with_suffix(filename, "mask", ".tiff")), useCompression=True)
                self.write_thumbnail(self.mask, filename_with_suffix(filename, "mask", ".png"))
        logger.trace(f"Saved image to cache: {filename} for {self.modality.name} in {timer()}")

    @staticmethod
    def write_thumbnail(image: sitk.Image, filename: PathLike, size: int = 512) -> None:
        """Write thumbnail."""
        from image2image_reg.utils.preprocessing import create_thumbnail

        thumbnail = create_thumbnail(image, size)
        sitk.WriteImage(thumbnail, str(filename), useCompression=True)

    def load_cache(self, cache_dir: PathLike, use_cache: bool = True, extra: str | None = None) -> None:
        """Load data from cache."""
        if not use_cache:
            return
        with MeasureTimer() as timer:
            filename = self.get_cache_path(self.modality, cache_dir, extra=extra, preprocessing=self.preprocessing)
            if filename.exists():
                self.image = sitk.ReadImage(str(filename))
                self.initial_transforms = read_json_data(filename_with_suffix(filename, "initial", ".json"))
            logger.trace(f"Loaded image from cache: {filename} for {self.modality.name}")
            # don't replace an explicit (edge-override) preprocessing with the modality-level one
            if self.preprocessing is None and filename_with_suffix(filename, "preprocessing", ".json").exists():
                self.preprocessing = Preprocessing(
                    **read_json_data(filename_with_suffix(filename, "preprocessing", ".json")),
                )
            if filename_with_suffix(filename, "original_size_transform", ".json").exists():
                self.original_size_transform = read_json_data(
                    filename_with_suffix(filename, "original_size_transform", ".json"),
                )
            if filename_with_suffix(filename, "registration_pixel_cap", ".json").exists():
                data = read_json_data(filename_with_suffix(filename, "registration_pixel_cap", ".json"))
                self.registration_pixel_cap_factor = float(data.get("factor", 1.0) or 1.0)
            if filename_with_suffix(filename, "mask", ".tiff").exists():
                self._mask = sitk.ReadImage(str(filename_with_suffix(filename, "mask", ".tiff")))
            if filename_with_suffix(filename, "spacing", ".json").exists():
                # restore the exact spacing, as the registration is sensitive to its (tiny) TIFF rounding
                spacing = tuple(float(i) for i in read_json_data(filename_with_suffix(filename, "spacing", ".json")))
                for image in (self.image, self._mask):
                    if image is not None:
                        image.SetSpacing(spacing)
        logger.trace(f"Loaded data from cache in {timer()}")

    @classmethod
    def load_initial_transform(
        cls, modality: Modality, cache_dir: PathLike, extra: str | None = None
    ) -> list[dict] | None:
        """Load preparation transforms from the selected registration cache."""
        filename = cls.get_cache_path(modality, cache_dir, extra=extra)
        output_filename = filename_with_suffix(filename, "initial", ".json")
        transforms = []
        if output_filename.exists():
            data = read_json_data(output_filename)
            data = [data] if isinstance(data, dict) else data
            if data:
                transforms.extend(data)
        return transforms or None

    @classmethod
    def load_original_size_transform(
        cls, modality: Modality, cache_dir: PathLike, extra: str | None = None
    ) -> list[dict] | None:
        """Load original size transform metadata."""
        filename = cls.get_cache_path(modality, cache_dir, extra=extra)
        output_filename = filename_with_suffix(filename, "original_size_transform", ".json")
        transforms = []
        if output_filename.exists():
            data = read_json_data(output_filename)
            data = [data] if isinstance(data, dict) else data
            if data:
                transforms.extend(data)
        return transforms or None

    def preprocess(
        self,
        max_registration_pixels: int | None = DEFAULT_MAX_REGISTRATION_PIXELS,
        registration_pixel_size: float | None = None,
    ) -> None:
        """Pre-process image.

        Parameters
        ----------
        max_registration_pixels
            Maximum number of pixels of the registration image. None or <= 0 means no limit.
        registration_pixel_size
            Target pixel size of the registration image, picked from the image pyramid. None means native resolution.
        """
        from image2image_reg.elastix.transform_utils import ImageGrid
        from image2image_reg.utils.preprocessing import convert_and_cast, preprocess, preprocess_dask_array

        preprocessing = self.preprocessing or self.modality.preprocessing
        transform_mask = bool(preprocessing and preprocessing.transform_mask)

        # retrieve the best registration image before materializing the array
        image, pixel_size = self._get_capped_image(max_registration_pixels, registration_pixel_size)
        channel_names = self.reader.channel_names
        full_grid = None
        if self.registration_pixel_cap_factor != 1.0:
            height, width = _spatial_shape(self.reader.pyramid[0], self.reader)
            full_grid = ImageGrid((width, height), pixel_size / self.registration_pixel_cap_factor)

        # pre-process image
        with MeasureTimer() as timer:
            logger.trace(f"Pre-processing image {self.modality.name} with {preprocessing}...")
            image = _normalize_channel_axis_for_preprocessing(image, self.reader)
            image = preprocess_dask_array(
                image,
                channel_names,
                is_rgb=self.reader.is_rgb,
                preprocessing=preprocessing,
            )
            logger.trace(f"Initialized from dask array in {timer()}")
            # convert and cast
            image = convert_and_cast(image, preprocessing)
            logger.trace(f"Converted and cast image in {timer(since_last=True)}")
            _set_registration_spacing(image, pixel_size)

            # if mask is not going to be transformed, then we don't need to retrieve it at this moment in time
            self.image = image
            mask = _resample_mask_to_image(self.mask, image) if transform_mask else None
            # set image
            if preprocessing:
                self.image, mask, self.initial_transforms, self.original_size_transform = preprocess(
                    image,
                    mask,
                    preprocessing,
                    pixel_size,
                    self.reader.is_rgb,
                    self.initial_transforms,
                    transform_mask=transform_mask,
                    full_grid=full_grid,
                )
            else:
                self.image, mask, self.original_size_transform = image, mask, None
            # mask was not transformed so let's now retrieve it if it actually exists
            if not transform_mask:
                mask = _resample_mask_to_image(self.mask, self.image) if self.image is not None else self.mask
            # overwrite existing mask
            self._mask = mask
            logger.trace(f"Pre-processed image in {timer(since_last=True)}")

    def read_mask(self, mask: str | Path | sitk.Image | np.ndarray) -> sitk.Image:
        """Read a mask from geoJSON or a binary image.

        Parameters
        ----------
        mask: path to image/geoJSON or image
            Data to be used to make the mask, can be a path to a geoJSON
            or an image file, or a if an np.ndarray, used directly.

        Returns
        -------
        mask: sitk.Image
            Mask image with spacing/size of `reg_image`
        """
        pixel_size = self.modality.pixel_size
        if isinstance(mask, np.ndarray):
            mask = sitk.GetImageFromArray(mask)
            logger.trace(f"Loaded mask from array for {self.modality.name}")
        elif isinstance(mask, str | Path):
            if Path(mask).suffix.lower() == ".geojson":
                image_shape = self.reader.image_shape
                # pixel_size = self.reader.resolution
                mask_shapes = ShapesReader(mask)
                mask = mask_shapes.to_mask_alt(image_shape[::-1], with_index=False)
                mask = sitk.GetImageFromArray(mask)
                logger.trace(f"Loaded mask from GeoJSON for {self.modality.name}")
            else:
                mask = sitk.ReadImage(mask)
                logger.trace(f"Loaded mask from image for {self.modality.name}")
        elif isinstance(mask, sitk.Image):
            mask = mask
            logger.trace(f"Loaded mask from image for {self.modality.name}")
        else:
            raise TypeError(f"Unknown mask type: {type(mask)}")
        mask.SetSpacing((pixel_size, pixel_size))  # type: ignore[no-untyped-call]
        return mask

    def make_bbox_mask(
        self,
        bbox: BoundingBox | Polygon,
        pixel_size: float | None = None,
        image_shape: tuple[int, int] | None = None,
    ) -> sitk.Image:
        """Make mask from bounding box or polygon.

        The coordinates are in full-resolution pixels. When the mask is drawn onto the (pre-processed) registration
        image, they are rescaled to its pixel size, which can be larger due to downsampling or the pixel cap.
        """
        if image_shape is None:
            # should be height, width
            image_shape = self.image.GetSize()[::-1] if self.image else self.reader.image_shape
        if pixel_size is None:
            if self.image:
                pixel_size = self.image.GetSpacing()[0]
                full_resolution_pixel_size = float(self.reader.resolution or self.modality.pixel_size or 1.0)
                bbox = bbox.scaled(full_resolution_pixel_size / pixel_size)
            else:
                pixel_size = self.modality.pixel_size
        mask = bbox.to_sitk_image(image_shape, pixel_size)
        mask.SetSpacing((pixel_size, pixel_size))  # type: ignore[no-untyped-call]
        kind = "bbox" if isinstance(bbox, BoundingBox) else "polygon"
        logger.trace(
            f"Loaded mask from {kind} for {self.modality.name} with shape: {image_shape} "
            f"and pixel size: {pixel_size:.2f}",
        )
        return mask
