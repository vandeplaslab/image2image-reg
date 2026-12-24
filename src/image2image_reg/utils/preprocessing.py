"""Pre-process dask array."""

from __future__ import annotations

import math
from copy import deepcopy

import cv2
import dask.array as da
import numpy as np
import SimpleITK as sitk
from image2image_io.utils.utilities import grayscale, guess_rgb
from koyo.timer import MeasureTimer
from loguru import logger

from image2image_reg.elastix.transform_utils import (
    ImageGrid,
    affine_to_itk_affine,
    generate_affine_flip_transform,
    generate_rigid_original_transform,
    generate_rigid_rotation_transform,
    generate_rigid_translation_transform,
    generate_rigid_translation_transform_alt,
    prepare_wsireg_transform_data,
    transform_plane,
)
from image2image_reg.enums import BackgroundSubtractType, ImageType
from image2image_reg.models import Preprocessing
from image2image_reg.models.bbox import BoundingBox, Polygon

# Background removal kernel diameters in micrometers. They are converted to pixels using the pixel size of the image
# being processed, so the small preview image and the full registration image are processed the same way.
BACKGROUND_NOISE_DIAMETER_UM = 250.0
BACKGROUND_BLACKHAT_DIAMETER_UM = 100.0
BACKGROUND_TOPHAT_DIAMETER_UM = 40.0
# Larger kernels are applied to a downscaled copy of the image so that the kernel is at most this many pixels wide.
BACKGROUND_MAX_KERNEL_PX = 15


def _sitk_to_numpy(image: sitk.Image, as_uint8: bool = False) -> tuple[np.ndarray, tuple[float, float]]:
    spacing = image.GetSpacing()
    image = sitk.GetArrayFromImage(image)
    if as_uint8:
        image = image.astype(np.uint8)
    return image, spacing


def _numpy_to_sitk(image: np.ndarray, spacing: tuple[float, float]) -> sitk.Image:
    image = sitk.GetImageFromArray(image)
    image.SetSpacing(spacing)
    return image


def convert_image_to_array(array: da.core.Array) -> np.ndarray:
    """Convert dask array to a numpy array."""
    if isinstance(array, da.core.Array):
        return array.compute()
    if isinstance(array, sitk.Image):
        return sitk.GetArrayFromImage(array)
    return array


def get_channel_indices_from_names(channel_names: list[str], channel_names_to_select: list[str]) -> list[int]:
    """Get channel indices from channel names."""
    channel_indices = []
    for channel_name in channel_names_to_select:
        if channel_name in channel_names:
            channel_indices.append(channel_names.index(channel_name))
        else:
            logger.warning(f"Channel name {channel_name} not found in the list of channel names")
    return channel_indices


def sort_indices(channel_indices: list[int]) -> list[int]:
    """Sort channel indices and remove duplicates."""
    return np.unique(channel_indices).tolist()


def _get_channel_indices(
    array: np.ndarray,
    channel_names: list[str],
    preprocessing: Preprocessing | None = None,
):
    # select channels
    channel_indices = None
    if preprocessing:
        if len(array.shape) > 2 and preprocessing.channel_indices is not None:
            channel_indices = list(preprocessing.channel_indices)
        elif len(array.shape) > 2 and preprocessing.channel_names is not None:
            channel_indices = get_channel_indices_from_names(channel_names, preprocessing.channel_names)
    return channel_indices


# above this many pixels, the clip percentile is estimated from a regular subsample
_PERCENTILE_SAMPLE_PIXELS = 4_000_000


def scale_to_uint8_range(array: np.ndarray, clip_percentile: float | None = None) -> np.ndarray:
    """Scale an image to the 0-255 range.

    Parameters
    ----------
    array : np.ndarray
        2D image.
    clip_percentile : float, optional
        Upper percentile used as the maximum, so brighter pixels saturate at 255 and the result is uint8. When None
        (or 100), plain min-max scaling is used and the input dtype is kept.
    """
    array = np.asarray(array)
    if clip_percentile is None or clip_percentile >= 100:
        return cv2.normalize(array, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    step = max(1, int(np.ceil(np.sqrt(array.size / _PERCENTILE_SAMPLE_PIXELS))))
    lower = float(array.min())
    upper = float(np.percentile(array[::step, ::step], clip_percentile))
    if upper <= lower:
        upper = float(array.max())
    if upper <= lower:
        return np.zeros(array.shape, dtype=np.uint8)
    if array.dtype in (np.uint8, np.uint16):
        # same arithmetic applied to every possible value once, then looked up (much faster than per pixel)
        values = np.arange(int(array.max()) + 1, dtype=np.float32)
        lut = np.rint((np.clip(values, lower, upper) - lower) * (255.0 / (upper - lower))).astype(np.uint8)
        if array.dtype == np.uint8:
            return cv2.LUT(array, np.pad(lut, (0, 256 - lut.size)))
        return lut[array]
    scaled = (np.clip(array, lower, upper).astype(np.float32) - lower) * (255.0 / (upper - lower))
    return np.rint(scaled).astype(np.uint8)


def _scale_to_uint8(array: np.ndarray, clip_percentile: float | None) -> np.ndarray:
    """Scale an image to the 0-255 range and return it as uint8.

    Min-max scaling keeps the input dtype, but the values are already in the 0-255 range, so casting them is exact.
    """
    return scale_to_uint8_range(array, clip_percentile).astype(np.uint8, copy=False)


def preprocess_dask_array(
    array: da.core.Array,
    channel_names: list[str],
    is_rgb: bool | None = None,
    preprocessing: Preprocessing | None = None,
) -> sitk.Image:
    """Pre-process dask array."""
    logger.trace(f"Pre-processing array of shape {array.shape}")
    is_rgb = is_rgb if isinstance(is_rgb, bool) else guess_rgb(array.shape)
    with MeasureTimer() as timer:
        # handle 2D image
        if array.ndim == 2:
            array = np.asarray(array)
            if preprocessing and preprocessing.as_uint8:
                array = _scale_to_uint8(array, preprocessing.clip_percentile)
            array = sitk.GetImageFromArray(array)  # type: ignore[assignment]
            logger.trace(f"Converted 2D array to SimpleITK image in {timer()} ({array.GetSize()})")
        # handle RGB image
        elif is_rgb:
            if preprocessing:
                array = np.asarray(grayscale(array, is_interleaved=is_rgb))
                array = sitk.GetImageFromArray(array)  # type: ignore[assignment]
                logger.trace(f"Converted RGB to greyscale in {timer()}")
            else:
                array = np.asarray(array)
                array = sitk.GetImageFromArray(array, isVector=True)  # type: ignore[assignment]
                logger.trace(f"Converted RGB to SimpleITK image in {timer()} ({array.GetSize()})")
        # handle multi-channel image
        else:
            # select channels
            if preprocessing:
                channel_indices = _get_channel_indices(array, channel_names, preprocessing)
                logger.trace(f"Pre-processing dask array with {channel_indices} channels.")
                if channel_indices:
                    array = array[sort_indices(channel_indices), :, :]
            # to save memory, convert to uint8
            if preprocessing and preprocessing.as_uint8:
                if preprocessing.max_intensity_projection:
                    # project one channel at a time, so only a single plane is kept in memory
                    projected = None
                    for channel in array:
                        channel = _scale_to_uint8(channel, preprocessing.clip_percentile)
                        projected = channel if projected is None else np.maximum(projected, channel, out=projected)
                    array = projected
                else:
                    array = np.asarray(
                        [_scale_to_uint8(channel, preprocessing.clip_percentile) for channel in array],
                    )
            array = sitk.GetImageFromArray(np.squeeze(np.asarray(array)))  # type: ignore[assignment]
            logger.trace(f"Pre-processed dask array in {timer()} ({array.GetSize()})")
    return array


def resize_image(
    array: np.ndarray,
    resolution: float,
    is_rgb: bool | None = None,
    max_size: int = 2048,
    as_sitk: bool = False,
) -> tuple[np.ndarray | sitk.Image, float]:
    """Resize the image to a maximum size.

    Parameters
    ----------
    array : np.ndarray
        Image, which could be 2D, RGB or multichannel.
    resolution : float
        Resolution for the image in microns per pixel.
    is_rgb : bool, optional
        Flag indicating if the image is RGB.
    max_size : int
        Maximum size in pixels. This will be applied to the longest dimension of the image.
    as_sitk : bool
        Convert image to SimpleITK image.
    """
    with MeasureTimer() as timer:
        # SimpleITK's `GetSize` is (x, y[, z]), so take the shape in numpy (row, column) order instead
        shape = sitk.GetArrayViewFromImage(array).shape if isinstance(array, sitk.Image) else array.shape
        is_rgb = is_rgb if isinstance(is_rgb, bool) else guess_rgb(shape)
        ndim = len(shape)

        if ndim == 2:
            height, width = shape
        elif is_rgb:
            height, width, _ = shape
        else:
            _, height, width = shape
        longest_dim = max(height, width)
        if longest_dim > max_size:
            scale_factor = max_size / longest_dim
            new_width = int(width * scale_factor)
            new_height = int(height * scale_factor)

            array = convert_image_to_array(array)
            if array.ndim == 2:
                array = cv2.resize(array, (new_width, new_height), interpolation=cv2.INTER_AREA)
            elif is_rgb:
                array = np.asarray(
                    [
                        cv2.resize(array[:, :, i], (new_width, new_height), interpolation=cv2.INTER_AREA)
                        for i in range(array.shape[2])
                    ],
                )
            else:
                array = np.asarray(
                    [
                        cv2.resize(array[i, :, :], (new_width, new_height), interpolation=cv2.INTER_AREA)
                        for i in range(array.shape[0])
                    ],
                )
            resolution = resolution / scale_factor
            logger.debug(f"Resized image to {array.shape} at resolution {resolution:.2f} um/px in {timer()}")
    if as_sitk and not isinstance(array, sitk.Image):
        array = sitk.GetImageFromArray(array)
    return array, resolution


def convert_and_cast(image: sitk.Image, preprocessing: Preprocessing | None = None) -> sitk.Image:
    """Covert the image to uint8 if specified in preprocessing."""
    with MeasureTimer() as timer:
        if preprocessing is not None and preprocessing.as_uint8 and image.GetPixelID() != sitk.sitkUInt8:
            image = sitk.RescaleIntensity(image)
            image = sitk.Cast(image, sitk.sitkUInt8)
            logger.trace(f"Converted image to uint8 in {timer()} ({image.GetSize()})")
    return image


def sitk_vect_to_gs(image: sitk.Image) -> sitk.Image:
    """Converts simpleITK RGB image to greyscale using cv2.

    Parameters
    ----------
    image
        SimpleITK image.

    Returns
    -------
        Greyscale SimpleITK image
    """
    image = sitk.GetArrayFromImage(image)
    if image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return sitk.GetImageFromArray(image, isVector=False)


def sitk_max_int_proj(image: sitk.Image) -> sitk.Image:
    """Finds maximum intensity projection of multi-channel SimpleITK image.

    Parameters
    ----------
    image
        multichannel SimpleITK image

    Returns
    -------
    SimpleITK image
    """
    # check if there are 3 dimensions (XYC)
    size = image.GetSize()
    if len(image.GetSize()) == 3:
        if size[2] < size[0]:
            return sitk.MaximumProjection(image, 2)[:, :, 0]
        return sitk.MaximumProjection(image, 0)[0, :, :]
    # logger.warning("Cannot perform maximum intensity project on single channel image")
    return image


def sitk_mean_int_proj(image: sitk.Image) -> sitk.Image:
    """Finds maximum intensity projection of multi-channel SimpleITK image.

    Parameters
    ----------
    image
        multichannel SimpleITK image

    Returns
    -------
    SimpleITK image
    """
    # check if there are 3 dimensions (XYC)
    size = image.GetSize()
    if len(image.GetSize()) == 3:
        if size[2] < size[0]:
            return sitk.MeanProjection(image, 2)[:, :, 0]
        return sitk.MeanProjection(image, 0)[0, :, :]
    # logger.warning("Cannot perform mean intensity project on single channel image")
    return image


def sitk_inv_int(image: sitk.Image, mask_zeros: bool = True) -> sitk.Image:
    """Inverts intensity of images for registration, useful for alignment of bright field and fluorescence images."""
    if image.GetPixelID() == sitk.sitkUInt8:
        array = sitk.GetArrayViewFromImage(image)
        inverted = 255 - array
        if mask_zeros:
            inverted[array == 0] = 0
        return sitk.GetImageFromArray(inverted)
    mask = None
    if mask_zeros:
        image = sitk.GetArrayFromImage(image)
        mask = image < 1
        image = sitk.GetImageFromArray(image)
    image = sitk.InvertIntensity(image)
    if mask is not None and mask_zeros:
        image = sitk.GetArrayFromImage(image)
        image[mask] = 0
        image = sitk.GetImageFromArray(image)
    return image


def contrast_enhance(image: sitk.Image, alpha: float = 7, beta: float = 1) -> sitk.Image:
    """Enhance contrast of image."""
    image, spacing = _sitk_to_numpy(image)
    image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    return _numpy_to_sitk(image, spacing)


def equalize_histogram(image: sitk.Image) -> sitk.Image:
    """Equalize histogram of image."""
    image, spacing = _sitk_to_numpy(image, True)
    image = cv2.equalizeHist(image)
    return _numpy_to_sitk(image, spacing)


def clip_intensity(image: sitk.Image, min_val: int = 0, max_val: int = 255) -> sitk.Image:
    """Clip intensity of image."""
    image, spacing = _sitk_to_numpy(image)
    mask_below = image < min_val
    image[mask_below] = 0
    mask_above = image > max_val
    image[mask_above] = max_val
    # image = np.clip(image, min_val, max_val)
    return _numpy_to_sitk(image, spacing)


def equalize_clahe(image: sitk.Image) -> sitk.Image:
    """Equalize histogram of image."""
    image, spacing = _sitk_to_numpy(image, True)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16))
    image = clahe.apply(image)
    return _numpy_to_sitk(image, spacing)


def equalize_adapthist(image: sitk.Image) -> sitk.Image:
    """Equalize histogram of image."""
    from skimage import exposure

    image, spacing = _sitk_to_numpy(image, True)
    image = exposure.equalize_adapthist(image)
    return _numpy_to_sitk(image, spacing)


def norm_and_adjust(image: sitk.Image) -> sitk.Image:
    """Normalize and brightness adjustment."""
    image, spacing = _sitk_to_numpy(image, True)
    image = cv2.normalize(image, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    image = cv2.add(image, 50)
    return _numpy_to_sitk(image, spacing)


def median_filter(image: sitk.Image) -> sitk.Image:
    """Equalize histogram of image."""
    image, spacing = _sitk_to_numpy(image)
    image = cv2.medianBlur(image, 5)
    return _numpy_to_sitk(image, spacing)


def remove_background_rolling_ball(image: sitk.Image) -> sitk.Image:
    """Remove background using rolling ball algorithm."""
    from skimage.restoration import rolling_ball

    image, spacing = _sitk_to_numpy(image)
    background = rolling_ball(image)
    image = image - background
    return _numpy_to_sitk(image, spacing)


def _estimate_background(array: np.ndarray, diameter_um: float, pixel_size: float, operation: int) -> np.ndarray:
    """Estimate the background of an image with a morphological opening or closing.

    The kernel diameter is given in micrometers, so the result does not depend on the resolution of the image. Large
    kernels are applied to a downscaled copy (so that the kernel is at most `BACKGROUND_MAX_KERNEL_PX` wide) and the
    estimate is upscaled back to the original size, which keeps the cost low for whole-slide images.

    The copy is made by averaging on purpose. That removes the noise before the opening/closing, so the estimate sits
    near the local mean instead of the noise envelope (part of the noise floor is clipped to zero). Unlike the exact
    operation, this makes the result almost independent of resolution, so the preview matches the registration image.
    Min/max-pooling would follow the exact operation more closely but match the preview less well.

    Parameters
    ----------
    array
        2D image.
    diameter_um
        Diameter of the structuring element in micrometers. Structures smaller than this are not part of the background.
    pixel_size
        Pixel size of `array` in micrometers.
    operation
        Either `cv2.MORPH_OPEN` (bright structures on dark background) or `cv2.MORPH_CLOSE` (dark on bright).

    Returns
    -------
    background
        Background estimate with the same shape and dtype as `array`.
    """
    kernel_px = diameter_um / max(pixel_size, 1e-6)
    height, width = array.shape[:2]
    scale = min(1.0, BACKGROUND_MAX_KERNEL_PX / kernel_px)
    small = array
    if scale < 1.0:
        small_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        small = cv2.resize(array, small_size, interpolation=cv2.INTER_AREA)
    size = max(3, round(kernel_px * scale) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    background = cv2.morphologyEx(small, operation, kernel)
    if small is not array:
        background = cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR)
    return background


def remove_background_blackhat(
    image: sitk.Image, pixel_size: float, diameter_um: float = BACKGROUND_BLACKHAT_DIAMETER_UM
) -> sitk.Image:
    """Keep dark structures smaller than `diameter_um` (black top-hat), removing the bright background."""
    array, spacing = _sitk_to_numpy(image)
    background = _estimate_background(array, diameter_um, pixel_size, cv2.MORPH_CLOSE)
    array = cv2.subtract(background, array)
    return _numpy_to_sitk(array, spacing)


def remove_background_tophat(
    image: sitk.Image, pixel_size: float, diameter_um: float = BACKGROUND_TOPHAT_DIAMETER_UM
) -> sitk.Image:
    """Keep bright structures smaller than `diameter_um` (white top-hat), removing the dark background."""
    array, spacing = _sitk_to_numpy(image)
    background = _estimate_background(array, diameter_um, pixel_size, cv2.MORPH_OPEN)
    array = cv2.subtract(array, background)
    return _numpy_to_sitk(array, spacing)


def remove_background_noise(
    image: sitk.Image,
    pixel_size: float,
    diameter_um: float = BACKGROUND_NOISE_DIAMETER_UM,
    smooth: bool = False,
) -> sitk.Image:
    """Remove a slowly varying background and speckle noise from a 2D image.

    Parameters
    ----------
    image
        Single-channel image.
    pixel_size
        Pixel size of `image` in micrometers.
    diameter_um
        Structures larger than this (in micrometers) are treated as background.
    smooth
        If True, the result is additionally smoothed with a small Gaussian blur.
    """
    array, spacing = _sitk_to_numpy(image)
    # mild speckle reduction (keeps edges)
    array = cv2.medianBlur(array, 3)
    background = _estimate_background(array, diameter_um, pixel_size, cv2.MORPH_OPEN)
    array = cv2.subtract(array, background)
    if smooth:
        array = cv2.GaussianBlur(array, (0, 0), 1.0)
    return _numpy_to_sitk(array, spacing)


def remove_background(image: sitk.Image, mode: BackgroundSubtractType, pixel_size: float) -> sitk.Image:
    """Remove the background of a single-channel image.

    Parameters
    ----------
    image
        Single-channel image.
    mode
        Background removal method.
    pixel_size
        Pixel size of `image` in micrometers, used to convert the kernel sizes from micrometers to pixels.
    """
    if mode == BackgroundSubtractType.SHARP:
        return remove_background_noise(image, pixel_size)
    if mode == BackgroundSubtractType.SMOOTH:
        return remove_background_noise(image, pixel_size, smooth=True)
    if mode == BackgroundSubtractType.BLACKHAT:
        return remove_background_blackhat(image, pixel_size)
    if mode == BackgroundSubtractType.TOPHAT:
        return remove_background_tophat(image, pixel_size)
    if mode == BackgroundSubtractType.BILATERAL:
        return bilateral_filter(image)
    return image


def denoise_general(image: sitk.Image, h: int = 12) -> sitk.Image:
    """Denoise general."""
    image, spacing = _sitk_to_numpy(image)
    # Strong grain removal
    image = cv2.fastNlMeansDenoising(image, None, h=h, templateWindowSize=7, searchWindowSize=21)
    return _numpy_to_sitk(image, spacing)


def bilateral_filter(image: sitk.Image, d: int = 5, color: int = 75, space: int = 75) -> sitk.Image:
    """Equalize histogram of image."""
    image, spacing = _sitk_to_numpy(image)
    image = cv2.bilateralFilter(image, d, color, space)
    return _numpy_to_sitk(image, spacing)


def nlmeans_filter(image: sitk.Image) -> sitk.Image:
    """Non-local means denoising."""
    image, spacing = _sitk_to_numpy(image)
    image = cv2.fastNlMeansDenoising(image, None, 10, 7, 21)
    return _numpy_to_sitk(image, spacing)


def background_subtract(image: sitk.Image) -> sitk.Image:
    """Subtract background from image."""
    image, spacing = _sitk_to_numpy(image)
    image = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    return _numpy_to_sitk(image, spacing)


def _has_background_subtract(preprocessing: Preprocessing) -> bool:
    return bool(preprocessing.background_subtract) and preprocessing.background_subtract != BackgroundSubtractType.NONE


def reduce_to_single_plane(image: sitk.Image, preprocessing: Preprocessing) -> sitk.Image:
    """Cast the image and reduce multi-channel images to a single plane (maximum or mean intensity projection)."""
    with MeasureTimer() as timer:
        image = convert_and_cast(image, preprocessing)
        if preprocessing.max_intensity_projection and image.GetDepth() > 1:
            image = sitk_max_int_proj(image)
            logger.trace(f"Maximum intensity projection applied in {timer(since_last=True)} ({image.GetSize()})")
        if image.GetDepth() > 1:
            logger.warning("Image has more than one channel, mean intensity projection will be used")
            image = sitk_mean_int_proj(image)
            # mean projection returns a float image, so convert it again
            image = convert_and_cast(image, preprocessing)
            logger.trace(f"Mean intensity projection applied in {timer(since_last=True)} ({image.GetSize()})")
    return image


def preprocess_intensity(
    image: sitk.Image,
    preprocessing: Preprocessing,
    pixel_size: float,
    is_rgb: bool,
) -> sitk.Image:
    """Preprocess image intensity data to single channel image.

    `pixel_size` must be the pixel size of `image`, since background removal kernels are defined in micrometers.
    """
    image = reduce_to_single_plane(image, preprocessing)
    with MeasureTimer() as timer:
        if _has_background_subtract(preprocessing):
            image = remove_background(image, preprocessing.background_subtract, pixel_size)
            logger.trace(f"Background removed ({preprocessing.background_subtract}) in {timer(since_last=True)}")
        # contrast enhancement
        if preprocessing.equalize_histogram:
            # image = equalize_histogram(image)
            image = equalize_clahe(image)
            logger.trace(f"Equalized histogram applied in {timer(since_last=True)} ({image.GetSize()})")
        if preprocessing.contrast_enhance:
            image = contrast_enhance(image)
            logger.trace(f"Contrast enhancement applied in {timer(since_last=True)} ({image.GetSize()})")
        if preprocessing.invert_intensity:
            image = sitk_inv_int(image)
            logger.trace(f"Inverted intensity in {timer(since_last=True)} ({image.GetSize()})")
        # custom pre-processing
        if preprocessing.custom_processing:
            for k, v in preprocessing.custom_processing.items():
                logger.trace(f"Performing preprocessing step: {k} in {timer(since_last=True)} ({image.GetSize()})")
                image = v(image)
        image.SetSpacing((pixel_size, pixel_size))
    return image


def compute_mask_to_bbox(mask: sitk.Image, mask_padding: int = 100) -> BoundingBox:
    """Calculate bbox of mask."""
    mask.SetSpacing((1, 1))
    mask_size = mask.GetSize()  # type: ignore[no-untyped-call]
    mask = sitk.Threshold(mask, 1, 255)
    mask = sitk.ConnectedComponent(mask)

    label_stats = sitk.LabelShapeStatisticsImageFilter()  # type: ignore[no-untyped-call]
    label_stats.SetBackgroundValue(0)  # type: ignore[no-untyped-call]
    label_stats.ComputePerimeterOff()  # type: ignore[no-untyped-call]
    label_stats.ComputeFeretDiameterOff()  # type: ignore[no-untyped-call]
    label_stats.ComputeOrientedBoundingBoxOff()  # type: ignore[no-untyped-call]
    label_stats.Execute(mask)  # type: ignore[no-untyped-call]

    bb_points = []
    for label in label_stats.GetLabels():
        x1, y1, xw, yh = label_stats.GetBoundingBox(label)
        x2, y2 = x1 + xw, y1 + yh
        lab_points = np.asarray([[x1, y1], [x2, y2]])
        bb_points.append(lab_points)

    bb_points = np.concatenate(bb_points)
    x_min = np.min(bb_points[:, 0])
    y_min = np.min(bb_points[:, 1])
    x_max = np.max(bb_points[:, 0])
    y_max = np.max(bb_points[:, 1])

    if (x_min - mask_padding) < 0:
        x_min = 0
    else:
        x_min -= mask_padding

    if (y_min - mask_padding) < 0:
        y_min = 0
    else:
        y_min -= mask_padding

    if (x_max + mask_padding) > mask_size[0]:
        x_max = mask_size[0]
    else:
        x_max += mask_padding

    if (y_max + mask_padding) > mask_size[1]:
        y_max = mask_size[1]
    else:
        y_max += mask_padding

    x_width = x_max - x_min
    y_height = y_max - y_min
    return BoundingBox(x_min, y_min, x_width, y_height)


def downsample_image(
    image: sitk.Image, mask: sitk.Image | None, pixel_size: float, factor: int
) -> tuple[sitk.Image, sitk.Image | None, float]:
    """Downsample image (and mask) by an integer factor, returning them with the new pixel size.

    Every `factor`-th pixel is kept, starting with the first one, so that the origin of the image does not move.
    """
    image.SetSpacing((pixel_size, pixel_size))  # type: ignore[no-untyped-call]
    image = image[::factor, ::factor]
    if mask is not None:
        mask.SetSpacing((pixel_size, pixel_size))  # type: ignore[no-untyped-call]
        mask = mask[::factor, ::factor]
    return image, mask, image.GetSpacing()[0]  # type: ignore[no-untyped-call]


def preprocess_spatial(
    image: sitk.Image,
    preprocessing: Preprocessing,
    pixel_size: float,
    mask: sitk.Image | None = None,
    imported_transforms=None,
    transform_mask: bool = True,
    spatial: bool = True,
    original_size: tuple[int, int] | None = None,
    full_grid: ImageGrid | None = None,
) -> tuple[sitk.Image, sitk.Image | None, list[dict], tuple]:
    """
    Spatial preprocessing of the reg_image.

    If `original_size` is given, the image (and mask) were already downsampled by the caller and `pixel_size` is the
    downsampled pixel size, so downsampling is skipped.

    `full_grid` is the grid of the full-size image when `image` was reduced for the registration only (before any
    downsampling). Flips and rotations are made around the centre of the full-size image, so that the frame of the
    pre-processed image is the same for every pixel cap and downsampling factor.

    Returns
    -------
    image: sitk.Image
        Spatially pre-processed image ready for registration
    mask: sitk.Image, optional
        Spatially pre-processed mask ready for registration
    transforms: list of transforms
        List of pre-initial transformations.
    original_size_transform: tuple, optional
        Transform to return the image to its original size.
    transform_mask : bool
        If True, mask will be transformed using the same transformation parameters as the image.
    """
    transforms: list[dict] = []
    already_downsampled = original_size is not None
    original_size = original_size or image.GetSize()  # type: ignore[no-untyped-call]
    if full_grid is None:
        full_grid = ImageGrid(
            original_size[:2], pixel_size / preprocessing.downsample if already_downsampled else pixel_size
        )

    with MeasureTimer() as timer:
        if preprocessing.downsample > 1 and spatial and not already_downsampled:
            image, mask, pixel_size = downsample_image(image, mask, pixel_size, preprocessing.downsample)
            logger.trace(
                f"Downsampled image (factor {preprocessing.downsample}) in {timer(since_last=True)} ({image.GetSize()})"
            )

        # apply affine transformation
        if preprocessing.affine is not None and spatial:
            affine_tform = preprocessing.affine
            if isinstance(affine_tform, np.ndarray):
                size = affine_to_itk_affine(affine_tform, full_grid.size, full_grid.spacing, True)["Size"]
                full_grid = full_grid._replace(size=(int(size[0]), int(size[1])))
                affine_tform = affine_to_itk_affine(  # type: ignore[assignment]
                    affine_tform,
                    original_size,
                    pixel_size,
                    True,
                )
            transforms.append(affine_tform)  # type: ignore[arg-type]
            composite_transform, _, final_tform = prepare_wsireg_transform_data({"initial": [affine_tform]})
            image = transform_plane(image, final_tform, composite_transform, linear=True)

            if mask is not None and transform_mask:
                mask.SetSpacing((pixel_size, pixel_size))  # type: ignore[no-untyped-call]
                mask = transform_plane(mask, final_tform, composite_transform)
            logger.trace(f"Applied affine transformation in {timer(since_last=True)} ({image.GetSize()})")

        # flip image
        if preprocessing.flip and spatial:
            flip_tform = generate_affine_flip_transform(image, pixel_size, preprocessing.flip.value, full_grid)
            transforms.append(flip_tform)
            composite_transform, _, final_tform = prepare_wsireg_transform_data({"initial": [flip_tform]})
            image = transform_plane(image, final_tform, composite_transform, linear=True)

            if mask is not None and transform_mask:
                mask.SetSpacing((pixel_size, pixel_size))  # type: ignore[no-untyped-call]
                mask = transform_plane(mask, final_tform, composite_transform)
            logger.trace(
                f"Applied flip transformation ({preprocessing.flip.value}) in"
                f" {timer(since_last=True)} ({image.GetSize()})"
            )

        # rotate counter-clockwise
        if float(preprocessing.rotate_counter_clockwise) != 0.0 and spatial:
            rot_tform = generate_rigid_rotation_transform(
                image, pixel_size, preprocessing.rotate_counter_clockwise, full_grid
            )
            transforms.append(rot_tform)
            composite_transform, _, final_tform = prepare_wsireg_transform_data({"initial": [rot_tform]})
            image = transform_plane(image, final_tform, composite_transform, linear=True)

            if mask is not None and transform_mask:
                mask.SetSpacing((pixel_size, pixel_size))  # type: ignore[no-untyped-call]
                mask = transform_plane(mask, final_tform, composite_transform)
            logger.trace(
                f"Applied rotation transformation ({preprocessing.rotate_counter_clockwise}) in"
                f" {timer(since_last=True)} ({image.GetSize()})"
            )

        # translate x/y image
        if (preprocessing.translate_x or preprocessing.translate_y) and spatial:
            translation_transform = generate_rigid_translation_transform_alt(
                image,
                pixel_size,
                preprocessing.translate_x,
                preprocessing.translate_y,
            )
            transforms.append(translation_transform)
            composite_transform, _, final_tform = prepare_wsireg_transform_data({"initial": [translation_transform]})
            image = transform_plane(image, final_tform, composite_transform, linear=True)

            if mask is not None and transform_mask:
                mask.SetSpacing((pixel_size, pixel_size))  # type: ignore[no-untyped-call]
                mask = transform_plane(mask, final_tform, composite_transform)
            logger.trace(
                f"Applied translation ({preprocessing.translate_x}, {preprocessing.translate_y})"
                f" transformation in {timer(since_last=True)} ({image.GetSize()})"
            )

        original_size_transform = None
        if preprocessing.use_crop and (preprocessing.crop_bbox or preprocessing.crop_polygon):
            # crops are in micrometers; a polygon crops to its bounding box
            if preprocessing.crop_bbox:
                crop = preprocessing.crop_bbox
                x, y, width, height = crop.x[0], crop.y[0], crop.width[0], crop.height[0]
            else:
                crop = preprocessing.crop_polygon
                xy = np.concatenate([np.asarray(xy_) for xy_ in crop.xy])
                x, y = (int(v) for v in np.floor(xy.min(axis=0)))
                width, height = (math.ceil(v) for v in xy.max(axis=0) - (x, y))
            translation_transform = generate_rigid_translation_transform(image, pixel_size, x, y, width, height)
            transforms.append(translation_transform)
            composite_transform, _, final_tform = prepare_wsireg_transform_data(
                {"initial": [translation_transform]},
            )
            image = transform_plane(image, final_tform, composite_transform, linear=True)
            original_size_transform = generate_rigid_original_transform(
                original_size,
                deepcopy(translation_transform),
            )

            if mask is not None:
                mask.SetSpacing((pixel_size, pixel_size))  # type: ignore[no-untyped-call]
                mask = transform_plane(mask, final_tform, composite_transform)
            if preprocessing.crop_bbox is None:
                image = _zero_outside_polygon(image, crop.xy, (x, y), pixel_size)
            logger.trace(f"Applied cropping ({crop}) in {timer(since_last=True)} ({image.GetSize()})")
    return image, mask, transforms, original_size_transform  # type: ignore[return-value]


def _zero_outside_polygon(
    image: sitk.Image, polygons: list[np.ndarray], origin: tuple[int, int], pixel_size: float
) -> sitk.Image:
    """Set pixels outside the polygons (xy, micrometers) to 0, where `origin` is the image's top-left corner."""
    width, height = image.GetSize()[:2]  # type: ignore[no-untyped-call]
    keep = Polygon([(np.asarray(xy) - origin) / pixel_size for xy in polygons]).to_mask((height, width))
    array = sitk.GetArrayFromImage(image)  # type: ignore[no-untyped-call]
    if image.GetNumberOfComponentsPerPixel() > 1:  # type: ignore[no-untyped-call]
        keep = keep[..., None]
    masked = sitk.GetImageFromArray(array * keep, isVector=image.GetNumberOfComponentsPerPixel() > 1)  # type: ignore[no-untyped-call]
    masked.CopyInformation(image)  # type: ignore[no-untyped-call]
    return masked


def create_thumbnail(input_image: sitk.Image, max_thumbnail_size: int = 512) -> sitk.Image:
    """
    Creates a thumbnail from a SimpleITK.Image.

    Parameters
    ----------
    input_image:
        The input SimpleITK.Image object.
    max_thumbnail_size:
        The maximum size of the thumbnail's longest dimension.

    Returns
    -------
    - A SimpleITK.Image object representing the thumbnail.
    """
    # Get the original size and spacing
    original_size = input_image.GetSize()  # type: ignore[no-untyped-call]
    original_spacing = input_image.GetSpacing()  # type: ignore[no-untyped-call]

    # Calculate the aspect ratio and new size while maintaining the aspect ratio
    aspect_ratio = original_size[1] / original_size[0]
    if original_size[0] > original_size[1]:
        new_size = [max_thumbnail_size, int(max_thumbnail_size * aspect_ratio)]
    else:
        new_size = [int(max_thumbnail_size / aspect_ratio), max_thumbnail_size]

    # Calculate new spacing to maintain the aspect ratio
    new_spacing = [
        original_spacing[0] * (original_size[0] / new_size[0]),
        original_spacing[1] * (original_size[1] / new_size[1]),
    ]

    # Resample the image to the new size
    resampler = sitk.ResampleImageFilter()  # type: ignore[no-untyped-call]
    resampler.SetSize(new_size)  # type: ignore[no-untyped-call]
    resampler.SetOutputSpacing(new_spacing)  # type: ignore[no-untyped-call]
    resampler.SetOutputOrigin(input_image.GetOrigin())  # type: ignore[no-untyped-call]
    resampler.SetOutputDirection(input_image.GetDirection())  # type: ignore[no-untyped-call]
    resampler.SetInterpolator(sitk.sitkLinear)  # type: ignore[no-untyped-call]
    return resampler.Execute(input_image)  # type: ignore[no-untyped-call]


def preprocess(
    image: sitk.Image,
    mask: sitk.Image | None,
    preprocessing: Preprocessing,
    pixel_size: float,
    is_rgb: bool,
    transforms: list,
    transform_mask: bool = True,
    check: bool = False,
    spatial: bool = True,
    full_grid: ImageGrid | None = None,
) -> tuple[sitk.Image, sitk.Image, list, list]:
    """Run full intensity and spatial preprocessing.

    The `preprocessing` object is copied so the caller's instance is never modified. `full_grid` is the grid of the
    full-size image when `image` was reduced for the registration, see `preprocess_spatial`.
    """
    preprocessing = preprocessing.model_copy(deep=True)
    # force invert intensity for dark images
    if check:
        if preprocessing.image_type == ImageType.DARK:
            preprocessing.invert_intensity = False
        elif preprocessing.image_type == ImageType.LIGHT:
            preprocessing.max_intensity_projection = False
            preprocessing.contrast_enhance = False
            if is_rgb:
                preprocessing.invert_intensity = True
    # Always convert to uint8
    preprocessing.as_uint8 = True

    # background removal is expensive at full resolution, so downsample first when it is requested
    original_size = None
    if spatial and preprocessing.downsample > 1 and _has_background_subtract(preprocessing):
        image = reduce_to_single_plane(image, preprocessing)
        original_size = image.GetSize()  # type: ignore[no-untyped-call]
        image, mask, pixel_size = downsample_image(image, mask, pixel_size, preprocessing.downsample)
    # intensity-based pre-processing (includes conversion to uint8 and reduction to a single channel)
    image = preprocess_intensity(image, preprocessing, pixel_size, is_rgb)
    # spatial pre-processing
    image, mask, transforms, original_size_transform = preprocess_spatial(
        image,
        preprocessing,
        pixel_size,
        mask,
        transforms,
        transform_mask=transform_mask,
        spatial=spatial,
        original_size=original_size,
        full_grid=full_grid,
    )
    # ensure that intensity-based pre-processing resulted in a single-channel image
    if image.GetDepth() >= 1:  # type: ignore[no-untyped-call]
        raise ValueError("preprocessing did not result in a single image plane\nmulti-channel or 3D image return")
    if image.GetNumberOfComponentsPerPixel() > 1:  # type: ignore[no-untyped-call]
        raise ValueError(
            "preprocessing did not result in a single image plane\nmulti-component / RGB(A) image returned",
        )
    return image, mask, transforms, original_size_transform  # type: ignore[return-value]


def preprocess_preview(
    image: np.ndarray,
    is_rgb: bool,
    resolution: float,
    preprocessing: Preprocessing,
    initial_transforms: list | None = None,
    transform_mask: bool = False,
    spatial: bool = True,
    resize: bool = True,
    valis: bool = False,
) -> tuple[np.ndarray, float]:
    """Complete pre-processing."""
    channel_names = preprocessing.channel_names

    # process image
    image = preprocess_dask_array(  # type: ignore[assignment]
        image,  # type: ignore[arg-type]
        channel_names,  # type: ignore[arg-type]
        is_rgb=is_rgb,
        preprocessing=preprocessing,
    )
    # resize the image so that it's not too large during preview
    if resize:
        image, resolution = resize_image(image, resolution, as_sitk=True)
    # convert and cast
    image = convert_and_cast(image, preprocessing)  # type: ignore[assignment,arg-type]

    # if the mask is not going to be transformed, then we don't need to retrieve it at this moment in time
    image, _mask, initial_transforms, _original_size_transform = preprocess(  # type: ignore[assignment]
        image,  # type: ignore[arg-type]
        None,
        preprocessing=preprocessing,
        pixel_size=resolution,
        is_rgb=is_rgb,
        transforms=initial_transforms,  # type: ignore[arg-type]
        transform_mask=transform_mask,
        check=False,
        spatial=spatial,
    )
    if preprocessing.downsample:
        resolution *= preprocessing.downsample
    return sitk.GetArrayFromImage(image), resolution  # type: ignore[return-value,arg-type]


def preprocess_preview_valis(
    image: np.ndarray,
    is_rgb: bool,
    resolution: float,
    preprocessing: Preprocessing,
    initial_transforms: list | None = None,
    transform_mask: bool = False,
    spatial: bool = True,
    resize: bool = True,
) -> tuple[np.ndarray, float]:
    """Complete pre-processing."""
    if preprocessing.method == "I2RegPreprocessor":
        channel_names = preprocessing.channel_names

        # process image
        image = preprocess_dask_array(  # type: ignore[assignment]
            image,  # type: ignore[arg-type]
            channel_names,  # type: ignore[arg-type]
            preprocessing=preprocessing,
        )
        # resize the image so that it's not too large during preview
        if resize:
            image, resolution = resize_image(image, resolution, as_sitk=True)
        # convert and cast
        image = convert_and_cast(image, preprocessing)  # type: ignore[assignment,arg-type]

        # if mask is not going to be transformed, then we don't need to retrieve it at this moment in time
        # set image
        image, _mask, initial_transforms, _original_size_transform = preprocess(  # type: ignore[assignment]
            image,  # type: ignore[arg-type]
            None,
            preprocessing,
            resolution,
            is_rgb,
            initial_transforms,  # type: ignore[arg-type]
            transform_mask=transform_mask,
            check=False,
            spatial=spatial,
        )
        if preprocessing.downsample:
            resolution *= preprocessing.downsample
        return sitk.GetArrayFromImage(image), resolution  # type: ignore[arg-type]

    from image2image_reg.valis.utilities import get_processor, require_image2image_valis

    require_image2image_valis()
    from image2image_valis.preprocessing import process
    from image2image_valis.project import Settings

    image = np.asarray(image)
    if image.ndim == 3 and not is_rgb:
        image = np.moveaxis(image, 0, 2)  # image2image-valis expects channels-last images
    processor = get_processor(preprocessing, is_rgb)
    if processor is None:  # same default as the registration
        spec = Settings().brightfield if is_rgb else Settings().fluorescence
        processor = spec.name, dict(spec.params)
    name, params = processor
    if isinstance(params.get("channel"), str):  # channel names are not known here
        params["channel"] = 0
    # `downsample` is not used by the image2image-valis processors (nor by the registration): the image keeps its size
    return process(image, name, **params), resolution
