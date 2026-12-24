from __future__ import annotations

import typing as ty

import SimpleITK as sitk

# Maximum number of pixels used for registration to prevent excessive memory usage and long computation times.
DEFAULT_MAX_REGISTRATION_PIXELS = 0  # 1_000_000_000

# Pixel size (in um) of the registration inputs when `--registration_pixel_size` is passed without a value. Registering
# at native resolution can take ~10x the image size in memory (e.g. ~100 GB for a 0.22 um whole slide image).
DEFAULT_REGISTRATION_PIXEL_SIZE = 1.0

# Smallest side (in pixels) the coarsest pyramid level keeps when a registration starts from a known alignment.
# Coarser levels are skipped as they hold too little structure and can move the images away from that start.
PRE_ALIGNED_MINIMUM_PYRAMID_SIZE = 256

# Smallest side (in pixels) of the coarsest pyramid level of a registration that has to find the overlap itself, when
# its pyramid is built from the image size.
MINIMUM_PYRAMID_SIZE = 64

# Smallest side (in pixels) of the coarsest pyramid level of a registration preset. Coarser levels of a small image
# are dropped, as elastix can fail on levels of a few pixels.
DEFAULT_MINIMUM_PYRAMID_SIZE = 16

# Increment when the output of background removal changes, so previously cached pre-processed images are not reused.
BACKGROUND_SUBTRACT_VERSION = 2

# Increment when the position of downsampled images changes, so previously cached ones are not reused.
DOWNSAMPLE_VERSION = 2

ELX_TO_ITK_INTERPOLATORS: dict[str, ty.Any] = {
    "FinalNearestNeighborInterpolator": sitk.sitkNearestNeighbor,
    "FinalLinearInterpolator": sitk.sitkLinear,
    "FinalBSplineInterpolator": sitk.sitkBSpline,
}
