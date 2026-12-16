from __future__ import annotations

import typing as ty

import SimpleITK as sitk

# Maximum number of pixels used for registration to prevent excessive memory usage and long computation times.
DEFAULT_MAX_REGISTRATION_PIXELS = 0  # 1_000_000_000

# Increment when the output of background removal changes, so previously cached pre-processed images are not reused.
BACKGROUND_SUBTRACT_VERSION = 2

ELX_TO_ITK_INTERPOLATORS: dict[str, ty.Any] = {
    "FinalNearestNeighborInterpolator": sitk.sitkNearestNeighbor,
    "FinalLinearInterpolator": sitk.sitkLinear,
    "FinalBSplineInterpolator": sitk.sitkBSpline,
}
