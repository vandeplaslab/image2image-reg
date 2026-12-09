"""Parameter maps for registration."""

from __future__ import annotations

from copy import deepcopy


def _transform(transform: str, parameters: list[str], spacing: list[str]) -> dict[str, list[str]]:
    """Return an identity elastix transform map for `transform` with the given parameters and spacing."""
    return deepcopy(
        {
            "Transform": [transform],
            "NumberOfParameters": [str(len(parameters))],
            "TransformParameters": parameters,
            "InitialTransformParametersFileName": ["NoInitialTransform"],
            "HowToCombineTransforms": ["Compose"],
            "FixedImageDimension": ["2"],
            "MovingImageDimension": ["2"],
            "FixedInternalImagePixelType": ["float"],
            "MovingInternalImagePixelType": ["float"],
            "Size": ["0", "0"],
            "Index": ["0", "0"],
            "Spacing": spacing,
            "Origin": ["0.0000", "0.0000"],
            "Direction": [
                "1.0000000000",
                "0.0000000000",
                "0.0000000000",
                "1.0000000000",
            ],
            "UseDirectionCosines": ["true"],
            "CenterOfRotationPoint": ["0", "0"],
            "ResampleInterpolator": ["FinalNearestNeighborInterpolator"],
            "Resampler": ["DefaultResampler"],
            "DefaultPixelValue": ["0.000000"],
            "ResultImageFormat": ["mha"],
            "ResultImagePixelType": ["float"],
            "CompressResultImage": ["true"],
        }
    )


# note: Spacing is ["", ""] for rigid/translation but ["0", "0"] for affine - inconsistent, kept as-is
BASE_RIGID_TRANSFORM = _transform("EulerTransform", ["0", "0", "0"], ["", ""])  # ?, tx, ty
BASE_TRANSLATION_TRANSFORM = _transform("TranslationTransform", ["0", "0"], ["", ""])
BASE_AFFINE_TRANSFORM = _transform("AffineTransform", ["1", "0", "0", "1", "0", "0"], ["0", "0"])
