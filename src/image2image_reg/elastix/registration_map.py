"""Parameter maps for registration."""

from __future__ import annotations

from copy import deepcopy


def _preset(base: dict[str, list[str]], **overrides: list[str]) -> dict[str, list[str]]:
    """Return a deep copy of `base` updated with `overrides`.

    Keys are kept in alphabetical order (the order elastix parameter files are written in) and no list
    is shared with `base` or `overrides`.
    """
    merged = {**base, **overrides}
    return deepcopy({key: merged[key] for key in sorted(merged)})


_LINEAR_STEP_LENGTH = ["100.0", "75.0", "66.0", "50.0", "25.0", "15.0", "10.0", "10.0", "5.0", "1.0"]
_NL_STEP_LENGTH = ["100", "90", "70", "50", "40", "30", "20", "10", "1", "1"]
_NL_GRID_SPACING = [
    *("512", "512", "392", "392", "256", "256", "128", "128", "64", "64"),
    *("32", "32", "16", "16", "4", "4", "2", "2", "1", "1"),
]

# values shared by all presets (Transform is set per preset)
_BASE = {
    "AutomaticScalesEstimation": ["true"],
    "AutomaticTransformInitialization": ["true"],
    "BSplineInterpolationOrder": ["1"],
    "CompressResultImage": ["true"],
    "DefaultPixelValue": ["0"],
    "ErodeMask": ["false"],  # could also be true - need to experiment
    "FinalBSplineInterpolationOrder": ["1"],
    "FixedImageDimension": ["2"],
    "FixedImagePyramid": ["FixedRecursiveImagePyramid"],
    "FixedInternalImagePixelType": ["float"],
    "HowToCombineTransforms": ["Compose"],
    "ImageSampler": ["Random"],
    "Interpolator": ["LinearInterpolator"],
    "MaximumNumberOfIterations": ["200"],
    "MaximumNumberOfSamplingAttempts": ["25"],
    "MaximumStepLength": _LINEAR_STEP_LENGTH,
    "Metric": ["AdvancedMattesMutualInformation"],
    "MovingImageDimension": ["2"],
    "MovingImagePyramid": ["MovingRecursiveImagePyramid"],
    "MovingInternalImagePixelType": ["float"],
    "NewSamplesEveryIteration": ["true"],
    "NumberOfHistogramBins": ["32"],
    "NumberOfResolutions": ["10"],
    "NumberOfSpatialSamples": ["10000"],
    "Optimizer": ["AdaptiveStochasticGradientDescent"],
    "Registration": ["MultiResolutionRegistration"],
    "RequiredRatioOfValidSamples": ["0.05"],
    "ResampleInterpolator": ["FinalNearestNeighborInterpolator"],
    "Resampler": ["DefaultResampler"],
    "ResultImageFormat": ["mha"],
    "ResultImagePixelType": ["short"],
    "UseDirectionCosines": ["true"],
    "WriteResultImage": ["false"],
    "WriteTransformParametersEachResolution": ["true"],
}

_rigid = _preset(_BASE, NumberOfHistogramBins=["16"], Transform=["EulerTransform"])
_affine = _preset(_BASE, Transform=["AffineTransform"])
_similarity = _preset(_BASE, Transform=["SimilarityTransform"])
_nl = _preset(
    _BASE,
    AutomaticTransformInitialization=["false"],
    FinalGridSpacingInPhysicalUnits=["100"],
    GridSpacingSchedule=_NL_GRID_SPACING,
    MaximumStepLength=_NL_STEP_LENGTH,
    NumberOfSpatialSamples=["50000"],
    Transform=["BSplineTransform"],
)
_nl_expanded = _preset(_nl, FinalGridSpacingInPhysicalUnits=["50"], MaximumNumberOfIterations=["1000"])

DEFAULT_REGISTRATION_PARAMETERS_MAP = {
    "rigid": _rigid,
    "rigid_expanded": _preset(_rigid, MaximumNumberOfIterations=["500"], NumberOfSpatialSamples=["30000"]),
    "rigid_extreme": _preset(_rigid, MaximumNumberOfIterations=["500"], NumberOfSpatialSamples=["75000"]),
    "affine": _affine,
    "affine_expanded": _preset(_affine, MaximumNumberOfIterations=["500"], NumberOfSpatialSamples=["30000"]),
    "affine_extreme": _preset(_affine, MaximumNumberOfIterations=["500"], NumberOfSpatialSamples=["75000"]),
    # note: unlike rigid/affine, the expanded/extreme similarity presets keep 200 iterations
    "similarity": _similarity,
    "similarity_expanded": _preset(_similarity, NumberOfSpatialSamples=["30000"]),
    "similarity_extreme": _preset(_similarity, NumberOfSpatialSamples=["75000"]),
    "nl": _nl,
    "nl_reduced": _preset(
        _nl,
        GridSpacingSchedule=["392", "392", "256", "256", "128", "128", "64", "64", "32", "32"],
        MaximumNumberOfIterations=["150"],
        MaximumStepLength=["50", "40", "30", "20"],
        NumberOfResolutions=["5"],
    ),
    "nl_mid": _preset(
        _nl,
        FinalGridSpacingInPhysicalUnits=["150"],
        GridSpacingSchedule=["512", "512", "128", "128", "64", "64", "32", "32", "2", "2"],
        MaximumStepLength=["100", "70", "50", "30", "10"],
        NumberOfResolutions=["5"],
    ),
    "nl_expanded": _preset(_nl_expanded, NumberOfSpatialSamples=["30000"]),
    "nl_extreme": _preset(_nl_expanded, NumberOfSpatialSamples=["75000"]),
    "nl2": _preset(
        _nl,
        FinalGridSpacingInPhysicalUnits=["75"],
        MaximumStepLength=["25", "20", "15", "10", "10", "8", "5", "5", "5", "2"],
        NumberOfSpatialSamples=["15000"],
    ),
    "nl3": _preset(
        _nl,
        FinalGridSpacingInPhysicalUnits=["200"],
        FixedImagePyramidSchedule=[str(2**2), str(2**2)],
        GridSpacingSchedule=["8", "8"],
        MaximumNumberOfIterations=["1000"],
        MaximumStepLength=["10"],
        MovingImagePyramidSchedule=[str(2**2), str(2**2)],
        NumberOfResolutions=["1"],
        NumberOfSpatialSamples=["125000"],
    ),
    "fi_correction": _preset(
        _rigid,
        AutomaticTransformInitialization=["false"],
        ImagePyramidSchedule=["8", "8", "4", "4", "2", "2", "1", "1"],
        MaximumNumberOfIterations=["75"],
        MaximumStepLength=["100", "50", "20", "10"],
        NumberOfResolutions=["4"],
        WriteResultImage=["true"],
        WriteTransformParametersEachResolution=["false"],
    ),
}

# advanced mean squares (ams) and normalized correlation (anc)
DEFAULT_REGISTRATION_PARAMETERS_MAP.update(
    {
        f"{name}_{suffix}": _preset(DEFAULT_REGISTRATION_PARAMETERS_MAP[name], Metric=[metric])
        for suffix, metric in (("ams", "AdvancedMeanSquares"), ("anc", "AdvancedNormalizedCorrelation"))
        for name in ("rigid", "affine", "similarity", "nl")
    }
)

# do this here so we can exclude the test registrations
AVAILABLE_REGISTRATIONS = list(DEFAULT_REGISTRATION_PARAMETERS_MAP.keys())

# test
DEFAULT_REGISTRATION_PARAMETERS_MAP.update(
    {
        f"{name}_test": _preset(DEFAULT_REGISTRATION_PARAMETERS_MAP[name], MaximumNumberOfIterations=["10"])
        for name in ("rigid", "affine", "similarity", "nl")
    }
)
