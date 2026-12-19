"""Registration utilities."""

from __future__ import annotations

import math
import re
import typing as ty
from copy import deepcopy
from pathlib import Path

import itk
import numpy as np
import SimpleITK as sitk
from koyo.json import read_json_data, write_json_data
from koyo.timer import MeasureTimer
from loguru import logger

from image2image_reg.constants import (
    DEFAULT_MAX_REGISTRATION_PIXELS,
    DEFAULT_MINIMUM_PYRAMID_SIZE,
    MINIMUM_PYRAMID_SIZE,
    PRE_ALIGNED_MINIMUM_PYRAMID_SIZE,
)
from image2image_reg.elastix.initialization import estimate_initial_transform, tissue_mask
from image2image_reg.elastix.registration import Registration
from image2image_reg.elastix.transformation_map import BASE_AFFINE_TRANSFORM
from image2image_reg.preprocessing.convert import itk_image_to_sitk_image, sitk_image_to_itk_image
from image2image_reg.wrapper import _resample_mask_to_image, normalize_max_registration_pixels

if ty.TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from image2image_reg.wrapper import ImageWrapper

# transforms whose pyramid is shortened when a registration starts from a known alignment
_LINEAR_TRANSFORMS = ("EulerTransform", "SimilarityTransform", "AffineTransform", "TranslationTransform")
# elastix keys that describe the grid of the fixed image
_FIXED_GRID_KEYS = ("Size", "Spacing", "Origin", "Direction")
_PYRAMID_SCHEDULES = ("ImagePyramidSchedule", "FixedImagePyramidSchedule", "MovingImagePyramidSchedule")
_PER_RESOLUTION_PARAMETERS = {
    "AutomaticParameterEstimation",
    "BSplineInterpolationOrder",
    "CheckNumberOfSamples",
    "ErodeFixedMask",
    "ErodeMask",
    "ErodeMovingMask",
    "GridSpacingSchedule",
    "MaximumNumberOfIterations",
    "MaximumNumberOfSamplingAttempts",
    "MaximumStepLength",
    "NewSamplesEveryIteration",
    "NumberOfHistogramBins",
    "NumberOfSpatialSamples",
    "RequiredRatioOfValidSamples",
    "SP_a",
    "SP_A",
    "SP_alpha",
}


def sitk_pmap_to_dict(pmap: sitk.ParameterMap) -> dict[str, ty.Any]:
    """
    Convert SimpleElastix ParameterMap to python dictionary.

    Parameters
    ----------
    pmap
        SimpleElastix ParameterMap

    Returns
    -------
    Python dict of SimpleElastix ParameterMap
    """
    pmap_dict = {}
    for k, v in pmap.items():
        if k in ["image", "invert"]:
            t_pmap = {}
            for k2, v2 in v.items():
                t_pmap[k2] = v2
            pmap_dict[k] = t_pmap
        else:
            pmap_dict[k] = v
    return pmap_dict


def pmap_dict_to_sitk(pmap_dict: dict[str, ty.Any]) -> sitk.ParameterMap:
    """
    Convert python dict to SimpleElastix ParameterMap.

    Parameters
    ----------
    pmap_dict
        SimpleElastix ParameterMap in python dictionary

    Returns
    -------
    SimpleElastix ParameterMap of Python dict
    """
    # pmap = sitk.ParameterMap()
    # pmap = {}
    # for k, v in pmap_dict.items():
    #     pmap[k] = v
    return pmap_dict


def pmap_dict_to_json(pmap_dict: dict, output_file: str) -> None:
    """
    Save python dict of ITKElastix to json.

    Parameters
    ----------
    pmap_dict : dict
        parameter map stored in python dict
    output_file : str
        filepath of where to save the json
    """
    write_json_data(output_file, pmap_dict)


def json_to_pmap_dict(json_file: str) -> dict[str, ty.Any]:
    """
    Load python dict of SimpleElastix stored in json.

    Parameters
    ----------
    json_file : dict
        filepath to json contained SimpleElastix parameter map
    """
    return read_json_data(json_file)


def _prepare_reg_models(
    reg_params: list[str | Path | Registration | dict[str, list[str]]],
) -> list[dict[str, list[str]]]:
    prepared_params = []
    for rp in reg_params:
        if isinstance(rp, Registration):
            prepared_params.append(rp.value)
        elif isinstance(rp, (str, Path)):
            # preset name returns a `Registration`, a parameter file path returns a plain dict
            params = Registration[rp]
            prepared_params.append(params.value if isinstance(params, Registration) else params)
        elif isinstance(rp, dict):
            prepared_params.append(rp)
        else:
            raise TypeError(f"Unsupported registration parameter type: {type(rp)}")
    return prepared_params


def parameter_to_itk_pobj(reg_param_map: dict[str, list[str]]) -> itk.ParameterObject:
    """
    Transfer parameter data stored in dict to ITKElastix ParameterObject.

    Parameters
    ----------
    reg_param_map: dict
        elastix registration parameters

    Returns
    -------
    itk_param_map:itk.ParameterObject
        ITKElastix object for registration parameters
    """
    parameter_object = itk.ParameterObject.New()
    itk_param_map = parameter_object.GetDefaultParameterMap("rigid")
    for k, v in reg_param_map.items():
        itk_param_map[k] = v
    return itk_param_map


def _cap_sitk_image(image: sitk.Image, max_registration_pixels: int | None) -> tuple[sitk.Image, int]:
    """Cap a SimpleITK image by integer shrinking."""
    max_registration_pixels = normalize_max_registration_pixels(max_registration_pixels)
    if max_registration_pixels is None:
        return image, 1

    size = image.GetSize()
    n_pixels = int(size[0]) * int(size[1])
    if n_pixels <= max_registration_pixels:
        return image, 1

    factor = math.ceil(math.sqrt(n_pixels / max_registration_pixels))
    shrink_factors = [factor, factor, *([1] * (image.GetDimension() - 2))]
    return sitk.Shrink(image, shrink_factors), factor  # type: ignore[no-untyped-call]


def _pyramid_levels(smallest_side: int, minimum_pyramid_size: int) -> int:
    """Return the number of pyramid levels that keeps `minimum_pyramid_size` pixels on the smallest image side."""
    return max(1, 1 + math.floor(math.log2(smallest_side / max(1, minimum_pyramid_size))))


def _shorten_pyramid(pmap: dict[str, list[str]], levels: int) -> bool:
    """Keep only the `levels` finest resolutions of a registration parameter map, in place.

    Parameters
    ----------
    pmap : dict
        Elastix registration parameter map.
        Per-resolution values and schedules are trimmed to the finest levels.
    levels : int
        Maximum number of resolutions to keep.

    Returns
    -------
    bool
        True if the map had more resolutions and was shortened.
    """
    original_levels = int(pmap.get("NumberOfResolutions", ["1"])[0])
    if levels >= original_levels:
        return False
    # Component lists such as Metric and ImageSampler can have the same length by coincidence.
    for key, values in pmap.items():
        if key in (*_PYRAMID_SCHEDULES, "GridSpacingSchedule") and len(values) == 2 * original_levels:
            pmap[key] = values[-2 * levels :]
        elif len(values) == original_levels and (
            key in _PER_RESOLUTION_PARAMETERS or re.fullmatch(r"Metric\d+(?:Relative)?Weight|UseMetric\d+", key)
        ):
            pmap[key] = values[-levels:]
    pmap["NumberOfResolutions"] = [str(levels)]
    return True


def _level_step_lengths(pmap: dict[str, list[str]], spacing: float) -> list[str]:
    """Return a `MaximumStepLength` of one pixel of each pyramid level, coarsest level first.

    Parameters
    ----------
    pmap : dict
        Elastix registration parameter map. Its pyramid schedule is used when it has one,
        otherwise the elastix default (halving per level) is assumed.
    spacing : float
        Pixel size of the fixed image, in physical units.
    """
    levels = int(pmap["NumberOfResolutions"][0])
    schedule = pmap.get("FixedImagePyramidSchedule") or pmap.get("ImagePyramidSchedule")
    if schedule and len(schedule) == 2 * levels:
        factors = [float(value) for value in schedule[::2]]
    else:
        factors = [2.0 ** (levels - 1 - level) for level in range(levels)]
    return [str(spacing * factor) for factor in factors]


def _shorten_for_aligned_start(pmap: dict[str, list[str]], smallest_side: int, spacing: float) -> bool:
    """Adapt a linear registration parameter map, in place, to a registration that starts from a known alignment.

    The coarsest pyramid levels are dropped and the step length is set to one pixel of each remaining level, as
    the preset step lengths are in physical units and tuned for the full pyramid. Non-linear maps and maps that
    already have a short enough pyramid are not changed.

    Parameters
    ----------
    pmap : dict
        Elastix registration parameter map.
    smallest_side : int
        Smallest side of the registered images, in pixels.
    spacing : float
        Pixel size of the fixed image, in physical units.

    Returns
    -------
    bool
        True if the map was changed.
    """
    if pmap.get("Transform", [""])[0] not in _LINEAR_TRANSFORMS:
        return False
    if not _shorten_pyramid(pmap, _pyramid_levels(smallest_side, PRE_ALIGNED_MINIMUM_PYRAMID_SIZE)):
        return False
    pmap["MaximumStepLength"] = _level_step_lengths(pmap, spacing)
    return True


def _set_pyramid(
    pmap: dict[str, list[str]],
    pixel_size: float,
    minimum_size: int,
    fixed: tuple[tuple[int, ...], float],
    moving: tuple[tuple[int, ...], float],
) -> None:
    """Build the pyramid of a registration parameter map, in place, from the size and pixel size of the images.

    The finest level has a pixel size of about `pixel_size` in both images (never finer than an image itself) and
    every coarser level doubles it, down to the last level that keeps `minimum_size` pixels on the smallest image
    side. Levels are only removed from the preset, never added. The optimizer moves by at most one pixel of the
    current level per iteration, samples positions between the pixels and runs for at least 500 iterations, as the
    elastix manual recommends. A B-spline grid is halved from level to level.

    Parameters
    ----------
    pmap : dict
        Elastix registration parameter map.
    pixel_size : float
        Pixel size at which the registration finishes, in physical units.
    minimum_size : int
        Smallest side, in pixels, of the coarsest level.
    fixed : tuple
        Size (in pixels) and pixel size of the fixed image.
    moving : tuple
        Size (in pixels) and pixel size of the moving image.
    """
    if not math.isfinite(pixel_size) or pixel_size <= 0:
        raise ValueError(f"Working pixel size must be finite and positive, got {pixel_size}.")
    factors = []
    for name, (size, spacing) in (("target", fixed), ("source", moving)):
        factor = max(1, round(pixel_size / spacing))
        if factor > min(size[:2]):
            extent = min(size[:2]) * spacing
            message = f"Working pixel size {pixel_size:g} exceeds the {name} image's shortest side ({extent:g})."
            raise ValueError(message)
        factors.append(factor)
    smallest_side = min(min(size[:2]) / factor for (size, _), factor in zip((fixed, moving), factors, strict=True))
    _shorten_pyramid(pmap, _pyramid_levels(int(smallest_side), minimum_size))
    levels = int(pmap["NumberOfResolutions"][0])
    doubling = [2 ** (levels - 1 - level) for level in range(levels)]
    for key, factor in zip(("FixedImagePyramidSchedule", "MovingImagePyramidSchedule"), factors, strict=True):
        pmap[key] = [str(factor * scale) for scale in doubling for _ in range(2)]
    pmap["MaximumStepLength"] = _level_step_lengths(pmap, fixed[1])
    pmap["ImageSampler"] = ["RandomCoordinate"]
    pmap["MaximumNumberOfIterations"] = [str(max(500, int(n))) for n in pmap["MaximumNumberOfIterations"]]
    if pmap.get("Transform") == ["BSplineTransform"]:
        pmap["GridSpacingSchedule"] = [str(scale) for scale in doubling for _ in range(2)]


def _initial_transform_object(
    initial_transform: dict[str, list[str]] | list[dict[str, list[str]]],
    fixed_grid: dict[str, list[str]],
) -> itk.ParameterObject:
    """Return the elastix parameter object of an initial transform, with its output grid set to the fixed image.

    Parameters
    ----------
    initial_transform : dict or list of dict
        Elastix transform map(s) that map points of the fixed image to the moving image.
        Several maps are applied in the given order.
    fixed_grid : dict
        Size, spacing, origin and direction of the fixed image as elastix values.
    """
    maps = [initial_transform] if isinstance(initial_transform, dict) else list(initial_transform)
    if not maps:
        raise ValueError("Initial transform is empty.")
    parameter_object = itk.ParameterObject.New()
    for tform in maps:
        # elastix needs strings, and the grid of the transform is the grid of the image it is applied on
        tform = {key: [str(value) for value in values] for key, values in tform.items()}
        tform.update(fixed_grid)
        parameter_object.AddParameterMap(tform)
    return parameter_object


def landmark_transform(
    target: ArrayLike, source: ArrayLike, model: ty.Literal["rigid", "similarity", "affine"] = "affine"
) -> dict[str, list[str]]:
    """Fit the elastix transform that maps landmarks of the target image onto their pairs in the source image.

    Parameters
    ----------
    target : array-like
        XY positions, shape (n, 2), in physical units of the target image.
    source : array-like
        XY positions of the same landmarks in physical units of the source image.
    model : str
        "rigid" (rotation and shift), "similarity" (and scale) or "affine" (and shear, which can also mirror the
        image). All need two pairs but the affine model, which needs three and is a similarity fit with two.

    Returns
    -------
    dict
        Elastix AffineTransform map, e.g. for the `initial_transform` of `register_2d_images`.
    """
    from image2image_reg.fiducial import _fit_linear

    target = np.asarray(target, dtype=np.float64).reshape(-1, 2)
    source = np.asarray(source, dtype=np.float64).reshape(-1, 2)
    if model == "affine" and len(target) < 3:
        model = "similarity"
    # scikit-image, which does the fit, calls a rigid transform euclidean
    return _affine_map(_fit_linear(target, source, "euclidean" if model == "rigid" else model))  # type: ignore[arg-type]


def _affine_map(matrix: np.ndarray) -> dict[str, list[str]]:
    """Return the elastix AffineTransform map of a 2 x 3 matrix that maps physical positions."""
    tform = deepcopy(BASE_AFFINE_TRANSFORM)
    tform["TransformParameters"] = [str(v) for v in (*matrix[:, :2].ravel(), *matrix[:, 2])]
    return tform


def _landmark_model(reg_params: list[dict[str, list[str]]]) -> ty.Literal["rigid", "similarity", "affine"]:
    """Return the most flexible linear model that the registration models can still refine.

    The positions of landmarks are a little off, and so are the scale and the shear of a transform fitted to them.
    A registration that only rotates and shifts cannot remove those, so its start must not have them.
    """
    transforms = {pmap.get("Transform", [""])[0] for pmap in reg_params}
    if transforms <= {"EulerTransform", "TranslationTransform"}:
        return "rigid"
    if transforms <= {"EulerTransform", "TranslationTransform", "SimilarityTransform"}:
        return "similarity"
    return "affine"


def _write_points(path: Path, points: ArrayLike) -> str:
    """Write XY positions in physical units as an elastix point set and return its path."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    path.write_text(f"point\n{len(points)}\n" + "".join(f"{x!r} {y!r}\n" for x, y in points.tolist()))
    return str(path)


def _add_landmark_metric(pmap: dict[str, list[str]], weight: float) -> None:
    """Add the distance between corresponding points to the metrics of a registration parameter map.

    Relative weights are used: `weight` is the pull of the points as a fraction of the pull of the first metric
    (the image similarity), whatever the units of either.
    """
    metrics = list(pmap.get("Metric", ["AdvancedMattesMutualInformation"]))
    pmap["Registration"] = ["MultiMetricMultiResolutionRegistration"]
    # elastix expects the point metric to be the last one
    pmap["Metric"] = [*metrics, "CorrespondingPointsEuclideanDistanceMetric"]
    pmap["UseRelativeWeights"] = ["true"]
    pmap[f"Metric{len(metrics)}RelativeWeight"] = [str(weight)]


def register_2d_images(
    source: ImageWrapper,
    target: ImageWrapper,
    reg_params: list[dict[str, list[str]]],
    output_dir: str | Path,
    histogram_match: bool = False,
    return_image: bool = False,
    max_registration_pixels: int | None = DEFAULT_MAX_REGISTRATION_PIXELS,
    minimum_pyramid_size: int | None = None,
    initialize_with_mask: bool = False,
    initial_transform: dict[str, list[str]] | list[dict[str, list[str]]] | None = None,
    pre_aligned: bool = False,
    landmarks: tuple[ArrayLike, ArrayLike] | None = None,
    landmark_weight: float = 0.0,
    auto_initialize: bool = False,
    auto_mask: bool = False,
    linear_pixel_size: float | None = None,
    nonlinear_pixel_size: float | None = None,
) -> list[dict[str, list[str]]] | tuple[list[dict[str, list[str]]], sitk.Image]:
    """Register 2D images with multiple models and return a list of elastix transformation maps.

    A registration that starts from a known alignment (`initial_transform` or `pre_aligned`) does not use elastix's
    automatic initialization, which would replace that alignment by one of the image centres. Its linear stages also
    skip the coarsest pyramid levels (the coarsest level keeps `PRE_ALIGNED_MINIMUM_PYRAMID_SIZE` pixels on the
    smallest image side) and move by at most one pixel of the current level per iteration, so that the optimizer
    refines the start instead of walking away from it. Non-linear stages are not changed.

    Parameters
    ----------
    source : SimpleITK.Image
        RegImage of image to be aligned
    target : SimpleITK.Image
        RegImage that is being aligned to (grammar is hard)
    reg_params : list of dict
        registration parameter maps stored in a dict, can be file paths to SimpleElastix parameterMaps stored
        as text or one of the default parameter maps (see parameter_load() function)
    output_dir : str
        where to store registration outputs (iteration data and transformation files)
    histogram_match : bool
        whether to attempt histogram matching to improve registration
    return_image : bool
        whether to return the registered image
    max_registration_pixels : int, optional
        Maximum pixels per registration input. Values less than one disable this cap.
    minimum_pyramid_size : int, optional
        Smallest side, in pixels, of the coarsest pyramid level; `DEFAULT_MINIMUM_PYRAMID_SIZE` when not given.
        Coarser levels of a small image are dropped, as elastix can fail on levels of a few pixels. A linear model
        that loses levels then moves by at most one pixel of the current level per iteration, as the large preset
        step lengths belong to the dropped levels, and a non-linear model uses elastix's default step length.
        Images whose coarsest level is at least this large keep the preset pyramid. 1 keeps every level that has
        at least one pixel, which is the whole preset pyramid of an image of 512 pixels or more.
    initialize_with_mask : bool
        Keep automatic transform initialization when the target has a mask. Elastix then maps the centre of the
        target mask onto the centre of the moving image (or of its mask). When False, a target mask starts the first
        registration from the identity. Ignored when the registration starts from a known alignment.
    initial_transform : dict or list of dict, optional
        Elastix transform map(s) (e.g. EulerTransform, AffineTransform) that map points of the target image to the
        source image, in physical units. The source image is not resampled: elastix applies the transform before
        the registration models and optimizes those on top of it. Several maps are applied in the given order.
    pre_aligned : bool
        The images already overlap in physical space (e.g. the source was translated by hand during
        pre-processing), so the first registration starts from the identity.
    landmarks : tuple of array-like, optional
        Paired XY positions, shape (n, 2), in physical units of the target and of the source image. Without an
        `initial_transform`, the registration starts from the transform fitted to them (`landmark_transform`), which
        is rigid, similarity or affine: the most flexible of those that `reg_params` can still refine.
    landmark_weight : float
        Above zero, the landmarks also constrain every registration model: it is their pull as a fraction of the
        pull of the image similarity. The constraint is soft, and a position that is a little off biases the result
        more the higher this is.
    auto_initialize : bool
        Search for the rotation, mirroring and shift that overlay the images (`estimate_initial_transform`) and
        start from it. Not used when the registration already starts from a known alignment or from landmarks.
        Without a trustworthy overlap the registration starts as it does without this option.
    auto_mask : bool
        Restrict the registration to the tissue of the target image (`tissue_mask`) when it has no mask. Elastix
        then samples the tissue and its outline instead of the whole image.
    linear_pixel_size : float, optional
        Pixel size, in physical units, at which the rigid, similarity and affine models finish. Their pyramids are
        then built from the size and the pixel size of the images instead of taken from the preset, see
        `_set_pyramid`. A model that starts from a known alignment (every model but a first one without a start)
        keeps `PRE_ALIGNED_MINIMUM_PYRAMID_SIZE` pixels on its coarsest level, a model that has to find the overlap
        `MINIMUM_PYRAMID_SIZE`; `minimum_pyramid_size` replaces both. Presets with their own pyramid schedule are
        not changed.
    nonlinear_pixel_size : float, optional
        The same for the non-linear (B-spline) models.

    Returns
    -------
        tform_list: list
            list of ITKElastix transformation parameter maps. With `initial_transform`, its map(s) come first, so
            the list is the complete transform from target to source and composes like a single elastix run.
        image: itk.Image
            resulting registered moving image
    """
    if source.image is None:
        raise ValueError("Source image is None")
    if target.image is None:
        raise ValueError("Target image is None")

    source_image, source_factor = _cap_sitk_image(source.image, max_registration_pixels)
    source_mask = source.mask
    if source_factor > 1 and source_mask is not None:
        source_mask = sitk.Shrink(source_mask, [source_factor, source_factor])  # type: ignore[no-untyped-call]
    source_mask = _resample_mask_to_image(source_mask, source_image)

    target_image, target_factor = _cap_sitk_image(target.image, max_registration_pixels)
    target_mask = target.mask
    if target_factor > 1 and target_mask is not None:
        target_mask = sitk.Shrink(target_mask, [target_factor, target_factor])  # type: ignore[no-untyped-call]
    target_mask = _resample_mask_to_image(target_mask, target_image)

    if histogram_match:
        with MeasureTimer() as timer:
            matcher = sitk.HistogramMatchingImageFilter()  # type: ignore[no-untyped-call]
            matcher.SetNumberOfHistogramLevels(64)  # type: ignore[no-untyped-call]
            matcher.SetNumberOfMatchPoints(7)  # type: ignore[no-untyped-call]
            matcher.ThresholdAtMeanIntensityOn()  # type: ignore[no-untyped-call]
            source_image = matcher.Execute(source_image, target_image)  # type: ignore[no-untyped-call]
        logger.info(f"Histogram matching took {timer()}")

    pixel_id = source_image.GetPixelID()  # type: ignore[union-attr]
    smallest_side = min(*source_image.GetSize(), *target_image.GetSize())
    fixed_grid = {key: [str(v) for v in getattr(target_image, f"Get{key}")()] for key in _FIXED_GRID_KEYS}
    fixed_spacing = sum(target_image.GetSpacing()[:2]) / 2
    if landmarks is not None and initial_transform is None:
        initial_transform = landmark_transform(*landmarks, model=_landmark_model(reg_params))
    if auto_initialize and initial_transform is None and not pre_aligned:
        with MeasureTimer() as timer:
            overlay = estimate_initial_transform(source_image, target_image, source_mask, target_mask)
        if overlay is None:
            logger.warning("Could not find the overlap of the images - registration starts without it.")
        else:
            initial_transform = _affine_map(overlay)
            logger.info(f"Found the overlap of the images in {timer()} - registration starts from it.")
    # only a mask that was given changes how the registration starts, see `initialize_with_mask`
    target_is_masked = target_mask is not None
    if auto_mask and target_mask is None:
        target_mask = tissue_mask(target_image)
        if target_mask is None:
            logger.warning("Could not find the tissue in the target image - registration uses the whole image.")
    start_aligned = pre_aligned or initial_transform is not None
    grids = tuple((image.GetSize(), sum(image.GetSpacing()[:2]) / 2) for image in (target_image, source_image))
    with MeasureTimer() as timer:
        moving_image = sitk_image_to_itk_image(source_image)
        fixed_image = sitk_image_to_itk_image(target_image)
        moving_mask = sitk_image_to_itk_image(source_mask) if source_mask is not None else None
        fixed_mask = sitk_image_to_itk_image(target_mask) if target_mask is not None else None
        source.release_image_data()
        target.release_image_data()
        del source_image, target_image, source_mask, target_mask
    logger.info(f"Converting images to ITK took {timer()}")

    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    logger.info(f"Created output directory {output_dir}")

    # Create a registration object
    with MeasureTimer() as timer:
        logger.trace("Creating Elastix registrar")
        registrar = itk.ElastixRegistrationMethod.New(fixed_image, moving_image)
        logger.trace("Create Elastix registrar")
        registrar.SetLogToConsole(True)
        registrar.LogToConsoleOn()
        registrar.SetLogToFile(True)
        registrar.SetOutputDirectory(str(output_dir))
        logger.trace("Setup registrar parameters")
        if moving_mask is not None:
            registrar.SetMovingMask(moving_mask)
        if fixed_mask is not None:
            registrar.SetFixedMask(fixed_mask)
        if initial_transform is not None:
            registrar.SetInitialTransformParameterObject(_initial_transform_object(initial_transform, fixed_grid))
        constrained = landmarks is not None and landmark_weight > 0
        if constrained:
            registrar.SetFixedPointSetFileName(_write_points(output_dir / "landmarks_target.txt", landmarks[0]))
            registrar.SetMovingPointSetFileName(_write_points(output_dir / "landmarks_source.txt", landmarks[1]))
        logger.trace("Setup registrar images")

        # Set registration parameters
        parameter_object_registration = itk.ParameterObject.New()
        for idx, pmap in enumerate(reg_params):
            pmap = dict(pmap)
            linear = pmap.get("Transform", [""])[0] in _LINEAR_TRANSFORMS
            pixel_size = linear_pixel_size if linear else nonlinear_pixel_size
            if pixel_size is not None and not any("PyramidSchedule" in key for key in pmap):
                aligned = start_aligned or idx > 0
                minimum_size = PRE_ALIGNED_MINIMUM_PYRAMID_SIZE if aligned else MINIMUM_PYRAMID_SIZE
                _set_pyramid(pmap, pixel_size, minimum_pyramid_size or minimum_size, *grids)
                logger.trace(
                    f"Registration model {idx} uses {pmap['NumberOfResolutions'][0]} resolutions with pyramid"
                    f" {pmap['FixedImagePyramidSchedule'][::2]} and step lengths {pmap['MaximumStepLength']}"
                )
            else:
                levels = _pyramid_levels(smallest_side, minimum_pyramid_size or DEFAULT_MINIMUM_PYRAMID_SIZE)
                if _shorten_pyramid(pmap, levels):
                    if pmap.get("Transform") == ["BSplineTransform"]:
                        # Whole-slide steps can move across a small image in one iteration.
                        # Use Elastix's voxel-spacing default for the shortened pyramid.
                        pmap.pop("MaximumStepLength", None)
                    elif linear:
                        # the large preset steps belong to the dropped levels
                        pmap["MaximumStepLength"] = _level_step_lengths(pmap, fixed_spacing)
                if start_aligned and _shorten_for_aligned_start(pmap, smallest_side, fixed_spacing):
                    logger.trace(
                        f"Registration model {idx} starts aligned - using {pmap['NumberOfResolutions'][0]}"
                        f" resolutions with step lengths {pmap['MaximumStepLength']}"
                    )
            if constrained:
                _add_landmark_metric(pmap, landmark_weight)
            if idx == 0:
                pmap["WriteResultImage"] = ["true"] if return_image else ["false"]
                if start_aligned or (target_is_masked and not initialize_with_mask):
                    pmap["AutomaticTransformInitialization"] = ["false"]
                else:
                    pmap["AutomaticTransformInitialization"] = ["true"]

                parameter_object_registration.AddParameterMap(pmap)
            else:
                pmap["WriteResultImage"] = ["true"] if return_image else ["false"]
                pmap["AutomaticTransformInitialization"] = ["false"]
                parameter_object_registration.AddParameterMap(pmap)
            logger.trace(f"Added registration model {idx} to registrar")
        registrar.SetParameterObject(parameter_object_registration)
        logger.trace("Finished setting up registrar")
    logger.info(f"Setting up registration took {timer()}")

    # Update filter object (required)
    with MeasureTimer() as timer:
        registrar.UpdateLargestPossibleRegion()
    logger.info(f"Registration took {timer()}")

    # Results of Registration
    result_transform_parameters = registrar.GetTransformParameterObject()

    # execute registration:
    tform_list = []
    for idx in range(result_transform_parameters.GetNumberOfParameterMaps()):
        tform = {}
        for k, v in result_transform_parameters.GetParameterMap(idx).items():
            tform[k] = v
        tform_list.append(tform)

    if return_image:
        image = registrar.GetOutput()
        image = itk_image_to_sitk_image(image)
        image = sitk.Cast(image, pixel_id)  # type: ignore[no-untyped-call]
        del registrar, moving_image, fixed_image, moving_mask, fixed_mask
        return tform_list, image
    del registrar, moving_image, fixed_image, moving_mask, fixed_mask
    return tform_list
