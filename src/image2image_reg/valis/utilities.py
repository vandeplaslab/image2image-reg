"""Map the image2image-reg VALIS configuration onto `image2image_valis`.

Nothing in this module imports `image2image_valis` at import time, so image2image-reg can be imported without it.
"""

from __future__ import annotations

import math
import typing as ty
from pathlib import Path

import numpy as np
from koyo.timer import MeasureTimer
from koyo.typing import PathLike
from loguru import logger

if ty.TYPE_CHECKING:
    from image2image_valis.io import SlideReader
    from image2image_valis.project import Project, Settings

    from image2image_reg.models import Modality, Preprocessing

# name of the processor registered in `image2image_valis` that runs the image2image-reg intensity pre-processing
I2REG_PROCESSOR = "i2reg"
# sub-directory of the image2image-reg project that holds the `image2image_valis` project
PROJECT_SUBDIR = "data"
# `Preprocessing` fields used by the `i2reg` processor; spatial and mask options do not apply to VALIS
I2REG_FIELDS = (
    "image_type",
    "max_intensity_projection",
    "equalize_histogram",
    "contrast_enhance",
    "invert_intensity",
    "channel_indices",
    "clip_percentile",
    "background_subtract",
)

# upstream VALIS feature detector class -> (image2image_valis extractor, extractor parameters)
_DETECTORS: dict[str, tuple[str, dict[str, ty.Any]]] = {
    "VggFD": ("brisk_vgg", {}),
    "SensitiveVggFD": ("brisk_vgg", {"detector_params_override": {"thresh": 5}}),
    "VerySensitiveVggFD": ("brisk_vgg", {"detector_params_override": {"thresh": 2}}),
    "OrbVggFD": ("orb_vgg", {}),
    "BoostFD": ("boost", {}),
    "LatchFD": ("latch", {}),
    "DaisyFD": ("daisy", {}),
    "KazeFD": ("kaze", {}),
    "AkazeFD": ("akaze", {}),
    "BriskFD": ("brisk", {}),
    "OrbFD": ("orb", {}),
    "DiskFD": ("disk", {}),
    "DeDoDeFD": ("dedode", {}),
}
# detectors without an equivalent in `image2image_valis`; they fall back to BRISK + VGG
_UNSUPPORTED_DETECTORS = ("CensureVggFD", "SuperPointFD")

# upstream pre-processing method (lower case) -> (image2image_valis processor, parameters)
_PROCESSORS: dict[str, tuple[str, dict[str, ty.Any]]] = {
    "od": ("od", {}),
    "channelgetter": ("channel", {"channel": "dapi"}),
    "colorfulstandardizer": ("colorful_standardizer", {"c": 0.2, "h": 0.0}),
    "cs": ("colorful_standardizer", {"c": 0.2, "h": 0.0}),
    "luminosity": ("luminosity", {}),
    "lum": ("luminosity", {}),
    "bgcolordistance": ("bg_color_distance", {}),
    "stainflattener": ("stain_flattener", {}),
    "gray": ("gray", {}),
    "hedeconvolution": ("he_deconvolution", {}),
    "jcdist": ("jc_dist", {}),
    "colordeconvolver": ("color_deconvolver", {}),
    "maxintensityprojection": ("max_intensity_projection", {}),
    "mip": ("max_intensity_projection", {}),
}
# image2image-reg feature matcher -> `image2image_valis` matcher that re-matches aligned pairs
_MATCHERS = ("lightglue_disk", "lightglue_dedode", "superglue")
# extractors that `image2image_valis` cannot use in a descriptor matcher
_TORCH_EXTRACTORS = ("disk", "dedode")
# non-rigid methods of `image2image_valis`
NON_RIGID_METHODS = ("deepflow", "elastix", "raft")
# detectors, matchers and non-rigid methods that need the `torch` extra of image2image-valis
TORCH_OPTIONS = frozenset({"disk", "dedode", "lightglue_disk", "lightglue_dedode", "superglue", "raft"})

# pre-processing methods without an equivalent in `image2image_valis` -> closest processor
_REMAPPED_PROCESSORS: dict[str, tuple[str, dict[str, ty.Any]]] = {
    "hepreprocessing": ("luminosity", {}),
    "he": ("luminosity", {}),
    "noprocessing": ("max_intensity_projection", {"adaptive_eq": False}),
}


def require_image2image_valis() -> None:
    """Import `image2image_valis` and register the image2image-reg pre-processor in it.

    Raises
    ------
    ImportError
        If `image2image_valis` is not installed.
    """
    try:
        from image2image_valis.preprocessing import available_processors, register
    except ImportError as exc:
        raise ImportError(
            "The VALIS workflow needs the 'image2image-valis' package. Install it to use VALIS registration."
        ) from exc
    if I2REG_PROCESSOR not in available_processors():
        register(I2REG_PROCESSOR)(i2reg_processor)


def i2reg_processor(image: np.ndarray, is_rgb: bool = False, **preprocessing: ty.Any) -> np.ndarray:
    """Run the image2image-reg intensity pre-processing on a channels-last image.

    Parameters
    ----------
    image : np.ndarray
        Image as given by `image2image_valis`: (H, W), (H, W, 3) for RGB or (H, W, C).
    is_rgb : bool
        Whether the image is RGB.
    **preprocessing
        Fields of `image2image_reg.models.Preprocessing`.

    Returns
    -------
    np.ndarray
        uint8 image of shape (H, W).
    """
    from image2image_reg.models import Preprocessing
    from image2image_reg.utils.preprocessing import preprocess_preview

    if image.ndim == 3 and not is_rgb:
        image = np.moveaxis(image, 2, 0)  # image2image-reg expects multichannel images as (C, H, W)
    pre = Preprocessing(**preprocessing)
    out = preprocess_preview(image, is_rgb, 1.0, preprocessing=pre, spatial=False, resize=False)[0]
    return np.asarray(out, dtype=np.uint8)


def has_torch() -> bool:
    """Return True when the optional torch dependencies of image2image-valis (torch and kornia) are installed."""
    from koyo.system import is_installed

    return is_installed("torch") and is_installed("kornia")


def available_options(options: ty.Iterable[str]) -> list[str]:
    """Return the detectors, matchers or non-rigid methods in `options` that can run in this environment."""
    torch = has_torch()
    return [option for option in options if torch or option.lower() not in TORCH_OPTIONS]


def get_feature_detector_str(feature_detector: str) -> str:
    """Return the canonical (upstream VALIS) class name of a feature detector name or alias."""
    available = {
        "vgg": "VggFD",
        "brisk_vgg": "VggFD",
        "orb_vgg": "OrbVggFD",
        "boost": "BoostFD",
        "latch": "LatchFD",
        "daisy": "DaisyFD",
        "kaze": "KazeFD",
        "akaze": "AkazeFD",
        "brisk": "BriskFD",
        "orb": "OrbFD",
        "skcensure": "CensureVggFD",
        "skdaisy": "DaisyFD",
        "super_point": "SuperPointFD",
        # custom
        "sensitive_vgg": "SensitiveVggFD",
        "svgg": "SensitiveVggFD",
        "very_sensitive_vgg": "VerySensitiveVggFD",
        "vsvgg": "VerySensitiveVggFD",
        "disk": "DiskFD",
        "dedode": "DeDoDeFD",
    }
    feature_detector_key = feature_detector.lower()
    canonical_by_key = {detector.lower(): detector for detector in available.values()}
    if feature_detector_key in available:
        return available[feature_detector_key]
    if feature_detector_key in canonical_by_key:
        return canonical_by_key[feature_detector_key]
    all_available = list(available.values()) + list(available.keys())
    raise ValueError(f"Feature detector {feature_detector} not found. Please one of use: {all_available}")


def get_extractor(feature_detector: str) -> tuple[str, dict[str, ty.Any]]:
    """Return the `image2image_valis` feature extractor and its parameters for a feature detector name.

    Detectors without an equivalent (`skcensure`, `super_point`) are replaced by BRISK + VGG with a warning.
    """
    name = get_feature_detector_str(feature_detector)
    if name in _UNSUPPORTED_DETECTORS:
        logger.warning(
            f"Feature detector '{feature_detector}' is not available in image2image-valis; using BRISK + VGG."
        )
        return "brisk_vgg", {}
    extractor, params = _DETECTORS[name]
    return extractor, dict(params)


def get_matcher(
    feature_matcher: str,
    extractor: str = "brisk_vgg",
    extractor_params: dict[str, ty.Any] | None = None,
) -> tuple[str | None, dict[str, ty.Any]]:
    """Return the `image2image_valis` matcher and its parameters for a feature matcher name.

    Parameters
    ----------
    feature_matcher : str
        `RANSAC` (descriptor matches filtered with USAC MAGSAC, the default of image2image-valis), `GMS` (descriptor
        matches filtered with Grid-based Motion Statistics), `lightglue_disk`, `lightglue_dedode` or `superglue`.
        The upstream names `super_glue` and `super_point` are accepted for older projects.
    extractor : str
        `image2image_valis` feature extractor; GMS re-matches the images with it.
    extractor_params : dict | None
        Parameters of the extractor.

    Returns
    -------
    tuple[str | None, dict]
        Matcher name (None means the descriptor matches found during ordering are used) and its parameters.
    """
    key = feature_matcher.lower()
    if key == "ransac":
        return None, {}
    if key == "gms":
        if extractor in _TORCH_EXTRACTORS:
            logger.warning(f"GMS filtering needs a descriptor-based feature detector, not '{extractor}'; using RANSAC.")
            return None, {}
        params: dict[str, ty.Any] = {"filter_method": "GMS", "cross_check": False}
        if extractor_params:
            params["extractor_params"] = dict(extractor_params)
        return extractor, params
    if key == "super_glue":
        key = "superglue"
    if key in _MATCHERS:
        return key, {}
    if key == "super_point":
        logger.warning("SuperPoint matching is not available in image2image-valis; using descriptor matching instead.")
        return None, {}
    raise ValueError(f"Feature matcher {feature_matcher} not found. Please use one of: ['ransac', 'gms', *{_MATCHERS}]")


def get_non_rigid_method(non_rigid_method: str | None) -> str:
    """Return the `image2image_valis` non-rigid method for a name (None means DeepFlow, the default)."""
    method = (non_rigid_method or "deepflow").lower()
    if method not in NON_RIGID_METHODS:
        raise ValueError(f"Non-rigid method '{non_rigid_method}' not found. Please use one of: {NON_RIGID_METHODS}")
    return method


def get_processor(
    preprocessing: Preprocessing | None,
    is_rgb: bool,
    channel_names: ty.Sequence[str] = (),
) -> tuple[str, dict[str, ty.Any]] | None:
    """Return the `image2image_valis` processor and its parameters for a modality.

    Parameters
    ----------
    preprocessing : Preprocessing | None
        Pre-processing of the modality; its `method` selects the processor.
    is_rgb : bool
        Whether the image is RGB.
    channel_names : Sequence[str]
        Channel names of the image, used to resolve `preprocessing.channel_names` to indices.

    Returns
    -------
    tuple[str, dict] | None
        Processor name and parameters, or None to use the `image2image_valis` default for brightfield/fluorescence.
    """
    method = preprocessing.method if preprocessing is not None else None
    if method is None or method.lower() == "auto":
        if method is not None:
            logger.info("Pre-processing method 'auto' uses the image2image-valis default for brightfield/fluorescence.")
        return None
    key = method.lower()
    if key in ("i2regpreprocessor", "i2r"):
        params = preprocessing.model_dump(mode="json", include=set(I2REG_FIELDS))
        if params["channel_indices"] is None and preprocessing.channel_names:
            from image2image_reg.utils.preprocessing import get_channel_indices_from_names

            params["channel_indices"] = get_channel_indices_from_names(
                list(channel_names), list(preprocessing.channel_names)
            )
        return I2REG_PROCESSOR, {"is_rgb": is_rgb, **params}
    if key in _REMAPPED_PROCESSORS:
        name, params = _REMAPPED_PROCESSORS[key]
        logger.warning(f"Pre-processing method '{method}' is not available in image2image-valis; using '{name}'.")
        return name, dict(params)
    if key not in _PROCESSORS:
        options = sorted({*_PROCESSORS, *_REMAPPED_PROCESSORS, "i2regpreprocessor", "auto"})
        raise ValueError(f"Pre-processing method '{method}' not found. Please use one of: {options}")
    name, params = _PROCESSORS[key]
    if name == "max_intensity_projection":
        indices = preprocessing.channel_indices
        if indices is None and preprocessing.channel_names:
            from image2image_reg.utils.preprocessing import get_channel_indices_from_names

            indices = get_channel_indices_from_names(list(channel_names), list(preprocessing.channel_names))
        # the GUI lists every channel, which is the plain projection; a real selection needs the i2reg processor
        if indices and set(indices) != set(range(len(channel_names))):
            from image2image_reg.models import Preprocessing

            selection = Preprocessing(
                max_intensity_projection=True,
                equalize_histogram=False,
                contrast_enhance=False,
                invert_intensity=False,
                channel_indices=sorted(set(indices)),
            )
            return I2REG_PROCESSOR, {"is_rgb": is_rgb, **selection.model_dump(mode="json", include=set(I2REG_FIELDS))}
    return name, dict(params)


def get_crop(crop: bool | str | None) -> str | None:
    """Return the `image2image_valis` crop mode for an image2image-reg crop value.

    True uses the project setting (None), False is the whole canvas ('all'); strings are passed on.
    """
    if crop is True or crop is None:
        return None
    if crop is False:
        return "all"
    return crop


def build_settings(
    feature_detector: str = "sensitive_vgg",
    feature_matcher: str = "RANSAC",
    reference: str | None = None,
    check_for_reflections: bool = False,
    non_rigid: bool = False,
    slide_processors: dict[str, tuple[str, dict[str, ty.Any]]] | None = None,
    crop: bool | str | None = None,
    non_rigid_method: str = "deepflow",
) -> Settings:
    """Create `image2image_valis` registration settings from the image2image-reg configuration.

    Parameters
    ----------
    feature_detector : str
        Feature detector name or alias (see `get_feature_detector_str`).
    feature_matcher : str
        Feature matcher name (see `get_matcher`).
    reference : str | None
        Slide name of the reference image. When set, every image is aligned directly to it.
    check_for_reflections : bool
        Check whether images are mirrored.
    non_rigid : bool
        Run non-rigid registration after the rigid one.
    slide_processors : dict[str, tuple[str, dict]] | None
        Processor name and parameters by slide name, as returned by `get_processor`.
    crop : bool | str | None
        Crop of the registered images. None crops to the reference when one is set and keeps the whole canvas
        otherwise.
    non_rigid_method : str
        Non-rigid method (`deepflow`, `elastix` or `raft`), used when `non_rigid` is True.

    Returns
    -------
    Settings
        Settings for `image2image_valis.pipeline.register`.
    """
    require_image2image_valis()
    from image2image_valis.project import ProcessorSpec, Settings

    extractor, extractor_params = get_extractor(feature_detector)
    matcher, matcher_params = get_matcher(feature_matcher, extractor, extractor_params)
    if crop is None:
        crop = "reference" if reference else "all"
    return Settings(
        extractor=extractor,
        extractor_params=extractor_params,
        matcher=matcher,
        matcher_params=matcher_params,
        ordered=True,
        reference=reference,
        align_to_reference=reference is not None,
        check_reflections=bool(check_for_reflections),  # `simple-valis init` stores None when -R is not given
        non_rigid=get_non_rigid_method(non_rigid_method) if non_rigid else None,
        slide_processors={
            name: ProcessorSpec(name=processor, params=params)
            for name, (processor, params) in (slide_processors or {}).items()
        },
        crop=get_crop(crop) or "overlap",
    )


def open_modality_reader(modality: Modality) -> SlideReader:
    """Open the image of a modality with its scene and, when the file has no pixel size, its pixel size.

    A modality pixel size of 1.0 is the default of an unset value, so it is not used as a fallback.
    """
    from image2image_valis.io import get_reader

    kws: dict[str, ty.Any] = {}
    scene_index = (modality.reader_kws or {}).get("scene_index")
    if scene_index is not None:
        kws["scene_index"] = scene_index
    if modality.pixel_size != 1.0:
        kws["pixel_size_um"] = modality.pixel_size
    return get_reader(modality.path, **kws)


def get_slide_name(path: PathLike) -> str:
    """Return the `image2image_valis` slide name of an image (file name without its image suffix)."""
    require_image2image_valis()
    from image2image_valis.pipeline import slide_name

    return slide_name(Path(path).name)


def get_image_name(filename: PathLike) -> str:
    """To get an object's name, remove image type extension from filename."""
    filename = str(filename)
    if "." not in filename:
        # Extension already removed
        return filename

    filename = Path(filename).name
    back_slice_idx = 2 if filename.endswith((".ome.tiff", ".ome.tif")) else 1
    return ".".join(filename.split(".")[:-back_slice_idx])


def get_preprocessing_for_path(path: PathLike) -> list:
    """Get the default pre-processing method and its parameters for an image."""
    from image2image_io.config import CONFIG
    from image2image_io.readers import get_simple_reader

    with CONFIG.temporary_overwrite(only_last_pyramid=True, init_pyramid=False):
        reader = get_simple_reader(path)
        if reader.is_rgb:
            kws = ["ColorfulStandardizer", {"c": 0.2, "h": 0}]
        else:
            kws = ["MaxIntensityProjection", {"channel_names": reader.channel_names}]
    return kws


def get_micro_registration_dimension(project: Project, fraction: float = 0.125) -> int:
    """Return the canvas size for micro-registration: `fraction` of the smallest full-resolution image."""
    min_max_size = min(max(slide.level0_shape_rc) for slide in project.slides)
    return max(1, math.floor(min_max_size * fraction))


def run_micro_registration(project: Project, fraction: float = 0.125, non_rigid: bool = True) -> bool:
    """Refine the non-rigid registration of `project` at a higher resolution.

    Returns True when the refinement ran. It is skipped (with a warning) when non-rigid registration is disabled,
    when the requested size is not larger than the existing non-rigid registration, or when it fails.
    """
    from image2image_valis.pipeline import micro_register

    if not non_rigid:
        logger.warning("Micro-registration skipped: it refines the non-rigid registration, which is disabled.")
        return False
    size = get_micro_registration_dimension(project, fraction)
    fields = [project.field(name) for name in project.names]
    current = max((max(field.shape_rc) for field in fields if field is not None), default=0)
    if size <= current:
        logger.warning(
            f"Micro-registration skipped: {size} px (fraction {fraction}) is not larger than the {current} px of the"
            " non-rigid registration."
        )
        return False
    logger.info(f"Micro-registering using {size} pixels.")
    try:
        with MeasureTimer() as timer:
            micro_register(project, max_dim=size)
    except Exception as exc:
        logger.exception(f"Error during micro registration: {exc}")
        return False
    logger.info(f"Registered high-res images in {timer()}")
    return True


def get_project_dir(project_dir: PathLike) -> Path:
    """Return the directory of the `image2image_valis` project inside an image2image-reg project."""
    return Path(project_dir) / PROJECT_SUBDIR


def load_project(project_dir: PathLike) -> Project | None:
    """Load the `image2image_valis` project of an image2image-reg project, or return None when it is not registered."""
    directory = get_project_dir(project_dir)
    if not (directory / "project.json").exists():
        if list(directory.glob("*.pickle")):
            logger.warning(
                f"'{directory}' contains a registration made with the upstream VALIS package, which can no longer be"
                " read. Please register the project again."
            )
        return None
    require_image2image_valis()
    from image2image_valis.project import Project

    return Project.load(directory)
