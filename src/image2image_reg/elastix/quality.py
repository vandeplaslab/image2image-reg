"""Numeric checks of how well a registration overlays the source image on the target image.

No single measure without landmarks tells a good registration from a bad one, so three are combined:

- tissue overlap: intersection over union of the tissue masks of the target and of the registered source, inside
  the part of the target that the source covers; catches a wrong position, rotation or mirroring. Both masks are made
  with the same rule in physical units, so images of different extent or tissue that fills the image are compared
  fairly
- image similarity: normalized mutual information (NMI) of the images in the tissue of the target; values differ
  between pairs, so only its change from the start of the registration is used, and how sharply it peaks at the
  registered position: shifting the overlay by a few thumbnail pixels lowers it markedly when the images are aligned,
  and barely when they are off by more than that
- transform sanity: scale and anisotropy of the transform, which are about 1 when both images are in physical units,
  and for non-linear transforms the fraction of folded pixels and the spread of the Jacobian determinant

All are measured on thumbnails, at the start of the registration (its initial transform, or the identity) and after
it. The thresholds are the published starting values of URQA (arXiv 2602.04046) and Wodzinski and Muller (arXiv
2409.15931), and can be checked against landmark errors with `benchmarks/elastix_landmarks.py`.
"""

from __future__ import annotations

import math
import typing as ty

import numpy as np
import SimpleITK as sitk

from image2image_reg.utils.mask import generate_tissue_mask

# longest side, in pixels, of the thumbnails that are compared
QUALITY_SIZE = 1024
# tissue overlap (intersection over union) for a pass, and below which the registration failed
TISSUE_IOU_PASS = 0.80
TISSUE_IOU_FAIL = 0.64
# drop of the tissue overlap or of the NMI from the start that is reported
TISSUE_IOU_DROP = 0.05
NMI_DROP = 0.002
# relative change of scale that is reported, and above which the registration failed
SCALE_WARN = 0.10
SCALE_FAIL = 0.25
# ratio of the largest to the smallest stretch of the transform that is reported
ANISOTROPY_WARN = 1.10
# fraction of folded pixels above which the registration failed
FOLDED_FAIL = 0.015
# standard deviation of the Jacobian determinant that is reported
JACOBIAN_STD_WARN = 0.25
# histogram bins per image for the NMI
NMI_BINS = 32
# shift, in thumbnail pixels, of the overlay that the NMI at the registered position is compared with
NMI_PEAK_PIXELS = 4
# relative drop of the NMI at that shift below which the images are reported as not aligned
NMI_PEAK_WARN = 0.10
# fewest pixels a measure is made on
MINIMUM_PIXELS = 100
# side of the smallest piece of tissue that is kept, as a fraction of the longest side of the target
MINIMUM_TISSUE_SIZE = 0.02

QualityStatus = ty.Literal["pass", "warn", "fail"]


class RegistrationQuality(ty.TypedDict):
    """Quality of a registration: measures at its start and after it, and the grade they give."""

    status: QualityStatus
    # why the status is not a pass
    reasons: list[str]
    tissue_iou_start: float | None
    tissue_iou: float | None
    nmi_start: float | None
    nmi: float | None
    # relative drop of the NMI when the overlay is shifted by `NMI_PEAK_PIXELS`; about 0 when not aligned
    nmi_peak: float | None
    scale: float
    anisotropy: float
    folded_fraction: float
    jacobian_std: float


def quality_thumbnail(image: sitk.Image, size: int = QUALITY_SIZE) -> sitk.Image:
    """Return a single-channel float copy of an image whose longest side is at most `size` pixels.

    The thumbnail averages blocks of pixels, and the channels of a multi-channel image, and keeps the physical
    extent of the image.
    """
    factor = max(1, math.ceil(max(image.GetSize()[:2]) / size))
    if factor > 1:
        image = sitk.BinShrink(image, [factor, factor])  # type: ignore[no-untyped-call]
    n_channels = image.GetNumberOfComponentsPerPixel()
    if n_channels == 1:
        return sitk.Cast(image, sitk.sitkFloat32)  # type: ignore[no-untyped-call]
    channels = [sitk.VectorIndexSelectionCast(image, i, sitk.sitkFloat32) for i in range(n_channels)]  # type: ignore[no-untyped-call]
    return sum(channels[1:], channels[0]) / n_channels  # type: ignore[no-any-return]


def registration_quality(
    source: sitk.Image, target: sitk.Image, start: sitk.Transform | None, final: sitk.Transform
) -> RegistrationQuality:
    """Measure and grade how well a transform overlays the source image on the target image.

    Parameters
    ----------
    source, target : sitk.Image
        Pre-processed images as they were registered (tissue brighter than background), preferably thumbnails
        (`quality_thumbnail`).
    start : sitk.Transform, optional
        Transform the registration started from; the identity when not given.
    final : sitk.Transform
        Registered transform. Both map physical positions of the target to the source, as elastix transforms do.

    Returns
    -------
    RegistrationQuality
        Measures and their grade: "fail" when the tissue barely overlaps, the scale is far off, the transform
        folds, or the image similarity does not peak at the registered position while the tissue overlap is below
        a pass, "warn" when a measure is borderline or got worse during the registration, otherwise "pass".
    """
    start = start or sitk.Transform(2, sitk.sitkIdentity)  # type: ignore[no-untyped-call]
    target_array = sitk.GetArrayFromImage(target)  # type: ignore[no-untyped-call]
    minimum_size = MINIMUM_TISSUE_SIZE * float(np.max(np.multiply(target.GetSize(), target.GetSpacing())))
    target_tissue = _mask_array(_tissue_mask(target, minimum_size))
    source_tissue = _tissue_mask(source, minimum_size)

    def similarity(transform: sitk.Transform) -> tuple[float | None, np.ndarray, np.ndarray]:
        """Return the NMI of the overlay, the part of the target that the source covers and its tissue there."""
        warped = sitk.GetArrayFromImage(_warp(source, target, transform))  # type: ignore[no-untyped-call]
        covered = sitk.GetArrayFromImage(_warp(_ones(source), target, transform)) > 0  # type: ignore[no-untyped-call]
        region = covered & target_tissue if target_tissue is not None else covered
        return _nmi(target_array, warped, region), covered, region

    measures: dict[str, ty.Any] = {}
    for key, transform in (("_start", start), ("", final)):
        measures[f"nmi{key}"], covered, region = similarity(transform)
        measures[f"tissue_iou{key}"] = None
        if target_tissue is not None and source_tissue is not None:
            warped_tissue = sitk.GetArrayFromImage(_warp(source_tissue, target, transform)) > 0  # type: ignore[no-untyped-call]
            measures[f"tissue_iou{key}"] = _iou(target_tissue, warped_tissue, covered)
    measures["nmi_peak"] = _nmi_peak(measures["nmi"], final, target, similarity)
    jacobian_region = region if region.sum() >= MINIMUM_PIXELS else np.ones_like(region)
    measures.update(_jacobian_measures(final, target, jacobian_region))
    status, reasons = _grade(measures)
    return {"status": status, "reasons": reasons, **measures}  # type: ignore[typeddict-item]


def is_misaligned(quality: RegistrationQuality | None) -> bool:
    """Return whether a registration likely failed: it is graded so, or the similarity does not peak at its position.

    The second is only a warning, as it also happens for images with little in common, but it is the measure that
    catches tissue registered upside down or mirrored when its outline still overlaps.
    """
    if quality is None:
        return False
    peak = quality.get("nmi_peak")
    return quality["status"] == "fail" or (peak is not None and peak < NMI_PEAK_WARN)


def is_better_quality(quality: RegistrationQuality | None, other: RegistrationQuality | None) -> bool:
    """Return whether a registration is better than another one of the same images.

    A better grade wins; for the same grade, the higher image similarity.
    """
    if quality is None or other is None:
        return quality is not None

    def _rank(value: RegistrationQuality) -> tuple[int, float]:
        nmi = value["nmi"]
        return -ty.get_args(QualityStatus).index(value["status"]), nmi if nmi is not None else -math.inf

    return _rank(quality) > _rank(other)


def format_quality(quality: RegistrationQuality) -> str:
    """Return a one-line summary of the quality of a registration."""

    def _change(key: str, precision: int) -> str:
        start, end = quality.get(f"{key}_start"), quality.get(key)
        if end is None:
            return "n/a"
        return f"{end:.{precision}f}" if start is None else f"{start:.{precision}f} -> {end:.{precision}f}"

    peak = quality.get("nmi_peak")
    text = (
        f"{quality['status']} (tissue IoU {_change('tissue_iou', 2)}, NMI {_change('nmi', 3)},"
        f" NMI peak {'n/a' if peak is None else f'{peak:.2f}'}, scale {quality['scale']:.3f},"
        f" folded {quality['folded_fraction']:.1%})"
    )
    if quality["reasons"]:
        text += f": {'; '.join(quality['reasons'])}"
    return text


class QualityRow(ty.TypedDict):
    """One measure of a registration, with its grade and what it means, as shown in a table."""

    key: str
    name: str
    # value at the start of the registration; None for measures that are only taken after it
    before: float | None
    after: float | None
    # after - before, when both were measured
    change: float | None
    # whether the measure got better during the registration; None when it has no value before it
    improved: bool | None
    # grade of this measure alone; None when it could not be measured and that does not count against the registration
    status: QualityStatus | None
    # what the value of this registration means
    interpretation: str
    # what the measure is and when it passes
    description: str


QUALITY_NAMES: dict[str, str] = {
    "tissue_iou": "Tissue overlap",
    "nmi": "Image similarity (NMI)",
    "nmi_peak": "Similarity peak",
    "scale": "Scale",
    "anisotropy": "Anisotropy",
    "folded_fraction": "Folded tissue",
    "jacobian_std": "Deformation spread",
}
QUALITY_DESCRIPTIONS: dict[str, str] = {
    "tissue_iou": "Intersection over union of the tissue of the target and of the registered source (1 is a perfect"
    f" overlap). Pass at {TISSUE_IOU_PASS} or above, fail below {TISSUE_IOU_FAIL}; a drop of more than"
    f" {TISSUE_IOU_DROP} from the start is reported.",
    "nmi": "Normalized mutual information of the images in the tissue of the target (1 for unrelated, 2 for identical"
    " images). Its value differs between pairs of images, so only its change matters: a drop of more than"
    f" {NMI_DROP} from the start is reported.",
    "nmi_peak": f"Relative drop of the NMI when the overlay is shifted by {NMI_PEAK_PIXELS} thumbnail pixels: about 0"
    f" when the images are not aligned. Reported below {NMI_PEAK_WARN}, and a failure when the tissue overlap is also"
    f" below {TISSUE_IOU_PASS}.",
    "scale": "Average scaling of the transform, about 1 when both images are in physical units. Reported when it"
    f" differs from 1 by more than {SCALE_WARN}, a failure above {SCALE_FAIL}.",
    "anisotropy": "Ratio of the largest to the smallest stretch of the transform (1 without shear or uneven scaling)."
    f" Reported above {ANISOTROPY_WARN}.",
    "folded_fraction": "Fraction of the tissue where a non-linear transform folds the image onto itself. A failure"
    f" above {FOLDED_FAIL:.1%}.",
    "jacobian_std": "Standard deviation of the Jacobian determinant: how unevenly a non-linear transform stretches the"
    f" tissue. Reported above {JACOBIAN_STD_WARN}.",
}


def describe_quality(quality: RegistrationQuality) -> list[QualityRow]:
    """Return each measure of a registration with its value before and after it, its grade and what it means.

    The grades follow the same thresholds as the status of the registration: its status is the worst of them.
    """
    iou, iou_start = quality.get("tissue_iou"), quality.get("tissue_iou_start")
    nmi, nmi_start = quality.get("nmi"), quality.get("nmi_start")
    peak = quality.get("nmi_peak")
    scale, anisotropy = quality["scale"], quality["anisotropy"]
    folded, jacobian_std = quality["folded_fraction"], quality["jacobian_std"]

    status: QualityStatus | None
    rows: list[QualityRow] = []

    def _add(
        key: str, after: float | None, grade: QualityStatus | None, text: str, before: float | None = None
    ) -> None:
        both = before is not None and after is not None
        rows.append(
            {
                "key": key,
                "name": QUALITY_NAMES[key],
                "before": before,
                "after": after,
                "change": after - before if both else None,  # type: ignore[operator]
                "improved": after > before if both else None,  # type: ignore[operator]
                "status": grade,
                "interpretation": text,
                "description": QUALITY_DESCRIPTIONS[key],
            }
        )

    # tissue overlap
    if iou is None:
        status, text = "warn", "Could not be measured: no tissue was found in one of the images."
    elif iou < TISSUE_IOU_FAIL:
        status, text = "fail", "The tissue barely overlaps: the position, rotation or mirroring is likely wrong."
    elif iou < TISSUE_IOU_PASS:
        status, text = "warn", "The tissue overlaps only partly: check the overlay."
    else:
        status, text = "pass", "The tissue overlaps well."
    if iou is not None and iou_start is not None and iou < iou_start - TISSUE_IOU_DROP:
        status = "fail" if status == "fail" else "warn"
        text += " It overlapped better before the registration."
    _add("tissue_iou", iou, status, text, iou_start)

    # image similarity
    if nmi is None:
        status, text = None, "Could not be measured: too little tissue in common."
    elif nmi_start is None:
        status, text = None, "Nothing to compare with: too little tissue in common at the start."
    elif nmi < nmi_start - NMI_DROP:
        status, text = "warn", "The images are less similar than before the registration."
    elif nmi > nmi_start + NMI_DROP:
        status, text = "pass", "The images are more similar than before the registration."
    else:
        status, text = "pass", "The similarity barely changed (fine when the images were already aligned)."
    _add("nmi", nmi, status, text, nmi_start)

    # similarity peak
    if peak is None:
        status, text = None, "Could not be measured."
    elif peak < NMI_PEAK_WARN:
        low_overlap = iou is not None and iou < TISSUE_IOU_PASS
        status = "fail" if low_overlap else "warn"
        text = "The similarity does not peak at the registered position: the images may be off by a few pixels."
        if low_overlap:
            text += " Together with the low tissue overlap the registration likely failed."
    else:
        status, text = "pass", "The similarity peaks at the registered position: the images are aligned."
    _add("nmi_peak", peak, status, text)

    # scale
    if abs(scale - 1) > SCALE_FAIL:
        status, text = "fail", "The transform scales the image far too much: check the pixel sizes of the images."
    elif abs(scale - 1) > SCALE_WARN:
        status, text = "warn", "The transform scales the image noticeably: check the pixel sizes of the images."
    else:
        status, text = "pass", "The size of the image is kept."
    _add("scale", scale, status, text)

    # anisotropy
    if anisotropy > ANISOTROPY_WARN:
        status, text = "warn", "The transform stretches the image more along one direction (shear)."
    else:
        status, text = "pass", "The transform stretches the image evenly."
    _add("anisotropy", anisotropy, status, text)

    # folding
    if folded > FOLDED_FAIL:
        status, text = "fail", "The transform folds the tissue onto itself, which is not physically possible."
    else:
        status, text = "pass", "The transform does not fold the tissue."
    _add("folded_fraction", folded, status, text)

    # deformation spread
    if jacobian_std > JACOBIAN_STD_WARN:
        status, text = "warn", "The tissue is deformed unevenly: check the non-linear registration."
    else:
        status, text = "pass", "The tissue is deformed evenly."
    _add("jacobian_std", jacobian_std, status, text)
    return rows


def _grade(measures: dict[str, ty.Any]) -> tuple[QualityStatus, list[str]]:
    """Return the status of a registration and the reasons it is not a pass."""
    failures, warnings = [], []
    iou, iou_start = measures["tissue_iou"], measures["tissue_iou_start"]
    if iou is None:
        warnings.append("tissue overlap could not be measured")
    elif iou < TISSUE_IOU_FAIL:
        failures.append(f"tissue overlap {iou:.2f} below {TISSUE_IOU_FAIL}")
    elif iou < TISSUE_IOU_PASS:
        warnings.append(f"tissue overlap {iou:.2f} below {TISSUE_IOU_PASS}")
    if iou is not None and iou_start is not None and iou < iou_start - TISSUE_IOU_DROP:
        warnings.append(f"tissue overlap dropped from {iou_start:.2f}")
    nmi, nmi_start = measures["nmi"], measures["nmi_start"]
    if nmi is not None and nmi_start is not None and nmi < nmi_start - NMI_DROP:
        warnings.append(f"image similarity dropped (NMI {nmi_start:.3f} -> {nmi:.3f})")
    peak = measures.get("nmi_peak")
    if peak is not None and peak < NMI_PEAK_WARN:
        reason = f"image similarity does not peak at the registered position (NMI peak {peak:.2f})"
        # either alone can occur in an aligned pair, both together did not in any of the benchmarked pairs
        if iou is not None and iou < TISSUE_IOU_PASS:
            failures.append(f"{reason} and the tissue overlap is low")
        else:
            warnings.append(reason)
    scale_change = abs(measures["scale"] - 1)
    if scale_change > SCALE_FAIL:
        failures.append(f"scale {measures['scale']:.2f} (check the pixel sizes)")
    elif scale_change > SCALE_WARN:
        warnings.append(f"scale {measures['scale']:.2f}")
    if measures["anisotropy"] > ANISOTROPY_WARN:
        warnings.append(f"anisotropy {measures['anisotropy']:.2f}")
    if measures["folded_fraction"] > FOLDED_FAIL:
        failures.append(f"{measures['folded_fraction']:.1%} of the tissue is folded")
    if measures["jacobian_std"] > JACOBIAN_STD_WARN:
        warnings.append(f"uneven deformation (Jacobian std {measures['jacobian_std']:.2f})")
    status: QualityStatus = "fail" if failures else "warn" if warnings else "pass"
    return status, failures + warnings


def _nmi_peak(
    nmi: float | None,
    transform: sitk.Transform,
    target: sitk.Image,
    similarity: ty.Callable[[sitk.Transform], tuple[float | None, np.ndarray, np.ndarray]],
) -> float | None:
    """Return how much the NMI drops, relative to its value above 1, when the overlay is shifted by a few pixels.

    The overlay is shifted by `NMI_PEAK_PIXELS` target pixels along +-x and +-y. None when the NMI cannot be measured.
    """
    if nmi is None or nmi <= 1:
        return None
    distance = NMI_PEAK_PIXELS * float(np.mean(target.GetSpacing()[:2]))
    shifted = []
    for offset in ((distance, 0.0), (-distance, 0.0), (0.0, distance), (0.0, -distance)):
        moved = sitk.CompositeTransform([transform, sitk.TranslationTransform(2, offset)])  # type: ignore[no-untyped-call]
        value = similarity(moved)[0]
        if value is None:
            return None
        shifted.append(value)
    return (nmi - float(np.mean(shifted))) / (nmi - 1)


def _warp(image: sitk.Image, reference: sitk.Image, transform: sitk.Transform) -> sitk.Image:
    """Resample an image onto the grid of the reference with a transform from reference to image positions."""
    interpolator = sitk.sitkNearestNeighbor if image.GetPixelID() == sitk.sitkUInt8 else sitk.sitkLinear
    return sitk.Resample(image, reference, transform, interpolator, 0.0, image.GetPixelID())  # type: ignore[no-untyped-call]


def _ones(image: sitk.Image) -> sitk.Image:
    """Return a uint8 image of ones on the grid of an image."""
    ones = sitk.Image(image.GetSize(), sitk.sitkUInt8) + 1  # type: ignore[no-untyped-call]
    ones.CopyInformation(image)  # type: ignore[no-untyped-call]
    return ones


def _tissue_mask(image: sitk.Image, minimum_size: float) -> sitk.Image | None:
    """Return the tissue (brighter than background) of an image as a uint8 mask on its grid; None without tissue.

    Unlike the mask that guides the registration (`initialization.tissue_mask`), it has no margin and no limit on how
    much of the image it covers, both of which depend on the extent of the image and would bias the overlap.

    Parameters
    ----------
    image : sitk.Image
        Single-channel 2D image.
    minimum_size : float
        Side, in physical units, of the smallest piece of tissue that is kept.
    """
    spacing = sum(image.GetSpacing()[:2]) / 2
    array = generate_tissue_mask(sitk.GetArrayFromImage(image), min_size_px=minimum_size / spacing)  # type: ignore[no-untyped-call]
    if not array.any():
        return None
    mask = sitk.GetImageFromArray(array.astype(np.uint8))  # type: ignore[no-untyped-call]
    mask.CopyInformation(image)  # type: ignore[no-untyped-call]
    return mask


def _mask_array(mask: sitk.Image | None) -> np.ndarray | None:
    """Return a mask as a boolean array."""
    return None if mask is None else sitk.GetArrayFromImage(mask) > 0  # type: ignore[no-untyped-call]


def _iou(first: np.ndarray, second: np.ndarray, region: np.ndarray) -> float:
    """Return the intersection over union of two masks inside a region; 0 when neither has pixels there."""
    first, second = first & region, second & region
    union = np.count_nonzero(first | second)
    return float(np.count_nonzero(first & second) / union) if union else 0.0


def _nmi(first: np.ndarray, second: np.ndarray, region: np.ndarray) -> float | None:
    """Return the normalized mutual information (H(A) + H(B)) / H(A, B) of two images inside a region.

    It is 1 for unrelated and 2 for identical images; None when the region is too small.
    """
    if np.count_nonzero(region) < MINIMUM_PIXELS:
        return None
    values = [np.asarray(image[region], dtype=np.float64) for image in (first, second)]
    ranges = [tuple(np.percentile(value, [0.5, 99.5])) for value in values]
    ranges = [(low, high if high > low else low + 1) for low, high in ranges]
    joint, _, _ = np.histogram2d(*[np.clip(v, *r) for v, r in zip(values, ranges, strict=True)], NMI_BINS, ranges)
    joint /= joint.sum()

    def entropy(p: np.ndarray) -> float:
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())

    joint_entropy = entropy(joint)
    if joint_entropy == 0:
        return None
    return (entropy(joint.sum(axis=0)) + entropy(joint.sum(axis=1))) / joint_entropy


def _jacobian_measures(transform: sitk.Transform, reference: sitk.Image, region: np.ndarray) -> dict[str, float]:
    """Return the scale, anisotropy, folded fraction and Jacobian spread of a transform in a region of the grid.

    A transform that mirrors has a negative Jacobian determinant everywhere, so pixels are folded where the sign of the
    determinant differs from its median.
    """
    field = sitk.TransformToDisplacementField(  # type: ignore[no-untyped-call]
        transform,
        sitk.sitkVectorFloat64,
        reference.GetSize(),
        reference.GetOrigin(),
        reference.GetSpacing(),
        reference.GetDirection(),
    )
    displacement = sitk.GetArrayFromImage(field)  # type: ignore[no-untyped-call]
    spacing_x, spacing_y = reference.GetSpacing()[:2]
    # rows of the Jacobian are the x and y positions, columns their derivatives along x and y
    jacobian = np.empty((*displacement.shape[:2], 2, 2))
    for row in range(2):
        jacobian[..., row, 0] = np.gradient(displacement[..., row], spacing_x, axis=1)
        jacobian[..., row, 1] = np.gradient(displacement[..., row], spacing_y, axis=0)
        jacobian[..., row, row] += 1
    jacobian = jacobian[region]
    determinant = np.linalg.det(jacobian)
    orientation = np.sign(np.median(determinant)) or 1.0
    stretches = np.linalg.svd(np.median(jacobian, axis=0), compute_uv=False)
    return {
        "scale": float(math.sqrt(stretches[0] * stretches[1])),
        "anisotropy": float(stretches[0] / stretches[1]) if stretches[1] > 0 else math.inf,
        "folded_fraction": float(np.mean(determinant * orientation <= 0)),
        "jacobian_std": float(determinant.std()),
    }
