"""Headless registration of serial tissue sections to one reference section.

Neighbouring sections are registered to each other and chained toward the reference with `ElastixReg`. Each run gets
its own directory with one SimpleITK transform per section and a manifest, `transforms.json`, that describes them.

All transforms work on XY positions in physical units (um), where the centre of the first pixel is at (0, 0) and
position = pixel index * pixel size.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import typing as ty
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from uuid import uuid4

import numpy as np
import SimpleITK as sitk
from koyo.typing import PathLike
from loguru import logger

from image2image_reg.models import Preprocessing
from image2image_reg.workflows.elastix import ElastixReg

if ty.TYPE_CHECKING:
    from image2image_reg.elastix.quality import RegistrationQuality

SerialPreset = ty.Literal["rigid", "affine", "deformable"]
SerialPath = tuple[int, int, int | None]

MANIFEST_NAME = "transforms.json"
MANIFEST_VERSION = 1

_PRESETS: dict[str, list[str]] = {
    "rigid": ["rigid"],
    "affine": ["rigid", "affine"],
    "deformable": ["rigid", "affine", "nl"],
}
# most nodes along one side of the displacement field that stores the inverse of a deformable transform
_INVERSE_MAX_NODES = 1024
_INVERSE_MAX_ITERATIONS = 50


@dataclass(frozen=True)
class SerialSection:
    """One physical section of a stack.

    Attributes
    ----------
    number : int
        Physical section number, positive and unique within the stack.
    path : Path
        Image that is registered.
    pixel_size : float, optional
        Pixel size in um; by default it is read from the image.
    leaf : bool
        Whether the registration is expected to be weak, so that no other section is registered through this one.
    channel : int
        Registration channel. Ignored for an RGB image and when `preprocessing` selects channels itself.
    preprocessing : Preprocessing, optional
        Pre-processing of the image, used as given (including its `downsample`). By default brightfield for an RGB
        image and fluorescence otherwise. Fluorescence expects tissue brighter than the background; its contrast
        enhancement saturates a bright background and erases dark tissue. For such an image use
        `Preprocessing.basic(invert_intensity=True)`.
    """

    number: int
    path: Path
    pixel_size: float | None = None
    leaf: bool = False
    channel: int = 0
    preprocessing: Preprocessing | None = None


@dataclass(frozen=True)
class SerialManifest:
    """Content of the manifest of a run. All but the first two attributes are None or empty when not in the file.

    Attributes
    ----------
    fingerprint : str
        Hash of the inputs of the run.
    transforms : dict
        File name of the output-to-source transform of each section number.
    inverse_transforms : dict
        File name of the source-to-output transform of the sections whose transform is not linear.
    version : int, optional
        Version of the manifest format.
    reference : int, optional
        Section number of the reference.
    preset, leaf_preset : str, optional
        Registration presets of the links and of the leaves.
    paths : list of tuple
        (source, target, through) of each section but the reference, see `serial_registration_paths`.
    sections : dict
        "path", "pixel_size", "leaf" and "shape" (height, width) of each section number.
    canvas_xywh : tuple, optional
        Extent (x, y, width, height) of the reference image in um.
    quality : dict
        Quality of the registration of each section but the reference to the next section on its path. A measure that
        is not finite (a degenerate transform) is stored as None; the status and reasons still tell that it failed.
    """

    fingerprint: str
    transforms: dict[int, str]
    inverse_transforms: dict[int, str] = field(default_factory=dict)
    version: int | None = None
    reference: int | None = None
    preset: str | None = None
    leaf_preset: str | None = None
    paths: list[SerialPath] = field(default_factory=list)
    sections: dict[int, dict[str, ty.Any]] = field(default_factory=dict)
    canvas_xywh: tuple[float, float, float, float] | None = None
    quality: dict[int, RegistrationQuality | None] = field(default_factory=dict)


def serial_registration_paths(numbers: Iterable[int], reference: int, leaves: Collection[int] = ()) -> list[SerialPath]:
    """Return how each section reaches the reference.

    Sections that are not leaves (links) are chained from neighbour to neighbour toward the reference. A leaf is
    registered to its nearest link, on the side of the reference when two are equally near, and never sits between
    other sections. When every section is a leaf, all are treated as links.

    Parameters
    ----------
    numbers : iterable of int
        Section numbers, in any order.
    reference : int
        Section that all others are registered to. It must be a link.
    leaves : collection of int
        Section numbers of the leaves.

    Returns
    -------
    list of tuple
        (source, target, through) of each section but the reference. The target is always the reference; `through` is
        the section the source is registered to first, or None when it is registered to the reference directly.
    """
    numbers = sorted(numbers)
    if any(isinstance(number, bool) or not isinstance(number, int) or number <= 0 for number in numbers):
        raise ValueError("Section numbers must be positive integers.")
    if len(set(numbers)) != len(numbers):
        raise ValueError("Section numbers must be unique.")
    if reference not in numbers:
        raise ValueError(f"Reference section {reference} is not in the stack.")
    if unknown := set(leaves) - set(numbers):
        raise ValueError(f"Leaf sections {sorted(unknown)} are not in the stack.")
    links = _links(numbers, leaves)
    if reference not in links:
        raise ValueError(f"Reference section {reference} cannot be a leaf.")

    def path(source: int, neighbour: int) -> SerialPath:
        return source, reference, None if neighbour == reference else neighbour

    index = links.index(reference)
    paths = [path(links[i], links[i + 1]) for i in range(index - 1, -1, -1)]
    paths += [path(links[i], links[i - 1]) for i in range(index + 1, len(links))]
    for leaf in numbers:
        if leaf not in links:
            paths.append(path(leaf, min(links, key=lambda link: (abs(link - leaf), abs(link - reference)))))
    return paths


def register_serial_sections(
    sections: Sequence[SerialSection],
    output_dir: PathLike,
    *,
    reference: int | None = None,
    preset: SerialPreset = "rigid",
    leaf_preset: SerialPreset = "affine",
    registration_downsample: int = 1,
    max_registration_pixels: int = 4_000_000,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Register serial sections to a reference section and store one transform per section.

    Sections may differ in data type, channels, RGB layout and pixel size.

    Parameters
    ----------
    sections : sequence of SerialSection
        At least two sections, in any order.
    output_dir : PathLike
        Directory in which a new directory is made for this run.
    reference : int, optional
        Number of the reference section, which cannot be a leaf. By default the middle section that is not a leaf.
    preset : str
        "rigid", "affine" or "deformable" registration of the sections that are not leaves.
    leaf_preset : str
        The same for the registration of each leaf to its nearest link. Not used when every section is a leaf.
    registration_downsample : int
        Factor by which images without their own `preprocessing` are downsampled for the registration. Keep it at 1
        when the pixel sizes differ: `ElastixReg` places a downsampled image about factor // 2 pixels off, which only
        cancels out between images of the same pixel size.
    max_registration_pixels : int
        Maximum number of pixels of each image during the registration. Larger images are reduced without an offset.
    progress : callable, optional
        Called with a message at each stage.

    Returns
    -------
    Path
        Directory of the run, for `read_serial_manifest` and `load_serial_transform`. The directory of a run that
        failed or was interrupted, e.g. by an exception raised from `progress`, is removed.
    """
    sections = sorted(sections, key=lambda section: section.number)
    if len(sections) < 2:
        raise ValueError("At least two sections are required.")
    for name in (preset, leaf_preset):
        if name not in _PRESETS:
            raise ValueError(f"Unknown preset '{name}', choose one of {list(_PRESETS)}.")
    numbers = [section.number for section in sections]
    leaves = {section.number for section in sections if section.leaf}
    links = _links(numbers, leaves)
    if reference is None:
        reference = links[(len(links) - 1) // 2]
    paths = serial_registration_paths(numbers, reference, leaves)
    report = progress or (lambda _message: None)

    run_dir = Path(output_dir).resolve() / uuid4().hex
    with _run_project(run_dir) as project:
        infos = {section.number: _add_section(project, section, registration_downsample) for section in sections}
        for source, target, through in paths:
            project.add_registration_path(
                _name(source),
                _name(target),
                transform=_PRESETS[preset if source in links else leaf_preset],
                through=None if through is None else _name(through),
            )
        canvas = _reference_canvas(project, reference, infos[reference])

        report(f"Registering {len(paths)} sections to section {reference}")
        # small images keep at least 16 pixels on the coarsest pyramid level
        project.register(max_registration_pixels=max_registration_pixels, minimum_pyramid_size=16)
        if not project.is_registered:
            raise RuntimeError("Registration did not complete for every section.")

        transforms, inverse_transforms = {}, {}
        for number, info in infos.items():
            report(f"Saving the transform of section {number}")
            name = _name(number)
            transform = project.get_resampling_transform(name, max_registration_pixels=max_registration_pixels)
            transforms[number] = f"{name}.h5"
            sitk.WriteTransform(transform, str(run_dir / transforms[number]))
            if not transform.IsLinear():
                inverse_transforms[number] = f"{name}_inverse.h5"
                inverse = _invert_deformable(transform, canvas[2:], info["shape"], info["pixel_size"])
                sitk.WriteTransform(inverse, str(run_dir / inverse_transforms[number]))

        manifest = SerialManifest(
            fingerprint=_fingerprint(project, sections, reference, preset, leaf_preset, max_registration_pixels),
            transforms=transforms,
            inverse_transforms=inverse_transforms,
            version=MANIFEST_VERSION,
            reference=reference,
            preset=preset,
            leaf_preset=leaf_preset,
            paths=paths,
            sections=infos,
            canvas_xywh=canvas,
            quality={
                int(source.removeprefix("section_")): _finite(quality)
                for source, _, quality in ElastixReg.read_quality(project.project_dir)
            },
        )
        (run_dir / MANIFEST_NAME).write_text(json.dumps(asdict(manifest), indent=2, allow_nan=False))
        report(f"Registration complete: {run_dir}")
    return run_dir


def read_serial_manifest(run_dir: PathLike) -> SerialManifest:
    """Read the manifest of a run.

    Parameters
    ----------
    run_dir : PathLike
        Directory returned by `register_serial_sections`, or a run of the image2image app, whose manifest only has
        the fingerprint and the transforms.
    """
    data = json.loads((Path(run_dir) / MANIFEST_NAME).read_text())
    canvas = data.get("canvas_xywh")

    def by_number(key: str) -> dict[int, ty.Any]:
        return {int(number): value for number, value in data.get(key, {}).items()}

    return SerialManifest(
        fingerprint=data["fingerprint"],
        transforms=by_number("transforms"),
        inverse_transforms=by_number("inverse_transforms"),
        version=data.get("version"),
        reference=data.get("reference"),
        preset=data.get("preset"),
        leaf_preset=data.get("leaf_preset"),
        paths=[tuple(path) for path in data.get("paths", [])],
        sections=by_number("sections"),
        canvas_xywh=None if canvas is None else tuple(canvas),
        quality=by_number("quality"),
    )


def load_serial_transform(run_dir: PathLike, number: int, inverse: bool = False) -> sitk.Transform:
    """Load the transform of a section.

    Parameters
    ----------
    run_dir : PathLike
        Directory of the run, see `read_serial_manifest`.
    number : int
        Section number.
    inverse : bool
        By default the transform maps XY positions (um) of the reference to those of the section, as needed by
        `image2image_reg.elastix.tiles.resample_region`. If True, it maps positions of the section to the reference.
        That is exact for a linear transform. For a deformable one it is a displacement field that is exact at pixel
        centres of the section (every n-th pixel of an image larger than about 1000 pixels), interpolated in between
        and only linear outside the image.

    Returns
    -------
    sitk.Transform
        Transform of XY positions in um.
    """
    run_dir = Path(run_dir)
    manifest = read_serial_manifest(run_dir)
    if number not in manifest.transforms:
        raise ValueError(f"Section {number} is not in the run, choose one of {sorted(manifest.transforms)}.")
    if inverse and number in manifest.inverse_transforms:
        return sitk.ReadTransform(str(run_dir / manifest.inverse_transforms[number]))
    transform = sitk.ReadTransform(str(run_dir / manifest.transforms[number]))
    if not inverse:
        return transform
    if not transform.IsLinear():
        raise ValueError(
            f"The transform of section {number} is deformable and the run has no inverse of it. Register the sections"
            " again with `register_serial_sections` to get one."
        )
    return transform.GetInverse()


def _finite(quality: RegistrationQuality | None) -> RegistrationQuality | None:
    """Return a quality with None in place of the non-finite measures of a degenerate transform, which JSON lacks."""
    if quality is None:
        return None
    return ty.cast(
        "RegistrationQuality",
        {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in quality.items()},
    )


@contextmanager
def _run_project(run_dir: Path) -> Iterator[ElastixReg]:
    """Make the directory of a run and yield its project.

    The log sink of the project is removed on exit. The directory is removed when anything is raised.
    """
    run_dir.mkdir(parents=True)
    try:
        project = ElastixReg(name="sections", output_dir=run_dir, cache=True, merge=False)
        try:
            yield project
        finally:
            if project._log_sink is not None:
                # the application may have removed all sinks in the meantime
                with suppress(ValueError):
                    logger.remove(project._log_sink)
    except BaseException:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise


def _links(numbers: list[int], leaves: Collection[int]) -> list[int]:
    """Return the sections that others can be registered through: those that are not leaves, or all if none is left."""
    return [number for number in numbers if number not in leaves] or numbers


def _name(number: int) -> str:
    """Return the modality name of a section."""
    return f"section_{number}"


def _add_section(project: ElastixReg, section: SerialSection, downsample: int) -> dict[str, ty.Any]:
    """Add a section to the project and return its description for the manifest."""
    from image2image_io.readers import get_simple_reader

    path = Path(section.path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Image of section {section.number} is missing: {path}")
    reader = get_simple_reader(path, init_pyramid=False, auto_pyramid=False)
    try:
        height, width = (int(size) for size in reader.image_shape)
        pixel_size = float(reader.resolution if section.pixel_size is None else section.pixel_size)
        is_rgb = bool(reader.is_rgb)
        channel_names = list(reader.channel_names)
    finally:
        reader.close()
    if not math.isfinite(pixel_size) or pixel_size <= 0:
        raise ValueError(f"Pixel size of section {section.number} must be finite and positive, got {pixel_size}.")

    if section.preprocessing is not None:
        # the project adds its own settings to the pre-processing it is given
        preprocessing = section.preprocessing.model_copy()
    else:
        preprocessing = Preprocessing.brightfield() if is_rgb else Preprocessing.fluorescence()
        preprocessing.downsample = downsample
    if not is_rgb and preprocessing.channel_indices is None and preprocessing.channel_names is None:
        if not 0 <= section.channel < len(channel_names):
            raise ValueError(f"Channel {section.channel} is not in section {section.number}: {channel_names}.")
        preprocessing.channel_indices = [section.channel]
        preprocessing.channel_names = [channel_names[section.channel]]
    project.add_modality(_name(section.number), path, pixel_size=pixel_size, preprocessing=preprocessing)
    return {"path": str(path), "pixel_size": pixel_size, "leaf": section.leaf, "shape": [height, width]}


def _reference_canvas(
    project: ElastixReg, reference: int, info: dict[str, ty.Any]
) -> tuple[float, float, float, float]:
    """Return the extent (x, y, width, height), in um, of the reference image after its rotation and translation."""
    from image2image_reg.elastix.transform_utils import compute_rotation_bounds

    preprocessing = project.modalities[_name(reference)].preprocessing
    pixel_size = info["pixel_size"]
    bounds = compute_rotation_bounds(info["shape"], preprocessing.rotate_counter_clockwise)
    # a positive translation moves the image toward the origin, which leaves less of it
    width, height = (
        float(np.ceil(np.ceil(round(size, 6)) - shift / pixel_size) * pixel_size)
        for size, shift in zip(bounds, (preprocessing.translate_x, preprocessing.translate_y), strict=True)
    )
    if min(width, height) <= 0:
        raise ValueError("The translation of the reference section moves it off the canvas.")
    return 0.0, 0.0, width, height


def _fingerprint(
    project: ElastixReg,
    sections: list[SerialSection],
    reference: int,
    preset: str,
    leaf_preset: str,
    max_registration_pixels: int,
) -> str:
    """Return a hash of the inputs of a run. Of the images it uses the path, size and modification time of each file."""
    from image2image_reg.wrapper import ImageWrapper

    data: list[ty.Any] = [reference, preset, leaf_preset, max_registration_pixels]
    for section in sections:
        modality = project.modalities[_name(section.number)]
        path = Path(modality.path)
        # the chunks of a directory store (zarr) can change without a change of the directory itself
        files = sorted(item for item in path.rglob("*") if item.is_file()) if path.is_dir() else [path]
        data.append(
            [
                section.number,
                section.leaf,
                str(path),
                [[str(item.relative_to(path)), item.stat().st_size, item.stat().st_mtime_ns] for item in files],
                modality.pixel_size,
                ImageWrapper.preprocessing_hash(modality),
            ]
        )
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def _invert_deformable(
    transform: sitk.Transform, canvas_wh: tuple[float, float], shape: Sequence[int], pixel_size: float
) -> sitk.Transform:
    """Return the numerical inverse of a deformable output-to-source transform over the extent of the source image.

    The inverse is the inverse of the affine fit of the transform after a small displacement field d on the source
    image. The field is refined until transform(affine^-1(y + d(y))) = y at each of its nodes. One field for the whole
    chain replaces the inverse of each B-spline that `TransformSequence.inverse_final_transform` stores at the size of
    the registration image, and which has no displacement at the image borders.

    Parameters
    ----------
    transform : sitk.Transform
        Transform of positions of the output to positions of the source, in um.
    canvas_wh : tuple
        Width and height of the output, in um.
    shape : sequence of int
        Height and width of the source image, in pixels.
    pixel_size : float
        Pixel size of the source image, in um.
    """
    grid = np.stack(np.meshgrid(*(np.linspace(0, size, 21) for size in canvas_wh)), axis=-1).reshape(-1, 2)
    mapped = np.array([transform.TransformPoint(point) for point in grid.tolist()])
    fit = np.linalg.lstsq(np.c_[grid, np.ones(len(grid))], mapped, rcond=None)[0]
    affine_inverse = sitk.AffineTransform(fit[:2].T.ravel().tolist(), fit[2].tolist()).GetInverse()

    # a whole number of pixels between nodes, so that the nodes are pixel centres
    step = math.ceil(max(shape) / _INVERSE_MAX_NODES)
    height, width = (math.ceil(size / step) + 1 for size in shape)
    spacing = (step * pixel_size, step * pixel_size)

    def compose(displacement: np.ndarray) -> sitk.CompositeTransform:
        image = sitk.GetImageFromArray(displacement, isVector=True)
        image.SetSpacing(spacing)
        # the transform that is added last is applied first
        return sitk.CompositeTransform([sitk.Transform(affine_inverse), sitk.DisplacementFieldTransform(image)])

    displacement = np.zeros((height, width, 2), dtype=np.float64)
    tolerance = 0.001 * pixel_size
    for _ in range(_INVERSE_MAX_ITERATIONS):
        round_trip = sitk.CompositeTransform(2)
        round_trip.AddTransform(transform)
        round_trip.AddTransform(compose(displacement))
        residual = sitk.GetArrayFromImage(
            sitk.TransformToDisplacementField(round_trip, sitk.sitkVectorFloat64, (width, height), (0, 0), spacing)
        )
        error = np.linalg.norm(residual, axis=-1)
        if error.max() <= tolerance:
            break
        displacement -= residual
    else:
        logger.warning(
            f"The inverse of a deformable transform did not converge in {np.mean(error > tolerance):.2%} of the image"
            f" (error of up to {error.max():.3g} um), where the transform folds or at the border of its grid."
        )
    return compose(displacement)
