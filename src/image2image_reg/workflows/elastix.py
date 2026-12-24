"""Image registration in 2D."""

from __future__ import annotations

import glob
import itertools
import json
import re
import time
import typing as ty
from contextlib import suppress
from copy import deepcopy
from math import isclose
from pathlib import Path
from warnings import warn

import numpy as np
from image2image_io.config import CONFIG
from koyo.json import default as json_default
from koyo.json import read_json_data, write_json_data
from koyo.timer import MeasureTimer
from koyo.typing import PathLike
from koyo.utilities import clean_path
from loguru import logger
from mpire import WorkerPool
from tqdm import tqdm

from image2image_reg._typing import (
    ElastixRegConfig,
    OnError,
    RegistrationNode,
    SerializedRegisteredRegistrationNode,
    SourceTargetPair,
    TransformPair,
)
from image2image_reg.constants import DEFAULT_MAX_REGISTRATION_PIXELS
from image2image_reg.elastix.quality import (
    RegistrationQuality,
    format_quality,
    is_better_quality,
    is_misaligned,
    quality_thumbnail,
    registration_quality,
)
from image2image_reg.elastix.registration import Registration
from image2image_reg.elastix.transform_sequence import Transform, TransformSequence
from image2image_reg.enums import WriterMode
from image2image_reg.models import Modality, Preprocessing
from image2image_reg.utils.utilities import make_new_name
from image2image_reg.workflows._base import Workflow

if ty.TYPE_CHECKING:
    import SimpleITK as sitk
    from image2image_io.models.merge import MergeImages
    from image2image_io.readers import BaseReader
    from numpy.typing import ArrayLike

    from image2image_reg.workflows.valis import ValisReg
    from image2image_reg.wrapper import ImageWrapper

# override certain parameters
CONFIG.init_pyramid = False
CONFIG.only_last_pyramid = False

# formats that `ElastixReg.write` can actually produce
SUPPORTED_WRITE_FORMATS: tuple[WriterMode, ...] = ("ome-tiff", "ome-tiff-by-plane")


def _spatial_frame(preprocessing: Preprocessing | None) -> dict[str, ty.Any]:
    """Return the pre-processing settings that define the frame an image is registered in.

    Downsampling and masks are left out: elastix works in physical units, so they do not move the frame.
    """
    if preprocessing is None:
        return {}
    frame = preprocessing.model_dump(
        include={"rotate_counter_clockwise", "flip", "translate_x", "translate_y", "affine"},
    )
    if preprocessing.is_cropped():
        frame.update(preprocessing.model_dump(include={"crop_bbox", "crop_polygon"}))
    return frame


def _is_pre_aligned(source: Preprocessing | None, target: Preprocessing | None) -> bool:
    """Return whether the pre-processed images were overlaid by hand, so registration should start from there.

    A translation or an affine matrix is only set to place one image on top of the other, while a rotation or a
    flip on its own only fixes the orientation. Crops move the origin of an image, so the overlay only holds when
    both images are cropped the same way (or not at all).

    Parameters
    ----------
    source : Preprocessing, optional
        Pre-processing of the image that is registered.
    target : Preprocessing, optional
        Pre-processing of the image that is registered to.
    """

    def _crop(preprocessing: Preprocessing | None) -> dict[str, ty.Any] | None:
        if preprocessing is None or not preprocessing.is_cropped():
            return None
        return preprocessing.model_dump(include={"crop_bbox", "crop_polygon"})

    overlaid = any(p is not None and (p.translate_x or p.translate_y or p.affine is not None) for p in (source, target))
    return overlaid and _crop(source) == _crop(target)


def _without_alignment(preprocessing: Preprocessing | None) -> Preprocessing | None:
    """Return the pre-processing without the manual alignment that elastix can start from instead.

    The translation, and an affine matrix that is not followed by a flip or a rotation, are the last steps applied to
    an image. They can therefore be given to elastix as the initial transform, so the image is not resampled for them.

    Parameters
    ----------
    preprocessing : Preprocessing, optional
        Pre-processing of the image that is registered.

    Returns
    -------
    Preprocessing, optional
        Copy without the alignment, or None when the alignment has to stay in the image: there is none, or the image
        is cropped or masked in the aligned frame.
    """
    if preprocessing is None or preprocessing.is_cropped():
        return None
    if preprocessing.is_masked() and not preprocessing.transform_mask:
        return None
    update: dict[str, ty.Any] = {}
    if preprocessing.translate_x or preprocessing.translate_y:
        update.update(translate_x=0, translate_y=0)
    if preprocessing.affine is not None and not preprocessing.flip and not preprocessing.rotate_counter_clockwise:
        update["affine"] = None
    return preprocessing.model_copy(update=update) if update else None


def _alignment_transforms(aligned: Preprocessing, deferred: Preprocessing, image: sitk.Image) -> list[dict]:
    """Return the manual alignment that `_without_alignment` left out as elastix transforms.

    Parameters
    ----------
    aligned : Preprocessing
        Pre-processing with the manual alignment.
    deferred : Preprocessing
        The same pre-processing without the alignment, see `_without_alignment`.
    image : sitk.Image
        Image pre-processed with `deferred`.

    Returns
    -------
    list of dict
        Transforms from the target to the image, in the order they are applied.
    """
    from image2image_reg.elastix.transform_utils import affine_to_itk_affine, generate_rigid_translation_transform_alt

    spacing = image.GetSpacing()[0]  # type: ignore[no-untyped-call]
    transforms = []
    if aligned.translate_x or aligned.translate_y:
        transforms.append(
            generate_rigid_translation_transform_alt(image, spacing, aligned.translate_x, aligned.translate_y)
        )
    if aligned.affine is not None and deferred.affine is None:
        transforms.append(affine_to_itk_affine(aligned.affine, image.GetSize(), spacing, True))  # type: ignore[no-untyped-call]
    return transforms


def _validate_landmarks(landmarks: tuple[ArrayLike, ArrayLike], reg_params: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return paired landmarks as two (n, 2) arrays, raising when a transform cannot be fitted to them."""
    from image2image_reg.elastix.registration_utils import _landmark_model, _prepare_reg_models, landmark_transform

    target, source = (np.asarray(points, dtype=np.float64).reshape(-1, 2) for points in landmarks)
    if len(target) != len(source):
        raise ValueError(f"Landmarks must be paired, got {len(target)} target and {len(source)} source positions.")
    if not (np.isfinite(target).all() and np.isfinite(source).all()):
        raise ValueError("Landmark positions must be finite.")
    landmark_transform(target, source, model=_landmark_model(_prepare_reg_models(reg_params)))
    return target, source


def _landmarks_to_physical(points: np.ndarray, wrapper: ImageWrapper) -> np.ndarray:
    """Return XY pixel positions in an image as physical positions in its pre-processed image.

    Parameters
    ----------
    points : np.ndarray
        XY pixel positions, shape (n, 2), in the image of the modality.
    wrapper : ImageWrapper
        Pre-processed image of that modality.
    """
    points = points * wrapper.modality.pixel_size
    to_image = _to_transform_sequence(wrapper.initial_transforms)
    if to_image is None:
        return points
    # the initial transforms map the pre-processed image onto the image, as it is resampled with them
    to_preprocessed = to_image.final_transform.GetInverse()
    return np.array([to_preprocessed.TransformPoint(point) for point in points.tolist()])


def _landmark_error(transforms: list[dict], landmarks: tuple[np.ndarray, np.ndarray]) -> float:
    """Return the mean distance between target landmarks mapped by elastix transform maps and their source pairs."""
    final_transform = TransformSequence([Transform(t) for t in transforms], [0] * len(transforms)).final_transform
    mapped = np.array([final_transform.TransformPoint(point) for point in landmarks[0].tolist()])
    return float(np.linalg.norm(mapped - landmarks[1], axis=1).mean())


def _measure_quality(
    source: sitk.Image, target: sitk.Image, registration: TransformSequence, n_models: int
) -> RegistrationQuality | None:
    """Measure how well a registration overlays the source thumbnail on the target thumbnail.

    The registration starts from its first maps, those before the `n_models` registration models, or from the
    identity when there are none. Returns None, with a warning, when the quality cannot be measured.
    """
    n_start = len(registration.transforms) - n_models
    start = TransformSequence(registration.transforms[:n_start], [0] * n_start).final_transform if n_start else None
    try:
        return registration_quality(source, target, start, registration.final_transform)
    except Exception as exc:  # noqa: BLE001 - the measure must never fail a registration
        logger.warning(f"Could not measure the quality of the registration: {exc}")
        return None


def _landmark_config(node: RegistrationNode) -> dict[str, ty.Any] | None:
    """Return the landmark settings as stored in the project configuration."""
    landmarks = node.get("landmarks")
    if landmarks is None:
        return None
    target, source = landmarks
    return {"target": target.tolist(), "source": source.tolist(), "weight": node["landmark_weight"]}


class ElastixReg(Workflow):
    """Whole slide registration utilizing WsiReg approach of graph based registration."""

    CONFIG_NAME = "project.config.json"
    REGISTERED_CONFIG_NAME = "registered-project.config.json"
    EXTENSION = ".elastix"
    LEGACY_EXTENSIONS = (".wsireg",)

    log_file: Path | None = None
    _name: str | None = None

    def __init__(
        self,
        name: str | None = None,
        output_dir: PathLike | None = None,
        project_dir: PathLike | None = None,
        cache: bool = True,
        merge: bool = False,
        pairwise: bool = False,
        log: bool = False,
        init: bool = True,
        **_kwargs: ty.Any,
    ):
        super().__init__(
            name=name,
            output_dir=output_dir,
            project_dir=project_dir,
            cache=cache,
            merge=merge,
            log=log,
            init=init,
            **_kwargs,
        )
        # setup project directory
        self.pairwise = pairwise

        # setup registration paths
        self.registration_paths: dict[str, list[str]] = {}
        self.registration_nodes: list[RegistrationNode] = []
        self.transform_path_map: dict[str, list[SourceTargetPair]] = {}
        self.original_size_transforms: dict[str, list[dict]] = {}
        self.transformations: dict[str, dict] = {}
        # (old, new) modality renames that still have to be applied to files on disk (done by `save`)
        self._pending_renames: list[tuple[str, str]] = []

        # cache where we will store temporary data
        self.preprocessed_cache: dict[str, dict] = {
            "image_spacing": {},
            "image_sizes": {},
            "iterations": {},
            "registration_pixel_cap_factors": {},
            # cache key (`registration_cache_extra`) each modality was pre-processed with, to find its cached transforms
            "registration_cache_extras": {},
            "transformations": {},
        }

    @property
    def transformations_dir(self) -> Path:
        """Results directory."""
        directory = self.project_dir / "Transformations"
        directory.mkdir(exist_ok=True, parents=True)
        return directory

    @property
    def final_transformations_dir(self) -> Path:
        """Results directory."""
        directory = self.project_dir / "FinalTransformations"
        directory.mkdir(exist_ok=True, parents=True)
        return directory

    @property
    def overlap_dir(self) -> Path:
        """Results directory."""
        directory = self.project_dir / "Overlap"
        directory.mkdir(exist_ok=True, parents=True)
        return directory

    @classmethod
    def read_quality(cls, path: PathLike) -> list[tuple[str, str, RegistrationQuality | None]]:
        """Return the source, target and quality of each registration of a project, without loading the project.

        Parameters
        ----------
        path : PathLike
            Project directory.

        Returns
        -------
        list of tuple
            One (source, target, quality) per registered registration; empty when the project was not registered.
            The quality is None for registrations made before it was measured.
        """
        config_path = Path(path) / cls.REGISTERED_CONFIG_NAME
        if not config_path.exists():
            return []
        edges = read_json_data(config_path).get("registration_graph_edges") or []
        return [
            (edge["modalities"]["source"], edge["modalities"]["target"], edge.get("quality"))
            for edge in edges
            if edge.get("registered")
        ]

    def measure_quality(
        self, max_registration_pixels: int | None = DEFAULT_MAX_REGISTRATION_PIXELS
    ) -> list[tuple[str, str, RegistrationQuality | None]]:
        """Measure the quality of each registration again from its saved transforms, without registering again.

        The images are pre-processed as for the registration (from the cache when it exists), with the pixel cap and
        pixel size it used, and the quality is stored in the registered configuration, which is otherwise left as it
        was registered. A registration whose images were pre-processed differently since is not measured, as its
        transforms no longer fit them: it keeps its stored quality.

        Parameters
        ----------
        max_registration_pixels : int, optional
            Maximum pixels per registration input, for projects registered before the pixel cap of each image was
            stored with the registration.

        Returns
        -------
        list of tuple
            One (source, target, quality) per measured registration; the quality is None when it could not be
            measured.

        Raises
        ------
        ValueError
            When the project has not been registered, or when the transforms, images or pre-processing of some
            registrations changed since they were registered (after storing the quality of the others).
        """
        from image2image_reg.wrapper import parse_registration_cache_extra

        config_path = self.project_dir / self.REGISTERED_CONFIG_NAME
        if not config_path.exists():
            raise ValueError(f"Project '{self.name}' has not been registered.")
        config = read_json_data(config_path)
        registered_edges = {
            (serialized["modalities"]["source"], serialized["modalities"]["target"]): serialized
            for serialized in config.get("registration_graph_edges") or []
        }
        registered_modalities = config.get("modalities") or {}
        cache_extras = config.get("registration_cache_extras") or {}

        def _settings(name: str) -> tuple[int | None, float | None]:
            # the pixel cap and pixel size the image was registered with
            if name in cache_extras:
                return parse_registration_cache_extra(cache_extras[name])
            return max_registration_pixels, None

        results, changed = [], []
        for edge in self.registration_nodes:
            source, target = edge["modalities"]["source"], edge["modalities"]["target"]
            if not edge["registered"] or not edge.get("transforms"):
                if registered_edges.get((source, target), {}).get("registered"):
                    # registered with other settings, so its transforms were not loaded
                    changed.append(f"{source} to {target}")
                continue
            if self._preprocessing_changed(edge, registered_modalities, registered_edges.get((source, target))):
                logger.warning(
                    f"The pre-processing of {source} or {target} changed since they were registered, so the quality"
                    " of their registration is not measured. Register them again to measure it."
                )
                changed.append(f"{source} to {target}")
                continue
            # the source is pre-processed without a manual alignment that started the registration, as in `register`
            source_preprocessing = edge["source_preprocessing"]
            deferred = self._deferred_alignment(source, source_preprocessing)
            source_pixels, source_pixel_size = _settings(source)
            source_wrapper = self._preprocess_image(
                deepcopy(self.modalities[source]),
                deferred or source_preprocessing,
                max_registration_pixels=source_pixels,
                registration_pixel_size=source_pixel_size,
            )
            target_pixels, target_pixel_size = _settings(target)
            target_wrapper = self._preprocess_image(
                deepcopy(self.modalities[target]),
                edge["target_preprocessing"],
                max_registration_pixels=target_pixels,
                registration_pixel_size=target_pixel_size,
            )
            thumbnails = quality_thumbnail(source_wrapper.image), quality_thumbnail(target_wrapper.image)
            del source_wrapper, target_wrapper
            edge["quality"] = _measure_quality(*thumbnails, edge["transforms"]["registration"], len(edge["params"]))
            if edge["quality"] is not None:
                log = logger.info if edge["quality"]["status"] == "pass" else logger.warning
                log(f"Quality of the registration of {source} to {target}: {format_quality(edge['quality'])}")
            results.append((source, target, edge["quality"]))

        # only the quality is updated, so the rest of the configuration stays exactly as it was registered
        for source, target, quality in results:
            if (source, target) in registered_edges:
                registered_edges[source, target]["quality"] = quality
        write_json_data(config_path, config)
        if changed:
            raise ValueError(
                f"Could not measure the quality of the registration of {', '.join(changed)}: its transforms, images or"
                " their pre-processing changed since it was registered. Register again to measure it."
            )
        return results

    def _preprocessing_changed(
        self, edge: RegistrationNode, registered_modalities: dict[str, dict], registered_edge: dict | None
    ) -> bool:
        """Return whether the images of a registration are pre-processed differently than when it was registered.

        Compares the file name, pixel size and pre-processing of both modalities, and the pre-processing overrides of
        the registration, with those stored in the registered configuration. Settings that were not stored are not
        compared. The folder of an image can change, as projects are moved.
        """

        def _as_json(preprocessing: Preprocessing | dict | None) -> ty.Any:
            # the same values as they would be stored in the configuration by this version
            if not preprocessing:
                return None
            if isinstance(preprocessing, dict):
                preprocessing = Preprocessing(**preprocessing)
            return json.loads(json.dumps(preprocessing.to_dict(), default=json_default))

        for name in (edge["modalities"]["source"], edge["modalities"]["target"]):
            registered = registered_modalities.get(name)
            if registered is None:
                continue
            modality = self.modalities.get(name)
            if modality is None:
                return True
            if modality.pixel_size != registered.get("pixel_size", modality.pixel_size):
                return True
            if _as_json(modality.preprocessing) != _as_json(registered.get("preprocessing")):
                return True
            path = registered.get("path")
            if path and isinstance(modality.path, (str, Path)) and Path(modality.path).name != clean_path(path).name:
                return True
        if registered_edge is None:
            return False
        for key in ("source_preprocessing", "target_preprocessing"):
            if key in registered_edge and _as_json(edge[key]) != _as_json(registered_edge[key]):
                return True
        return False

    def _find_changed_sources(self, registered_config: ElastixRegConfig) -> set[str]:
        """Return the sources whose registration was set up differently than when it was registered.

        Compares the target, transforms, landmarks and pre-processing of each registration, see
        `_preprocessing_changed`.
        """
        previous_landmarks = {
            path["source"]: {"weight": 0.0, **landmarks}
            for path in (registered_config.get("registration_paths") or {}).values()
            if (landmarks := path.get("landmarks"))
        }
        registered_modalities = registered_config.get("modalities") or {}
        registered_edges = {
            edge["modalities"]["source"]: edge for edge in registered_config.get("registration_graph_edges") or []
        }
        changed = set()
        for node in self.registration_nodes:
            source = node["modalities"]["source"]
            registered_edge = registered_edges.get(source)
            if registered_edge is None:
                continue
            reasons = []
            if registered_edge["modalities"]["target"] != node["modalities"]["target"]:
                reasons.append("target")
            if registered_edge.get("params", node["params"]) != node["params"]:
                reasons.append("transforms")
            if previous_landmarks.get(source) != _landmark_config(node):
                reasons.append("landmarks")
            if self._preprocessing_changed(node, registered_modalities, registered_edge):
                reasons.append("images or their pre-processing")
            if reasons:
                logger.warning(
                    f"The {' and '.join(reasons)} of the registration of '{source}' changed since it was registered, so"
                    " it has to be registered again."
                )
                changed.add(source)
        return changed

    def find_outdated_registrations(self) -> set[str]:
        """Return the sources whose stored registration no longer fits the project, so has to be run again.

        This is the case when the images or settings of any registration on their path changed since it was run.
        """
        path = self.project_dir / self.REGISTERED_CONFIG_NAME
        if not path.exists():
            return set()
        return self._paths_using_sources(self._find_changed_sources(read_json_data(path)))

    @property
    def is_registered(self) -> bool:
        """Check if the project has registration paths and all of them have been registered."""
        return bool(self.registration_nodes) and not self.registration_pending

    @property
    def registration_pending(self) -> bool:
        """Check if any registration path still has to be registered (False when there are no paths)."""
        return not all(reg_edge.get("registered") for reg_edge in self.registration_nodes)

    def check_registration(self) -> None:
        """Check if all registration paths have been registered."""
        for reg_edge in self.registration_nodes:
            if not reg_edge["registered"]:
                logger.warning(
                    f"Registration from '{reg_edge['modalities']['source']}' to "
                    f"'{reg_edge['modalities']['target']}' has not been performed yet.",
                )

    @classmethod
    def _update_config_on_load(cls, config: dict, path: Path) -> dict:
        """Fill in missing or legacy keys of a configuration read by `from_path`."""
        config = super()._update_config_on_load(config, path)
        if "pairwise" not in config:
            config["pairwise"] = False
        if "attachment_geojsons" in config:
            config["attachment_shapes"] = config.pop("attachment_geojsons")
        return config

    def _load_project(
        self, has_config: bool, on_error: OnError = "raise", quick: bool = False, **kwargs: ty.Any
    ) -> None:
        """Restore project state from the i2reg config or, if absent, from a WsiReg YAML file."""
        if has_config:
            self.load_from_i2reg(on_error=on_error, quick=quick)
        elif list(self.project_dir.glob("*.yaml")):
            self.load_from_wsireg()

    def load_preprocessed_cache(self) -> None:
        """Load cache of sizes and shapes."""
        from image2image_reg.wrapper import ImageWrapper

        for modality_name in self.get_image_modalities(with_attachment=False):
            modality = self.modalities[modality_name]
            if modality.name not in self.preprocessed_cache["image_spacing"]:
                wrapper = ImageWrapper(modality, quick=True, quiet=True)
                self.preprocessed_cache["image_spacing"][modality.name] = wrapper.reader.scale
                self.preprocessed_cache["image_sizes"][modality.name] = wrapper.reader.image_shape[::-1]

    def print_summary(self, func: ty.Callable = logger.info) -> None:
        """Print summary about the project."""
        elbow, pipe, tee, blank = "└──", "│  ", "├──", "   "

        self._print_summary_header(func)
        func(f"Pairwise registration: {self.pairwise}")
        self._print_summary_modalities(func)

        # func information about registration paths
        func(f"Number of registration paths: {len(self.registration_paths)}")
        n = len(self.registration_paths) - 1
        for i, (source, targets) in enumerate(self.registration_paths.items()):
            if len(targets) == 1:
                func(f" {elbow if i == n else tee}{source} to {targets[0]}")
            else:
                func(f" {elbow if i == n else tee}{source} to {targets[1]} via {targets[0]}")

        # func information about registration nodes
        func(f"Number of registrations: {self.n_registrations}")
        n = len(self.registration_nodes) - 1
        for i, edge in enumerate(self.registration_nodes):
            insert = pipe if i != n else blank
            modalities = edge["modalities"]
            func(f" {tee if i != n else elbow}{modalities['source']} to {modalities['target']}")
            func(f" {insert}{tee}Transformations: {edge['params']}")
            func(f" {insert}{tee}Registered: {edge['registered']}")
            if edge.get("quality"):
                func(f" {insert}{tee}Quality: {format_quality(edge['quality'])}")
            func(f" {insert}{tee}Source preprocessing: {edge['source_preprocessing']}")
            if edge.get("landmarks"):
                func(f" {insert}{tee}Landmarks: {len(edge['landmarks'][0])} (weight {edge['landmark_weight']})")
            func(f" {insert}{elbow}Target preprocessing: {edge['target_preprocessing']}")

        self._print_summary_attachments_and_merge(func)

    def _is_reference(self, modality: Modality) -> bool:
        """Check whether modality is reference, which doesn't have to be registered."""
        return (
            all(targets[-1] == modality.name for targets in self.registration_paths.values())
            if self.registration_paths
            else False
        )

    def _is_being_registered(self, modality: Modality, check_target: bool = False) -> bool:
        """Check whether the modality will be registered or is simply an attachment."""
        if modality.name in self.attachment_images:
            return False
        if check_target:
            for edge in self.registration_nodes:
                if modality.name == edge["modalities"]["target"]:
                    return True
        return not modality.name not in self.registration_paths

    def validate_paths(self, log: bool = True) -> tuple[bool, list[str]]:
        """Validate paths."""
        errors = []
        for name in self.get_image_modalities(with_attachment=False):
            modality = self.get_modality(name=name)
            if (
                modality is not None
                and not self._is_being_registered(modality, check_target=True)
                and not self._is_reference(modality)
            ):
                errors.append(f"❌ Modality '{name}' has been defined but isn't being registered.")
        errors.extend(self._check_registration_paths_exist())
        errors.extend(self._check_through_modalities())
        errors.extend(self._check_chain_spatial_frames())

        # log errors
        if log and errors:
            for error in errors:
                logger.error(error)
        elif log and not errors:
            logger.success("✅ Project paths are valid.")
        return len(errors) == 0, errors

    def _check_registration_paths_exist(self) -> list[str]:
        """Return errors for registration paths that reference unknown modalities or register onto themselves."""
        errors = []
        for source, targets in self.registration_paths.items():
            if source not in self.modalities:
                errors.append(f"❌ Source modality '{source}' does not exist.")
            for target in targets:
                if target not in self.modalities:
                    errors.append(f"❌ Target modality '{target}' does not exist.")
                if source == target:
                    errors.append("❌ Source and target modalities cannot be the same.")
        return errors

    def _check_through_modalities(self) -> list[str]:
        """Return errors for 'through' modalities that are not registered themselves or don't lead to the target."""
        errors = []
        for source, targets in self.registration_paths.items():
            if len(targets) == 2:
                modality = self.get_modality(name=targets[0])
                if modality is not None and not self._is_being_registered(modality, check_target=False):
                    errors.append(f"❌ Through modality '{targets[0]}' has been defined but isn't being registered.")
                    continue
                # the through modality must itself be registered (directly or via others) to the final target
                chain = self.transform_path_map.get(source) or []
                if not self.pairwise and chain and chain[-1]["target"] != targets[-1]:
                    errors.append(
                        f"❌ The registration path of '{source}' does not reach '{targets[-1]}' because through"
                        f" modality '{targets[0]}' isn't registered to '{targets[-1]}'.",
                    )
        return errors

    def _check_chain_spatial_frames(self) -> list[str]:
        """Return errors for intermediate modalities whose spatial pre-processing differs between two hops.

        Only the initial transform of the first modality in a chain is applied, so an intermediate modality must be
        cropped, flipped, rotated and translated the same way as the target of one hop and the source of the next.
        """
        errors: list[str] = []
        nodes = {(n["modalities"]["source"], n["modalities"]["target"]): n for n in self.registration_nodes}
        for edges in self.transform_path_map.values():
            for incoming, outgoing in itertools.pairwise(edges):
                name = incoming["target"]
                modality = self.modalities.get(name)
                incoming_node = nodes.get((incoming["source"], incoming["target"]))
                outgoing_node = nodes.get((outgoing["source"], outgoing["target"]))
                if modality is None or incoming_node is None or outgoing_node is None:
                    continue
                as_target = incoming_node["target_preprocessing"] or modality.preprocessing
                as_source = outgoing_node["source_preprocessing"] or modality.preprocessing
                if _spatial_frame(as_target) != _spatial_frame(as_source):
                    error = (
                        f"❌ Modality '{name}' is cropped, flipped, rotated or translated differently as the target of"
                        f" '{incoming['source']}' than as the source of the '{name}' to '{outgoing['target']}'"
                        f" registration, so the chained transform would be wrong."
                    )
                    if error not in errors:
                        errors.append(error)
        return errors

    def validate(self, allow_not_registered: bool = True, require_paths: bool = False) -> tuple[bool, list[str]]:
        """Perform several checks on the project."""
        # check whether the paths are still where they were set up
        errors = self._validate_modality_paths()

        # check whether all modalities exist
        for edge in self.registration_nodes:
            modalities = edge["modalities"]
            if modalities["source"] not in self.modalities:
                errors.append(f"❌ Source modality '{modalities['source']}' does not exist.")
                logger.error(errors[-1])
            elif modalities["target"] not in self.modalities:
                errors.append(f"❌ Target modality '{modalities['target']}' does not exist.")
                logger.error(errors[-1])
            elif modalities["source"] == modalities["target"]:
                errors.append("❌ Source and target modalities cannot be the same.")
                logger.error(errors[-1])
            else:
                logger.success(f"✅ Modality pair {modalities['source']} - {modalities['target']} exist.")
        if require_paths and not self.registration_nodes:
            errors.append("❌ No registration paths have been added.")
            logger.error(errors[-1])

        # check whether all registration paths exist and chain consistently
        for error in (
            self._check_registration_paths_exist()
            + self._check_through_modalities()
            + self._check_chain_spatial_frames()
        ):
            errors.append(error)
            logger.error(error)

        # check whether all modalities have been registered
        if not allow_not_registered:
            for edge in self.registration_nodes:
                if not edge["registered"]:
                    errors.append(
                        f"❌ Modality pair {edge['modalities']['source']} - {edge['modalities']['target']} "
                        f"has not been registered.",
                    )
                    logger.error(errors[-1])
                else:
                    logger.success(
                        f"✅ Modality pair {edge['modalities']['source']} - {edge['modalities']['target']} "
                        f"has been registered.",
                    )
        return self._finalize_validation(errors)

    def load_from_i2reg(self, on_error: OnError = "raise", quick: bool = False) -> None:
        """Load data from image2image-reg project file."""
        config: ElastixRegConfig = self._update_config_on_load(
            read_json_data(self.project_dir / self.CONFIG_NAME), self.project_dir
        )
        name = config.get("name")
        if name != self.project_dir.stem:
            name = self.project_dir.stem
            logger.trace(f"Name in config does not match directory name. Using '{name}' instead.")
        # restore parameters
        self.name = name
        self.cache_images = config.get("cache_images", self.cache_images)
        self.pairwise = config["pairwise"]
        self.merge_images = config.get("merge", self.merge_images)

        # add modality information
        with MeasureTimer() as timer:
            self._load_modalities_from_config(config, on_error=on_error)
            # load attachment images
            self._load_attachment_from_config(config)
            # load merge
            self._load_merge_from_config(config)

            # add registration paths
            for _key, edge in config["registration_paths"].items():
                landmarks = edge.get("landmarks")
                self.add_registration_path(
                    source=edge["source"],
                    target=edge["target"],
                    through=edge["through"],
                    transform=edge["reg_params"],
                    preprocessing={
                        "source": edge.get("source_preprocessing"),
                        "target": edge.get("target_preprocessing"),
                    },
                    landmarks=(landmarks["target"], landmarks["source"]) if landmarks else None,
                    landmark_weight=landmarks.get("weight", 0.0) if landmarks else 0.0,
                )
            logger.trace(f"Loaded registration paths in {timer(since_last=True)}")

            # check whether the registered version of the config exists
            if not quick and (self.project_dir / self.REGISTERED_CONFIG_NAME).exists():
                registered_config: ElastixRegConfig = read_json_data(self.project_dir / self.REGISTERED_CONFIG_NAME)
                logger.trace(f"Loading registered configuration from {self.REGISTERED_CONFIG_NAME}.")
                stale_paths = self._paths_using_sources(self._find_changed_sources(registered_config))
                # load transformation data from file
                transformations = {}
                for registered_edge in registered_config["registration_graph_edges"] or []:
                    source = registered_edge["modalities"]["source"]
                    if source not in self.registration_paths:
                        logger.warning(f"Could not find registration path for '{source}'.")
                        continue
                    if source in stale_paths or not registered_edge.get("registered", True):
                        continue
                    if registered_edge.get("target_pixel_cap_factor") is None:
                        # saved before it was stored for each registration
                        factors = registered_config.get("registration_pixel_cap_factors") or {}
                        registered_edge["target_pixel_cap_factor"] = factors.get(
                            registered_edge["modalities"]["target"]
                        )
                    target = self.registration_paths[source][-1]
                    transforms_seq = self._load_registered_transform(
                        registered_edge,
                        target,
                        on_error=on_error,
                    )
                    if transforms_seq:
                        transformations[source] = transforms_seq
                if transformations:
                    self.transformations = transformations
                else:
                    self.transformations = self._collate_transformations()
                self.preprocessed_cache["registration_pixel_cap_factors"] = (
                    registered_config.get(
                        "registration_pixel_cap_factors",
                        {},
                    )
                    or {}
                )
                self.preprocessed_cache["registration_cache_extras"] = (
                    registered_config.get("registration_cache_extras") or {}
                )
                self.preprocessed_cache["image_spacing"].update(
                    registered_config.get("registration_image_spacing") or {},
                )
                self.preprocessed_cache["image_sizes"].update(registered_config.get("registration_image_sizes") or {})
                logger.trace(f"Loaded registered transformations in {timer(since_last=True)}")

    def _load_registered_transform(
        self,
        edge: SerializedRegisteredRegistrationNode,
        target: str,
        on_error: OnError = "raise",
    ) -> dict[str, TransformSequence | None] | None:
        """Load registered transform and make sure all attributes are correctly set-up."""
        from image2image_reg.wrapper import ImageWrapper

        index, edge_ = self._find_edge_by_edge(edge)
        if not edge_:
            logger.warning("Could not find appropriate registration node.")
            return None

        with MeasureTimer() as timer:
            source = edge["modalities"]["source"]
            transform_tag = f"{source}_to_{target}_transformations.json"
            if transform_tag and not (self.transformations_dir / transform_tag).exists():
                logger.warning(f"Could not find cached registration data. ('{transform_tag}' file does not exist)")
                transform_tag = f"{self.name}-{source}_to_{target}_transformations.json"
                if transform_tag and not (self.transformations_dir / transform_tag).exists():
                    logger.warning(f"Could not find cached registration data. ('{transform_tag}' file does not exist)")
                    return None

            target_modality = self.modalities[target]
            target_wrapper = ImageWrapper(
                target_modality,
                edge["target_preprocessing"],
                quick=True,
                quiet=True,
                on_error=on_error,
            )
            self.original_size_transforms[target_wrapper.name] = target_wrapper.original_size_transform

            # the transforms the source was resampled with are read from the registration itself: the cache only
            # tells how the image would be pre-processed now
            data = read_json_data(self.transformations_dir / transform_tag)
            initial_transforms_seq = _to_transform_sequence([v for k, v in data.items() if "initial" in k])
            # one registration per hop of the path, keyed as in the file so that it is saved back unchanged
            hops = {
                key: TransformSequence.from_list(value, [0] * len(value))
                for key, value in ((k, v if isinstance(v, list) else [v]) for k, v in data.items())
                if "initial" not in key
            }

            transforms_partial_seq, transforms_full_seq = TransformSequence.read_partial_and_full(
                self.transformations_dir / transform_tag,
            )

            # setup parameters
            edge_["transforms"] = {"registration": transforms_partial_seq, "initial": initial_transforms_seq}
            edge_["registered"] = True
            edge_["quality"] = edge.get("quality")
            edge_["target_pixel_cap_factor"] = edge.get("target_pixel_cap_factor")
            edge_["transform_tag"] = f"{source}_to_{target}_transformations.json"
            self.registration_nodes[index] = edge_
        logger.trace(f"Restored previous transformation data for {source} - {target} in {timer()}")
        return {
            f"initial-{source}": initial_transforms_seq,
            **hops,
            "full-transform-seq": transforms_full_seq,
        }

    def _find_edge_by_edge(
        self,
        edge: SerializedRegisteredRegistrationNode,
    ) -> tuple[int | None, RegistrationNode | None]:
        """Find edge by another edge, potentially from cache."""
        for index, edge_ in enumerate(self.registration_nodes):
            if edge_["modalities"]["source"] == edge["modalities"]["source"]:
                if edge_["modalities"]["target"] == edge["modalities"]["target"]:
                    return index, edge_
        return None, None

    def load_from_wsireg(self) -> None:
        """Load data from WsiReg YAML project file."""

    def rename_modality(self, old_name: str, new_name: str) -> None:
        """Rename modality."""
        super().rename_modality(old_name, new_name)

        # rename registration paths
        for edge in self.registration_nodes:
            if edge["modalities"]["source"] == old_name:
                edge["modalities"]["source"] = new_name
            if edge["modalities"]["target"] == old_name:
                edge["modalities"]["target"] = new_name
        registration_paths = deepcopy(self.registration_paths)
        for source, targets in self.registration_paths.items():
            if source == old_name:
                registration_paths[new_name] = registration_paths.pop(old_name)
            if old_name in targets:
                targets[targets.index(old_name)] = new_name
                registration_paths[source] = targets
        self.registration_paths = registration_paths
        self._create_transformation_paths(self.registration_paths)

        # re-key per-modality caches
        for data in (self.transformations, self.original_size_transforms, *self.preprocessed_cache.values()):
            if old_name in data:
                data[new_name] = data.pop(old_name)
        # rename the modality inside transformation keys, keeping their order (it defines the composition order)
        mapping = {old_name: new_name}
        for source, transforms in self.transformations.items():
            self.transformations[source] = {_rename_transform_key(k, mapping): v for k, v in transforms.items()}
        for edge in self.registration_nodes:
            if edge.get("transform_tag"):
                edge["transform_tag"] = (
                    f"{edge['modalities']['source']}_to_{edge['modalities']['target']}_transformations.json"
                )
        # cache, transformation files and the registered config are renamed on the next `save()`
        self._pending_renames.append((old_name, new_name))

    def save(self, registered: bool = False, auto: bool = False, **kwargs: ty.Any) -> Path:
        """Save configuration to file and rename files of renamed modalities on disk."""
        path = super().save(registered=registered, auto=auto, **kwargs)
        if not auto:
            self._rename_files_on_disk(update_registered_config=not registered)
        return path

    def _rename_files_on_disk(self, update_registered_config: bool) -> None:
        """Apply pending modality renames to the cache, transformation files and the registered config."""
        mapping = _compose_renames(self._pending_renames)
        self._pending_renames = []
        if not mapping or not self.project_dir.exists():
            return
        current_to_original = {current: original for original, current in mapping.items()}
        moves: list[tuple[Path, Path]] = []
        # cache files: `<name>_hash=...` and `<name>[-regpx=<n>][-regum=<um>]_hash=...`
        for path in self.cache_dir.iterdir():
            for original, current in mapping.items():
                match = re.match(rf"{re.escape(original)}((?:-regpx=\d+)?(?:-regum=[\d.e+-]+)?_hash=.+)$", path.name)
                if match:
                    moves.append((path, path.with_name(current + match.group(1))))
                    break
        # transformation files: `[<project>-]<source>_to_<target>_transformations.json`
        transformation_files = []
        attached = [name for name, attach_to in self.attachment_images.items() if attach_to in self.registration_paths]
        sources = [*self.registration_paths, *attached]
        for source in sources:
            target = self.registration_paths[self.attachment_images.get(source, source)][-1]
            old_source, old_target = current_to_original.get(source, source), current_to_original.get(target, target)
            for prefix in ("", f"{self.name}-"):
                old = self.transformations_dir / f"{prefix}{old_source}_to_{old_target}_transformations.json"
                new = self.transformations_dir / f"{prefix}{source}_to_{target}_transformations.json"
                if old != new and old.exists():
                    moves.append((old, new))
                transformation_files.append(new)
        _move_files(moves)
        for path in transformation_files:
            if path.exists():
                data = read_json_data(path)
                renamed = {_rename_transform_key(k, mapping): v for k, v in data.items()}
                if list(renamed) != list(data):
                    write_json_data(path, renamed)

        path = self.project_dir / self.REGISTERED_CONFIG_NAME
        if update_registered_config and path.exists():
            registered_config = read_json_data(path)
            config = self._get_config(registered=False)
            # Keep the registration settings used by the saved transforms, even if the setup has since changed.
            registered_paths = registered_config.get("registration_paths") or {}
            for reg_path in registered_paths.values():
                for key in ("source", "target", "through"):
                    if reg_path.get(key) in mapping:
                        reg_path[key] = mapping[reg_path[key]]
            config["registration_paths"] = registered_paths
            for edge in registered_config.get("registration_graph_edges") or []:
                for key in ("source", "target"):
                    edge["modalities"][key] = mapping.get(edge["modalities"][key], edge["modalities"][key])
                if edge.get("transform_tag"):
                    edge["transform_tag"] = (
                        f"{edge['modalities']['source']}_to_{edge['modalities']['target']}_transformations.json"
                    )
            config["registration_graph_edges"] = registered_config.get("registration_graph_edges")
            for key in (
                "original_size_transforms",
                "registration_image_spacing",
                "registration_image_sizes",
                "registration_pixel_cap_factors",
                "registration_cache_extras",
            ):
                values = registered_config.get(key)
                config[key] = {mapping.get(k, k): v for k, v in values.items()} if values else values
            self.write_config(path, config)

    @property
    def n_registrations(self) -> int:
        """Number of registrations to be performed."""
        return len(self.registration_nodes)

    def has_registration_path(self, source: str, target: str, through: str | None = None) -> bool:
        """Check whether registration path exists."""
        modalities = {"source": source, "target": through or target}
        return any(node["modalities"] == modalities for node in self.registration_nodes)

    def add_registration_path(
        self,
        source: str,
        target: str,
        transform: str | Path | ty.Iterable[str | Path],
        through: str | None = None,
        preprocessing: dict | None = None,
        landmarks: tuple[ArrayLike, ArrayLike] | None = None,
        landmark_weight: float = 0.0,
    ) -> None:
        """Add a registration path between modalities.

        You can define registration from source to target or from source through 'through' to target. Each
        transform is either a `Registration` preset name or a path to an existing elastix parameter file.

        Parameters
        ----------
        source : str
            Modality that is registered.
        target : str
            Modality that is registered to.
        transform : str, Path or iterable of those
            Registration presets or elastix parameter files, in the order they are run.
        through : str, optional
            Modality the source is registered to first, which must have its own path to the target.
        preprocessing : dict, optional
            Pre-processing overrides of this registration, with "source" and "target" keys.
        landmarks : tuple of array-like, optional
            The same landmarks marked in both images: XY pixel positions, shape (n, 2), in the image the source is
            registered to (`through` if given, otherwise `target`) and in the source image, e.g. as returned by
            `load_landmarks`. The registration starts from the transform fitted to them instead of from a manual
            translation or affine matrix of the source. The fit is rigid, similarity or affine: the most flexible
            of those that the `transform` steps can still refine, as the positions are never exact. A rigid or
            similarity fit cannot mirror, so flip a mirrored source in its pre-processing.
        landmark_weight : float
            Above zero, the landmarks also constrain every registration model: it is their pull as a fraction of
            the pull of the image similarity. With the default of zero they only set the start.
        """
        if source not in self.modalities:
            raise ValueError(f"Source modality '{source}' does not exist.")
        if target not in self.modalities:
            raise ValueError(f"Target modality '{target}' does not exist.")
        if through is not None:
            if through not in self.modalities:
                raise ValueError(f"Through modality '{through}' does not exist.")
            if through == target:
                raise ValueError("Through modality cannot be the same as target.")
            if through == source:
                raise ValueError("Through modality cannot be the same as source.")
        if preprocessing is None:
            preprocessing = {"target": None, "source": None}
        elif isinstance(preprocessing, dict):
            if "target" not in preprocessing:
                raise ValueError("Preprocessing must contain target key.")
            if "source" not in preprocessing:
                raise ValueError("Preprocessing must contain source key.")
        if landmark_weight < 0:
            raise ValueError("Landmark weight cannot be negative.")
        # make sure  that registration methods are valid
        if isinstance(transform, (str, Path)):
            transform = [transform]
        validated = []
        for transform_ in transform:
            # store enum members by name; a member is a dict and would be saved as the full parameter map
            if isinstance(transform_, Registration):
                transform_ = transform_.name
            try:
                Registration.from_name(transform_)
            except (ValueError, TypeError):
                # custom elastix parameter files are stored as absolute paths so that the project config reloads
                if not (isinstance(transform_, (str, Path)) and Path(transform_).is_file()):
                    raise ValueError(
                        f"Unrecognized registration method ({transform_}), please specify one of"
                        f" {[i.name for i in Registration]} or a path to an elastix parameter file.",
                    ) from None
                transform_ = str(Path(transform_).absolute())
            validated.append(transform_)
        validated_landmarks = _validate_landmarks(landmarks, validated) if landmarks is not None else None

        # check whether the (source, target) pair already exists
        if self.has_registration_path(source, target, through):
            logger.warning(f"Registration path from '{source}' to '{target}' through '{through}' already exists.")
        self._add_registration_node(
            source, target, through, validated, preprocessing, validated_landmarks, landmark_weight
        )

    def update_registration_path(
        self,
        source: str,
        target: str,
        transform: str | Path | ty.Iterable[str | Path],
        through: str | None = None,
        preprocessing: dict | None = None,
        landmarks: tuple[ArrayLike, ArrayLike] | None = None,
        landmark_weight: float = 0.0,
    ) -> None:
        """Update registration path, see `add_registration_path`. Landmarks that are not given again are removed."""
        if not self.has_registration_path(source, target, through):
            return
        self.add_registration_path(source, target, transform, through, preprocessing, landmarks, landmark_weight)

    def find_index_of_registration_path(self, source: str, target: str, through: str | None = None) -> int | None:
        """Remove a registration path."""
        index = None
        modalities = {"source": source, "target": through or target}
        for i, node in enumerate(self.registration_nodes):
            if node["modalities"] == modalities:
                index = i
                break
        if index is not None:
            return index
        return None

    def remove_registration_path(self, source: str, target: str, through: str | None = None) -> None:
        """Remove a registration path."""
        index = self.find_index_of_registration_path(source, target, through)
        if index is not None:
            if _landmark_config(self.registration_nodes[index]) is not None:
                self._discard_registrations(self._paths_using_sources({source}))
            self.registration_nodes.pop(index)
            logger.trace(f"Removed registration path from '{source}' to '{target}' through '{through}'.")
        if source in self.registration_paths:
            self.registration_paths.pop(source)
        self._create_transformation_paths(self.registration_paths)

    def reset_registration_paths(self) -> None:
        """Reset registration paths."""
        self.registration_nodes.clear()
        self.registration_paths.clear()
        self._create_transformation_paths(self.registration_paths)

    def _add_registration_node(
        self,
        source: str,
        target: str,
        through: str | None,
        transform: str | ty.Iterable[str],
        preprocessing: dict | None = None,
        landmarks: tuple[np.ndarray, np.ndarray] | None = None,
        landmark_weight: float = 0.0,
    ) -> None:
        """Add registration node."""
        # setup override pre-processing
        source_preprocessing, target_preprocessing = None, None
        if preprocessing:
            if preprocessing.get("source"):
                source_preprocessing = preprocessing["source"]
                if isinstance(source_preprocessing, dict):
                    source_preprocessing = Preprocessing(**source_preprocessing)  # type: ignore[arg-type]
            if preprocessing.get("target"):
                target_preprocessing = preprocessing["target"]
                if isinstance(target_preprocessing, dict):
                    target_preprocessing = Preprocessing(**target_preprocessing)  # type: ignore[arg-type]

        # validate transform
        if isinstance(transform, str):
            transform = [transform]

        node: RegistrationNode = {
            "modalities": {"source": source, "target": through or target},
            "params": list(transform),
            "registered": False,
            "transforms": None,
            "transform_tag": None,
            "source_preprocessing": source_preprocessing,
            "target_preprocessing": target_preprocessing,
            "landmarks": landmarks,
            "landmark_weight": landmark_weight,
            "quality": None,
        }
        previous = next((edge for edge in self.registration_nodes if edge["modalities"]["source"] == source), None)
        if previous is not None and _landmark_config(previous) != _landmark_config(node):
            self._discard_registrations(self._paths_using_sources({source}))
        self.registration_paths[source] = [target] if not through else [through, target]
        # A source has a single registration path.
        self.registration_nodes[:] = [edge for edge in self.registration_nodes if edge is not previous]
        self.registration_nodes.append(node)
        self._create_transformation_paths(self.registration_paths)
        logger.trace(f"Added registration path from '{source}' to '{target}' through '{through}'.")

    def _paths_using_sources(self, sources: set[str]) -> set[str]:
        """Return the sources of paths that use any of the given registration hops."""
        return {
            source for source, hops in self.transform_path_map.items() if any(hop["source"] in sources for hop in hops)
        }

    def _discard_registrations(self, sources: ty.Collection[str]) -> None:
        """Discard the registration results of the given sources, so that they are registered again."""
        for node in self.registration_nodes:
            name = node["modalities"]["source"]
            if name in sources:
                node.update(registered=False, transforms=None, transform_tag=None, quality=None)
                self.transformations.pop(name, None)

    def _create_transformation_paths(self, registration_paths: dict[str, list[str]]) -> None:
        """Create the path for each registration."""
        transform_path_map: dict[str, list[SourceTargetPair]] = {}
        for key, value in registration_paths.items():
            transform_path_modalities = self.find_registration_path(key, value[-1])
            if not transform_path_modalities:
                raise ValueError(f"Could not find registration path from {key} to {value[-1]}.")
            # the path ends at the final target, so its own outgoing registration is not part of this chain
            transform_path_modalities = transform_path_modalities[:-1]
            if self.pairwise:
                transform_path_modalities = transform_path_modalities[:1]
            transform_edges: list[SourceTargetPair] = []
            for modality in transform_path_modalities:
                for edge in self.registration_nodes:
                    edge_modality = edge["modalities"]["source"]
                    if modality == edge_modality:
                        transform_edges.append(edge["modalities"])
                    transform_path_map[key] = transform_edges
        self.transform_path_map = transform_path_map

    def find_registration_path(self, start: str, end: str, path: list[str] | None = None) -> list[str] | None:
        """Find the path from the 'start' modality to 'end' modality in the graph."""
        if path is None:
            path = []
        path = [*path, start]
        if start == end:
            return path
        if start not in self.registration_paths:
            return None
        for node in self.registration_paths[start]:
            if node not in path:
                extended_path = self.find_registration_path(node, end, path)
                if extended_path:
                    return extended_path
        return None

    def _deferred_alignment(self, name: str, preprocessing: Preprocessing | None = None) -> Preprocessing | None:
        """Return the pre-processing of a registered modality without its manual alignment, see `_without_alignment`.

        None keeps the alignment in the image. That is also the case for a modality that others are registered to, as
        their transforms end in its aligned frame.
        """
        if name not in self.registration_paths:
            return None
        if any(node["modalities"]["target"] == name for node in self.registration_nodes):
            return None
        return _without_alignment(preprocessing or self.modalities[name].preprocessing)

    def _preprocess_image(
        self,
        modality: Modality,
        preprocessing: Preprocessing | None = None,
        overwrite: bool = False,
        quick: bool = False,
        max_registration_pixels: int | None = DEFAULT_MAX_REGISTRATION_PIXELS,
        registration_pixel_size: float | None = None,
        keep_outdated: bool = True,
    ) -> ImageWrapper:
        """Pre-process images. `keep_outdated` is that of `ImageWrapper.check_cache`."""
        from image2image_reg.wrapper import ImageWrapper, registration_cache_extra

        wrapper = ImageWrapper(modality, preprocessing, quick=True)
        cache_extra = registration_cache_extra(max_registration_pixels, registration_pixel_size)
        cached = not overwrite and wrapper.check_cache(
            self.cache_dir, self.cache_images, extra=cache_extra, keep_outdated=keep_outdated
        )
        if not cached:
            logger.trace(f"'{modality.name}' is not cached - pre-processing...")
            wrapper.preprocess(
                max_registration_pixels=max_registration_pixels, registration_pixel_size=registration_pixel_size
            )
            wrapper.save_cache(self.cache_dir, self.cache_images, extra=cache_extra)
        else:
            if not quick:
                logger.trace(f"Loading cached '{modality.name}' image.")
                wrapper.load_cache(self.cache_dir, self.cache_images, extra=cache_extra)
        if not quick:
            if wrapper.image is None:
                raise ValueError(f"'{modality.name}' image has not been pre-processed.")
            # update caches
            spacing = wrapper.image.GetSpacing()  # type:ignore[no-untyped-call]
            self.preprocessed_cache["image_spacing"][modality.name] = spacing
            size = wrapper.image.GetSize()  # type:ignore[no-untyped-call]
            self.preprocessed_cache["image_sizes"][modality.name] = size
            self.preprocessed_cache["registration_pixel_cap_factors"][modality.name] = (
                wrapper.registration_pixel_cap_factor
            )
            self.preprocessed_cache["registration_cache_extras"][modality.name] = cache_extra
        return wrapper

    def _coregister_images(
        self,
        source_wrapper: ImageWrapper,
        target_wrapper: ImageWrapper,
        parameters: list[str],
        output_dir: Path,
        histogram_match: bool = False,
        max_registration_pixels: int | None = DEFAULT_MAX_REGISTRATION_PIXELS,
        minimum_pyramid_size: int | None = None,
        initialize_with_mask: bool = False,
        initial_transform: list[dict] | None = None,
        landmarks: tuple[np.ndarray, np.ndarray] | None = None,
        landmark_weight: float = 0.0,
        auto_initialize: bool = False,
        auto_mask: bool = False,
        linear_pixel_size: float | None = None,
        nonlinear_pixel_size: float | None = None,
    ) -> tuple[TransformSequence, TransformSequence | None]:
        """Co-register images.

        `initial_transform` is the manual alignment of the source that was left out of its pre-processing.
        `landmarks` are physical positions in the pre-processed target and source image; without an initial
        transform their fit is the start of the registration.
        """
        from image2image_reg.elastix.registration_utils import (
            _prepare_reg_models,
            register_2d_images,
            sitk_pmap_to_dict,
        )

        # a manual overlay (translation or affine) is the start of the registration
        pre_aligned = _is_pre_aligned(
            source_wrapper.preprocessing or source_wrapper.modality.preprocessing,
            target_wrapper.preprocessing or target_wrapper.modality.preprocessing,
        )
        if landmarks is not None:
            logger.info(f"Starting registration of {source_wrapper.name} from its landmarks.")
        elif pre_aligned or initial_transform:
            logger.info(f"Starting registration of {source_wrapper.name} from its manual pre-alignment.")

        with MeasureTimer() as timer:
            logger.trace(f"Co-registering {source_wrapper.name} to {target_wrapper.name} using {parameters}.")
            # co-register images
            transform = register_2d_images(
                source_wrapper,
                target_wrapper,
                _prepare_reg_models(parameters),
                output_dir,
                histogram_match=histogram_match,
                max_registration_pixels=None,
                minimum_pyramid_size=minimum_pyramid_size,
                initialize_with_mask=initialize_with_mask,
                initial_transform=initial_transform,
                pre_aligned=pre_aligned,
                landmarks=landmarks,
                landmark_weight=landmark_weight,
                auto_initialize=auto_initialize,
                auto_mask=auto_mask,
                linear_pixel_size=linear_pixel_size,
                nonlinear_pixel_size=nonlinear_pixel_size,
            )
            # convert transformation to something readable
            transforms = [sitk_pmap_to_dict(tf) for tf in transform]
            if landmarks is not None:
                # the fit of the landmarks is the first transform
                n_start = len(initial_transform) if initial_transform else 1
                logger.info(
                    f"Landmarks of {target_wrapper.name} are on average"
                    f" {_landmark_error(transforms[:n_start], landmarks):.2f} from their pairs in"
                    f" {source_wrapper.name} at the start and {_landmark_error(transforms, landmarks):.2f} after"
                    f" registration (physical units)."
                )
            # check whether the source modality had any initial transforms
            initial_transforms_seq = _to_transform_sequence(source_wrapper.initial_transforms)
            # convert transformation data to transform sequence
            # all parameter maps of one elastix run share an index, so they are composed like elastix does
            transforms_seq = TransformSequence([Transform(t) for t in transforms], [0] * len(transforms))
            self.original_size_transforms[target_wrapper.name] = target_wrapper.original_size_transform
        logger.info(f"Co-registration of {source_wrapper.name} to {target_wrapper.name} took {timer()}.")
        return transforms_seq, initial_transforms_seq

    def _generate_figures(self, source: str, target: str, output_dir: Path) -> None:
        """Generate figures."""
        from image2image_reg.elastix.figures import (
            read_elastix_iteration_dir,
            read_elastix_transform_dir,
            write_iteration_plots,
        )

        with suppress(ValueError, IndexError, TypeError), MeasureTimer() as timer:
            key = f"{source}_to_{target}"
            transform_data = read_elastix_transform_dir(output_dir)
            self.preprocessed_cache["transformations"][key] = transform_data
        logger.info(f"Loaded registered transforms for {key} in {timer}.")

        with suppress(ValueError, IndexError, TypeError), MeasureTimer() as timer:
            iteration_data = read_elastix_iteration_dir(output_dir)
            write_iteration_plots(iteration_data, key, output_dir)
            self.preprocessed_cache["iterations"][key] = iteration_data
        logger.info(f"Generated figures for {key} in {timer}.")

    def _collate_transformations(
        self, strict: bool = False, sources: ty.Collection[str] | None = None
    ) -> dict[str, dict]:
        """Chain the registered edges of each registration path into one transform sequence per modality.

        A path with a missing hop is never returned as a shorter chain: it raises when `strict` is set, otherwise the
        modality is skipped with a warning. Only the paths of `sources` are returned when they are given.
        """
        transforms = {}
        edge_modality_pairs = [v["modalities"] for v in self.registration_nodes]
        for modality, edges in self.transform_path_map.items():
            if not edges or (sources is not None and modality not in sources):
                continue
            edge_transforms: list[TransformPair] = [
                self.registration_nodes[edge_modality_pairs.index(edge)]["transforms"] for edge in edges
            ]
            missing = [edge for edge, edge_transform in zip(edges, edge_transforms, strict=True) if not edge_transform]
            if missing:
                message = f"No registration data for {missing} in the registration path of '{modality}'."
                if strict:
                    raise ValueError(message)
                logger.warning(f"{message} Skipping '{modality}'.")
                continue

            initial = edge_transforms[0]["initial"]
            full_tform_seq = TransformSequence()
            if initial:
                full_tform_seq.append(initial)
            transforms[modality] = {f"initial-{edges[0]['source']}": initial}
            for index, (edge, edge_transform) in enumerate(zip(edges, edge_transforms, strict=True)):
                transforms[modality][f"{str(index).zfill(3)}-to-{edge['target']}"] = edge_transform["registration"]
                full_tform_seq.append(edge_transform["registration"])
            transforms[modality]["full-transform-seq"] = full_tform_seq
        return transforms

    def _remove_modality(self, modality: Modality) -> None:
        """Remove modality from project.

        This function should handle registration paths.
        """
        if self._is_being_registered(modality):
            logger.warning("Removed modality that is being used in registration paths.")
        name = modality.name

        # remove nodes
        to_remove_nodes = []
        for index, node in enumerate(self.registration_nodes):
            if name == node["modalities"]["source"] or name == node["modalities"]["target"]:
                to_remove_nodes.append(index)
        if to_remove_nodes:
            for index in reversed(to_remove_nodes):
                node = self.registration_nodes.pop(index)
                logger.warning(f"Removed registration node ({node}).")
        # remove paths
        to_remove_paths = []
        for source, targets in self.registration_paths.items():
            if source == name:
                to_remove_paths.append(source)
            if name in targets:
                to_remove_paths.append(source)
        for source in to_remove_paths:
            self.registration_paths.pop(source)
            logger.warning(f"Removed registration path from {source}.")
        self._create_transformation_paths(self.registration_paths)

    def _has_registrations(self) -> bool:
        """Return whether any pair of images is registered, so that its transforms depend on the cached images."""
        return any(edge["registered"] for edge in self.registration_nodes)

    def preprocess(
        self,
        n_parallel: int = 1,
        overwrite: bool = False,
        quick: bool = False,
        max_registration_pixels: int | None = DEFAULT_MAX_REGISTRATION_PIXELS,
        registration_pixel_size: float | None = None,
    ) -> None:
        """Pre-process all images."""
        # one at a time: on images of up to 24000x24000 pixels, starting worker processes took longer than they saved
        self.set_logger()
        keep_outdated = self._has_registrations()

        with MeasureTimer() as timer:
            for modality in tqdm(self.modalities.values(), desc="Pre-processing images"):
                if not self._is_being_registered(modality, check_target=True):
                    logger.trace(f"Skipping pre-processing for {modality.name} as it's not being registered.")
                    continue
                logger.trace(f"Pre-processing {modality.name}.")
                # TODO: allow extra pre-processing specification
                self._preprocess_image(
                    modality,
                    self._deferred_alignment(modality.name),
                    overwrite=overwrite,
                    quick=quick,
                    max_registration_pixels=max_registration_pixels,
                    registration_pixel_size=registration_pixel_size,
                    keep_outdated=keep_outdated,
                )
        logger.info(f"Pre-processing of all images took {timer(since_last=True)}.")

    def register(
        self,
        n_parallel: int = 1,
        preprocess_first: bool = True,
        histogram_match: bool = False,
        max_registration_pixels: int | None = DEFAULT_MAX_REGISTRATION_PIXELS,
        minimum_pyramid_size: int | None = None,
        initialize_with_mask: bool = False,
        auto_initialize: bool = False,
        auto_mask: bool = False,
        linear_pixel_size: float | None = None,
        nonlinear_pixel_size: float | None = None,
        registration_pixel_size: float | None = None,
        overwrite: bool = False,
        retry: bool = True,
    ) -> None:
        """Co-register images.

        Each registration is saved as soon as it is finished. One that fails does not stop the others, except those
        whose path goes through it: the project is registered as far as possible, and an error is raised at the end.
        Calling this again only runs the registrations that are missing.

        Parameters
        ----------
        n_parallel : int
            Number of parallel pre-processing workers.
        preprocess_first : bool
            Pre-process all images before registering, when the project caches them.
        histogram_match : bool
            Match image histograms before co-registering.
        max_registration_pixels : int, optional
            Maximum pixels per registration input. Values less than one disable this cap.
        minimum_pyramid_size : int, optional
            Drop coarse pyramid levels whose smallest side would be below this many pixels, see
            `register_2d_images`. By default `DEFAULT_MINIMUM_PYRAMID_SIZE`; 1 keeps (nearly) every level.
        initialize_with_mask : bool
            Keep elastix's automatic initialization when the target has a mask. Elastix then maps the centre of the
            target mask onto the centre of the moving image (or of its mask). Off by default, which starts the first
            registration from the identity whenever the target has a mask.
        auto_initialize : bool
            Search for the rotation, mirroring and shift that overlay each source image on its target and start the
            registration from it. Not used for a source with a manual alignment or landmarks.
        auto_mask : bool
            Restrict each registration to the tissue of its target image, when that has no mask.
        linear_pixel_size : float, optional
            Pixel size (in physical units, e.g. 2 um) at which rigid, similarity and affine models finish. Their
            pyramids are then built from the image size and pixel size, see `register_2d_images`.
        nonlinear_pixel_size : float, optional
            The same for non-linear models (e.g. 8 um).
        registration_pixel_size : float, optional
            Pixel size (in physical units, e.g. 1 um) of the registration inputs. Each image is read from the coarsest
            pyramid level whose pixel size does not exceed it, which bounds the memory of elastix. By default the
            native resolution is used. `max_registration_pixels` is applied on top of it.
        overwrite : bool
            Register every path again, also those that were registered before.
        retry : bool
            Register again with `auto_initialize` and `auto_mask` when elastix fails or the quality check finds the
            images misaligned (see `is_misaligned`), and keep the better of the two results. Not used for a source
            with a manual alignment or landmarks.

        Raises
        ------
        RuntimeError
            When some of the registrations failed, after the others were registered and saved.

        Notes
        -----
        An image that was translated (or given an affine matrix) during pre-processing is registered from that
        manual alignment: elastix's automatic initialization is turned off and the linear stages use a shorter
        pyramid, see `register_2d_images`. Where possible the alignment is given to elastix as the initial transform
        and is the first transform of the registration, so the image is not resampled for it. It stays part of the
        pre-processed image (and of its initial transforms) when the image is cropped, masked in the aligned frame or
        the target of another registration.

        A registration path with landmarks starts from the transform fitted to them instead, and is also constrained
        by them when its landmark weight is above zero, see `add_registration_path`.
        """
        self.set_logger()
        # check whether registration nodes have been specified
        if not self.registration_nodes:
            raise ValueError("No registration paths have been defined.")
        if overwrite:
            self._discard_registrations(self.registration_paths)
        if self.is_registered:
            logger.info("Project has already been registered. Use `overwrite` to register it again.")
            return
        errors = self._check_through_modalities() + self._check_chain_spatial_frames()
        if errors:
            raise ValueError("Cannot register the project:\n" + "\n".join(errors))

        self.save(registered=False)
        keep_outdated = self._has_registrations()
        # without a cache the images would only be pre-processed twice
        if preprocess_first and self.cache_images:
            try:
                self.preprocess(
                    n_parallel=n_parallel,
                    quick=True,
                    max_registration_pixels=max_registration_pixels,
                    registration_pixel_size=registration_pixel_size,
                )
            except Exception as exc:  # noqa: BLE001 - only the registrations of that image have to fail
                logger.error(f"Could not pre-process all images: {exc}")

        # compute transformation information, starting next to the final targets: a registration is then only saved
        # once the rest of its path exists
        failed: dict[str, Exception] = {}
        for edge in tqdm(
            sorted(reversed(self.registration_nodes), key=self._n_hops_to_target),
            desc="Registering nodes...",
        ):
            source, target = edge["modalities"]["source"], edge["modalities"]["target"]
            if edge["registered"]:
                logger.trace(f"Skipping registration for {source} to {target}.")
                continue
            blocked = [hop["source"] for hop in self.transform_path_map.get(source, []) if hop["source"] in failed]
            if blocked:
                logger.error(f"Skipping registration of {source} to {target} as that of {blocked[0]} failed.")
                failed[source] = failed[blocked[0]]
                continue
            try:
                self._register_edge(
                    edge,
                    histogram_match=histogram_match,
                    max_registration_pixels=max_registration_pixels,
                    minimum_pyramid_size=minimum_pyramid_size,
                    initialize_with_mask=initialize_with_mask,
                    auto_initialize=auto_initialize,
                    auto_mask=auto_mask,
                    linear_pixel_size=linear_pixel_size,
                    nonlinear_pixel_size=nonlinear_pixel_size,
                    registration_pixel_size=registration_pixel_size,
                    retry=retry,
                    keep_outdated=keep_outdated,
                )
            except Exception as exc:  # noqa: BLE001 - reported once the other registrations are finished
                logger.exception(f"Registration of {source} to {target} failed.")
                failed[source] = exc
                continue
            self._delete_previews(self._paths_using_sources({source}))
            # save every path that the registration completes, so that an interrupted run can be continued
            registered = {node["modalities"]["source"] for node in self.registration_nodes if node["registered"]}
            completed = {
                name
                for name in self._paths_using_sources({source})
                if all(hop["source"] in registered for hop in self.transform_path_map[name])
            }
            self.transformations.update(self._collate_transformations(strict=True, sources=completed))
            self._write_transformations()
            self.save(registered=True)

        if failed:
            if (self.project_dir / self.REGISTERED_CONFIG_NAME).exists():
                # a previous result must not be taken for that of a registration that failed now
                self.save(registered=True)
            error = next(iter(failed.values()))
            message = f"Registration of {', '.join(failed)} failed: {error}"
            raise RuntimeError(message) from error
        # collect transformations
        self.transformations = self._collate_transformations(strict=True)
        # save transformations
        self.save_transformations()
        self.save(registered=True)

    def _delete_previews(self, sources: ty.Iterable[str]) -> None:
        """Delete the overlays and zoomed-in crops of the given sources, which show their previous registration."""
        from image2image_reg.utils.utilities import _safe_delete

        for source in map(glob.escape, sources):
            for pattern in (f"overlap_{source}_to_*.png", f"zoom/zoom_{source}_to_*.png"):
                for path in self.overlap_dir.glob(pattern):
                    _safe_delete(path)

    def _n_hops_to_target(self, edge: RegistrationNode) -> int:
        """Return the number of registrations between the source of a registration and its final target."""
        return len(self.transform_path_map.get(edge["modalities"]["source"], []))

    def _register_edge(
        self,
        edge: RegistrationNode,
        max_registration_pixels: int | None,
        registration_pixel_size: float | None,
        auto_initialize: bool,
        auto_mask: bool,
        retry: bool,
        keep_outdated: bool,
        **kwargs: ty.Any,
    ) -> None:
        """Pre-process and register one pair of images and store the result in `edge`, see `register`."""
        # retrieve modalities
        source = edge["modalities"]["source"]
        source_preprocessing = edge["source_preprocessing"]
        target = edge["modalities"]["target"]

        # a manual alignment of the source starts the registration instead of being resampled into its image
        deferred = self._deferred_alignment(source, source_preprocessing)

        def _get_wrappers() -> tuple[ImageWrapper, ImageWrapper]:
            source_wrapper = self._preprocess_image(
                deepcopy(self.modalities[source]),
                deferred or source_preprocessing,
                max_registration_pixels=max_registration_pixels,
                registration_pixel_size=registration_pixel_size,
                keep_outdated=keep_outdated,
            )
            target_wrapper = self._preprocess_image(
                deepcopy(self.modalities[target]),
                edge["target_preprocessing"],
                max_registration_pixels=max_registration_pixels,
                registration_pixel_size=registration_pixel_size,
                keep_outdated=keep_outdated,
            )
            return source_wrapper, target_wrapper

        source_wrapper, target_wrapper = _get_wrappers()
        initial_transform = None
        landmarks = edge.get("landmarks")
        if landmarks is not None:
            # landmarks replace a manual alignment: their fit between the registered images is the start
            landmarks = (
                _landmarks_to_physical(landmarks[0], target_wrapper),
                _landmarks_to_physical(landmarks[1], source_wrapper),
            )
        elif deferred is not None:
            initial_transform = _alignment_transforms(
                source_preprocessing or self.modalities[source].preprocessing, deferred, source_wrapper.image
            )
        # the automatic start replaces neither landmarks nor a manual alignment
        can_retry = (
            retry
            and not (auto_initialize and auto_mask)
            and landmarks is None
            and not initial_transform
            and not _is_pre_aligned(
                source_wrapper.preprocessing or source_wrapper.modality.preprocessing,
                target_wrapper.preprocessing or target_wrapper.modality.preprocessing,
            )
        )

        # the images are released during the registration, so its quality is measured on thumbnails
        thumbnails = quality_thumbnail(source_wrapper.image), quality_thumbnail(target_wrapper.image)

        def _run(
            wrappers: tuple[ImageWrapper, ImageWrapper], directory: Path, auto_initialize: bool, auto_mask: bool
        ) -> tuple[TransformSequence, TransformSequence | None, RegistrationQuality | None]:
            directory.mkdir(exist_ok=True, parents=True)
            registration, initial = self._coregister_images(
                *wrappers,
                edge["params"],
                directory,
                max_registration_pixels=max_registration_pixels,
                initial_transform=initial_transform,
                landmarks=landmarks,
                landmark_weight=edge.get("landmark_weight", 0.0),
                auto_initialize=auto_initialize,
                auto_mask=auto_mask,
                **kwargs,
            )
            quality = _measure_quality(*thumbnails, registration, len(edge["params"]))
            if quality is not None:
                log = logger.info if quality["status"] == "pass" else logger.warning
                log(f"Quality of the registration of {source} to {target}: {format_quality(quality)}")
            return registration, initial, quality

        # create registration directory
        registration_dir = self.progress_dir / f"{source}-{target}_reg_output"
        # register images
        error, result = None, None
        try:
            result = _run((source_wrapper, target_wrapper), registration_dir, auto_initialize, auto_mask)
        except RuntimeError as exc:
            # raised by elastix, e.g. when the images do not overlap at the start
            if not can_retry:
                raise
            logger.warning(f"Registration of {source} to {target} failed: {exc}")
            error = exc
        if can_retry and (result is None or is_misaligned(result[2])):
            logger.info(f"Registering {source} to {target} again from an automatic start, within the tissue.")
            retry_dir = self.progress_dir / f"{source}-{target}_retry_reg_output"
            try:
                retried = _run(_get_wrappers(), retry_dir, auto_initialize=True, auto_mask=True)
            except Exception as exc:  # noqa: BLE001 - the first registration is kept
                logger.warning(f"Could not register {source} to {target} again: {exc}")
            else:
                if result is None or is_better_quality(retried[2], result[2]):
                    logger.info(f"Kept the second registration of {source} to {target}.")
                    result, registration_dir = retried, retry_dir
                else:
                    logger.info(f"Kept the first registration of {source} to {target}.")
        if result is None:
            raise error  # type: ignore[misc]
        registration, initial, quality = result

        edge["transforms"] = {"registration": registration, "initial": initial}
        edge["registered"] = True
        edge["transform_tag"] = f"{source}_to_{target}_transformations.json"
        edge["quality"] = quality
        edge["target_pixel_cap_factor"] = target_wrapper.registration_pixel_cap_factor

        # load plot data
        try:
            self._generate_figures(source, target, registration_dir)
        except Exception as exc:  # noqa: BLE001 - the registration itself succeeded
            logger.warning(f"Could not generate the figures of the registration of {source} to {target}: {exc}")

    def clear(
        self,
        cache: bool = False,
        image: bool = False,
        transformations: bool = False,
        final: bool = False,
        progress: bool = False,
        overlap: bool = False,
        clear_all: bool = False,
    ) -> None:
        """Clear existing data."""
        from image2image_reg.utils.utilities import _safe_delete

        if clear_all:
            cache = image = transformations = progress = final = overlap = True

        def _clear_dir(directory: Path) -> None:
            """Delete the contents of a directory and then the directory itself."""
            for file in directory.glob("*"):
                _safe_delete(file)
            _safe_delete(directory)

        # clear transformations, cache, images
        if cache:
            _clear_dir(self.cache_dir)
        if progress:
            _clear_dir(self.progress_dir)
        if overlap:
            _clear_dir(self.overlap_dir)
        if image:
            _clear_dir(self.image_dir)
        if transformations:
            _clear_dir(self.transformations_dir)
            # remove config files
            _safe_delete(self.project_dir / self.REGISTERED_CONFIG_NAME)
        if final:
            _clear_dir(self.final_transformations_dir)

    @staticmethod
    def _transforms_to_txt(transformations: dict[str, TransformSequence]) -> dict[str, list[str]]:
        tform_txt = {}
        for key, transform in transformations.items():
            if key == "full-transform-seq":
                continue
            if "initial" in key:
                if transform:
                    for idx, registered_transform in enumerate(transform.transforms):
                        tform_txt.update({f"{key}-{str(idx).zfill(2)}": registered_transform.elastix_transform})
            else:
                # tform_txt.update({key: [rt.elastix_transform for rt in transform.transforms]})
                tform_txt[key] = [rt.elastix_transform for rt in transform.transforms]
        return tform_txt

    def _find_merge_modalities(self) -> list[str]:
        merge_modalities = []
        for _k, v in self.merge_modalities.items():
            merge_modalities.extend(v)
        return merge_modalities

    def _find_not_registered_modalities(self) -> list[str]:
        registered_modalities = [edge["modalities"]["source"] for edge in self.registration_nodes]
        non_reg_modalities = list(set(self.modalities.keys()).difference(registered_modalities))
        # remove attachment modalities
        for attachment_modality in self.attachment_images:
            non_reg_modalities.pop(non_reg_modalities.index(attachment_modality))
        return non_reg_modalities

    def _check_if_all_registered(self) -> bool:
        """Return False (and warn) when some registration paths have not been registered yet."""
        if self.registration_pending:
            warn(
                "Registration has not been executed for the graph no transformations to save. Please run register()"
                " first.",
                stacklevel=2,
            )
            return False
        return True

    def save_transformations(self) -> list[Path] | None:
        """Save all transformations for a given modality as JSON."""
        if not self._check_if_all_registered():
            logger.warning("Cannot save transformation as not all modalities have been registered.")
            return None

        return self._write_transformations()

    def _write_transformations(self) -> list[Path]:
        """Write the transformations of the paths that have been registered, and of the images attached to them."""
        out = []
        for source_modality in self.registration_paths:
            if source_modality not in self.transformations:
                continue
            logger.trace(f"Saving transformations for {source_modality}...")
            target_modalities = self.registration_paths[source_modality]
            target_modality = target_modalities[-1]
            output_path = self.transformations_dir / f"{source_modality}_to_{target_modality}_transformations.json"
            tform_txt = self._transforms_to_txt(self.transformations[source_modality])
            write_json_data(output_path, tform_txt)
            out.append(output_path)
            logger.trace(
                f"Saved transformations to '{output_path}'. source={source_modality}; target={target_modalities}.",
            )

        not_registered_modalities = self._find_not_registered_modalities()
        for attached_modality, attached_to_modality in self.attachment_images.items():
            if attached_to_modality not in not_registered_modalities and attached_to_modality in self.transformations:
                target_modalities = self.registration_paths[attached_to_modality]
                target_modality = target_modalities[-1]
                output_path = (
                    self.transformations_dir / f"{attached_modality}_to_{target_modality}_transformations.json"
                )
                tform_txt = self._transforms_to_txt(self.transformations[attached_to_modality])
                write_json_data(output_path, tform_txt)
                logger.trace(
                    f"Saved transformations to '{output_path}'. source={attached_to_modality}; "
                    f"target={target_modalities}.",
                )
        return out

    def _registration_output_is_current(self, path: Path) -> bool:
        """Check that an output exists and is at least as recent as the saved registration."""
        try:
            output_mtime = path.stat().st_mtime_ns
        except FileNotFoundError:
            return False
        try:
            registration_mtime = (self.project_dir / self.REGISTERED_CONFIG_NAME).stat().st_mtime_ns
        except FileNotFoundError:
            return True
        return output_mtime >= registration_mtime

    def preview(
        self,
        pyramid: int = -1,
        overwrite: bool = False,
        zoom: bool = False,
        n_zoom: int = 4,
        zoom_size: int = 512,
        zoom_rois: ty.Sequence[tuple[float, float, float, float]] | None = None,
        **kwargs: ty.Any,
    ) -> None:
        """Preview registration.

        Parameters
        ----------
        pyramid : int
            Pyramid level of the low-resolution overview images.
        overwrite : bool
            Overwrite preview images even if they are current for the saved registration.
        zoom : bool
            Also export full-resolution zoomed-in crops of each registration path to `Overlap/zoom`.
        n_zoom : int
            Number of automatically selected zoom regions per registration path.
        zoom_size : int
            Width and height (px) of automatically selected zoom regions, at the target's native resolution.
        zoom_rois : sequence of (x, y, width, height), optional
            Zoom regions in um, relative to the top-left corner of the registered target image. When provided, these
            replace the automatically selected regions.
        **kwargs
            Ignored; accepted for compatibility with other workflows.
        """
        self.load_preprocessed_cache()
        self._generate_overlap_image(pyramid=pyramid, overwrite=overwrite)
        if zoom:
            self._generate_zoom_images(n_zoom=n_zoom, zoom_size=zoom_size, zoom_rois=zoom_rois, overwrite=overwrite)

    def _generate_overlap_image(self, pyramid: int = -1, overwrite: bool = False) -> None:
        """Generate overlap of images."""
        from koyo.visuals import save_gray, save_rgb

        from image2image_reg.utils.visuals import create_overlap_img

        if not self.is_registered:
            self.check_registration()
            logger.warning("Project has not been registered. Cannot generate overlap images.")
            return

        # let's iterate through all registration paths
        logger.trace(f"Generating overlap images at pyramid level of {pyramid}")
        all_path = self.overlap_dir / "overlap_all.png"
        # When refreshing an aggregate, include every path, even if some previews were already refreshed.
        if len(self.registration_paths) > 1 and all_path.exists():
            overwrite = overwrite or not self._registration_output_is_current(all_path)
        images_from_all = []
        name_to_gray = {}
        for source, _target_pair in self.registration_paths.items():
            images, greys, names = self._generate_overlap_image_for_modality(source, pyramid, overwrite=overwrite)
            images_from_all.extend(images)
            for name, grey in zip(names, greys, strict=False):
                name_to_gray[name] = grey

        # export gray-scale images
        for name, grey in name_to_gray.items():
            path = self.overlap_dir / f"grey_{name}.png"
            if not overwrite and self._registration_output_is_current(path):
                continue
            save_gray(path, grey, multiplier=1)
            logger.trace(f"Saved greyscale image to '{path}'.")

        # also export all images but don't bother if it's a single image
        if len(images_from_all) <= 2:
            return
        try:
            overlap, _ = create_overlap_img(images_from_all)
            save_rgb(all_path, overlap)
            logger.trace(f"Saved overlap image to '{all_path}'.")
        except Exception as e:
            logger.error(f"Could not save overlap image of all images. {e}")

    def _generate_overlap_image_for_modality(
        self,
        source: str,
        pyramid: int = -1,
        min_size: int = 1024,
        max_size: int = 2048,
        overwrite: bool = False,
    ) -> tuple[list, list, list]:
        from image2image_io.utils.utilities import clip_shape, get_pyramid_for_min_size, get_shape_of_image
        from koyo.visuals import save_rgb

        from image2image_reg.elastix.transform import transform_images_for_pyramid
        from image2image_reg.utils.visuals import create_overlap_img

        images, greys, names = [], [], []  # type: ignore[var-annotated]
        target_pair = self.registration_paths[source]
        target, through = (target_pair[-1], target_pair[0]) if len(target_pair) == 2 else (target_pair[0], None)
        path = self.overlap_dir / f"overlap_{source}_to_{target}.png"
        if not overwrite and self._registration_output_is_current(path):
            logger.warning(f"Overlap image at '{path}' is up to date. Skipping.")
            return images, greys, names

        pyramid_ = pyramid
        shape = None
        with MeasureTimer() as timer:
            # target modality
            target_modality = self.modalities[target]
            target_wrapper = self.get_wrapper(name=target_modality.name)
            if target_wrapper is None:
                raise ValueError(f"Could not find wrapper for {target_modality.name}")
            _, transform_seq, _ = self._prepare_transform(target_modality.name)
            pyramid = get_pyramid_for_min_size(target_wrapper.reader, min_size, max_size, pyramid_)
            if transform_seq:
                shape = target_wrapper.reader.pyramid[pyramid].shape
                _, _, shape = get_shape_of_image(shape)
                # determine scale and shape, making sure it does not exceed the maximum size
                if pyramid == -1 and max_size > max(shape):
                    scale = target_wrapper.reader.scale_for_pyramid(pyramid)
                else:
                    shape = clip_shape(shape, max_size)
                    scale = target_wrapper.reader.scale_for_shape(shape)
                transform_seq.set_output_spacing(scale, shape[::-1])
            target_image = transform_images_for_pyramid(target_wrapper, transform_seq, pyramid)
            logger.trace(f"Transformed {target} in {timer(since_last=True)}")
            if shape is None:
                _, _, shape = get_shape_of_image(target_image)
                scale = target_wrapper.reader.scale_for_shape(shape)
            images.append(target_image)
            names.append(target_modality.name)
            logger.trace(f"Previewing overview with {shape} ({pyramid})")

            # through modality
            if through:
                through_modality = self.modalities[through]
                through_wrapper = self.get_wrapper(name=through_modality.name)
                if through_wrapper is None:
                    raise ValueError(f"Could not find wrapper for {through_modality.name}")
                _, transform_seq, _ = self._prepare_transform(through_modality.name)
                if transform_seq is None:
                    raise ValueError(f"Transformation is None for {through_modality.name}")
                transform_seq.set_output_spacing(scale, shape[::-1])
                pyramid = get_pyramid_for_min_size(through_wrapper.reader, min_size, max_size, pyramid_)
                images.append(transform_images_for_pyramid(through_wrapper, transform_seq, pyramid))
                names.append(through_modality.name)
                logger.trace(f"Transformed {through} in {timer(since_last=True)}")

            # source modality
            source_modality = self.modalities[source]
            source_wrapper = self.get_wrapper(name=source_modality.name)
            if source_wrapper is None:
                raise ValueError(f"Could not find wrapper for {source_modality.name}")
            _, transform_seq, _ = self._prepare_transform(source_modality.name)
            if transform_seq is None:
                raise ValueError(f"Transformation is None for {source_modality.name}")
            transform_seq.set_output_spacing(scale, shape[::-1])
            pyramid = get_pyramid_for_min_size(source_wrapper.reader, min_size, max_size, pyramid_)
            images.append(transform_images_for_pyramid(source_wrapper, transform_seq, pyramid))
            names.append(source_modality.name)
            logger.trace(f"Transformed {source} in {timer(since_last=True)}")

            # create overlap images
            overlap, greys = create_overlap_img(images)

            # export gray-scale images
            save_rgb(path, overlap)
            logger.trace(f"Saved overlap image to '{path}'.")
        return images, greys, names

    @property
    def zoom_dir(self) -> Path:
        """Directory of zoomed-in preview images."""
        directory = self.overlap_dir / "zoom"
        directory.mkdir(exist_ok=True, parents=True)
        return directory

    def _generate_zoom_images(
        self,
        n_zoom: int = 4,
        zoom_size: int = 512,
        zoom_rois: ty.Sequence[tuple[float, float, float, float]] | None = None,
        overwrite: bool = False,
    ) -> None:
        """Export full-resolution zoomed-in crops of every registration path."""
        if not self.is_registered:
            self.check_registration()
            logger.warning("Project has not been registered. Cannot generate zoom images.")
            return
        for source in self.registration_paths:
            self._generate_zoom_images_for_modality(
                source, n_zoom=n_zoom, zoom_size=zoom_size, zoom_rois=zoom_rois, overwrite=overwrite
            )

    def _generate_zoom_images_for_modality(
        self,
        source: str,
        n_zoom: int = 4,
        zoom_size: int = 512,
        zoom_rois: ty.Sequence[tuple[float, float, float, float]] | None = None,
        overwrite: bool = False,
        overview_size: int = 1024,
    ) -> list[Path]:
        """Export zoomed-in crops of `source`, any through modality and the target, in the target's output space.

        Crops are resampled from the original images at full resolution, reading only the required source regions.
        """
        import numpy as np
        import SimpleITK as sitk
        from image2image_io.utils.utilities import get_pyramid_for_min_size
        from koyo.visuals import save_rgb

        from image2image_reg.elastix.tiles import resample_region
        from image2image_reg.elastix.transform import transform_images_for_pyramid
        from image2image_reg.utils.visuals import prepare_images_for_overlap
        from image2image_reg.utils.zoom import fit_crop, render_zoom_panel, roi_to_crop, select_zoom_regions

        target_pair = self.registration_paths[source]
        target, through = (target_pair[-1], target_pair[0]) if len(target_pair) == 2 else (target_pair[0], None)
        names = [target, through, source] if through else [target, source]
        wrappers, transforms = [], []
        target_seq = None
        for name in names:
            wrapper = self.get_wrapper(name=name)
            if wrapper is None:
                raise ValueError(f"Could not find wrapper for {name}")
            _, transform_seq, _ = self._prepare_transform(name)
            if transform_seq is None and name != target:
                raise ValueError(f"Transformation is None for {name}")
            if name == target:
                target_seq = transform_seq
            wrappers.append(wrapper)
            transforms.append(
                sitk.Transform(2, sitk.sitkIdentity) if transform_seq is None else transform_seq.final_transform
            )

        # output grid of the registered target image, in um
        readers = [wrapper.reader for wrapper in wrappers]
        target_reader = readers[0]
        if target_seq is not None:
            origin = (float(target_seq.output_origin[0]), float(target_seq.output_origin[1]))
            grid_spacing = (float(target_seq.output_spacing[0]), float(target_seq.output_spacing[1]))
            grid_size = (int(target_seq.output_size[0]), int(target_seq.output_size[1]))
        else:
            origin = (0.0, 0.0)
            grid_spacing = (target_reader.resolution, target_reader.resolution)
            grid_size = (target_reader.image_shape[1], target_reader.image_shape[0])
        extent = (grid_size[0] * grid_spacing[0], grid_size[1] * grid_spacing[1])
        spacing = float(target_reader.resolution)

        if zoom_rois:
            crops = [crop for roi in zoom_rois if (crop := roi_to_crop(roi, spacing, extent)) is not None]
            if len(crops) != len(zoom_rois):
                logger.warning(
                    f"Some zoom regions are outside of the '{target}' image extent {extent} and were skipped."
                )
        else:
            # select regions on a low-resolution overview of the registered target image
            pyramid = get_pyramid_for_min_size(target_reader, overview_size, 2 * overview_size, -1)
            if target_seq is not None:
                overview_spacing = max(max(extent) / overview_size, min(grid_spacing))
                target_seq.set_output_spacing(
                    (overview_spacing, overview_spacing),
                    (max(1, round(extent[0] / overview_spacing)), max(1, round(extent[1] / overview_spacing))),
                )
            overview = transform_images_for_pyramid(wrappers[0], target_seq, pyramid)
            overview = prepare_images_for_overlap([overview])[0]
            scale_x, scale_y = extent[0] / overview.shape[1], extent[1] / overview.shape[0]
            window = round(zoom_size * spacing / max(scale_x, scale_y))
            centres = select_zoom_regions(overview, n_zoom, window)
            crops = [
                fit_crop(((x + 0.5) * scale_x, (y + 0.5) * scale_y), zoom_size, spacing, extent) for y, x in centres
            ]

        paths = []
        for x, y, crop_spacing, width, height in crops:
            width_um, height_um = width * crop_spacing, height * crop_spacing
            path = self.zoom_dir / f"zoom_{source}_to_{target}_x{x:.0f}_y{y:.0f}_w{width_um:.0f}_h{height_um:.0f}.png"
            logger.info(
                f"Zoom region for {source} -> {target}: x={x:.1f}, y={y:.1f}, width={width_um:.1f},"
                f" height={height_um:.1f} um ({width}x{height} px)."
            )
            if not overwrite and self._registration_output_is_current(path):
                logger.warning(f"Zoom image at '{path}' is up to date. Skipping.")
                continue
            crop_origin = (origin[0] + x, origin[1] + y)
            images = []
            for reader, transform in zip(readers, transforms, strict=True):
                channels = [0, 1, 2] if reader.is_rgb else reader.channel_ids[:1]
                crop = [
                    resample_region(
                        reader,
                        transform,
                        channel,
                        origin=crop_origin,
                        spacing=(crop_spacing, crop_spacing),
                        region=(0, 0, height, width),
                    )
                    for channel in channels
                ]
                images.append(np.stack(crop, axis=-1) if reader.is_rgb else crop[0])
            if all(np.ptp(image) == 0 for image in images):
                logger.warning(f"Zoom region '{path.name}' has no signal in any modality.")
            save_rgb(path, render_zoom_panel(images, names))
            logger.trace(f"Saved zoom image to '{path}'.")
            paths.append(path)
        return paths

    def write(
        self,
        fmt: WriterMode = "ome-tiff",
        write_registered: bool = True,
        write_not_registered: bool = True,
        write_attached: bool = False,
        write_attached_images: bool | None = None,
        write_attached_points: bool | None = None,
        write_attached_shapes: bool | None = None,
        write_merged: bool = True,
        remove_merged: bool = True,
        to_original_size: bool = True,
        tile_size: int = 512,
        as_uint8: bool | None = None,
        clip: str = "ignore",
        rename: bool = False,
        n_parallel: int = 1,
        overwrite: bool = False,
        write_native_resolution: bool = False,
    ) -> list[Path] | None:
        """Export images, refreshing transformed outputs that predate the saved registration."""
        if fmt not in SUPPORTED_WRITE_FORMATS:
            raise ValueError(f"Unsupported format '{fmt}'. Supported formats: {SUPPORTED_WRITE_FORMATS}.")
        self.set_logger()
        if not self._check_if_all_registered():
            logger.warning("Cannot write images as not all modalities have been registered.")
            return None
        if write_attached:
            write_attached_images = write_attached_points = write_attached_shapes = True

        if n_parallel is None or n_parallel < 1:
            n_parallel = 1

        # update cache
        self.load_preprocessed_cache()

        paths = []
        reg_modality_list, not_reg_modality_list, merge_modalities = self._get_modalities_to_transform()
        if remove_merged:
            for merge_modality in merge_modalities:
                with suppress(ValueError):
                    index = reg_modality_list.index(merge_modality)
                    reg_modality_list.pop(index)
                    logger.trace(f"Removed {merge_modality} from registered modalities as it will be merged.")
                with suppress(ValueError):
                    index = not_reg_modality_list.index(merge_modality)
                    not_reg_modality_list.pop(index)
                    logger.trace(f"Removed {merge_modality} from not registered modalities as it will be merged.")

        # export registered modalities
        if write_registered and reg_modality_list:
            paths.extend(
                self._export_registered_images(
                    reg_modality_list,
                    fmt=fmt,
                    write_native_resolution=write_native_resolution,
                    to_original_size=to_original_size,
                    tile_size=tile_size,
                    as_uint8=as_uint8,
                    rename=rename,
                    n_parallel=n_parallel,
                    overwrite=overwrite,
                ),
            )
        # export non-registered modalities
        if write_not_registered and not_reg_modality_list:
            paths.extend(
                self._export_not_registered_images(
                    not_reg_modality_list,
                    fmt=fmt,
                    to_original_size=to_original_size,
                    tile_size=tile_size,
                    as_uint8=as_uint8,
                    rename=rename,
                    n_parallel=n_parallel,
                    overwrite=overwrite,
                ),
            )
        # write attached modalities
        if write_attached_shapes:
            paths.extend(
                self._export_attachment_shapes(n_parallel=n_parallel, clip=clip, rename=rename, overwrite=overwrite),
            )
        if write_attached_points:
            paths.extend(
                self._export_attachment_points(n_parallel=n_parallel, clip=clip, rename=rename, overwrite=overwrite),
            )
        if write_attached_images:
            paths.extend(
                self._export_attachment_images(
                    merge_modalities,
                    remove_merged,
                    fmt=fmt,
                    to_original_size=to_original_size,
                    tile_size=tile_size,
                    as_uint8=as_uint8,
                    rename=rename,
                    n_parallel=n_parallel,
                    overwrite=overwrite,
                ),
            )

        # export merge modalities
        if write_merged and self.merge_modalities:
            paths.extend(
                self._transform_write_merge_images(
                    to_original_size=to_original_size,
                    as_uint8=as_uint8,
                    overwrite=overwrite,
                ),
            )
        return paths

    def export_transforms(
        self,
        write_registered: bool = True,
        write_not_registered: bool = True,
        write_attached: bool = True,
        to_original_size: bool = True,
        rename: bool = False,
        gzip: bool = False,
    ) -> None:
        """Export transform data."""

        def _get_filename(filename: Path) -> Path:
            """Get filename for transformation file."""
            name = filename.stem.replace(".ome", "")
            return (self.final_transformations_dir / name).with_suffix(extension)

        def _export(filename):
            if gzip:
                transform_seq.to_gzip_json(filename)
            else:
                transform_seq.to_json(filename)

        if self.registration_pending:
            self.check_registration()
            return

        extension = ".elastix.json.gz" if gzip else ".elastix.json"
        self.load_preprocessed_cache()
        reg_modality_list, not_reg_modality_list, _merge_modalities = self._get_modalities_to_transform()
        if write_registered and reg_modality_list:
            for modality in reg_modality_list:
                _, transform_seq, filename = self._prepare_transform(
                    modality,
                    to_original_size=to_original_size,
                    rename=rename,
                )
                filename = _get_filename(filename)
                if transform_seq:
                    _export(filename)
                    logger.info(f"Exported {transform_seq} for {modality} to {filename} (registered)")
                else:
                    logger.warning(f"No transformation file found for modality {modality} (registered)")

        if write_not_registered and not_reg_modality_list:
            for modality in not_reg_modality_list:
                _, transform_seq, filename = self._prepare_transform(
                    modality,
                    to_original_size=to_original_size,
                    rename=rename,
                )
                filename = _get_filename(filename)
                if transform_seq:
                    _export(filename)
                    logger.info(f"Exported {transform_seq} for {modality} to {filename} (not-registered)")
                else:
                    logger.warning(f"No transformation file found for modality {modality} (not-registered)")

        if write_attached and self.attachment_images:
            for modality, attach_to_modality_key in tqdm(
                self.attachment_images.items(),
                desc="Exporting attachment images...",
            ):
                attached_modality = self.modalities[modality]
                _, transform_seq, filename = self._prepare_transform(
                    attach_to_modality_key,
                    to_original_size=to_original_size,
                    rename=rename,
                    attachment=True,
                    attachment_modality=attached_modality,
                )
                filename = _get_filename(filename)
                if transform_seq:
                    _export(filename)
                    logger.info(f"Exported {transform_seq} for {modality} to {filename} (attached)")
                else:
                    logger.warning(f"No transformation file found for modality {modality} (attached)")

    def _get_modalities_to_transform(self) -> tuple[list[str], list[str], list[str]]:
        # prepare merge modalities metadata
        merge_modalities = self._find_merge_modalities()
        if merge_modalities:
            logger.trace(f"Merge modalities: {merge_modalities}")
        reg_modality_list = list(self.registration_paths.keys())
        if reg_modality_list:
            logger.trace(f"Registered modalities: {reg_modality_list}")

        not_reg_modality_list = self._find_not_registered_modalities()
        if not_reg_modality_list:
            logger.trace(f"Not registered modalities: {not_reg_modality_list}")
        return reg_modality_list, not_reg_modality_list, merge_modalities

    def _export_registered_images(
        self,
        modalities: list[str],
        fmt: str | WriterMode = "ome-tiff",
        write_native_resolution: bool = False,
        to_original_size: bool = True,
        tile_size: int = 512,
        as_uint8: bool | None = None,
        rename: bool = False,
        n_parallel: int = 1,
        overwrite: bool = False,
    ) -> list[Path]:
        paths = []
        to_write = []
        for name in tqdm(modalities, desc="Exporting registered modalities...", total=len(modalities)):
            modality, transform_seq, output_path = self._prepare_transform(
                name,
                to_original_size=to_original_size,
                rename=rename,
            )

            final_path = _get_with_suffix(output_path, fmt)
            if not overwrite and self._registration_output_is_current(final_path):
                logger.trace(f"Skipping {name} as it is up to date. ({output_path})")
            elif not self._is_source_file(final_path):
                logger.trace(f"Exporting {name} to {output_path}... (registered)")
                to_write.append(
                    (
                        modality.name,
                        transform_seq,
                        output_path,
                        fmt,
                        tile_size,
                        as_uint8,
                    ),
                )

            if write_native_resolution:
                if transform_seq is None:
                    logger.warning(f"Cannot export {name} at native resolution without a transformation.")
                    continue
                native_transform = self._prepare_native_resolution_transform(modality, transform_seq)
                if native_transform is None:
                    logger.trace(f"Skipping redundant native-resolution export for {name}; output grids match.")
                    continue
                native_output_path = _get_native_resolution_path(output_path)
                if not overwrite and self._registration_output_is_current(_get_with_suffix(native_output_path, fmt)):
                    logger.trace(f"Skipping native-resolution export for {name} as it is up to date.")
                    continue
                if self._is_source_file(_get_with_suffix(native_output_path, fmt)):
                    continue
                logger.trace(f"Exporting {name} to {native_output_path}... (native resolution)")
                to_write.append(
                    (
                        modality.name,
                        native_transform,
                        native_output_path,
                        fmt,
                        tile_size,
                        as_uint8,
                    ),
                )
        if to_write:
            if n_parallel > 1:
                with WorkerPool(n_jobs=n_parallel, use_dill=True) as pool:
                    res = pool.imap(self._transform_write_image, to_write)
                paths.extend(list(res))
            else:
                for args in tqdm(to_write, desc="Exporting registered modalities (registered)..."):
                    path = self._transform_write_image(*args)
                    paths.append(path)
        return paths

    @staticmethod
    def _prepare_native_resolution_transform(
        modality: Modality,
        transform_seq: TransformSequence,
    ) -> TransformSequence | None:
        """Copy a transform sequence and set its output grid to the source image resolution."""
        from image2image_reg.wrapper import ImageWrapper

        reader = ImageWrapper(modality, quick=True).reader
        if reader is None:
            raise ValueError(f"Could not initialize reader for {modality.name}.")  # noqa: TRY003
        native_pixel_size = float(reader.resolution or modality.pixel_size or 1.0)
        if native_pixel_size <= 0:
            raise ValueError(f"Native pixel size for {modality.name} must be greater than zero.")  # noqa: TRY003
        native_spacing = (native_pixel_size, native_pixel_size)
        if all(
            isclose(current, native, rel_tol=1e-9, abs_tol=1e-12)
            for current, native in zip(
                transform_seq.output_spacing,
                native_spacing,
                strict=True,
            )
        ):
            return None

        native_transform = transform_seq.copy()
        native_transform.set_output_spacing(native_spacing)
        return native_transform

    def _export_not_registered_images(
        self,
        modalities: list[str],
        fmt: str | WriterMode = "ome-tiff",
        to_original_size: bool = True,
        tile_size: int = 512,
        as_uint8: bool | None = None,
        rename: bool = False,
        n_parallel: int = 1,
        overwrite: bool = False,
    ) -> list[Path]:
        # preprocess and save unregistered nodes
        paths = []
        to_write = []
        for name in tqdm(modalities, desc="Exporting not-registered images..."):
            try:
                modality, transform_seq, output_path = self._prepare_transform(
                    name,
                    to_original_size=to_original_size,
                    rename=rename,
                )
                if _get_with_suffix(output_path, fmt).exists() and not overwrite:
                    logger.trace(f"Skipping {name} as it already exists ({output_path}).")
                    continue
                if self._is_source_file(_get_with_suffix(output_path, fmt)):
                    continue
                logger.trace(f"Exporting {name} to {output_path}... (registered)")
                to_write.append(
                    (
                        modality,
                        transform_seq,
                        output_path,
                        fmt,
                        tile_size,
                        as_uint8,
                    ),
                )
            except (KeyError, ValueError):
                logger.exception(f"Could not find transformation data for {name}.")
        if to_write:
            if n_parallel > 1:
                with WorkerPool(n_jobs=n_parallel, use_dill=True) as pool:
                    res = pool.imap(self._transform_write_image, to_write)
                paths.extend(list(res))
            else:
                for args in tqdm(to_write, desc="Exporting not-registered modalities..."):
                    path = self._transform_write_image(*args)
                    paths.append(path)
        return paths

    def _export_attachment_shapes(
        self,
        n_parallel: int = 1,
        clip: str = "ignore",
        rename: bool = False,
        overwrite: bool = False,
    ) -> list[Path]:
        return self._export_attachment_files("shapes", clip=clip, rename=rename, overwrite=overwrite)

    def _export_attachment_points(
        self,
        n_parallel: int = 1,
        clip: str = "ignore",
        rename: bool = False,
        overwrite: bool = False,
    ) -> list[Path]:
        return self._export_attachment_files("points", clip=clip, rename=rename, overwrite=overwrite)

    def _export_attachment_files(
        self,
        kind: ty.Literal["shapes", "points"],
        clip: str = "ignore",
        rename: bool = False,
        overwrite: bool = False,
    ) -> list[Path]:
        """Transform and export attached shape (GeoJSON) or point files to the image directory.

        Files attached to a modality without a transformation are copied as-is.
        """
        from image2image_reg.elastix.transform import transform_attached_point, transform_attached_shape

        paths: list[Path] = []
        errors = []
        attached_to_modality_transform = {}
        attached_to_modality_image_shape = {}

        attachments = self.attachment_shapes if kind == "shapes" else self.attachment_points
        if not attachments:
            return paths

        # export attachment modalities
        with MeasureTimer() as timer:
            for _, attached_dict in tqdm(attachments.items(), desc=f"Exporting attachment {kind}..."):
                attached_to = attached_dict["attach_to"]
                # get pixel size - 1.0 means that the pixel size was not specified (1 px = 1 um), otherwise the data is
                # in pixel (index) coordinates and will be converted using the pixel size
                pixel_size = attached_dict["pixel_size"]
                attach_to_modality = self.modalities[attached_to]
                if attached_to not in attached_to_modality_transform:
                    _, transform_seq, _ = self._prepare_transform(attach_to_modality.name)
                    attached_to_modality_transform[attached_to] = transform_seq
                transform_seq = attached_to_modality_transform[attached_to]
                if attached_to not in attached_to_modality_image_shape:
                    attached_to_modality_image_shape[attached_to] = self.get_wrapper(
                        name=attached_to,
                    ).reader.image_shape
                image_shape = attached_to_modality_image_shape[attached_to]
                for file in attached_dict["files"]:
                    logger.trace(f"Exporting {file} to {attached_to} with {transform_seq}...")
                    name = Path(file).stem
                    suffix = Path(file).suffix
                    filename = make_new_name(name, attached_to, suffix=suffix) if rename else f"{name}{suffix}"
                    output_path = self.image_dir / filename
                    current = (
                        self._registration_output_is_current(output_path) if transform_seq else output_path.exists()
                    )
                    if not overwrite and current:
                        logger.trace(f"Skipping {attached_to} as it is up to date ({output_path}).")
                        continue
                    if self._is_source_file(output_path):
                        continue
                    if transform_seq is None:
                        output_path.write_bytes(Path(file).read_bytes())
                        paths.append(output_path)
                        continue
                    try:
                        if kind == "shapes":
                            path = transform_attached_shape(
                                transform_seq,
                                file,
                                pixel_size,
                                output_path,
                                silent=False,
                                mode="geojson",
                                image_shape=image_shape,
                                clip=clip,
                            )
                        else:
                            path = transform_attached_point(
                                transform_seq,
                                file,
                                pixel_size,
                                output_path,
                                silent=False,
                                as_image=False,
                                image_shape=image_shape,
                                clip=clip,
                            )
                        logger.trace(f"Exported {file} to {attached_to} in {timer(since_last=True)}")
                        paths.append(path)
                    except (KeyError, ValueError):
                        errors.append(file)
                        logger.exception(f"Could not export {file} to {attached_to}.")
        if errors:
            logger.error(f"Failed to export {len(errors)} attachment {kind}.")
        if paths:
            logger.info(f"Exporting attachment {kind} took {timer()}.")
        return paths

    def _export_attachment_images(
        self,
        merge_modalities: list[str],
        remove_merged: bool,
        fmt: str | WriterMode = "ome-tiff",
        to_original_size: bool = True,
        tile_size: int = 512,
        as_uint8: bool | None = None,
        rename: bool = False,
        n_parallel: int = 1,
        overwrite: bool = False,
    ) -> list[Path]:
        errors = []
        paths = []
        to_write = []

        if not self.attachment_images:
            return paths

        # keys are: attached image - attached to image (the one that was registered)
        with MeasureTimer() as timer:
            for attached_modality_key, attach_to_modality_key in tqdm(
                self.attachment_images.items(),
                desc="Exporting attachment images...",
            ):
                if attached_modality_key in merge_modalities and remove_merged:
                    continue

                attached_modality = self.modalities[attached_modality_key]
                image_modality, transform_seq, output_path = self._prepare_transform(
                    attach_to_modality_key,
                    to_original_size=to_original_size,
                    rename=rename,
                    attachment=True,
                    attachment_modality=attached_modality,
                )
                if not overwrite and self._registration_output_is_current(_get_with_suffix(output_path, fmt)):
                    logger.trace(f"Skipping {attach_to_modality_key} as it is up to date ({output_path}).")
                    continue
                if self._is_source_file(_get_with_suffix(output_path, fmt)):
                    continue
                logger.trace(f"Exporting {attached_modality} to {output_path}... (attached)")
                to_write.append(
                    (
                        image_modality.name,
                        transform_seq,
                        output_path,
                        fmt,
                        tile_size,
                        as_uint8,
                    ),
                )
            if to_write:
                for args in tqdm(to_write, desc="Exporting attachment modalities..."):
                    try:
                        path = self._transform_write_image(*args)
                        paths.append(path)
                    except (ValueError, KeyError):
                        errors.append(args)
                        logger.exception(f"Could not export {args[0]} to {args[2]}.")
        if errors:
            logger.error(f"Failed to export {len(errors)} attachment images.")
        if paths:
            logger.info(f"Exporting attachment images took {timer()}.")
        return paths

    def get_resampling_transform(
        self,
        modality: str,
        max_registration_pixels: int | None = DEFAULT_MAX_REGISTRATION_PIXELS,
        registration_pixel_size: float | None = None,
    ) -> sitk.Transform:
        """Return a physical output-to-source transform for independent tiled resampling.

        Uses the same original-reference geometry as registered image export.
        Registration must be complete; an untransformed reference uses identity.
        The pixel cap and registration pixel size must match the registration run to locate preparation metadata.
        """
        import SimpleITK as sitk

        from image2image_reg.wrapper import registration_cache_extra

        if modality not in self.modalities or self.registration_pending:
            message = "A known modality and completed registration are required."
            raise ValueError(message)
        self.load_preprocessed_cache()
        if modality in self.transformations:
            _, sequence, _ = self._prepare_registered_transform(modality, to_original_size=True)
        else:
            _, sequence, _ = self._prepare_not_registered_transform(
                modality,
                to_original_size=True,
                cache_extra=registration_cache_extra(max_registration_pixels, registration_pixel_size),
            )
        if sequence is None:
            return sitk.Transform(2, sitk.sitkIdentity)
        return sitk.Transform(sequence.final_transform)

    def _prepare_transform(
        self,
        edge_key: str,
        to_original_size: bool = True,
        rename: bool = False,
        attachment: bool = False,
        attachment_modality: Modality | None = None,
    ) -> tuple[Modality, TransformSequence | None, Path]:
        # only modalities without a registration path are treated as not-registered; any other missing data
        # (e.g. transformations or preprocessed cache) must raise instead of silently exporting untransformed images
        if edge_key in self.registration_paths:
            return self._prepare_registered_transform(
                edge_key,
                to_original_size=to_original_size,
                rename=rename,
                attachment=attachment,
                attachment_modality=attachment_modality,
            )
        return self._prepare_not_registered_transform(
            edge_key,
            to_original_size=to_original_size,
            rename=rename,
            attachment=attachment,
            attachment_modality=attachment_modality,
        )

    def _get_registration_pixel_cap_factor(self, modality_key: str) -> float:
        """Return registration-only pixel cap factor for a modality."""
        factors = self.preprocessed_cache.get("registration_pixel_cap_factors", {})
        return float(factors.get(modality_key, 1.0) or 1.0)

    def _get_output_grid_for_modality(self, modality_key: str) -> tuple[tuple[float, float], tuple[int, int]]:
        """Return output spacing and size after removing registration-only capping.

        A capped modality without spatial pre-processing uses its native grid, so images registered to it have exactly
        its size and it is itself exported without resampling.
        """
        cap_factor = self._get_registration_pixel_cap_factor(modality_key)
        modality = self.modalities.get(modality_key)
        if (
            cap_factor != 1.0
            and modality is not None
            and not _has_spatial_preprocessing(modality)
            and not self.original_size_transforms.get(modality_key)
        ):
            from image2image_reg.wrapper import ImageWrapper

            reader = ImageWrapper(modality, quick=True).reader
            height, width = (int(i) for i in reader.image_shape)
            resolution = float(reader.resolution)
            return (resolution, resolution), (width, height)
        spacing = self.preprocessed_cache["image_spacing"][modality_key]
        size = self.preprocessed_cache["image_sizes"][modality_key]
        output_spacing = (float(spacing[0]) / cap_factor, float(spacing[1]) / cap_factor)
        output_size = (
            max(1, round(float(size[0]) * cap_factor)),
            max(1, round(float(size[1]) * cap_factor)),
        )
        return output_spacing, output_size

    def _apply_output_grid_for_modality(self, transform_seq: TransformSequence, modality_key: str) -> None:
        """Set transform output grid while ignoring registration-only capping."""
        output_spacing, output_size = self._get_output_grid_for_modality(modality_key)
        transform_seq.set_output_spacing(output_spacing, output_size)

    def _needs_output_grid_reset(self, source: str, modality: Modality) -> bool:
        """Return whether the output grid differs from the raw elastix registration grid of a source to `modality`."""
        if modality.preprocessing and modality.preprocessing.downsample > 1:
            return True
        # the target can have been registered to other sources since, with another pixel cap
        hops = self.transform_path_map.get(source, [])[-1:]
        last_hop = next((edge for edge in self.registration_nodes if edge["modalities"] in hops), {})
        factors = (last_hop.get("target_pixel_cap_factor"), self._get_registration_pixel_cap_factor(modality.name))
        return any(factor not in (None, 1.0) for factor in factors)

    def _prepare_registered_transform(
        self,
        edge_key: str,
        attachment: bool = False,
        attachment_modality: Modality | None = None,
        to_original_size: bool = True,
        rename: bool = False,
    ) -> tuple[Modality, TransformSequence, Path]:
        final_modality_key = self.registration_paths[edge_key][-1]
        if "full-transform-seq" not in self.transformations.get(edge_key, {}):
            raise ValueError(
                f"No registration transforms for '{edge_key}'. Run `register()` first, or load the project without"
                f" `quick=True`."
            )
        transform_seq = self.transformations[edge_key]["full-transform-seq"].copy()

        # modality_key = None
        final_modality = self.modalities[final_modality_key]
        preprocessing_modality = self.modalities[edge_key]
        if attachment and attachment_modality:
            edge_key = attachment_modality.name
        modality = self.modalities[edge_key]
        # get filename
        filename = make_new_name(edge_key, final_modality_key, suffix="") if rename else Path(modality.path).name

        # handle original size
        if self.original_size_transforms.get(final_modality_key) and to_original_size:
            logger.trace("Adding transform to original size...")
            transform_seq.append(_original_size_transform_sequence(self.original_size_transforms[final_modality_key]))

        # handle downsampling
        if preprocessing_modality.preprocessing and preprocessing_modality.preprocessing.downsample > 1:
            if preprocessing_modality.output_pixel_size:
                transform_seq.set_output_spacing(preprocessing_modality.output_pixel_size)
            else:
                self._apply_output_grid_for_modality(transform_seq, final_modality_key)
        elif preprocessing_modality.output_pixel_size:
            transform_seq.set_output_spacing(preprocessing_modality.output_pixel_size)
        elif self._needs_output_grid_reset(preprocessing_modality.name, final_modality):
            self._apply_output_grid_for_modality(transform_seq, final_modality_key)

        if transform_seq:
            transform_seq.name = edge_key
        # handle attachment
        if attachment:  # and modality_key:
            modality = attachment_modality
        return modality, transform_seq, self.image_dir / filename

    def _identity_transform_sequence(self, modality_key: str) -> TransformSequence:
        """Return an identity transform sequence on the cached (pre-processed) grid of a modality."""
        from image2image_reg.elastix.transform_utils import identity_elx_transform

        transform = identity_elx_transform(
            self.preprocessed_cache["image_sizes"][modality_key],
            self.preprocessed_cache["image_spacing"][modality_key],
        )
        return TransformSequence([Transform(transform)], transform_sequence_index=[0])

    def _prepare_not_registered_transform(
        self,
        modality_key: str,
        attachment: bool = False,
        attachment_modality: Modality | None = None,
        to_original_size: bool = True,
        rename: bool = False,
        cache_extra: str | None = None,
    ) -> tuple[Modality, TransformSequence | None, Path]:
        from image2image_reg.wrapper import ImageWrapper

        logger.trace(f"Preparing transforms for non-registered modality : {modality_key} ")

        modality = self.modalities[modality_key]
        filename = f"{modality_key}_registered" if rename else Path(modality.path).name

        transform_seq = None
        # handle any spatial pre-processing. The original-size transform only undoes the modality's own crop, so it is
        # never applied on its own: an edge-only crop (target preprocessing override) leaves this modality unchanged.
        if _has_spatial_preprocessing(modality, include_downsample=False):
            # without an explicit cache key, use the one the modality was pre-processed with during registration
            lookup_extra = (
                cache_extra
                if cache_extra is not None
                else self.preprocessed_cache.get("registration_cache_extras", {}).get(modality_key)
            )
            initial_transform = ImageWrapper.load_initial_transform(modality, self.cache_dir, extra=lookup_extra)
            if cache_extra is not None and not initial_transform:
                message = f"Preparation transforms are missing for {modality_key}."
                raise ValueError(message)
            transform_seq = _to_transform_sequence(initial_transform)
            if transform_seq is None:
                logger.warning(f"No cached preparation transforms for {modality_key}; exporting it untransformed.")

            elif to_original_size and modality.is_cropped():
                # fall back to the transform stored during registration when the cache does not have it
                original_size_transform = ImageWrapper.load_original_size_transform(
                    modality, self.cache_dir, extra=lookup_extra
                ) or self.original_size_transforms.get(modality_key)
                if original_size_transform:
                    transform_seq.append(_original_size_transform_sequence(original_size_transform))

        # handle down-sampling
        if modality.preprocessing and modality.preprocessing.downsample > 1 and transform_seq:
            if not modality.output_pixel_size:
                self._apply_output_grid_for_modality(transform_seq, modality.name)
            else:
                transform_seq.set_output_spacing(modality.output_pixel_size)
        elif modality.preprocessing and modality.preprocessing.downsample > 1 and not transform_seq:
            transform_seq = self._identity_transform_sequence(modality_key)
            output_pixel_size = (
                self._get_output_grid_for_modality(modality.name)[0]
                if not modality.output_pixel_size
                else modality.output_pixel_size
            )
            if modality.output_pixel_size:
                transform_seq.set_output_spacing(output_pixel_size)
            else:
                self._apply_output_grid_for_modality(transform_seq, modality.name)
        # handle resampling
        if not transform_seq and modality.output_pixel_size:
            transform_seq = self._identity_transform_sequence(modality_key)
            transform_seq.set_output_spacing(modality.output_pixel_size)
        # a capped modality without spatial pre-processing is exported as it is: its native grid is the output grid
        elif (
            transform_seq
            and not modality.output_pixel_size
            and self._get_registration_pixel_cap_factor(modality.name) != 1.0
        ):
            self._apply_output_grid_for_modality(transform_seq, modality.name)

        # handle attachment
        if transform_seq:
            transform_seq.name = modality_key
        if attachment and attachment_modality:
            modality = attachment_modality
            filename = f"{attachment_modality.name}_registered" if rename else Path(modality.path).name
        return modality, transform_seq, self.image_dir / filename

    def _transform_write_image(
        self,
        modality: Modality | str,
        transformations: TransformSequence | None,
        filename: Path,
        fmt: WriterMode = "ome-tiff",
        tile_size: int = 512,
        as_uint8: bool | None = None,
        preview: bool = False,
    ) -> Path:
        """Transform and write image.

        The image is streamed tile-by-tile: each block of the output is resampled from the source region it maps onto,
        so memory stays bounded by a few blocks rather than by whole image planes.
        """
        from image2image_reg.wrapper import ImageWrapper

        if isinstance(modality, str):
            modality = self.modalities[modality]

        as_uint8_ = as_uint8
        wrapper = ImageWrapper(modality, preview=preview)
        logger.trace(f"Writing '{filename}' with {transformations} transform...")
        if fmt not in ["ome-tiff", "ome-tiff-by-plane"]:
            raise ValueError("Other writers are nto yet supported")
        name = filename.name if not preview else filename.name + "_preview"

        channel_ids, channel_names = None, None
        if modality.export:
            as_uint8 = modality.export.as_uint8
            channel_ids = modality.export.channel_ids
            channel_names = modality.export.channel_names
        if channel_ids:
            if len(channel_ids) == 0:
                raise ValueError("No channel ids have been specified.")
            if len(channel_ids) > wrapper.reader.n_channels:
                raise ValueError("More channel ids have been specified than there are channels.")
        if channel_names:
            if len(channel_names) == 0:
                raise ValueError("No channel names have been specified.")
            if len(channel_names) > wrapper.reader.n_channels:
                raise ValueError("More channel names have been specified than there are channels.")
            # names may be given for every channel of the image; the writer expects one per exported channel
            if channel_ids and len(channel_names) != len(channel_ids):
                channel_names = [channel_names[i] for i in channel_ids]

        # override as_uint8 if explicitly specified
        if isinstance(as_uint8_, bool):
            as_uint8 = as_uint8_
        logger.trace(f"Writing {name} to {filename}; channel_ids={channel_ids}; as_uint8={as_uint8}")
        return _write_tiled_image(
            wrapper.reader,
            transformations,
            name,
            self.image_dir,
            channel_ids=channel_ids,
            channel_names=channel_names,
            as_uint8=as_uint8,
            tile_size=tile_size,
        )

    def _transform_write_merge_images(
        self,
        to_original_size: bool = True,
        preview: bool = False,
        tile_size: int = 512,
        as_uint8: bool | None = None,
        overwrite: bool = False,
    ) -> list[Path]:
        from image2image_io.models.merge import MergeImages

        as_uint8_ = as_uint8
        merged_paths = []
        for merge_name, sub_images in self.merge_modalities.items():
            paths = []
            pixel_sizes = []
            channel_names = []
            channel_ids: list[list[int] | None] = []
            as_uint_all = []
            transformations: list[TransformSequence] = []
            for name in sub_images:
                modality = self.modalities[name]
                paths.append(modality.path)
                pixel_sizes.append(modality.pixel_size)
                channel_names.append(modality.channel_names)
                # keep channel ids aligned with sub_images (None = all channels)
                channel_ids.append(modality.export.channel_ids if modality.export else None)
                if modality.export:
                    as_uint_all.append(modality.export.as_uint8)
                # attachment images follow the transformation of the modality they are attached to
                attach_to = self.attachment_images.get(name)
                if attach_to:
                    _, transform_seq, _ = self._prepare_transform(
                        attach_to,
                        attachment=True,
                        attachment_modality=modality,
                        to_original_size=to_original_size,
                    )
                else:
                    _, transform_seq, _ = self._prepare_transform(name, to_original_size=to_original_size)
                transformations.append(transform_seq)
            # same semantics as `_transform_write_image`: None unless set in the export settings
            as_uint8 = all(as_uint_all) if as_uint_all else None

            # override as_uint8 if explicitly specified
            if isinstance(as_uint8_, bool):
                as_uint8 = as_uint8_

            filename = "merged-registered" if self.name == merge_name else f"{merge_name}_merged-registered"
            output_path = self.image_dir / filename
            if not overwrite and self._registration_output_is_current(output_path.with_suffix(".ome.tiff")):
                logger.trace(f"Skipping {merge_name} as it is up to date ({output_path}).")
                continue
            if self._is_source_file(output_path.with_suffix(".ome.tiff")):
                continue

            logger.trace(f"Writing {merge_name} to {output_path.name}; channel_ids={channel_ids}; as_uint8={as_uint8}")
            merge = MergeImages(paths, pixel_sizes, channel_names=channel_names)
            path = _write_tiled_merge(
                merge,
                transformations,
                sub_images,
                output_path.name,
                self.image_dir,
                channel_ids=channel_ids,
                as_uint8=as_uint8,
                tile_size=tile_size,
            )
            merged_paths.append(path)
        return merged_paths

    def _get_config(self, registered: bool = False) -> dict:
        registration_paths = {}
        for index, edge in enumerate(self.registration_nodes):
            source = edge["modalities"]["source"]
            target = self.registration_paths[source][-1]
            through = None if len(self.registration_paths[source]) == 1 else self.registration_paths[source][0]
            source_preprocessing = edge["source_preprocessing"].to_dict() if edge["source_preprocessing"] else None
            target_preprocessing = edge["target_preprocessing"].to_dict() if edge["target_preprocessing"] else None
            registration_paths[f"reg_path_{index}"] = {
                "source": source,
                "target": target,
                "through": through,
                "reg_params": edge.get("params"),
                "source_preprocessing": source_preprocessing,
                "target_preprocessing": target_preprocessing,
            }
            if landmarks := _landmark_config(edge):
                registration_paths[f"reg_path_{index}"]["landmarks"] = landmarks

        # clean-up edges
        reg_graph_edges = []
        if registered:
            for reg_edge in self.registration_nodes:
                reg_graph_edges.append(
                    {
                        "modalities": reg_edge["modalities"],
                        "params": reg_edge["params"],
                        "registered": reg_edge["registered"],
                        "transform_tag": reg_edge["transform_tag"],
                        "quality": reg_edge.get("quality"),
                        "target_pixel_cap_factor": reg_edge.get("target_pixel_cap_factor"),
                        "source_preprocessing": reg_edge["source_preprocessing"].to_dict()
                        if reg_edge["source_preprocessing"]
                        else None,
                        "target_preprocessing": reg_edge["target_preprocessing"].to_dict()
                        if reg_edge["target_preprocessing"]
                        else None,
                    },
                )

        # write config
        config: ElastixRegConfig = {
            "schema_version": "1.1",
            "name": self.name,
            "cache_images": self.cache_images,
            "pairwise": self.pairwise,
            "modalities": self._get_modalities_config(),
            "registration_paths": registration_paths,
            "registration_graph_edges": reg_graph_edges if registered else None,
            "original_size_transforms": self.original_size_transforms if registered else None,
            "registration_image_spacing": self.preprocessed_cache["image_spacing"] if registered else None,
            "registration_image_sizes": self.preprocessed_cache["image_sizes"] if registered else None,
            "registration_pixel_cap_factors": self.preprocessed_cache["registration_pixel_cap_factors"]
            if registered
            else None,
            "registration_cache_extras": self.preprocessed_cache["registration_cache_extras"] if registered else None,
            **self._get_attachment_and_merge_config(),
        }
        return config

    def save_to_wsireg(self, filename: PathLike | None = None, registered: bool = False) -> Path:
        """Save workflow configuration."""
        import yaml

        ts = time.strftime("%Y%m%d-%H%M%S")
        status = "registered" if registered is True else "setup"

        registration_paths = {}
        for index, edge in enumerate(self.registration_nodes):
            source = edge["modalities"]["source"]
            through = self.registration_paths[source][0] if len(self.registration_paths[source]) > 1 else None
            target = self.registration_paths[source][-1]
            registration_paths[f"reg_path_{index}"] = {
                "src_modality_name": source,
                "tgt_modality_name": target,
                "thru_modality": through,
                "reg_params": edge.get("params"),
            }

        # clean-up edges
        reg_graph_edges = deepcopy(self.registration_nodes)
        [rge.pop("transforms", None) for rge in reg_graph_edges]  # type: ignore[misc]

        modalities_out: dict[str, dict] = {}
        for modality in self.modalities.values():
            modalities_out[modality.name] = modality.to_dict(as_wsireg=True)

        # write config
        config = {
            "project_name": self.name,
            "output_dir": str(self.project_dir),
            "cache_images": self.cache_images,
            "modalities": modalities_out,
            "reg_paths": registration_paths,
            "reg_graph_edges": reg_graph_edges if status == "registered" else None,
            "original_size_transforms": self.original_size_transforms if status == "registered" else None,
            "attachment_shapes": self.attachment_shapes if len(self.attachment_shapes) > 0 else None,
            "attachment_images": self.attachment_images if len(self.attachment_images) > 0 else None,
            "merge_modalities": self.merge_modalities if len(self.merge_modalities) > 0 else None,
        }

        if not filename:
            filename = self.project_dir / f"{ts}-{self.name}-configuration-{status}.yaml"
        filename = Path(filename)
        with open(str(filename), "w") as f:
            yaml.dump(config, f, sort_keys=False)
        return filename

    def to_valis(self, output_dir: PathLike) -> ValisReg:
        """Convert the configuration to ValisReg."""
        from image2image_reg.workflows import ValisReg

        return ValisReg.from_wsireg(self, output_dir)

    @classmethod
    def from_valis(cls, obj: ValisReg, outout_dir: PathLike) -> ElastixReg:
        """Create ElastixReg from ValisReg."""
        iwsreg = cls(obj.name, output_dir=outout_dir, cache=obj.cache_images, merge=obj.merge_images)

        # add modalities
        for modality in obj.modalities.values():
            iwsreg.modalities[modality.name] = deepcopy(modality)
            if iwsreg.modalities[modality.name].preprocessing:
                iwsreg.modalities[modality.name].preprocessing.method = None

        # copy other attributes
        iwsreg.attachment_images = deepcopy(obj.attachment_images)
        iwsreg.attachment_shapes = deepcopy(obj.attachment_shapes)
        iwsreg.attachment_points = deepcopy(obj.attachment_points)
        iwsreg.merge_modalities = deepcopy(obj.merge_modalities)

        reference = obj.reference
        if reference:
            for name, modality in obj.modalities.items():
                if name == reference:
                    continue
                if iwsreg.is_attachment(name):
                    continue
                iwsreg.add_registration_path(name, reference, ["rigid", "affine", "nl"])
        iwsreg.save()
        return iwsreg


def _compose_renames(renames: list[tuple[str, str]]) -> dict[str, str]:
    """Collapse a chain of (old, new) renames into {original name: current name}."""
    mapping: dict[str, str] = {}
    for old, new in renames:
        original = next((k for k, v in mapping.items() if v == old), old)
        mapping[original] = new
    return {k: v for k, v in mapping.items() if k != v}


def _rename_transform_key(key: str, mapping: dict[str, str]) -> str:
    """Rename the modality in `initial-<name>[-NN]` and `NNN-to-<name>` transformation keys."""
    for old, new in mapping.items():
        match = re.fullmatch(rf"initial-{re.escape(old)}(-\d+)?", key)
        if match:
            return f"initial-{new}{match.group(1) or ''}"
        match = re.fullmatch(rf"(\d+-to-){re.escape(old)}", key)
        if match:
            return f"{match.group(1)}{new}"
    return key


def _move_files(moves: list[tuple[Path, Path]]) -> None:
    """Rename files in two steps so that swapped names do not overwrite each other."""
    staged = []
    for source, destination in moves:
        temporary = source.with_name(source.name + ".renaming")
        source.rename(temporary)
        staged.append((source, temporary, destination))
    for source, temporary, destination in staged:
        if destination.exists():
            logger.warning(f"Cannot rename '{source.name}' to '{destination.name}' as it already exists.")
            temporary.rename(source)
        else:
            temporary.rename(destination)


def _to_transform_sequence(transforms: list[dict] | None) -> TransformSequence | None:
    """Convert a list of elastix transform dicts into a transform sequence (None when there are no transforms)."""
    if not transforms:
        return None
    return TransformSequence([Transform(t) for t in transforms], transform_sequence_index=list(range(len(transforms))))


def _original_size_transform_sequence(transform: dict | list[dict]) -> TransformSequence:
    """Convert a stored original-size transform (a dict or a single-item list) into a transform sequence."""
    if isinstance(transform, list):
        transform = transform[0]
    return TransformSequence(Transform(transform), transform_sequence_index=[0])


def _get_with_suffix(p: Path, fmt: str) -> Path:
    fmt = fmt.removeprefix(".")
    name = p.stem
    for ext in [".ome", ".tiff", ".czi", ".txt", ".geojson", ".tsv", ".csv"]:
        name = name.replace(ext, "")

    if fmt in ["ome-tiff", "ome-tiff-by-plane", "ome-tiff-by-tile"]:
        return p.parent / (name + ".ome.tiff")
    if fmt in ["csv", "tsv", "txt", "geojson"]:
        return p.parent / (name + "." + fmt)
    raise ValueError(f"Writer {fmt} is not supported.")


def _get_native_resolution_path(path: Path) -> Path:
    """Return a filename with the native suffix."""
    name = path.stem.replace(".ome", "")
    return path.with_name(f"{name}_native")


def _has_spatial_preprocessing(modality: Modality, include_downsample: bool = True) -> bool:
    """Whether the pre-processing of a modality changes its pixel grid (rotation, flip, translation, affine, crop)."""
    preprocessing = modality.preprocessing
    if not preprocessing:
        return False
    return (
        preprocessing.rotate_counter_clockwise != 0
        or bool(preprocessing.flip)
        or preprocessing.translate_x != 0
        or preprocessing.translate_y != 0
        or preprocessing.affine is not None
        or modality.is_cropped()
        or (include_downsample and preprocessing.downsample > 1)
    )


def _write_tiled_image(
    reader: BaseReader,
    transformations: TransformSequence | None,
    name: str,
    output_dir: Path,
    channel_ids: list[int | tuple[int, ...]] | None = None,
    channel_names: list[str] | None = None,
    as_uint8: bool | None = None,
    tile_size: int = 512,
) -> Path:
    """Write `reader`, resampled onto the output grid of `transformations`, to OME-TIFF tile-by-tile.

    Output sizes, values and metadata follow `OmeTiffWriter`; the transformed image is never held as a whole plane.
    Grids that the tiled path cannot represent (rotated output direction, anisotropic spacing) use `OmeTiffWriter`.
    """
    from image2image_io.writers import OmeTiffTileWriter, OmeTiffWriter

    from image2image_reg.elastix.tiles import TransformedImageArray, is_identity_direction

    if transformations is not None and (
        not is_identity_direction(transformations.output_direction) or not np.isclose(*transformations.output_spacing)
    ):
        logger.warning(f"Writing '{name}' plane-by-plane as its output grid is rotated or anisotropic.")
        writer = OmeTiffWriter(reader, transformer=transformations)
        return writer.write(
            name,
            output_dir=output_dir,
            channel_ids=channel_ids,
            as_uint8=as_uint8,
            tile_size=tile_size,
            channel_names=channel_names,
            overwrite=True,
        )

    array = TransformedImageArray(reader, transformations, channel_ids)
    if reader.is_rgb:
        channel_names = None  # RGB samples are not named in the OME-XML
    else:
        channel_names = list(channel_names or reader.channel_names)
        if len(channel_names) != len(array.channel_ids):
            if not all(isinstance(i, int) for i in array.channel_ids):
                message = "The number of channel ids and channel names does not match."
                raise ValueError(message)
            channel_names = [channel_names[i] for i in array.channel_ids]
    resolution = transformations.output_spacing[0] if transformations is not None else reader.resolution
    writer = OmeTiffTileWriter(array, resolution=resolution, channel_names=channel_names, is_rgb=array.is_rgb)
    return writer.write(name, output_dir=output_dir, tile_size=tile_size, as_uint8=bool(as_uint8), overwrite=True)


def _write_tiled_merge(
    merge: MergeImages,
    transformations: list[TransformSequence | None],
    reader_names: list[str],
    name: str,
    output_dir: Path,
    channel_ids: list[list[int] | None],
    as_uint8: bool | None = None,
    tile_size: int = 512,
) -> Path:
    """Write the images of `merge`, each resampled by its transformation, to one OME-TIFF tile-by-tile.

    Uses `MergeOmeTiffTileWriter`, falling back to `MergeOmeTiffWriter` when an output grid is rotated or anisotropic,
    or the grids differ.

    With `as_uint8`, each channel is rescaled to 0-255 only when the merged data type is not already uint8, as in the
    export of a single image. `MergeOmeTiffWriter` also stretches uint8 channels to 0-255, so a merge of only uint8
    images keeps its original values here.
    """
    from image2image_io.writers.merge_tiff_tile_writer import MergeOmeTiffTileWriter
    from image2image_io.writers.merge_tiff_writer import MergeOmeTiffWriter

    from image2image_reg.elastix.tiles import TransformedImageArray, is_identity_direction

    arrays = None
    if all(
        t is None or (is_identity_direction(t.output_direction) and np.isclose(*t.output_spacing))
        for t in transformations
    ):
        arrays = [
            TransformedImageArray(reader, transform)
            for reader, transform in zip(merge.readers, transformations, strict=True)
        ]
        if any(a.image_shape != arrays[0].image_shape or not np.allclose(a.spacing, arrays[0].spacing) for a in arrays):
            arrays = None
    if arrays is None:
        logger.warning(f"Writing '{name}' plane-by-plane as its output grids are rotated, anisotropic or differ.")
        writer = MergeOmeTiffWriter(merge, transformers=transformations)
        return writer.write(
            name, reader_names, output_dir=output_dir, tile_size=tile_size, as_uint8=as_uint8, channel_ids=channel_ids
        )

    return MergeOmeTiffTileWriter(merge, sources=arrays).write(
        name, reader_names, output_dir=output_dir, tile_size=tile_size, as_uint8=as_uint8, channel_ids=channel_ids
    )
