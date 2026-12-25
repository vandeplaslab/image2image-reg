"""Base class for all workflows."""

from __future__ import annotations

import time
import typing as ty
from copy import deepcopy
from pathlib import Path

import numpy as np
from koyo.timer import MeasureTimer
from koyo.typing import PathLike
from koyo.utilities import clean_path
from loguru import logger

from image2image_reg._typing import AttachedShapeOrPointDict, OnError
from image2image_reg.models import Export, Modality, Preprocessing
from image2image_reg.models.bbox import BoundingBox, Polygon, _transform_to_bbox, _transform_to_polygon

if ty.TYPE_CHECKING:
    from image2image_io.readers import BaseReader

    from image2image_reg.wrapper import ImageWrapper


# tree characters used by `print_summary`
_TREE = ("└──", "│  ", "├──", "   ")
# supported attachment file extensions
GEOJSON_SUFFIXES: tuple[str, ...] = (".json", ".geojson")
POINTS_SUFFIXES: tuple[str, ...] = (".csv", ".txt", ".tsv", ".parquet")


def _require_config_keys(config: dict[str, ty.Any], keys: tuple[str, ...], description: str) -> None:
    """Validate required keys in a loaded configuration dictionary."""
    for key in keys:
        if key not in config:
            raise ValueError(f"{description} missing '{key}' key.")


def _validate_single_mask_source(
    mask: PathLike | np.ndarray | None = None,
    mask_bbox: BoundingBox | tuple[int, int, int, int] | None = None,
    mask_polygon: Polygon | np.ndarray | None = None,
) -> None:
    """Validate that only one mask source is configured."""
    if sum(value is not None for value in (mask, mask_bbox, mask_polygon)) > 1:
        raise ValueError("Mask can only be specified using one of the three options: mask, mask_bbox, mask_polygon")


class Workflow:
    """Base class for all workflows."""

    CONFIG_NAME: str
    REGISTERED_CONFIG_NAME: str | None = None
    EXTENSION: str
    LEGACY_EXTENSIONS: tuple[str, ...] = ()

    log_file: Path | None = None
    _log_sink: int | None = None
    _name: str | None = None

    def __init__(
        self,
        name: str | None = None,
        output_dir: PathLike | None = None,
        project_dir: PathLike | None = None,
        cache: bool = True,
        merge: bool = False,
        log: bool = False,
        init: bool = True,
        **_kwargs: ty.Any,
    ):
        # setup project directory
        if project_dir:
            project_dir = Path(project_dir)
            if not project_dir.exists():
                project_dir = self._with_project_extension(project_dir)
            self.project_dir = project_dir.resolve()
            self.name = self.project_dir.stem
        else:
            if name is None:
                raise ValueError("Name must be provided.")
            if output_dir is None:
                raise ValueError("Output directory must be provided.")
            self.project_dir = self._with_project_extension(Path(output_dir) / name).resolve()
            self.name = self.format_project_name(name)
        if self.project_dir.suffix not in self.project_extensions():
            logger.warning(f"Project directory '{self.project_dir}' does not have the correct extension but that's ok.")
        self.cache_images = cache
        self.merge_images = merge

        # setup modalities
        self.modalities: dict[str, Modality] = {}
        self.attachment_images: dict[str, str] = {}
        self.attachment_shapes: dict[str, AttachedShapeOrPointDict] = {}
        self.attachment_points: dict[str, AttachedShapeOrPointDict] = {}
        self.merge_modalities: dict[str, list[str]] = {}  # TODO

        # setup cache directory
        if init:
            self.project_dir.mkdir(exist_ok=True, parents=True)
        if log and init:
            self.set_logger()

    @property
    def cache_dir(self) -> Path:
        """Return cache directory."""
        cache_dir = self.project_dir / "Cache"
        cache_dir.mkdir(exist_ok=True, parents=True)
        return cache_dir

    @property
    def is_registered(self) -> bool:
        """Check if the project has been registered."""
        raise NotImplementedError("Must implement method")

    @classmethod
    def from_path(cls, path: PathLike, on_error: OnError = "raise", **kwargs: ty.Any) -> ty.Self:
        """Initialize based on the project path.

        Parameters
        ----------
        path : PathLike
            Path to the project directory or to one of its configuration files.
        on_error : OnError
            How to handle missing modality paths when restoring the project.
        **kwargs
            Extra keyword arguments forwarded to `_load_project` (e.g. `quick` for `ElastixReg`).
        """
        from koyo.json import read_json_data

        path = Path(path)
        if not path.exists():
            raise ValueError(f"Path does not exist ({path}).")
        if path.is_file() and path.name in (cls.CONFIG_NAME, cls.REGISTERED_CONFIG_NAME):
            path = path.parent
        if not path.is_dir():
            raise ValueError("Path is not a directory.")
        config_path = path / cls.CONFIG_NAME
        if path.suffix not in cls.project_extensions() and not config_path.exists():
            raise ValueError(f"Path is not a valid {cls.__name__} project.")

        with MeasureTimer() as timer:
            config: dict = read_json_data(config_path) if config_path.exists() else {}
            if config:
                config = cls._update_config_on_load(config, path)
            obj = cls(project_dir=path, **config)
            obj._load_project(config_path.exists(), on_error=on_error, **kwargs)
        logger.trace(f"Restored from config in {timer()}")
        return obj

    @classmethod
    def _update_config_on_load(cls, config: dict, path: Path) -> dict:
        """Fill in missing or legacy keys of a configuration read by `from_path`."""
        if "name" not in config:
            config["name"] = path.stem
        return config

    def _load_project(self, has_config: bool, on_error: OnError = "raise", **kwargs: ty.Any) -> None:
        """Restore project state after `from_path` created the instance."""
        raise NotImplementedError("Must implement method")

    def print_summary(self, func: ty.Callable = logger.info) -> None:
        """Print summary about the project."""
        raise NotImplementedError("Must implement method")

    def _print_summary_header(self, func: ty.Callable) -> None:
        """Print the project name, directory and merge flag."""
        func(f"Project name: {self.name}")
        func(f"Project directory: {self.project_dir}")
        func(f"Merging images: {self.merge_images}")

    def _print_summary_modalities(self, func: ty.Callable) -> None:
        """Print information about the specified modalities."""
        elbow, pipe, tee, blank = _TREE
        func(f"Number of modalities: {len(self.modalities)}")
        n = len(self.modalities) - 1
        for i, modality in enumerate(self.modalities.values()):
            func(f" {elbow if i == n else tee}{modality.name} ({modality.path})")
            func(f" {pipe if i != n else blank}{tee}Preprocessing: {modality.preprocessing is not None}")
            func(f" {pipe if i != n else blank}{elbow}Export: {modality.export}")

    def _print_summary_attachments_and_merge(self, func: ty.Callable) -> None:
        """Print information about attachment images, shapes, points and merge modalities."""
        elbow, pipe, tee, blank = _TREE
        func(f"Number of attachment images: {len(self.attachment_images)}")
        n = len(self.attachment_images) - 1
        for i, (name, attach_to) in enumerate(self.attachment_images.items()):
            func(f" {elbow if i == n else tee}{name} ({attach_to})")

        for kind, attachments in (("shapes", self.attachment_shapes), ("points", self.attachment_points)):
            func(f"Number of attachment {kind}: {len(attachments)}")
            n = len(attachments) - 1
            for i, (name, attachment) in enumerate(attachments.items()):
                func(f" {elbow if i == n else tee}{name}")
                func(f" {pipe if i != n else blank}{tee}Attached to: {attachment['attach_to']}")
                func(f" {pipe if i != n else blank}{tee}Pixel size: {attachment['pixel_size']}")
                nn = len(attachment["files"]) - 1
                for j, file in enumerate(attachment["files"]):
                    func(f" {pipe if i != n else blank}{tee if j != nn else elbow}File: {file}")

        func(f"Number of merge modalities: {len(self.merge_modalities)}")
        n = len(self.merge_modalities) - 1
        for i, (name, merge_modalities) in enumerate(self.merge_modalities.items()):
            func(f" {elbow if i == n else tee}{name} ({merge_modalities})")

    def validate(self, allow_not_registered: bool = True, require_paths: bool = False) -> tuple[bool, list[str]]:
        """Perform several checks on the project."""
        raise NotImplementedError("Must implement method")

    def _validate_modality_paths(self) -> list[str]:
        """Check that modalities were added and that their paths exist, logging each result."""
        errors = []
        if not self.modalities:
            errors.append("❌ No modalities have been added.")
            logger.error(errors[-1])
        for modality in self.modalities.values():
            if isinstance(modality.path, (str, Path)) and not Path(modality.path).exists():
                errors.append(f"❌ Modality '{modality.name}' path '{modality.path}' does not exist.")
                logger.error(errors[-1])
            else:
                logger.success(f"✅ Modality '{modality.name}' exist.")
        return errors

    @staticmethod
    def _finalize_validation(errors: list[str]) -> tuple[bool, list[str]]:
        """Log the overall validation result and return `(is_valid, errors)`."""
        is_valid = not errors
        if not is_valid:
            errors.append("❌ Project configuration is invalid.")
            logger.error(errors[-1])
        else:
            logger.success("✅ Project configuration is valid.")
        return is_valid, errors

    def preview(self, **kwargs: ty.Any) -> None:
        """Preview registration."""

    def register(self, **kwargs: ty.Any) -> None:
        """Co-register images."""
        raise NotImplementedError("Must implement method")

    def write(self, **kwargs: ty.Any) -> list[Path] | None:
        """Export images after applying transformation."""
        raise NotImplementedError("Must implement method")

    def _get_config(self, **kwargs: ty.Any) -> dict:
        raise NotImplementedError("Must implement method")

    def _get_modalities_config(self) -> dict[str, dict]:
        """Return serialized modalities keyed by their name."""
        return {modality.name: modality.to_dict() for modality in self.modalities.values()}

    def _get_attachment_and_merge_config(self) -> dict[str, ty.Any]:
        """Return the serialized attachments and merge settings (empty collections are stored as None)."""
        return {
            "attachment_shapes": self.attachment_shapes or None,
            "attachment_points": self.attachment_points or None,
            "attachment_images": self.attachment_images or None,
            "merge": self.merge_images,
            "merge_images": self.merge_modalities or None,
        }

    def save(self, registered: bool = False, auto: bool = False, **kwargs: ty.Any) -> Path:
        """Save configuration to file.

        Parameters
        ----------
        registered : bool
            Save the registered configuration (`REGISTERED_CONFIG_NAME`) instead of the setup one (`CONFIG_NAME`).
        auto : bool
            Save to a new, time-stamped file instead of the default configuration file.
        """
        status = "registered" if registered is True else "setup"
        config = self._get_config(registered=registered)
        if auto:
            filename = f"{time.strftime('%Y%m%d-%H%M%S')}-{self.name}-configuration-{status}.json"
        else:
            filename = (self.REGISTERED_CONFIG_NAME if registered else None) or self.CONFIG_NAME
        path = self.project_dir / filename
        self.project_dir.mkdir(exist_ok=True, parents=True)
        self.write_config(path, config)
        logger.trace(f"Saved configuration to '{path}'.")
        return path

    def clear(self, **kwargs: ty.Any) -> None:
        """Clear all data from the project."""
        raise NotImplementedError("Must implement method")

    @classmethod
    def project_extensions(cls) -> tuple[str, ...]:
        """Return the default project directory extension followed by legacy extensions."""
        return (cls.EXTENSION, *cls.LEGACY_EXTENSIONS)

    @classmethod
    def _with_project_extension(cls, path: Path) -> Path:
        if path.suffix in cls.project_extensions():
            return path
        return path.with_suffix(cls.EXTENSION)

    @classmethod
    def format_project_name(cls, name: str) -> str:
        """Format project name so that it's properly formatted."""
        for extension in cls.project_extensions():
            if name.endswith(extension):
                return name.removesuffix(extension)
        return name

    @property
    def name(self) -> str:
        """Project name."""
        return self._name

    @name.setter
    def name(self, value: str) -> None:
        if self._name == value:
            return
        # if self.project_dir.exists():
        #     raise ValueError("Project directory already exists - cannot edit project name.")
        self._name = value

    @property
    def project_name(self) -> str:
        """Project name."""
        return self.project_dir.name

    @property
    def output_dir(self) -> Path:
        """Output directory."""
        return self.project_dir.parent

    @output_dir.setter
    def output_dir(self, value: PathLike) -> None:
        path = Path(value) / self.name
        if path.name == self.project_dir.stem and self.project_dir.suffix in self.project_extensions():
            path = path.with_name(self.project_dir.name)
        else:
            path = self._with_project_extension(path)
        # if self.project_dir.exists():
        #     raise ValueError("Project directory already exists - cannot edit project name.")
        self.project_dir = path.resolve()

    @property
    def log_dir(self) -> Path:
        """Log directory."""
        directory = self.project_dir / "Logs"
        directory.mkdir(exist_ok=True, parents=True)
        return directory

    @property
    def progress_dir(self) -> Path:
        """Results directory."""
        directory = self.project_dir / "Progress"
        directory.mkdir(exist_ok=True, parents=True)
        return directory

    @property
    def image_dir(self) -> Path:
        """Results directory."""
        directory = self.project_dir / "Images"
        directory.mkdir(exist_ok=True, parents=True)
        return directory

    def _get_source_files(self) -> set[Path]:
        """Return the resolved paths of the images, shapes and points used by the project; never overwritten."""
        sources = [modality.path for modality in self.modalities.values()]
        for attached in (*self.attachment_shapes.values(), *self.attachment_points.values()):
            sources.extend(attached["files"])
        return {Path(source).resolve() for source in sources}

    def _is_source_file(self, path: Path) -> bool:
        """Check whether an output would replace one of the files used by the project."""
        if not path.exists() or path.resolve() not in self._get_source_files():
            return False
        logger.warning(f"Not writing '{path}' as it would overwrite a source file.")
        return True

    def set_logger(self) -> None:
        """Setup logger."""
        import sys

        from koyo.logging import get_loguru_env, set_loguru_log

        from image2image_reg.utils.utilities import print_versions

        if self.log_file is None:
            n = len(list(self.log_dir.glob("*_log.txt")))
            ts = time.strftime("%Y%m%d-%H%M%S")
            self.log_file = self.log_dir / f"{str(n).zfill(3)}_{ts}_log.txt"
            _, level, enqueue, _ = get_loguru_env()
            self._log_sink = set_loguru_log(
                self.log_file,
                level=level,
                enqueue=enqueue,
                colorize=False,
                no_color=True,
                catch=True,
                diagnose=True,
                logger=logger,
                remove=False,
            )
            [logger.enable(module) for module in ("image2image_io", "image2image_reg", "koyo")]  # type: ignore
            logger.info(f"Setup logging to file - '{self.log_file!s}'")
            logger.trace(f"Executed command: {sys.argv}")
            print_versions()

    def get_modality(
        self,
        name: str | None = None,
        path: PathLike | None = None,
        name_or_path: PathLike | None = None,
    ) -> Modality | None:
        """Get modality."""
        for modality in self.modalities.values():
            if name and modality.name == str(name):
                return modality
            if path and modality.path == Path(path):
                return modality
            if name_or_path and (modality.name == str(name_or_path) or modality.path == Path(name_or_path)):
                return modality
        return None

    def get_wrapper(
        self,
        name: str | None = None,
        path: PathLike | None = None,
        name_or_path: PathLike | None = None,
    ) -> ImageWrapper | None:
        """Get modality."""
        from image2image_reg.wrapper import ImageWrapper

        modality = self.get_modality(name, path, name_or_path)
        if modality:
            return ImageWrapper(modality)
        return None

    def has_modality(
        self,
        name: str | None = None,
        path: PathLike | None = None,
        name_or_path: PathLike | None = None,
    ) -> bool:
        """Check whether modality has been previously added."""
        modality = self.get_modality(name, path, name_or_path)
        return modality is not None

    def rename_modality(self, old_name: str, new_name: str) -> None:
        """Rename modality."""
        if old_name not in self.modalities:
            raise ValueError(f"Modality '{old_name}' does not exist.")
        if new_name in self.modalities:
            raise ValueError(f"Modality '{new_name}' already exists.")
        # rename modalities
        self.modalities[old_name].name = new_name
        self.modalities[new_name] = self.modalities.pop(old_name)
        # rename attachment images
        attachment_images = deepcopy(self.attachment_images)
        for name, attach_to in self.attachment_images.items():
            if attach_to == old_name:
                attachment_images[name] = new_name
            if name == old_name:
                attachment_images[new_name] = attachment_images.pop(old_name)
        self.attachment_images = attachment_images
        # rename attachment shapes
        for _, shape_dict in self.attachment_shapes.items():
            if shape_dict["attach_to"] == old_name:
                shape_dict["attach_to"] = new_name
        # rename attachment points
        for _, points_dict in self.attachment_points.items():
            if points_dict["attach_to"] == old_name:
                points_dict["attach_to"] = new_name
        # rename merge modalities
        for merge_name, modalities in self.merge_modalities.items():
            self.merge_modalities[merge_name] = [new_name if name == old_name else name for name in modalities]
        logger.trace(f"Renamed modality '{old_name}' to '{new_name}'.")

    def is_attachment(self, modality: str) -> bool:
        """Check if modality is an attachment."""
        return modality in self.attachment_images

    def has_attachments(self, name: str | None = None) -> bool:
        """Return True if there are any attachments."""
        if name:
            return bool(
                self.get_attachment_list(name, "image")
                or self.get_attachment_list(name, "geojson")
                or self.get_attachment_list(name, "points")
            )
        return bool(self.attachment_images or self.attachment_shapes or self.attachment_points)

    def get_image_modalities(self, with_attachment: bool = True) -> list[str]:
        """Return list of image modalities."""
        images = []
        for modality in self.modalities.values():
            if not with_attachment and self.is_attachment(modality.name):
                continue
            images.append(modality.name)
        return images

    def get_attachment_list(self, attach_to: str, kind: ty.Literal["image", "geojson", "points"]) -> list[str]:
        """Return list of attachment(s)."""
        if kind == "image":
            return [name for name, attach_to_ in self.attachment_images.items() if attach_to_ == attach_to]
        if kind == "geojson":
            return [name for name, attach_to_ in self.attachment_shapes.items() if attach_to_["attach_to"] == attach_to]
        if kind == "points":
            return [name for name, attach_to_ in self.attachment_points.items() if attach_to_["attach_to"] == attach_to]
        raise ValueError(f"Invalid kind '{kind}' - expected 'image', 'geojson', 'points'.")

    def get_attachment_count(self, attach_to: str, kind: ty.Literal["image", "geojson", "points"] | str) -> int:
        """Get number of attachments of a certain kind fora specified attachment image."""
        return len(self.get_attachment_list(attach_to, kind))

    def auto_add_modality(
        self,
        name: str,
        path: PathLike,
        preprocessing: Preprocessing | None = None,
        mask: PathLike | None = None,
        mask_bbox: tuple[int, int, int, int] | None = None,
        export: Export | dict[str, ty.Any] | None = None,
        method: str | None = None,
        overwrite: bool = False,
        pixel_size: float | None = None,
    ) -> Modality:
        """Add modality, reading its pixel size (unless given) and channels from the image."""
        from image2image_io.readers import get_simple_reader, is_supported

        path = Path(path)
        if not path.exists():
            raise ValueError("Path does not exist.")
        if not is_supported(path):
            raise ValueError("Unsupported file format.")
        if name in self.modalities and not overwrite:
            raise ValueError(f"Modality name '{name}' already exists.")
        reader: BaseReader = get_simple_reader(path, init_pyramid=False)
        preprocessing_mask_polygon = preprocessing.mask_polygon if preprocessing else None
        _validate_single_mask_source(mask, mask_bbox, preprocessing_mask_polygon)
        if preprocessing:
            preprocessing.channel_names = reader.channel_names
            preprocessing.channel_indices = reader.channel_ids
            preprocessing.mask = mask
            preprocessing.mask_bbox = mask_bbox
            preprocessing.method = method

        return self.add_modality(
            name,
            path,
            pixel_size=pixel_size or reader.resolution or 1.0,
            channel_names=reader.channel_names,
            preprocessing=preprocessing,
            export=export,
            reader_kws=reader.reader_kws,
            overwrite=overwrite,
        )

    def add_modality(
        self,
        name: str,
        path: PathLike,
        pixel_size: float = 1.0,
        channel_names: list[str] | None = None,
        channel_colors: list[str] | None = None,
        preprocessing: Preprocessing | dict[str, ty.Any] | None = None,
        transform_mask: bool = True,
        mask: PathLike | np.ndarray | None = None,
        mask_bbox: tuple[int, int, int, int] | BoundingBox | None = None,
        mask_polygon: np.ndarray | Polygon | None = None,
        output_pixel_size: tuple[float, float] | None = None,
        export: Export | dict[str, ty.Any] | None = None,
        reader_kws: dict[str, ty.Any] | None = None,
        method: str | None = None,
        overwrite: bool = False,
        on_error: OnError = "raise",
    ) -> Modality:
        """Add modality."""
        from image2image_io.readers import is_supported

        if "initial" in name:
            raise ValueError("Sorry, the word 'initial' cannot be used in the modality name as it's reserved.")

        path = Path(path)
        if not path.exists() and on_error != "ignore":
            if on_error == "raise":
                raise ValueError("Path does not exist.")
            logger.warning(f"Path '{path}' does not exist.")
        if not is_supported(path, raise_on_error=on_error == "raise"):
            if on_error == "raise":
                raise ValueError("Unsupported file format.")
            logger.warning(f"Unsupported file format for path '{path}'.")
        if pixel_size <= 0:
            raise ValueError("Pixel size must be greater than 0.")
        if name in self.modalities and not overwrite:
            raise ValueError(f"Modality '{name}' name already exists.")
        if isinstance(preprocessing, dict):
            preprocessing = Preprocessing(**preprocessing)
        preprocessing_mask = preprocessing.mask if preprocessing else None
        preprocessing_mask_bbox = preprocessing.mask_bbox if preprocessing else None
        preprocessing_mask_polygon = preprocessing.mask_polygon if preprocessing else None
        _validate_single_mask_source(
            mask if mask is not None else preprocessing_mask,
            mask_bbox if mask_bbox is not None else preprocessing_mask_bbox,
            mask_polygon if mask_polygon is not None else preprocessing_mask_polygon,
        )
        if isinstance(mask, (str, Path)):
            mask = Path(mask)
            if not mask.exists():
                raise ValueError("Mask path does not exist.")
        if mask_bbox is not None:
            mask_bbox = _transform_to_bbox(mask_bbox)
        if mask_polygon is not None:
            mask_polygon = _transform_to_polygon(mask_polygon)
        if preprocessing:
            if preprocessing.mask is None and mask is not None:
                preprocessing.mask = mask
            if preprocessing.mask_bbox is None and mask_bbox is not None:
                preprocessing.mask_bbox = mask_bbox
            if preprocessing.mask_polygon is None and mask_polygon is not None:
                preprocessing.mask_polygon = mask_polygon
            # only apply the default when the caller did not explicitly set `transform_mask` on the preprocessing
            if "transform_mask" not in preprocessing.model_fields_set:
                preprocessing.transform_mask = transform_mask
            if preprocessing.method is None and method:
                preprocessing.method = method
        if isinstance(export, dict):
            export = Export(**export)
        if isinstance(output_pixel_size, (int, float)):
            output_pixel_size = (float(output_pixel_size), float(output_pixel_size))
        self.modalities[name] = Modality(
            name=name,
            path=path.resolve() if on_error == "raise" else path,
            pixel_size=pixel_size,
            channel_names=channel_names,
            channel_colors=channel_colors,
            preprocessing=preprocessing,
            output_pixel_size=output_pixel_size,
            export=export,
            reader_kws=reader_kws,
        )
        logger.trace(f"Added modality '{name}'.")
        return self.modalities[name]

    def remove_modality(self, name: str | None = None, path: PathLike | None = None) -> Modality | None:
        """Remove modality from the project."""
        modality = None
        if name is not None and name in self.modalities:
            modality = self.modalities.pop(name, None)
            logger.trace(f"Removed modality '{name}'.")
        elif path is not None:
            path = Path(path)
            for modality_ in self.modalities.values():
                if Path(modality_.path) == path:
                    modality = self.modalities.pop(modality_.name)
                    logger.trace(f"Removed modality '{modality.name}'.")
                    break
        # remove registration paths
        if modality:
            # remove attached images
            to_remove_attachment = []
            for attached, attach_to in self.attachment_images.items():
                if attach_to == modality.name:
                    self.remove_modality(name=attached, path=path)
                    to_remove_attachment.append(attached)
            [self.attachment_images.pop(name) for name in to_remove_attachment]
            # remove attached shapes
            to_remove_shapes = []
            for name, shapes_dict in self.attachment_shapes.items():
                if shapes_dict["attach_to"] == modality.name:
                    to_remove_shapes.append(name)
            [self.attachment_shapes.pop(name) for name in to_remove_shapes]
            # remove attached points
            to_remove_points = []
            for name, points_dict in self.attachment_points.items():
                if points_dict["attach_to"] == modality.name:
                    to_remove_points.append(name)
            [self.attachment_points.pop(name) for name in to_remove_points]
            # remove from merge modalities, dropping groups that become empty
            for merge_name in list(self.merge_modalities):
                modalities = [name for name in self.merge_modalities[merge_name] if name != modality.name]
                if modalities:
                    self.merge_modalities[merge_name] = modalities
                else:
                    self.merge_modalities.pop(merge_name)

            # sub-models handle this
            self._remove_modality(modality)
        if not modality:
            logger.warning("Could not find modality to remove.")
        return modality

    def _remove_modality(self, modality: Modality) -> None:
        """Remove modality, handled by sub-class."""

    def _resolve_auto_attachment_path(
        self,
        attach_to: str,
        name: str,
        path: PathLike | None,
        suffixes: tuple[str, ...] | None = None,
        fmt: str = "",
    ) -> Path:
        """Validate the path used by the `auto_add_attachment_*` methods.

        Parameters
        ----------
        attach_to : str
            Modality to which the attachment is attached; it must already exist.
        name : str
            Attachment name; when `path` is empty, the path of the modality with this name is used.
        path : PathLike | None
            Path to the attachment file.
        suffixes : tuple[str, ...], optional
            Allowed file extensions; any extension is allowed when None.
        fmt : str
            Format name used in the error message when the extension is not allowed.
        """
        from image2image_io.readers import is_supported

        if not path:
            if name not in self.modalities:
                raise ValueError(f"Modality '{name}' does not exist. Please add it first.")
            path = self.modalities[name].path

        path = Path(path)
        if not path.exists():
            raise ValueError("Path does not exist.")
        if not is_supported(path):
            raise ValueError("Unsupported file format.")
        if suffixes is not None and path.suffix not in suffixes:
            raise ValueError(f"Attachment must be in {fmt} format.")
        if attach_to not in self.modalities:
            raise ValueError("Modality does not exist. Please add it before trying to add an attachment.")
        return path

    def _resolve_attachment_files(
        self,
        attach_to: str,
        paths: PathLike | list[PathLike],
        suffixes: tuple[str, ...],
        fmt: str,
        kind: str,
    ) -> list[Path]:
        """Validate the attachment files and return them as resolved paths.

        Parameters
        ----------
        attach_to : str
            Modality to which the files are attached; it must already exist.
        paths : PathLike | list[PathLike]
            Path(s) to the attachment files.
        suffixes : tuple[str, ...]
            Allowed file extensions.
        fmt : str
            Format name used in the error message when the extension is not allowed.
        kind : str
            Kind of attachment used in the error message when the modality does not exist.
        """
        if attach_to not in self.modalities:
            raise ValueError(
                f"The specified modality '{attach_to}' does not exist. Please add it before adding attachment {kind}.",
            )
        if isinstance(paths, (str, Path)):
            paths = [paths]

        paths_: list[Path] = []
        for path in paths:
            path = Path(path)
            if not path.exists():
                raise ValueError(f"Path '{path}' does not exist.")
            if path.suffix not in suffixes:
                raise ValueError(f"Attachment must be in {fmt} format.")
            paths_.append(path.resolve())
        return paths_

    def _add_attachment_set(
        self,
        attachments: dict[str, AttachedShapeOrPointDict],
        kind: ty.Literal["shape", "points"],
        attach_to: str,
        name: str,
        paths: list[Path],
        pixel_size: float | None,
    ) -> None:
        """Add a set of shape or point files to `attachments`.

        Parameters
        ----------
        attachments : dict[str, AttachedShapeOrPointDict]
            Either `attachment_shapes` or `attachment_points`.
        kind : str
            Kind of the attachment set, used in messages.
        attach_to : str
            Image modality to which the files are attached.
        name : str
            Unique name identifier for the set.
        paths : list[Path]
            Validated attachment files; they are stored as strings.
        pixel_size : float, optional
            Spatial resolution of the data's associated image in units per px (i.e. 0.9 um / px). When None, the pixel
            size of the `attach_to` modality is used.
        """
        if pixel_size is None:
            pixel_size = self.modalities[attach_to].pixel_size
        if name in attachments:
            raise ValueError(f"{kind.capitalize()} set with name '{name}' already exists. Please use a different name.")
        attachments[name] = {
            "files": [str(p) for p in paths],
            "pixel_size": pixel_size,
            "attach_to": attach_to,
        }
        logger.trace(
            f"Added {kind} set '{name}' with {len(paths)} files, pixel size of {pixel_size:.3f}"
            f" and attached to {attach_to}.",
        )

    def auto_add_attachment_images(self, attach_to_modality: str, name: str, path: PathLike) -> None:
        """Add attachment image, reading its pixel size and channel names from the file."""
        from image2image_io.readers import get_simple_reader

        path = self._resolve_auto_attachment_path(attach_to_modality, name, path)
        reader: BaseReader = get_simple_reader(path, init_pyramid=False)
        self.add_attachment_images(attach_to_modality, name, path, reader.resolution, reader.channel_names)

    def remove_attachment_image(self, name: str) -> None:
        """Remove attachment data."""
        if name not in self.attachment_images:
            raise ValueError(f"Attachment image with name '{name}' does not exist.")
        self.attachment_images.pop(name)
        self.modalities.pop(name)
        logger.trace(f"Removed attachment image '{name}'.")

    def add_attachment_images(
        self,
        attach_to_modality: str,
        name: str,
        path: PathLike,
        pixel_size: float = 1.0,
        channel_names: list[str] | None = None,
        channel_colors: list[str] | None = None,
    ) -> None:
        """Images which are unregistered between modalities.

        These are transformed following the path of one of the graph's modalities.

        Parameters
        ----------
        attach_to_modality : str
            image modality to which the new image is attached
        name : str
            name of the added attachment image
        path : str
            path to the attachment modality, it will be imported and transformed without preprocessing
        pixel_size : float
            spatial resolution of attachment image data in units per px (i.e. 0.9 um / px)
        channel_names: List[str]
            names for the channels to go into the OME-TIFF
        channel_colors: List[str]
            channels colors for OME-TIFF (not implemented)
        """
        if attach_to_modality not in self.modalities:
            raise ValueError(
                f"The specified modality '{attach_to_modality}' does not exist. Please add it before adding attachment"
                f" images.",
            )
        path = Path(path)
        if self.has_modality(path=path):
            logger.warning(f"This image '{name}' is already present in the project.")
            return
        if not path.exists():
            raise ValueError(f"Path '{path}' does not exist.")
        self.add_modality(
            name,
            path.resolve(),
            pixel_size,
            channel_names=channel_names,
            channel_colors=channel_colors,
            overwrite=True,
        )
        self.attachment_images[name] = attach_to_modality
        logger.trace(f"Added attachment image '{name}' to '{attach_to_modality}'.")

    def auto_add_attachment_geojson(self, attach_to_modality: str, name: str, path: PathLike) -> None:
        """Add attachment GeoJSON file after validating it."""
        path = self._resolve_auto_attachment_path(attach_to_modality, name, path, GEOJSON_SUFFIXES, "GeoJSON")
        self.add_attachment_geojson(attach_to_modality, name, path)

    def remove_attachment_geojson(self, name: str) -> None:
        """Remove attachment data."""
        if name not in self.attachment_shapes:
            raise ValueError(f"Shape set with name '{name}' does not exist.")
        self.attachment_shapes.pop(name)
        logger.trace(f"Removed shape set '{name}'.")

    def add_attachment_geojson(
        self,
        attach_to: str,
        name: str,
        paths: PathLike | list[PathLike],
        pixel_size: float | None = None,
    ) -> None:
        """
        Add attached shapes.

        Parameters
        ----------
        attach_to : str
            image modality to which the shapes are attached
        name : str
            Unique name identifier for the shape set
        paths : list of file paths
            list of shape data in geoJSON format or list of dicts containing the following keys:
            "array" = np.ndarray of xy coordinates, "shape_type" = geojson shape type (Polygon, MultiPolygon, etc.),
            "shape_name" = class of the shape("tumor","normal",etc.)
        pixel_size : float, optional
            spatial resolution of shape data's associated image in units per px (i.e. 0.9 um / px)
        """
        paths_ = self._resolve_attachment_files(attach_to, paths, GEOJSON_SUFFIXES, "GeoJSON", "shapes")
        self._add_attachment_set(self.attachment_shapes, "shape", attach_to, name, paths_, pixel_size)

    def auto_add_attachment_points(
        self,
        attach_to: str,
        name: str,
        path: PathLike,
        pixel_size: float | None = None,
    ) -> None:
        """Add attachment points file after validating it."""
        path = self._resolve_auto_attachment_path(attach_to, name, path, POINTS_SUFFIXES, "Points")
        if pixel_size is None:
            pixel_size = self.modalities[attach_to].pixel_size
        self.add_attachment_points(attach_to, name, path, pixel_size)

    def remove_attachment_points(self, name: str) -> None:
        """Remove attachment data."""
        if name not in self.attachment_points:
            raise ValueError(f"Points set with name '{name}' does not exist.")
        self.attachment_points.pop(name)
        logger.trace(f"Removed points set '{name}'.")

    def add_attachment_points(
        self,
        attach_to: str,
        name: str,
        paths: PathLike | list[PathLike],
        pixel_size: float | None = None,
    ) -> None:
        """
        Add attached points.

        Parameters
        ----------
        attach_to : str
            image modality to which the points are attached
        name : str
            Unique name identifier for the points set
        paths : list of file paths
            list of point data files (.csv, .txt, .tsv or .parquet)
        pixel_size : float, optional
            spatial resolution of point data's associated image in units per px (i.e. 0.9 um / px)
        """
        paths_ = self._resolve_attachment_files(attach_to, paths, POINTS_SUFFIXES, "Points", "objects")
        self._add_attachment_set(self.attachment_points, "points", attach_to, name, paths_, pixel_size)

    def auto_add_merge_modalities(self, name: str):
        """Add merge modalities."""
        modalities = list(self.modalities.keys())
        self.add_merge_modalities(name, modalities)

    def add_merge_modalities(self, name: str, modalities: list[str]) -> None:
        """Add merge modality."""
        for modality in modalities:
            if modality not in self.modalities:
                raise ValueError(f"Modality '{modality}' does not exist. Please add it first.")
        self.merge_modalities[name] = modalities
        logger.trace(f"Added merge modality '{name}'. Going to merge: {self.merge_modalities[name]}")

    def run(self) -> None:
        """Execute workflow."""
        self.set_logger()
        self.register()
        self.preview()
        self.write()

    def _load_modalities_from_config(self, config: dict, on_error: OnError = "raise") -> None:
        with MeasureTimer() as timer:
            for name, modality in config["modalities"].items():
                if not Path(modality["path"]).exists() and on_error != "ignore":
                    if on_error == "raise":
                        raise ValueError(f"Modality path '{modality['path']}' does not exist.")
                    logger.warning(f"Modality path '{modality['path']}' does not exist.")
                preprocessing = modality.get("preprocessing", {})
                self.add_modality(
                    name=name,
                    path=modality["path"],
                    preprocessing=Preprocessing(**preprocessing) if preprocessing else None,
                    channel_names=modality.get("channel_names", None),
                    channel_colors=modality.get("channel_colors", None),
                    mask=modality.get("mask", None),
                    mask_bbox=modality.get("mask_bbox", None),
                    mask_polygon=modality.get("mask_polygon", None),
                    output_pixel_size=modality.get("output_pixel_size", None),
                    pixel_size=modality.get("pixel_size", 1.0),
                    transform_mask=preprocessing.get("transform_mask", False),
                    export=Export(**modality["export"]) if modality.get("export") else None,
                    on_error=on_error,
                )
            logger.trace(f"Loaded modalities in {timer()}")

    def _load_attachment_from_config(self, config: dict) -> None:
        # load attachment images
        with MeasureTimer() as timer:
            if config.get("attachment_images"):
                for name, attach_to in config["attachment_images"].items():
                    self.attachment_images[name] = attach_to
                    logger.trace(f"Added attachment image '{name}' attached to '{attach_to}'")
                logger.trace(f"Loaded attachment images in {timer(since_last=True)}")

            # shapes and points share the same layout; `legacy_key` is the old name of the "files" key
            for key, legacy_key, attachments, label in (
                ("attachment_shapes", "shape_files", self.attachment_shapes, "Shape"),
                ("attachment_points", "point_files", self.attachment_points, "Point"),
            ):
                if not config.get(key):
                    continue
                for name, attachment in config[key].items():
                    if legacy_key in attachment:
                        attachment["files"] = attachment.pop(legacy_key)
                    if "attach_to_modality" in attachment:
                        attachment["attach_to"] = attachment.pop("attach_to_modality")
                    _require_config_keys(attachment, ("files", "pixel_size", "attach_to"), f"{label} dict")
                    attachments[name] = attachment
                logger.trace(f"Loaded {key.replace('_', ' ')} in {timer(since_last=True)}")

    def _load_merge_from_config(self, config: dict) -> None:
        # load merge modalities
        with MeasureTimer() as timer:
            if config["merge_images"]:
                for name, merge_modalities in config["merge_images"].items():
                    self.merge_modalities[name] = merge_modalities
                logger.trace(f"Loaded merge modalities in {timer(since_last=True)}")

    @classmethod
    def read_config(cls, path: PathLike) -> dict:
        """Read config without instantiating class."""
        from koyo.json import read_json_data

        path = Path(path)
        if path.is_dir() and path.suffix in cls.project_extensions():
            path = path / cls.CONFIG_NAME
        elif path.is_file() and path.name == cls.CONFIG_NAME:
            path = path.parent / cls.CONFIG_NAME
        if not path.exists():
            raise ValueError(f"Could not find config file at '{path}'.")
        return read_json_data(path)

    @classmethod
    def write_config(cls, path: PathLike, config: dict) -> None:
        """Write config without instantiating class."""
        from koyo.json import write_json_data

        path = Path(path)
        if path.is_dir() and path.suffix in cls.project_extensions():
            path = path / cls.CONFIG_NAME
        elif path.is_file() and path.name == cls.CONFIG_NAME:
            path = path.parent / cls.CONFIG_NAME
        write_json_data(path, config)

    @classmethod
    def update_paths(
        cls,
        path: PathLike,
        source_dirs: PathLike | list[PathLike],
        recursive: bool = False,
    ) -> None:
        """Update source paths."""
        if isinstance(source_dirs, (str, Path)):
            source_dirs = [source_dirs]

        source_dirs = [Path(source_dir) for source_dir in source_dirs]
        config = cls.read_config(path)
        config["modalities"] = cls._update_modality_paths(config["modalities"], source_dirs, recursive)
        config["attachment_shapes"] = cls._update_attachment_paths(config["attachment_shapes"], source_dirs, recursive)
        config["attachment_points"] = cls._update_attachment_paths(config["attachment_points"], source_dirs, recursive)
        cls.write_config(path, config)

    @staticmethod
    def _update_modality_paths(
        config: dict[str, dict],
        source_dirs: list[Path],
        recursive: bool = False,
    ) -> dict:
        for modality in config.values():
            name = modality["name"]
            path = clean_path(modality["path"])
            if not path.exists():
                logger.trace(f"Path '{path}' does not exist for modality={name}.")
                for source_dir in source_dirs:
                    updated, new_path = _get_new_path(path, source_dir, recursive=recursive)
                    if updated:
                        modality["path"] = str(new_path)
                        logger.trace(f"Updated path for modality={name} to '{new_path}'.")
            else:
                logger.success(f"Path '{path}' exists for modality={name}.")
        return config

    @staticmethod
    def _update_attachment_paths(
        config: dict[str, AttachedShapeOrPointDict] | None,
        source_dirs: list[Path],
        recursive: bool = False,
    ) -> AttachedShapeOrPointDict | None:
        if not config:
            return config
        for attachment in config.values():
            for i, path in enumerate(attachment["files"]):
                path = clean_path(path)
                if not path.exists():
                    logger.trace(f"Path '{path}' does not exist for attachment={attachment}.")
                    for source_dir in source_dirs:
                        _updated, new_path = _get_new_path(path, source_dir, recursive=recursive)
                        if new_path.exists():
                            attachment["files"][i] = str(new_path)
                            logger.trace(f"Updated path for attachment={attachment} to '{new_path}'.")
                else:
                    logger.success(f"Path '{path}' exists for attachment={attachment}.")
        return config


def _get_new_path(path: Path, source_dir: Path, recursive: bool = False) -> tuple[bool, Path]:
    # check if the file exists in the source directory
    new_path = source_dir / path.name
    if new_path.exists():
        return True, new_path
    # check whether part of the source directory is in the rest of the path
    if source_dir.name in path.parts:
        for i, part in enumerate(path.parts):
            if part == source_dir.name:
                new_path = Path(source_dir).joinpath(*path.parts[i + 1 :])
                if new_path.exists():
                    return True, new_path
    if recursive:
        for sub_dir in source_dir.glob("*"):
            if sub_dir.is_dir():
                updated, new_path = _get_new_path(path, sub_dir, recursive=True)
                if updated:
                    return updated, new_path
    return False, path
