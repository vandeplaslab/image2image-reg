"""Valis interface, backed by the `image2image_valis` package."""

from __future__ import annotations

import typing as ty
from copy import deepcopy
from pathlib import Path

from koyo.json import read_json_data, write_json_data
from koyo.system import is_installed
from koyo.timer import MeasureTimer
from koyo.typing import PathLike
from loguru import logger
from tqdm import tqdm

from image2image_reg._typing import ValisRegConfig
from image2image_reg.enums import WriterMode
from image2image_reg.workflows._base import Workflow

if ty.TYPE_CHECKING:
    from image2image_valis.project import Project

    from image2image_reg.workflows.elastix import ElastixReg

logger = logger.bind(src="Valis")

HAS_VALIS = is_installed("image2image_valis")


def is_valis_enabled() -> bool:
    """Return True when Valis support is available, i.e. the `image2image-valis` package is installed."""
    return HAS_VALIS


class ValisDisabledError(ImportError):
    """Raised when Valis is used without `image2image-valis`; an ImportError, so callers trying each backend skip it."""


class ValisReg(Workflow):
    """Registration using Valis (the `image2image_valis` implementation)."""

    CONFIG_NAME = "valis.config.json"
    EXTENSION = ".valis"

    _registrar: Project | None = None

    def __init__(
        self,
        name: str | None = None,
        output_dir: PathLike | None = None,
        project_dir: PathLike | None = None,
        cache: bool = True,
        merge: bool = False,
        log: bool = False,
        init: bool = True,
        check_for_reflections: bool = False,
        non_rigid_registration: bool = False,
        micro_registration: bool = True,
        micro_registration_fraction: float = 0.125,
        feature_detector: str = "sensitive_vgg",
        feature_matcher: str = "RANSAC",
        non_rigid_method: str = "deepflow",
        **_kwargs: ty.Any,
    ):
        if not is_valis_enabled():
            raise ValisDisabledError(
                "Valis support needs the 'image2image-valis' package. Install it with 'image2image-reg[valis]'."
            )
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
        self._reference: str = None
        self.check_for_reflections: bool = check_for_reflections
        self.non_rigid_registration: bool = non_rigid_registration
        self.micro_registration: bool = micro_registration
        self.micro_registration_fraction: float = micro_registration_fraction
        self.feature_detector: str = feature_detector
        self.feature_matcher: str = feature_matcher
        self.non_rigid_method: str = non_rigid_method

    @property
    def is_registered(self) -> bool:
        """Check if the project has been registered."""
        from image2image_reg.valis.utilities import get_project_dir

        return (get_project_dir(self.project_dir) / "project.json").exists()

    @classmethod
    def from_path(
        cls,
        path: PathLike,
        raise_on_error: bool = True,
    ) -> ValisReg:
        """Initialize based on the project path."""
        path = Path(path)
        if not path.exists():
            raise ValueError(f"Path does not exist ({path}).")
        if path.is_file() and path.name == cls.CONFIG_NAME:
            path = path.parent
        if not path.is_dir():
            raise ValueError("Path is not a directory.")
        config_path = path / cls.CONFIG_NAME
        if not path.suffix == ".valis" and not config_path.exists():
            raise ValueError("Path is not a valid Valis project.")

        with MeasureTimer() as timer:
            config: dict | ValisRegConfig | None = None
            if config_path.exists() and config_path.exists():
                config = read_json_data(config_path)
            if config and "name" not in config:
                config["name"] = path.stem
            obj = cls(project_dir=path, **(config or {}))
            if config_path.exists():
                obj.load_from_i2valis(raise_on_error=raise_on_error)
        logger.trace(f"Restored from config in {timer()}")
        return obj

    def to_i2reg(self, output_dir: PathLike) -> ElastixReg:
        """Export to ElastixReg object."""
        from image2image_reg.workflows import ElastixReg

        return ElastixReg.from_valis(self, output_dir)

    @classmethod
    def from_wsireg(
        cls,
        obj: ElastixReg,
        output_dir: PathLike,
        check_for_reflections: bool = False,
        non_rigid_registration: bool = False,
        micro_registration: bool = True,
        micro_registration_fraction: float = 0.125,
        feature_detector: str = "sensitive_vgg",
        feature_matcher: str = "RANSAC",
        non_rigid_method: str = "deepflow",
    ) -> ValisReg:
        """Create Valis configuration from ElastixReg object."""
        valis = cls(
            obj.name,
            output_dir=output_dir,
            merge=obj.merge_images,
            check_for_reflections=check_for_reflections,
            non_rigid_registration=non_rigid_registration,
            micro_registration=micro_registration,
            micro_registration_fraction=micro_registration_fraction,
            feature_detector=feature_detector,
            feature_matcher=feature_matcher,
            non_rigid_method=non_rigid_method,
        )
        # add modalities
        for modality in obj.modalities.values():
            valis.modalities[modality.name] = deepcopy(modality)
            if valis.modalities[modality.name].preprocessing:
                valis.modalities[modality.name].preprocessing.method = "I2RegPreprocessor"

        # try to get reference
        references = []
        for _source, targets in obj.registration_paths.items():
            references.append(targets[-1])  # last node is the final target
        references = list(set(references))
        if references and len(references) == 1:
            reference = references[0]
            valis.set_reference(name=reference)

        # copy other attributes
        valis.attachment_images = deepcopy(obj.attachment_images)
        valis.attachment_shapes = deepcopy(obj.attachment_shapes)
        valis.attachment_points = deepcopy(obj.attachment_points)
        valis.merge_modalities = deepcopy(obj.merge_modalities)
        valis.save()
        return valis

    def load_from_i2valis(self, raise_on_error: bool = True) -> None:
        """Load data from image2image-reg project file."""
        config: ValisRegConfig = read_json_data(self.project_dir / self.CONFIG_NAME)
        name = config.get("name")
        if name != self.project_dir.stem:
            name = self.project_dir.stem
            logger.trace(f"Name in config does not match directory name. Using '{name}' instead.")
        # restore parameters
        self.name = name
        self.cache_images = config["cache_images"]
        self.merge_images = config["merge"]
        self.check_for_reflections = config["check_for_reflections"]
        self.non_rigid_registration = config["non_rigid_registration"]
        self.non_rigid_method = config.get("non_rigid_method", "deepflow")
        self.micro_registration = config["micro_registration"]
        self.micro_registration_fraction = config["micro_registration_fraction"]

        # add modality information
        self._load_modalities_from_config(config, raise_on_error)
        # load attachment images
        self._load_attachment_from_config(config)
        # load merge
        self._load_merge_from_config(config)
        self.set_reference(config["reference"])

    def print_summary(self, func: ty.Callable = logger.info) -> None:
        """Print summary about the project."""
        elbow, pipe, tee, blank = "└──", "│  ", "├──", "   "

        func(f"Project name: {self.name}")
        func(f"Project directory: {self.project_dir}")
        func(f"Merging images: {self.merge_images}")
        func(f"Feature detector: {self.feature_detector}")
        func(f"Feature matcher: {self.feature_matcher}")
        func(f"Check for reflections: {self.check_for_reflections}")
        func(f"Non-rigid registration: {self.non_rigid_registration}")
        func(f"Non-rigid method: {self.non_rigid_method}")
        func(f"Micro registration: {self.micro_registration}")
        func(f"Micro registration fraction: {self.micro_registration_fraction}")

        # func information about the specified modalities
        func(f"Number of modalities: {len(self.modalities)}")
        n = len(self.modalities) - 1
        for i, modality in enumerate(self.modalities.values()):
            func(f" {elbow if i == n else tee}{modality.name} ({modality.path})")
            func(f" {pipe if i != n else blank}{tee}Preprocessing: {modality.preprocessing is not None}")
            func(f" {pipe if i != n else blank}{elbow}Export: {modality.export}")

        # func information about attachment images
        func(f"Number of attachment images: {len(self.attachment_images)}")
        n = len(self.attachment_images) - 1
        for i, (name, attach_to) in enumerate(self.attachment_images.items()):
            func(f" {elbow if i == n else tee}{name} ({attach_to})")
        # func information about attachment shapes
        func(f"Number of attachment shapes: {len(self.attachment_shapes)}")
        n = len(self.attachment_shapes) - 1
        for i, (name, shape_dict) in enumerate(self.attachment_shapes.items()):
            func(f" {elbow if i == n else tee}{name} ({shape_dict})")
        # func information about attachment shapes
        func(f"Number of attachment points: {len(self.attachment_points)}")
        n = len(self.attachment_points) - 1
        for i, (name, shape_dict) in enumerate(self.attachment_points.items()):
            func(f" {elbow if i == n else tee}{name} ({shape_dict})")
        # func information about merge modalities
        func(f"Number of merge modalities: {len(self.merge_modalities)}")
        n = len(self.merge_modalities) - 1
        for i, (name, merge_modalities) in enumerate(self.merge_modalities.items()):
            func(f" {elbow if i == n else tee}{name} ({merge_modalities})")

    def validate(self, allow_not_registered: bool = True, require_paths: bool = False) -> tuple[bool, list[str]]:
        """Perform several checks on the project."""
        # check whether the paths are still where they were set up
        errors = []
        if not self.modalities:
            errors.append("❌ No modalities have been added.")
            logger.error(errors[-1])
        # check if the paths exist
        for modality in self.modalities.values():
            if isinstance(modality.path, (str, Path)) and not Path(modality.path).exists():
                errors.append(f"❌ Modality '{modality.name}' path '{modality.path}' does not exist.")
                logger.error(errors[-1])
            else:
                logger.success(f"✅ Modality '{modality.name}' exist.")

        # check if the reference exists
        if self.reference and not self.has_modality(name_or_path=self.reference):
            errors.append(f"❌ Reference modality '{self.reference}' not found.")
            logger.error(errors[-1])

        is_valid = not errors
        if not is_valid:
            errors.append("❌ Project configuration is invalid.")
            logger.error(errors[-1])
        else:
            logger.success("✅ Project configuration is valid.")
        return is_valid, errors

    def clear(
        self,
        cache: bool = True,
        valis: bool = False,
        image: bool = False,
        metadata: bool = False,
        clear_all: bool = False,
    ) -> None:
        """Clear existing data."""
        from image2image_reg.utils.utilities import _safe_delete
        from image2image_reg.valis.utilities import get_project_dir

        if clear_all:
            cache = image = valis = metadata = True

        # clear transformations, cache, images
        if cache:
            for file in self.cache_dir.glob("*"):
                _safe_delete(file)
            _safe_delete(self.cache_dir)

        if metadata:  # quality-control images and the summary table; the registration itself is kept
            directory = get_project_dir(self.project_dir) / "qc"
            for file in directory.glob("*"):
                _safe_delete(file)
            _safe_delete(directory)
            _safe_delete(get_project_dir(self.project_dir) / "summary.csv")

        if image:
            for file in self.image_dir.glob("*"):
                _safe_delete(file)
            _safe_delete(self.image_dir)

        if valis:
            directory = get_project_dir(self.project_dir)
            for file in directory.glob("*"):
                _safe_delete(file)
            _safe_delete(directory)
            self._registrar = None

    @property
    def filelist(self) -> list[PathLike]:
        """Return list of file paths."""
        from natsort import natsorted

        # get all modality paths
        modalities = self.get_image_modalities(with_attachment=False)
        filelist = []
        for modality_name in modalities:
            filelist.append(self.modalities[modality_name].path)

        # sort images
        filelist = natsorted(filelist)
        filelist = [Path(path) for path in filelist]
        for path in filelist:
            if not path.exists():
                raise ValueError(f"{path} does not exist.")
        return filelist

    def set_reference(self, name: str | None = None, path: str | None = None) -> None:
        """Set reference image."""
        if not name and not path:
            self._reference = None
        else:
            # modality paths are stored resolved, so resolve relative/symlinked paths before comparing
            modality = self.get_modality(name, Path(path).resolve() if path else None)
            if not modality:
                raise ValueError(f"Modality {name or path} not found.")
            if not modality.path.exists():
                raise ValueError(f"Path {modality.path} does not exist.")
            self._reference = modality.name
        logger.trace(f"Set reference image to '{self._reference}'.")

    @property
    def reference(self) -> str | None:
        """Get reference image."""
        reference = self._reference
        if reference:
            if Path(reference).exists():
                reference = self.get_modality(name_or_path=reference).name
            modality = self.get_modality(reference)
            if not modality:
                raise ValueError(f"Modality {reference} not found.")
            reference = modality.name
        return reference

    @property
    def reference_path(self) -> PathLike | None:
        """Get reference image path."""
        reference = self.reference
        if reference:
            return self.modalities[reference].path
        return None

    @property
    def registrar(self) -> Project | None:
        """Return the registered `image2image_valis` project, or None when the project is not registered."""
        if self._registrar is None:
            from image2image_reg.valis.utilities import load_project

            self._registrar = load_project(self.project_dir)
            if self._registrar is not None:
                logger.trace(f"Loaded registration from '{self._registrar.directory}'.")
                self._update_slide_paths(self._registrar)
        return self._registrar

    def _update_slide_paths(self, project: Project) -> None:
        """Point slides whose image was moved after the registration to the current path of their modality."""
        from image2image_valis.errors import ProjectError

        from image2image_reg.valis.utilities import get_slide_name

        for name in self.get_image_modalities(with_attachment=False):
            path = Path(self.modalities[name].path)
            slide = get_slide_name(path)
            if slide not in project.names or not path.exists():
                continue
            try:
                project.slide_path(slide)
            except ProjectError:
                logger.info(f"Image of '{slide}' was moved; using '{path}'.")
                project.slide(slide).path_absolute = str(path.resolve())

    def _mergeable_groups(self, as_uint8: bool | None = None) -> dict[str, list[str]]:
        """Return the merge groups that can be written: registered image modalities sharing one data type.

        With `as_uint8`, all images are converted to uint8 so their data types can differ.
        """
        from image2image_reg.valis.utilities import open_modality_reader

        registered = set(self.get_image_modalities(with_attachment=False))
        groups: dict[str, list[str]] = {}
        for merge_name, names in self.merge_modalities.items():
            not_registered = [name for name in names if name not in registered]
            if not_registered:
                logger.warning(
                    f"Cannot merge '{merge_name}': {not_registered} are not registered image modalities"
                    " (attachment images cannot be merged in the Valis workflow)."
                )
                continue
            dtypes = set()
            for name in names:
                reader = open_modality_reader(self.modalities[name])
                dtypes.add(str(reader.dtype))
                reader.close()
            if len(dtypes) > 1 and not as_uint8:
                logger.warning(f"Cannot merge '{merge_name}': the images have different data types {sorted(dtypes)}.")
                continue
            groups[merge_name] = list(names)
        return groups

    def register(self, **kwargs: ty.Any) -> None:
        """Co-register images."""
        from image2image_reg.valis.utilities import (
            build_settings,
            get_processor,
            get_project_dir,
            get_slide_name,
            open_modality_reader,
            require_image2image_valis,
            run_micro_registration,
        )

        require_image2image_valis()
        from image2image_valis.pipeline import register, write_qc

        if self.registrar is not None:
            logger.info(f"Project is already registered ('{self._registrar.directory}').")
            return

        filelist = self.filelist
        logger.info(f"Filelist has {len(filelist)} images.")
        reference = self.reference_path
        logger.info(f"Reference image: {reference}")
        logger.info(f"Check for reflections: {self.check_for_reflections}")
        logger.info(f"Non-rigid registration: {self.non_rigid_registration} ({self.non_rigid_method})")
        logger.info(f"Micro-registration: {self.micro_registration}; fraction: {self.micro_registration_fraction}")

        modality_by_path = {
            Path(self.modalities[name].path).resolve(): self.modalities[name]
            for name in self.get_image_modalities(with_attachment=False)
        }
        readers = [open_modality_reader(modality_by_path[Path(path).resolve()]) for path in filelist]
        with MeasureTimer() as main_timer:
            try:
                processors = {}
                for path, reader in zip(filelist, readers, strict=True):
                    modality = modality_by_path[Path(path).resolve()]
                    processor = get_processor(modality.preprocessing, reader.is_rgb, reader.channel_names)
                    if processor is not None:
                        processors[get_slide_name(path)] = processor
                settings = build_settings(
                    feature_detector=self.feature_detector,
                    feature_matcher=self.feature_matcher,
                    reference=get_slide_name(reference) if reference else None,
                    check_for_reflections=self.check_for_reflections,
                    non_rigid=self.non_rigid_registration,
                    slide_processors=processors,
                    non_rigid_method=self.non_rigid_method,
                )
                with MeasureTimer() as timer:
                    project = register(readers, get_project_dir(self.project_dir), settings, name=self.name)
                logger.info(f"Registered low-res images in {timer()}")
            finally:
                for reader in readers:
                    reader.close()

            if self.micro_registration:
                run_micro_registration(project, self.micro_registration_fraction, self.non_rigid_registration)

            try:
                with MeasureTimer() as timer:
                    write_qc(project)
                logger.info(f"Exported overlap images in {timer()}")
            except Exception as exc:
                logger.exception(f"Failed to export overlap images: {exc}.")
            self._registrar = project
        logger.info(f"Completed registration in {main_timer()}")

    def write(
        self,
        n_parallel: int = 1,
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
        rename: bool = False,
        clip: str = "ignore",
        overwrite: bool = False,
        write_native_resolution: bool = False,
        **kwargs: ty.Any,
    ) -> list | None:
        """Export images after applying transformation.

        Images are always written as OME-TIFF. All image modalities are registered, so `write_not_registered` has
        nothing to write. `clip` (`ignore`, `clip`, `remove` or `part-remove`) sets what happens to attached points and
        shapes outside of the registered image. `write_native_resolution` also writes the registered images at the
        pixel size of their source image. `as_uint8` rescales each channel to 0-255 to reduce the size of the files.
        """
        if not self.registrar:
            raise ValueError("Registrar not found. Please register first.")
        if not fmt.startswith("ome-tiff"):
            logger.warning(f"Output format '{fmt}' is not supported by the Valis workflow; writing OME-TIFF.")
        if write_attached:
            write_attached_images = write_attached_points = write_attached_shapes = True

        if n_parallel is None or n_parallel < 1:
            n_parallel = 1

        merge_groups = self._mergeable_groups(as_uint8) if write_merged and self.merge_modalities else {}
        # only skip images whose merge can be written, otherwise they would be lost
        merged = {name for names in merge_groups.values() for name in names} if remove_merged else set()

        paths = []
        # export registered images
        if write_registered:
            paths.extend(
                self._export_registered_images(
                    fmt=fmt,
                    tile_size=tile_size,
                    as_uint8=as_uint8,
                    rename=rename,
                    overwrite=overwrite,
                    exclude=merged,
                    write_native_resolution=write_native_resolution,
                ),
            )

        # export attachment modalities
        if write_attached_shapes:
            paths.extend(self._export_attachment_shapes(n_parallel=n_parallel, clip=clip, overwrite=overwrite))
        if write_attached_points:
            paths.extend(self._export_attachment_points(n_parallel=n_parallel, clip=clip, overwrite=overwrite))
        if write_attached_images:
            paths.extend(
                self._export_attachment_images(
                    fmt=fmt,
                    tile_size=tile_size,
                    as_uint8=as_uint8,
                    rename=rename,
                    overwrite=overwrite,
                ),
            )
        if merge_groups:
            paths.extend(
                self._export_merged_images(merge_groups, tile_size=tile_size, as_uint8=as_uint8, overwrite=overwrite)
            )
        return paths

    def _export_registered_images(
        self,
        fmt: str | WriterMode = "ome-tiff",
        tile_size: int = 512,
        as_uint8: bool | None = None,
        rename: bool = False,
        overwrite: bool = False,
        exclude: ty.Collection[str] = (),
        write_native_resolution: bool = False,
    ) -> list[Path]:
        from image2image_reg.valis.transform import transform_registered_image

        path_to_name_map = {Path(modality.path): modality.name for modality in self.modalities.values()}
        names = [name for name in self.get_image_modalities(with_attachment=False) if name not in exclude]
        if not names:
            return []

        with MeasureTimer() as timer:
            paths = transform_registered_image(
                self.registrar,
                self.image_dir,
                non_rigid=self.non_rigid_registration,
                as_uint8=as_uint8,
                tile_size=tile_size,
                overwrite=overwrite,
                path_to_name_map=path_to_name_map,
                rename=rename,
                paths=[self.modalities[name].path for name in names],
                write_native_resolution=write_native_resolution,
                protected=self._get_source_files(),
            )
        if paths:
            logger.info(f"Exported registered images in {timer()}")
        return paths

    def _export_merged_images(
        self,
        groups: dict[str, list[str]],
        tile_size: int = 512,
        as_uint8: bool | None = None,
        overwrite: bool = False,
    ) -> list[Path]:
        from image2image_reg.valis.transform import merge_registered_images

        paths = []
        with MeasureTimer() as timer:
            for merge_name, names in groups.items():
                filename = "merged-registered" if self.name == merge_name else f"{merge_name}_merged-registered"
                output_path = self.image_dir / f"{filename}.ome.tiff"
                if output_path.exists() and not overwrite:
                    logger.trace(f"File {output_path} already exists. Moving on...")
                    continue
                if self._is_source_file(output_path):
                    continue
                paths.append(
                    merge_registered_images(
                        self.registrar,
                        output_path,
                        [self.modalities[name].path for name in names],
                        non_rigid=self.non_rigid_registration,
                        tile_size=tile_size,
                        as_uint8=as_uint8,
                        overwrite=overwrite,
                    )
                )
        if paths:
            logger.info(f"Exported merged images in {timer()}")
        return paths

    def _export_attachment_shapes(
        self, n_parallel: int = 1, clip: str = "ignore", overwrite: bool = False
    ) -> list[Path]:
        from image2image_reg.valis.transform import transform_attached_shapes

        paths = []
        if not self.attachment_shapes:
            return paths
        # export attachment modalities
        with MeasureTimer() as timer:
            for _name, attached_dict in tqdm(self.attachment_shapes.items(), desc="Exporting attachment shapes..."):
                attached_to = attached_dict["attach_to"]
                # get pixel size - if the pixel size is not 1.0, then data is in index, otherwise physical coordinates
                source_pixel_size = attached_dict["pixel_size"]  # source pixel size
                attach_to_modality = self.modalities[attached_to]

                paths_ = transform_attached_shapes(
                    self.registrar,
                    attach_to_modality.path,  # type: ignore[arg-type]
                    attached_dict["files"],
                    output_dir=self.image_dir,
                    source_pixel_size=source_pixel_size,
                    clip=clip,
                    overwrite=overwrite,
                    protected=self._get_source_files(),
                    non_rigid=self.non_rigid_registration,
                )
                paths.extend(paths_)
        if paths:
            logger.info(f"Exported attached shapes in {timer()}")
        return paths

    def _export_attachment_points(
        self, n_parallel: int = 1, clip: str = "ignore", overwrite: bool = False
    ) -> list[Path]:
        from image2image_reg.valis.transform import transform_attached_points

        paths = []
        if not self.attachment_points:
            return paths
        # export attachment modalities
        with MeasureTimer() as timer:
            for _name, attached_dict in tqdm(self.attachment_points.items(), desc="Exporting attachment shapes..."):
                attached_to = attached_dict["attach_to"]
                # get pixel size - if the pixel size is not 1.0, then data is in index, otherwise physical coordinates
                source_pixel_size = attached_dict["pixel_size"]
                attach_to_modality = self.modalities[attached_to]

                paths_ = transform_attached_points(
                    self.registrar,
                    attach_to_modality.path,  # type: ignore[arg-type]
                    attached_dict["files"],
                    output_dir=self.image_dir,
                    source_pixel_size=source_pixel_size,
                    clip=clip,
                    overwrite=overwrite,
                    protected=self._get_source_files(),
                    non_rigid=self.non_rigid_registration,
                )
                paths.extend(paths_)
        if paths:
            logger.info(f"Exported attached points in {timer()}")
        return paths

    def _export_attachment_images(
        self,
        fmt: str | WriterMode = "ome-tiff",
        tile_size: int = 512,
        as_uint8: bool | None = None,
        rename: bool = False,
        overwrite: bool = False,
    ) -> list[Path]:
        from image2image_reg.valis.transform import transform_attached_image

        # export attached images to OME-TIFFs
        paths = []
        if not self.attachment_images:
            return paths

        path_to_name_map = {Path(modality.path): modality.name for modality in self.modalities.values()}
        with MeasureTimer() as timer:
            attached_images_ = self.attachment_images
            # create mapping of attached_to and images that should be transformed
            attached_images = {}
            for src_name, attached_to in attached_images_.items():
                if attached_to not in attached_images:
                    attached_images[attached_to] = []
                attached_images[attached_to].append(self.modalities[src_name].path)

            names = list(attached_images.keys())
            for name in names:
                attached_images[name] = list(set(attached_images[name]))
                logger.trace(f"Exporting {len(attached_images[name])} images attached to '{name}'")

            for attached_to, sources in attached_images.items():
                attached_to_modality = self.modalities[attached_to]
                paths_ = transform_attached_image(
                    self.registrar,
                    attached_to_modality.path,  # type: ignore[arg-type]
                    sources,
                    self.image_dir,
                    as_uint8=as_uint8,
                    tile_size=tile_size,
                    overwrite=overwrite,
                    path_to_name_map=path_to_name_map,
                    rename=rename,
                    non_rigid=self.non_rigid_registration,
                    protected=self._get_source_files(),
                )
                paths.extend(paths_)
        if paths:
            logger.info(f"Exported attached images in {timer()}")
        return paths

    def _get_config(self, **kwargs: ty.Any) -> dict:
        """Get configuration."""
        modalities_out: dict[str, dict] = {}
        for modality in self.modalities.values():
            modalities_out[modality.name] = modality.to_dict()

        # write config
        config: ValisRegConfig = {
            "schema_version": "1.0",
            "name": self.name,
            "cache_images": self.cache_images,
            "reference": self.reference,
            "check_for_reflections": self.check_for_reflections,
            "non_rigid_registration": self.non_rigid_registration,
            "non_rigid_method": self.non_rigid_method,
            "micro_registration": self.micro_registration,
            "micro_registration_fraction": self.micro_registration_fraction,
            "feature_detector": self.feature_detector,
            "feature_matcher": self.feature_matcher,
            "modalities": modalities_out,
            "attachment_shapes": self.attachment_shapes if len(self.attachment_shapes) > 0 else None,
            "attachment_points": self.attachment_points if len(self.attachment_points) > 0 else None,
            "attachment_images": self.attachment_images if len(self.attachment_images) > 0 else None,
            "merge": self.merge_images,
            "merge_images": self.merge_modalities if len(self.merge_modalities) > 0 else None,
        }
        return config

    def save(self) -> Path:
        """Save configuration to file."""
        config = self._get_config()
        filename = self.CONFIG_NAME
        path = self.project_dir / filename
        self.project_dir.mkdir(exist_ok=True, parents=True)
        write_json_data(path, config)
        logger.trace(f"Saved configuration to '{path}'.")
        return path


def get_config(
    config: dict[str, str] | PathLike,
) -> dict[str, str]:
    """Get configuration."""
    if isinstance(config, (str, Path)):
        config = Path(config)
        if not config.exists():
            raise ValueError(f"{config} does not exist.")
        config = read_json_data(config)
        if not isinstance(config, dict):
            raise ValueError(f"{config} is not a dictionary.")
    return parse_config(config)


def parse_config(config: dict[str, ty.Any]) -> dict[str, ty.Any]:
    """Parse configuration."""
    if not config:
        raise ValueError("Configuration is empty.")
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a dictionary.")
    if "project_name" not in config:
        raise ValueError("Project name not found in configuration.")
    if "filelist" not in config:
        raise ValueError("Filelist not found in configuration.")
    if not isinstance(config["filelist"], list):
        raise ValueError("Filelist must be a list.")
    if not config["filelist"]:
        raise ValueError("Filelist is empty.")

    # validate channel_kws: {name: [method, kws]}
    for name, kws in config.get("channel_kws", {}).items():
        if not isinstance(kws, list):
            raise ValueError(f"Channel keyword arguments for {name} must be a list.")
        if len(kws) != 2:
            raise ValueError(f"Channel keyword arguments for {name} must have 2 elements.")
    return config


def valis_init_configuration(
    project_name: str,
    output_dir: PathLike,
    filelist: list[PathLike],
    reference: PathLike | None = None,
    check_for_reflections: bool = True,
    micro_reg_fraction: float = 0.125,
    non_rigid_reg: bool = False,
    micro_reg: bool = False,
    feature_detector: str = "sensitive_vgg",
    feature_matcher: str = "RANSAC",
    non_rigid_method: str = "deepflow",
):
    """Create Valis configuration."""
    from natsort import natsorted, ns

    from image2image_reg.valis.utilities import (
        get_feature_detector_str,
        get_preprocessing_for_path,
        get_slide_name,
    )

    logger.info(f"Creating configuration for '{project_name}' in '{output_dir}'")

    output_dir = Path(output_dir)
    # sort by name but ensure that its correctly rendered when not taking upper case into consideration
    filelist = natsorted(filelist, alg=ns.IGNORECASE)
    filelist = [Path(path).resolve() for path in filelist]
    for path in filelist:
        if not path.exists():
            raise ValueError(f"{path} does not exist.")
    logger.info(f"Filelist has {len(filelist)} images.")

    if reference:
        reference = Path(reference)
        if not reference.exists():
            raise ValueError(f"{reference} does not exist.")
        if reference not in filelist:
            raise ValueError(f"{reference} not in filelist.")
    logger.info(f"Reference image: {reference}")

    feature_detector = get_feature_detector_str(feature_detector)

    channel_kws = {}
    for path in filelist:
        name = get_slide_name(path)
        channel_kws[name] = get_preprocessing_for_path(path)
        logger.trace(f"Preprocessing for {name}: {channel_kws[name]}")

    attachment_images = {}
    attachment_shapes = {}
    attachment_points = {}
    for path in filelist:
        name = get_slide_name(path)
        attachment_images[name] = []
        attachment_shapes[name] = []
        attachment_points[name] = []

    config = {
        "project_name": project_name,
        "filelist": [str(path) for path in filelist],
        "reference": str(reference) if reference else None,
        "channel_kws": channel_kws,
        "check_for_reflections": check_for_reflections,
        "non_rigid_reg": non_rigid_reg,
        "micro_reg": micro_reg,
        "micro_reg_fraction": micro_reg_fraction,
        "feature_detector": feature_detector,
        "feature_matcher": feature_matcher,
        "non_rigid_method": non_rigid_method,
        "attachment_images": attachment_images,
        "attachment_shapes": attachment_shapes,
        "attachment_points": attachment_points,
    }

    filename = output_dir / f"{project_name}.valis.json"
    write_json_data(filename, config, check_existing=False)
    logger.info(f"Configuration saved to '{filename}'")


def valis_registration_from_config(config: PathLike, output_dir: PathLike) -> None:
    """Valis registration from config."""
    config = get_config(config)
    return valis_registration(output_dir=output_dir, **config)


def valis_registration(
    project_name: str,
    filelist: list[PathLike],
    reference: PathLike | None,
    output_dir: PathLike,
    channel_kws: dict[str, list] | None = None,
    check_for_reflections: bool = True,
    micro_reg_fraction: float = 0.25,
    non_rigid: bool = False,
    micro_reg: bool = False,
    feature_detector: str = "sensitive_vgg",
    feature_matcher: str = "RANSAC",
    non_rigid_method: str = "deepflow",
    **kwargs: ty.Any,
) -> None:
    """Valis-based registration of a list of images (the `simple-valis` workflow).

    The registration is saved to `<output_dir>/<project_name>/data` and the registered images are written to
    `<output_dir>/<project_name>/registered`. `channel_kws` maps slide names to `[method, kws]`; `kws` are only used
    by `I2RegPreprocessor`.
    """
    from natsort import natsorted

    from image2image_reg.models import Preprocessing
    from image2image_reg.valis.transform import transform_attached_image, transform_registered_image
    from image2image_reg.valis.utilities import (
        build_settings,
        get_processor,
        get_project_dir,
        get_slide_name,
        load_project,
        require_image2image_valis,
        run_micro_registration,
    )

    require_image2image_valis()
    from image2image_valis.io import get_reader
    from image2image_valis.pipeline import register

    output_dir = Path(output_dir)
    # configuration files written by `valis_init_configuration` use `non_rigid_reg`
    non_rigid = kwargs.pop("non_rigid_reg", non_rigid)
    attached_images = kwargs.pop("attachment_images", None) or {}
    for key in ("attachment_shapes", "attachment_points"):
        if any((kwargs.pop(key, None) or {}).values()):  # the configuration lists an empty list per slide
            logger.warning(f"'{key}' are not transformed by the simple Valis workflow.")
    if kwargs:
        logger.warning(f"Unused keyword arguments: {kwargs}")

    filelist = natsorted(filelist)
    filelist = [Path(path) for path in filelist]
    for path in filelist:
        if not path.exists():
            raise ValueError(f"{path} does not exist.")
    logger.info(f"Filelist has {len(filelist)} images.")

    if reference:
        reference = Path(reference)
        if not reference.exists():
            raise ValueError(f"{reference} does not exist.")
        if reference not in filelist:
            raise ValueError(f"{reference} not in filelist.")
    logger.info(f"Reference image: {reference}")

    project_dir = output_dir / project_name
    with MeasureTimer() as main_timer:
        project = load_project(project_dir)
        if project is None:
            readers = [get_reader(path) for path in filelist]
            try:
                processors = {}
                for path, reader in zip(filelist, readers, strict=True):
                    name = get_slide_name(path)
                    method, kws = (channel_kws or {}).get(name, (None, {}))
                    if method in ("I2RegPreprocessor", "i2r"):
                        preprocessing = Preprocessing(method=method, **kws)
                    else:
                        if kws:
                            logger.warning(f"Parameters {list(kws)} of '{method}' are not used by image2image-valis.")
                        preprocessing = Preprocessing(method=method)
                    processor = get_processor(preprocessing, reader.is_rgb, reader.channel_names)
                    if processor is not None:
                        processors[name] = processor
                settings = build_settings(
                    feature_detector=feature_detector,
                    feature_matcher=feature_matcher,
                    reference=get_slide_name(reference) if reference else None,
                    check_for_reflections=check_for_reflections,
                    non_rigid=non_rigid,
                    slide_processors=processors,
                    non_rigid_method=non_rigid_method,
                )
                with MeasureTimer() as timer:
                    project = register(readers, get_project_dir(project_dir), settings, name=project_name)
                logger.info(f"Registered low-res images in {timer()}")
            finally:
                for reader in readers:
                    reader.close()

            if micro_reg:
                run_micro_registration(project, micro_reg_fraction, non_rigid)

        # export images to OME-TIFFs
        with MeasureTimer() as timer:
            registered_dir = project_dir / "registered"
            registered_dir.mkdir(exist_ok=True, parents=True)
            transform_registered_image(project, registered_dir, non_rigid=non_rigid)
        logger.info(f"Exported registered images in {timer()}")

        # export attached images to OME-TIFFs
        with MeasureTimer() as timer:
            path_by_name = {get_slide_name(path): path for path in filelist}
            for src_name, attachments in attached_images.items():
                if attachments:
                    transform_attached_image(project, path_by_name[src_name], attachments, registered_dir)
        logger.info(f"Exported attached images in {timer()}")
    logger.info(f"Completed registration in {main_timer()}")
