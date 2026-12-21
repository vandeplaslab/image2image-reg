"""Tests for the VALIS workflow backed by `image2image_valis`."""

from __future__ import annotations

import sys
import typing as ty
from pathlib import Path

import numpy as np
import pytest

from image2image_reg.models import Preprocessing
from image2image_reg.valis.utilities import get_crop, get_extractor, get_matcher, get_processor

if ty.TYPE_CHECKING:
    from image2image_valis.transform import Affine

SHAPE = (600, 700)
PIXEL_SIZE = 2.0


@pytest.fixture
def warnings_log() -> list[str]:
    """Collect loguru warnings."""
    from loguru import logger

    messages: list[str] = []
    logger.enable("image2image_reg")
    handler_id = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    yield messages
    logger.remove(handler_id)
    logger.disable("image2image_reg")


@pytest.mark.parametrize(
    ("detector", "expected"),
    [
        ("vgg", ("brisk_vgg", {})),
        ("svgg", ("brisk_vgg", {"detector_params_override": {"thresh": 5}})),
        ("very_sensitive_vgg", ("brisk_vgg", {"detector_params_override": {"thresh": 2}})),
        ("orb_vgg", ("orb_vgg", {})),
        ("orb", ("orb", {})),
        ("akaze", ("akaze", {})),
        ("disk", ("disk", {})),
        ("DeDoDeFD", ("dedode", {})),
    ],
)
def test_get_extractor(detector: str, expected: tuple[str, dict]) -> None:
    assert get_extractor(detector) == expected


@pytest.mark.parametrize("detector", ["skcensure", "super_point"])
def test_get_extractor_unsupported_warns(detector: str, warnings_log: list[str]) -> None:
    assert get_extractor(detector) == ("brisk_vgg", {})
    assert any("not available in image2image-valis" in message for message in warnings_log)


def test_get_extractor_unknown_raises() -> None:
    with pytest.raises(ValueError, match="not found"):
        get_extractor("unknown")


def test_get_matcher(warnings_log: list[str]) -> None:
    assert get_matcher("RANSAC") == (None, {})
    assert get_matcher("GMS") == ("brisk_vgg", {"filter_method": "GMS", "cross_check": False})
    params = {"detector_params_override": {"thresh": 5}}
    assert get_matcher("gms", "brisk_vgg", params)[1]["extractor_params"] == params
    assert get_matcher("lightglue_disk") == ("lightglue_disk", {})
    assert get_matcher("LIGHTGLUE_DEDODE") == ("lightglue_dedode", {})
    assert get_matcher("superglue") == ("superglue", {})
    assert get_matcher("super_glue") == ("superglue", {})
    assert not warnings_log
    assert get_matcher("super_point") == (None, {})
    assert get_matcher("gms", "disk") == (None, {})
    assert len(warnings_log) == 2
    with pytest.raises(ValueError, match="not found"):
        get_matcher("flann")


def test_get_non_rigid_method() -> None:
    from image2image_reg.valis.utilities import get_non_rigid_method

    assert get_non_rigid_method(None) == "deepflow"
    assert get_non_rigid_method("RAFT") == "raft"
    assert get_non_rigid_method("elastix") == "elastix"
    with pytest.raises(ValueError, match="not found"):
        get_non_rigid_method("bspline")


def test_options_match_image2image_valis() -> None:
    """Every detector, matcher, non-rigid method and processor of image2image-reg exists in image2image-valis."""
    pytest.importorskip("image2image_valis")
    from image2image_valis.features import available_extractors, available_matchers
    from image2image_valis.nonrigid import available_estimators
    from image2image_valis.preprocessing import available_processors

    from image2image_reg.enums import ValisDetectorMethod, ValisMatcherMethod, ValisNonRigidMethod
    from image2image_reg.valis.utilities import _PROCESSORS, _REMAPPED_PROCESSORS, get_non_rigid_method

    extractors = {get_extractor(detector)[0] for detector in ty.get_args(ValisDetectorMethod)}
    assert extractors == set(available_extractors())
    for matcher in ty.get_args(ValisMatcherMethod):
        name = get_matcher(matcher)[0]
        assert name is None or name in available_matchers()
    assert {get_non_rigid_method(method) for method in ty.get_args(ValisNonRigidMethod)} == set(available_estimators())
    processors = {name for name, _ in [*_PROCESSORS.values(), *_REMAPPED_PROCESSORS.values()]}
    assert processors == set(available_processors()) - {"i2reg"}  # `i2reg` is registered by image2image-reg


def test_available_options(monkeypatch: pytest.MonkeyPatch) -> None:
    from image2image_reg.valis import utilities

    options = ["vgg", "disk", "lightglue_disk", "deepflow", "raft", "superglue"]
    monkeypatch.setattr(utilities, "has_torch", lambda: False)
    assert utilities.available_options(options) == ["vgg", "deepflow"]
    monkeypatch.setattr(utilities, "has_torch", lambda: True)
    assert utilities.available_options(options) == options


def test_get_processor_default_and_auto() -> None:
    assert get_processor(None, is_rgb=True) is None
    assert get_processor(Preprocessing(method="auto"), is_rgb=False) is None


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("OD", ("od", {})),
        ("ColorfulStandardizer", ("colorful_standardizer", {"c": 0.2, "h": 0.0})),
        ("Luminosity", ("luminosity", {})),
        ("ChannelGetter", ("channel", {"channel": "dapi"})),
        ("MaxIntensityProjection", ("max_intensity_projection", {})),
        ("StainFlattener", ("stain_flattener", {})),
    ],
)
def test_get_processor_methods(method: str, expected: tuple[str, dict]) -> None:
    assert get_processor(Preprocessing(method=method), is_rgb=False) == expected


@pytest.mark.parametrize(
    ("method", "expected"),
    [("HEPreprocessing", "luminosity"), ("NoProcessing", "max_intensity_projection")],
)
def test_get_processor_remapped_warns(method: str, expected: str, warnings_log: list[str]) -> None:
    name, _ = get_processor(Preprocessing(method=method), is_rgb=True)
    assert name == expected
    assert any("not available in image2image-valis" in message for message in warnings_log)


def test_get_processor_mip_channel_selection() -> None:
    """A selection of channels is honoured; listing every channel (as the GUI does) is the plain projection."""
    names = ["DAPI", "CD3", "CD8"]
    selected = Preprocessing(method="MaxIntensityProjection", channel_names=["DAPI", "CD8"])
    name, params = get_processor(selected, is_rgb=False, channel_names=names)
    assert name == "i2reg" and params["channel_indices"] == [0, 2] and params["max_intensity_projection"] is True
    image = np.zeros((20, 30, 3), dtype=np.uint16)
    image[..., 1] = 60000  # the channel that is not selected
    from image2image_valis.preprocessing import process

    from image2image_reg.valis.utilities import require_image2image_valis

    require_image2image_valis()  # registers the i2reg processor
    assert process(image, name, **params).max() == 0
    everything = Preprocessing(method="MaxIntensityProjection", channel_names=names)
    assert get_processor(everything, is_rgb=False, channel_names=names) == ("max_intensity_projection", {})


def test_get_processor_unknown_raises() -> None:
    with pytest.raises(ValueError, match="not found"):
        get_processor(Preprocessing(method="Magic"), is_rgb=False)


def test_get_processor_i2reg_resolves_channel_names() -> None:
    pre = Preprocessing(method="I2RegPreprocessor", channel_names=["CD45"], max_intensity_projection=True)
    name, params = get_processor(pre, is_rgb=False, channel_names=["DAPI", "CD45", "CD3"])
    assert name == "i2reg"
    assert params["is_rgb"] is False
    assert params["channel_indices"] == [1]
    assert params["max_intensity_projection"] is True
    assert "affine" not in params


def test_get_crop() -> None:
    assert get_crop(None) is None
    assert get_crop(True) is None
    assert get_crop(False) == "all"
    assert get_crop("overlap") == "overlap"


def test_require_image2image_valis_raises_without_package(monkeypatch: pytest.MonkeyPatch) -> None:
    from image2image_reg.valis.utilities import require_image2image_valis

    monkeypatch.setitem(sys.modules, "image2image_valis", None)
    monkeypatch.setitem(sys.modules, "image2image_valis.preprocessing", None)
    with pytest.raises(ImportError, match="image2image-valis"):
        require_image2image_valis()


def test_build_settings() -> None:
    pytest.importorskip("image2image_valis")
    from image2image_reg.valis.utilities import build_settings

    settings = build_settings(
        feature_detector="svgg",
        feature_matcher="lightglue_disk",
        reference="ref",
        check_for_reflections=True,
        non_rigid=True,
        slide_processors={"a": ("od", {}), "b": ("i2reg", {"is_rgb": False})},
        non_rigid_method="raft",
    )
    assert settings.extractor == "brisk_vgg"
    assert settings.extractor_params == {"detector_params_override": {"thresh": 5}}
    assert settings.matcher == "lightglue_disk"
    assert settings.matcher_params == {}
    assert settings.reference == "ref"
    assert settings.align_to_reference
    assert settings.ordered
    assert settings.check_reflections
    assert settings.non_rigid == "raft"
    assert settings.crop == "reference"
    assert settings.slide_processors["a"].name == "od"
    assert settings.slide_processors["b"].params == {"is_rgb": False}

    settings = build_settings(feature_detector="orb", feature_matcher="gms", non_rigid_method="elastix")
    assert settings.matcher == "orb"
    assert settings.matcher_params == {"filter_method": "GMS", "cross_check": False}
    assert settings.reference is None
    assert not settings.align_to_reference
    assert settings.non_rigid is None
    assert settings.crop == "all"
    assert build_settings(crop=True).crop == "overlap"


def test_i2reg_processor_registered() -> None:
    pytest.importorskip("image2image_valis")
    from image2image_valis.preprocessing import process

    from image2image_reg.valis.utilities import require_image2image_valis

    require_image2image_valis()
    image = np.random.default_rng(0).integers(0, 4000, size=(50, 60, 3), dtype=np.uint16)
    out = process(image, "i2reg", is_rgb=False, max_intensity_projection=True)
    assert out.shape == (50, 60)
    assert out.dtype == np.uint8


def test_transform_xy_converts_pixel_convention(monkeypatch: pytest.MonkeyPatch) -> None:
    """image2image-reg puts pixel centres at integers, image2image-valis at half-integers."""
    pytest.importorskip("image2image_valis")
    import image2image_valis.pipeline

    from image2image_reg.valis.transform import transform_xy

    seen = {}

    def _warp_points(
        project: object, name: str, xy: np.ndarray, crop: str | None = None, non_rigid: bool = True
    ) -> np.ndarray:
        seen["xy"] = xy.copy()
        return xy * 2  # scale by 2 about the image corner

    monkeypatch.setattr(image2image_valis.pipeline, "warp_points", _warp_points)
    out = transform_xy(None, "a", np.array([[0.0, 0.0]]))
    np.testing.assert_allclose(seen["xy"], [[0.5, 0.5]])
    # the centre of pixel 0 maps to the centre of pixel 0.5 at twice the size: (0.5 * 2) - 0.5
    np.testing.assert_allclose(out, [[0.5, 0.5]])


def _tissue(seed: int = 0) -> np.ndarray:
    import cv2

    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.random(SHAPE).astype(np.float32), (0, 0), 2.0)
    for _ in range(300):
        x, y = rng.integers(100, SHAPE[1] - 100), rng.integers(100, SHAPE[0] - 100)
        cv2.circle(img, (int(x), int(y)), int(rng.integers(3, 12)), float(rng.random()), -1)
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    inside = ((xx - SHAPE[1] / 2) / 270) ** 2 + ((yy - SHAPE[0] / 2) / 230) ** 2 < 1
    img = np.where(inside, img, img.min())
    return cv2.normalize(img, None, 0, 60000, cv2.NORM_MINMAX).astype(np.uint16)


def _truth(i: int) -> Affine:
    """Affine (image2image-valis convention) from base image coordinates to coordinates of slide `i`."""
    from image2image_valis.transform import Affine

    angle = np.radians(6.0 * i)
    c, s = np.cos(angle), np.sin(angle)
    centre = Affine.translation(SHAPE[1] / 2, SHAPE[0] / 2)
    rotation = Affine(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]))
    return Affine.translation(8.0 * i, -5.0 * i) @ centre @ rotation @ centre.inverse()


def test_valis_reg_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("image2image_valis")
    cv2 = pytest.importorskip("cv2")
    from image2image_io.readers import get_simple_reader
    from image2image_valis.io import write_ome_tiff

    from image2image_reg.valis.transform import transform_attached_points, transform_xy
    from image2image_reg.workflows.valis import ValisReg

    base = _tissue()
    paths = []
    for i in range(2):
        image = cv2.warpAffine(base, _truth(i).to_index_convention()[:2], (SHAPE[1], SHAPE[0]))
        path = tmp_path / "slides" / f"round_{i}.ome.tiff"
        path.parent.mkdir(exist_ok=True)
        write_ome_tiff(
            path,
            image,
            shape_rc=SHAPE,
            n_channels=1,
            dtype=np.uint16,
            is_rgb=False,
            pixel_size_um=PIXEL_SIZE,
            channel_names=["DAPI"],
        )
        paths.append(path)

    obj = ValisReg(
        name="test",
        output_dir=tmp_path,
        feature_detector="orb",
        micro_registration=False,
        non_rigid_registration=False,
    )
    for i, path in enumerate(paths):
        obj.add_modality(f"round_{i}", path, pixel_size=PIXEL_SIZE, preprocessing=Preprocessing(method="auto"))
    obj.add_merge_modalities("both", ["round_0", "round_1"])
    obj.set_reference(name="round_0")
    obj.save()
    obj.register()
    assert obj.is_registered
    project = obj.registrar
    assert project.settings.extractor == "orb"
    assert project.settings.reference == "round_0"

    # points on round_1 map back onto the base image, in image2image-reg (pixel centre at integer) coordinates
    base_pts = np.array([[200.0, 200.0], [500.0, 220.0], [450.0, 420.0], [350.0, 300.0]])
    on_slide = _truth(1).apply(base_pts + 0.5) - 0.5
    registered = transform_xy(project, "round_1", on_slide, non_rigid=False)
    assert np.abs(registered - base_pts).max() < 3.0

    # attached points in physical units
    points_path = tmp_path / "points.csv"
    points_path.write_text("x,y\n" + "\n".join(f"{x * PIXEL_SIZE},{y * PIXEL_SIZE}" for x, y in on_slide))
    (out_path,) = transform_attached_points(
        project, paths[1], [points_path], tmp_path / "out", source_pixel_size=1.0, non_rigid=False
    )
    lines = out_path.read_text().splitlines()
    header = lines[0].split(",")
    values = np.array([[float(v) for v in line.split(",")] for line in lines[1:]])
    xy = values[:, [header.index("x"), header.index("y")]]
    assert np.abs(xy / PIXEL_SIZE - base_pts).max() < 3.0

    written = obj.write(write_merged=True, remove_merged=False)
    names = sorted(Path(p).name for p in written)
    assert len(names) == 3, names
    assert any("merged-registered" in name for name in names)
    for path in written:
        reader = get_simple_reader(path, init_pyramid=False)
        assert reader.image_shape[-2:] == SHAPE or reader.image_shape[:2] == SHAPE


# ---------------------------------------------------------------------------------------------------------------------
# Pixel-centre convention. image2image-reg puts the centre of pixel [r, c] at (c, r); image2image-valis at (c + 0.5, r + 0.5).
# A wrong conversion shows up as an offset of (S - I) * 0.5 px, where S is the linear part of the mapping, so the tests
# below use both an exact whole-pixel shift (known ground truth) and a 2x scale (where a convention error is 0.5 px).
BIG_SHAPE = (440, 500)  # generated tissue; slides are crops of it
CROP_SHAPE = (400, 460)  # below max_processed_dim (512), so features are detected without resampling
SHIFT = (9, -6)  # content of slide 1 = content of slide 0 moved by (dx, dy) whole pixels


def _blob_tissue(seed: int = 1) -> np.ndarray:
    """Textured elliptical tissue on a constant background (uint16, values 10000-30000)."""
    import cv2

    rng = np.random.default_rng(seed)
    h, w = BIG_SHAPE
    img = cv2.GaussianBlur(rng.random(BIG_SHAPE).astype(np.float32), (0, 0), 2.0)
    for _ in range(250):
        x, y = rng.integers(90, w - 90), rng.integers(80, h - 80)
        cv2.circle(img, (int(x), int(y)), int(rng.integers(3, 10)), float(rng.random()), -1)
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    yy, xx = np.mgrid[0:h, 0:w]
    inside = ((xx - w / 2) / (0.35 * w)) ** 2 + ((yy - h / 2) / (0.35 * h)) ** 2 < 1
    img = np.where(inside, img, img.min())
    return cv2.normalize(img, None, 10000, 30000, cv2.NORM_MINMAX).astype(np.uint16)


def _crop(big: np.ndarray, dx: int = 0, dy: int = 0) -> np.ndarray:
    """Crop whose pixel (x + dx, y + dy) shows what pixel (x, y) of the unshifted crop shows."""
    y0, x0 = 20 - dy, 20 - dx
    return big[y0 : y0 + CROP_SHAPE[0], x0 : x0 + CROP_SHAPE[1]].copy()


def _write(path: Path, image: np.ndarray, pixel_size: float) -> Path:
    from image2image_valis.io import write_ome_tiff

    path.parent.mkdir(parents=True, exist_ok=True)
    write_ome_tiff(
        path,
        image,
        shape_rc=image.shape[:2],
        n_channels=1,
        dtype=image.dtype,
        is_rgb=False,
        pixel_size_um=pixel_size,
        channel_names=["DAPI"],
    )
    return path


def _read(path: Path) -> np.ndarray:
    import tifffile

    return np.squeeze(tifffile.imread(path)).astype(np.float64)


def _read_xy_csv(path: Path) -> np.ndarray:
    lines = path.read_text().splitlines()
    header = lines[0].split(",")
    values = np.array([[float(v) for v in line.split(",")] for line in lines[1:]])
    return values[:, [header.index("x"), header.index("y")]]


def _geojson(xy: np.ndarray) -> dict:
    ring = [*xy.tolist(), xy[0].tolist()]
    return {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": {"name": "a"}}
        ],
    }


def _read_geojson_ring(path: Path) -> np.ndarray:
    from koyo.json import read_json_data

    data = read_json_data(path)
    features = data["features"] if isinstance(data, dict) else data
    return np.asarray(features[0]["geometry"]["coordinates"][0], dtype=np.float64)[:-1]


def _valis(tmp_path: Path, slides: list[tuple[str, Path, float]]) -> ty.Any:
    from image2image_reg.workflows.valis import ValisReg

    obj = ValisReg(name="convention", output_dir=tmp_path, micro_registration=False, non_rigid_registration=False)
    for name, path, pixel_size in slides:
        obj.add_modality(name, path, pixel_size=pixel_size, preprocessing=Preprocessing(method="auto"))
    obj.set_reference(name=slides[0][0])
    return obj


POINTS = np.array([[120.0, 110.0], [330.0, 95.0], [345.0, 300.0], [140.0, 290.0], [231.0, 187.0]])


def test_valis_pixel_convention_exact_shift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Slide 1 is slide 0 moved by whole pixels, so the true mapping is known exactly (rigid only).

    Points, GeoJSON shapes, the registered image and an attached image must all land within 0.1 px of the truth.
    """
    pytest.importorskip("image2image_valis")
    import cv2

    from image2image_reg.valis.transform import transform_xy

    dx, dy = SHIFT
    big = _blob_tissue()
    fixed, moving = _crop(big), _crop(big, dx, dy)
    p0 = _write(tmp_path / "slides" / "s0.ome.tiff", fixed, PIXEL_SIZE)
    p1 = _write(tmp_path / "slides" / "s1.ome.tiff", moving, PIXEL_SIZE)
    p1_attached = _write(tmp_path / "slides" / "s1_copy.ome.tiff", moving, PIXEL_SIZE)

    on_moving = POINTS + [dx, dy]  # image2image-reg convention: pixel centres at whole numbers
    pixels_csv = tmp_path / "attached" / "pixels.csv"
    pixels_csv.parent.mkdir()
    pixels_csv.write_text("x,y\n" + "\n".join(f"{x},{y}" for x, y in on_moving))
    microns_csv = tmp_path / "attached" / "microns.csv"
    microns_csv.write_text("x,y\n" + "\n".join(f"{x * PIXEL_SIZE},{y * PIXEL_SIZE}" for x, y in on_moving))
    shapes = tmp_path / "attached" / "shapes.geojson"
    shapes.write_text(__import__("json").dumps(_geojson(on_moving)))

    obj = _valis(tmp_path, [("s0", p0, PIXEL_SIZE), ("s1", p1, PIXEL_SIZE)])
    obj.add_attachment_images("s1", "s1_copy", p1_attached, pixel_size=PIXEL_SIZE)
    obj.add_attachment_points("s1", "pixels", pixels_csv, pixel_size=PIXEL_SIZE)  # pixel size != 1 -> pixels
    obj.add_attachment_points("s1", "microns", microns_csv, pixel_size=1.0)  # pixel size 1 -> micrometres
    obj.add_attachment_geojson("s1", "shapes", shapes, pixel_size=PIXEL_SIZE)
    obj.save()
    obj.register()
    project = obj.registrar

    # direct point transform
    np.testing.assert_allclose(transform_xy(project, "s1", on_moving, non_rigid=False), POINTS, atol=0.1)
    # the reference maps onto itself
    np.testing.assert_allclose(transform_xy(project, "s0", POINTS, non_rigid=False), POINTS, atol=1e-6)

    written = [Path(p) for p in obj.write(write_attached=True, write_merged=False)]
    by_name = {p.name: p for p in written}

    # images: the reference is copied as is, the moving slide and its attached copy equal the reference
    np.testing.assert_array_equal(_read(by_name["s0.ome.tiff"]), fixed)
    inner = (slice(40, -40), slice(40, -40))
    for key in ("s1.ome.tiff", "s1_copy.ome.tiff"):
        registered = _read(by_name[key])
        assert registered.shape == CROP_SHAPE
        (sx, sy), _ = cv2.phaseCorrelate(fixed[inner].astype(np.float64), registered[inner])
        assert np.hypot(sx, sy) < 0.1, (key, sx, sy)
        assert np.abs(registered[inner] - fixed[inner]).mean() < 0.01 * fixed[inner].mean(), key

    # attached points (pixels and micrometres) and shapes
    np.testing.assert_allclose(_read_xy_csv(by_name["pixels.csv"]), POINTS, atol=0.1)
    np.testing.assert_allclose(_read_xy_csv(by_name["microns.csv"]) / PIXEL_SIZE, POINTS, atol=0.1)
    (shapes_out,) = [p for p in written if p.name.startswith("shapes")]
    np.testing.assert_allclose(_read_geojson_ring(shapes_out), POINTS, atol=0.1)

    # `i2reg valis apply` passes suffix='_transformed': the suffixed columns keep the original coordinates, so they
    # must not be labelled as transformed
    from image2image_reg.valis.transform import transform_attached_points

    (applied,) = transform_attached_points(
        project, p1, [pixels_csv], tmp_path / "apply", source_pixel_size=PIXEL_SIZE, suffix="_transformed"
    )
    header = applied.read_text().splitlines()[0].split(",")
    assert "x_transformed" not in header
    assert "x_original" in header
    np.testing.assert_allclose(_read_xy_csv(applied), POINTS, atol=0.1)


def test_valis_pixel_convention_scaled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Slide 1 is a 2x downsampled, shifted copy of slide 0; a half-pixel convention error would be 0.5 px here.

    Single-pixel markers are added to an image attached to slide 1. The registered marker positions (measured in the
    difference between the registered attached image and the registered slide, which contains only the warped
    markers) must agree with `transform_xy` and with the attached points to within 0.1 px, whatever the accuracy of
    the registration itself (the feature-based scale estimate across the 2x resolution change is not exact enough to
    compare with the analytic truth at sub-pixel level; `test_valis_pixel_convention_exact_shift` covers the truth).
    """
    pytest.importorskip("image2image_valis")
    import cv2

    from image2image_reg.valis.transform import transform_xy

    dx, dy = SHIFT
    big = _blob_tissue()
    fixed = _crop(big)
    half = CROP_SHAPE[1] // 2, CROP_SHAPE[0] // 2
    moving = cv2.resize(_crop(big, dx, dy), half, interpolation=cv2.INTER_AREA)  # pixel [v, u] averages 2x2 pixels
    markers_uv = np.array([[60, 55], [165, 48], [172, 150], [70, 145], [115, 93]])
    marked = moving.copy()
    marked[markers_uv[:, 1], markers_uv[:, 0]] += 30000
    p0 = _write(tmp_path / "slides" / "s0.ome.tiff", fixed, PIXEL_SIZE)
    p1 = _write(tmp_path / "slides" / "s1.ome.tiff", moving, 2 * PIXEL_SIZE)
    p1_marked = _write(tmp_path / "slides" / "s1_marked.ome.tiff", marked, 2 * PIXEL_SIZE)
    points_csv = tmp_path / "attached" / "points.csv"
    points_csv.parent.mkdir()
    points_csv.write_text("x,y\n" + "\n".join(f"{u},{v}" for u, v in markers_uv))

    obj = _valis(tmp_path, [("s0", p0, PIXEL_SIZE), ("s1", p1, 2 * PIXEL_SIZE)])
    obj.add_attachment_images("s1", "s1_marked", p1_marked, pixel_size=2 * PIXEL_SIZE)
    obj.add_attachment_points("s1", "points", points_csv, pixel_size=2 * PIXEL_SIZE)
    obj.save()
    obj.register()
    project = obj.registrar
    written = {Path(p).name: Path(p) for p in obj.write(write_attached=True, write_merged=False)}

    expected = transform_xy(project, "s1", markers_uv.astype(np.float64), non_rigid=False)
    np.testing.assert_allclose(_read_xy_csv(written["points.csv"]), expected, atol=1e-6)

    diff = _read(written["s1_marked.ome.tiff"]) - _read(written["s1.ome.tiff"])
    measured = []
    for x, y in np.rint(expected).astype(int):
        window = diff[y - 6 : y + 7, x - 6 : x + 7]
        yy, xx = np.mgrid[y - 6 : y + 7, x - 6 : x + 7]
        measured.append([(window * xx).sum() / window.sum(), (window * yy).sum() / window.sum()])
    np.testing.assert_allclose(np.array(measured), expected, atol=0.1)

    # the check has the power to see a convention error: without the half-pixel conversion points are ~0.5 px off
    from image2image_valis.pipeline import warp_points

    unconverted = warp_points(project, "s1", markers_uv.astype(np.float64), non_rigid=False)
    assert (np.abs(unconverted - np.array(measured)) > 0.4).all()


def test_build_settings_reflections_none() -> None:
    """`simple-valis init` writes `check_for_reflections: null` when -R is not given."""
    pytest.importorskip("image2image_valis")
    from image2image_reg.valis.utilities import build_settings

    assert build_settings(check_for_reflections=None).check_reflections is False


@pytest.mark.parametrize(("method", "is_rgb"), [(None, True), ("OD", True), ("mip", False), ("ChannelGetter", False)])
def test_preprocess_preview_valis_keeps_resolution(method: str | None, is_rgb: bool) -> None:
    """image2image-valis processors ignore `downsample`, so the returned resolution must match the returned image."""
    pytest.importorskip("image2image_valis")
    from image2image_reg.utils.preprocessing import preprocess_preview_valis

    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, size=(40, 50, 3) if is_rgb else (4, 40, 50), dtype=np.uint8)
    pre = Preprocessing(method=method)
    pre.downsample = 2
    out, resolution = preprocess_preview_valis(image, is_rgb, 0.5, pre)
    assert out.shape == (40, 50)
    assert resolution == 0.5


def _cli_slides(directory: Path) -> list[Path]:
    from image2image_valis.io import write_ome_tiff

    cv2 = pytest.importorskip("cv2")
    base = _tissue()
    paths = []
    for i in range(2):
        image = cv2.warpAffine(base, _truth(i).to_index_convention()[:2], (SHAPE[1], SHAPE[0]))
        path = directory / f"round_{i}.ome.tiff"
        write_ome_tiff(
            path,
            image,
            shape_rc=SHAPE,
            n_channels=1,
            dtype=np.uint16,
            is_rgb=False,
            pixel_size_um=PIXEL_SIZE,
            channel_names=["DAPI"],
        )
        paths.append(path)
    return paths


def test_valis_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Drive the `valis` CLI group: new, add-image (reference given by a relative path), attach, merge, register."""
    pytest.importorskip("image2image_valis")
    from click.testing import CliRunner
    from image2image_io.readers import get_simple_reader

    from image2image_reg.cli.valis import valis

    monkeypatch.chdir(tmp_path)
    slides = tmp_path / "slides"
    slides.mkdir()
    p0, p1 = _cli_slides(slides)
    copy = slides / "copy.ome.tiff"
    copy.write_bytes(p1.read_bytes())
    (tmp_path / "points.csv").write_text("x,y\n200,200\n400,300\n")
    project = tmp_path / "cli.valis"

    runner = CliRunner()
    commands = [
        [
            *["new", "-o", str(tmp_path), "-n", "cli", "-D", "orb", "-M", "gms"],
            *["--no_reflect", "--non_rigid", "--non_rigid_method", "elastix"],
        ],
        ["add-image", "-p", str(project), "-n", "round_0", "-i", "slides/round_0.ome.tiff", "-M", "auto", "-R"],
        ["add-image", "-p", str(project), "-n", "round_1", "-i", str(p1), "-M", "auto"],
        ["attach-image", "-p", str(project), "-a", "round_1", "-n", "copy", "-i", str(copy)],
        ["attach-points", "-p", str(project), "-a", "round_1", "-n", "pts", "-f", "points.csv", "-s", "2.0"],
        ["add-merge", "-p", str(project), "-n", "merged", "--auto"],  # includes the attached image
        ["register", "-p", str(project), "-r", "-a", "-m", "-g"],
    ]
    for args in commands:
        result = runner.invoke(valis, args, catch_exceptions=False)
        assert result.exit_code == 0, (args, result.output)
        if args[0] == "new":
            config = (project / "valis.config.json").read_text()
            assert '"non_rigid_registration": true' in config
            assert '"non_rigid_method": "elastix"' in config
            assert '"feature_matcher": "GMS"' in config
        if args[0] == "add-image" and "-R" in args:
            assert '"reference": "round_0"' in (project / "valis.config.json").read_text()

    # the merge cannot be written (it contains an attachment image), so the registered images must still be written
    names = sorted(p.name for p in (project / "Images").iterdir())
    assert names == ["copy.ome.tiff", "points.csv", "round_0.ome.tiff", "round_1.ome.tiff"], names
    for name in ("round_0.ome.tiff", "round_1.ome.tiff", "copy.ome.tiff"):
        reader = get_simple_reader(project / "Images" / name, init_pyramid=False)
        assert tuple(reader.image_shape[:2]) == SHAPE
        assert reader.resolution == pytest.approx(PIXEL_SIZE)
    assert p0.exists()


def test_simple_valis_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, warnings_log: list[str]) -> None:
    """`simple-valis init` (without -R) followed by `simple-valis register`, rigid only."""
    pytest.importorskip("image2image_valis")
    from click.testing import CliRunner

    from image2image_reg.cli.simple_valis import simple_valis

    slides = tmp_path / "slides"
    slides.mkdir()
    p0, p1 = _cli_slides(slides)
    runner = CliRunner()
    args = ["init", "-n", "simple", "-o", str(tmp_path), "-i", str(p0), "-i", str(p1), "-r", str(p0), "-N", "-M"]
    result = runner.invoke(simple_valis, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    config = tmp_path / "simple.valis.json"
    result = runner.invoke(simple_valis, ["register", "-c", str(config), "-o", str(tmp_path)], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in (tmp_path / "simple" / "registered").iterdir()) == [
        "round_0.ome.tiff",
        "round_1.ome.tiff",
    ]
    assert not any("are not transformed" in message for message in warnings_log)


def test_run_micro_registration_skips(warnings_log: list[str]) -> None:
    """Micro-registration is skipped, with a warning, when it cannot refine anything."""
    pytest.importorskip("image2image_valis")
    from types import SimpleNamespace

    from image2image_reg.valis.utilities import run_micro_registration

    assert run_micro_registration(ty.cast(ty.Any, None), non_rigid=False) is False
    field = SimpleNamespace(shape_rc=(600, 700))
    project = SimpleNamespace(
        slides=[SimpleNamespace(level0_shape_rc=(600, 700))], names=["a"], field=lambda name: field
    )
    assert run_micro_registration(ty.cast(ty.Any, project), fraction=1.0) is False  # 700 px is not larger
    assert sum("Micro-registration skipped" in message for message in warnings_log) == 2


def _review_project(tmp_path: Path, images: list[np.ndarray], reference: str | None) -> tuple[ty.Any, list[Path]]:
    from image2image_reg.workflows.valis import ValisReg

    paths = [_write(tmp_path / "slides" / f"s{i}.ome.tiff", image, PIXEL_SIZE) for i, image in enumerate(images)]
    obj = ValisReg(name="review", output_dir=tmp_path, micro_registration=False, non_rigid_registration=False)
    for i, path in enumerate(paths):
        obj.add_modality(f"s{i}", path, pixel_size=PIXEL_SIZE, preprocessing=Preprocessing(method="auto"))
    if reference:
        obj.set_reference(name=reference)
    obj.save()
    return obj, paths


def test_valis_apply_uses_the_frame_of_the_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a reference the export keeps the whole canvas; `valis apply` must write into the same frame."""
    pytest.importorskip("image2image_valis")
    from image2image_reg.workflows.transform import transform_valis

    big = _blob_tissue()
    obj, paths = _review_project(tmp_path, [_crop(big), _crop(big, 9, -6), _crop(big, -12, 10)], reference=None)
    obj.register()
    exported = {Path(p).name: Path(p) for p in obj.write(write_merged=False)}
    transform_valis([paths[0]], obj.project_dir, tmp_path / "apply", attached_to="s0")
    applied = next((tmp_path / "apply").glob("*.tiff"))
    np.testing.assert_array_equal(_read(applied), _read(exported["s0.ome.tiff"]))


def test_valis_export_after_images_were_moved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Moving the images and updating the modality paths must be enough to export again."""
    pytest.importorskip("image2image_valis")
    import json
    import shutil

    from image2image_reg.workflows.valis import ValisReg

    big = _blob_tissue()
    obj, _ = _review_project(tmp_path, [_crop(big), _crop(big, 9, -6)], reference="s0")
    obj.register()
    shutil.move(tmp_path / "slides", tmp_path / "moved")
    config_path = obj.project_dir / "valis.config.json"
    config = json.loads(config_path.read_text())
    for modality in config["modalities"].values():
        modality["path"] = modality["path"].replace("/slides/", "/moved/")
    config_path.write_text(json.dumps(config))
    again = ValisReg.from_path(obj.project_dir)
    assert len(again.write(write_merged=False)) == 2


def test_valis_merge_of_mixed_data_types_keeps_the_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, warnings_log: list[str]
) -> None:
    """A merge that cannot be written (uint16 + uint8) must not remove its images from the export."""
    pytest.importorskip("image2image_valis")

    big = _blob_tissue()
    obj, _ = _review_project(tmp_path, [_crop(big), (_crop(big, 9, -6) // 257).astype(np.uint8)], reference="s0")
    obj.add_merge_modalities("both", ["s0", "s1"])
    obj.save()
    obj.register()
    names = sorted(Path(p).name for p in obj.write())
    assert names == ["s0.ome.tiff", "s1.ome.tiff"], names
    assert any("different data types" in message for message in warnings_log)


def test_open_modality_reader_uses_scene_and_pixel_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The scene of a modality is opened and its pixel size is used when the file has none."""
    pytest.importorskip("image2image_valis")
    import tifffile

    from image2image_reg.models import Modality
    from image2image_reg.valis.utilities import open_modality_reader

    path = tmp_path / "plain.tif"
    tifffile.imwrite(path, np.zeros((64, 64), np.uint16))
    with open_modality_reader(Modality(name="a", path=path, pixel_size=0.5)) as reader:
        assert reader.pixel_size_um == 0.5
    with open_modality_reader(Modality(name="a", path=path)) as reader:
        assert reader.pixel_size_um is None
    with_metadata = _write(tmp_path / "meta.ome.tiff", np.zeros((64, 64), np.uint16), PIXEL_SIZE)
    with open_modality_reader(Modality(name="a", path=with_metadata, pixel_size=0.5)) as reader:
        assert reader.pixel_size_um == PIXEL_SIZE

    seen: dict[str, ty.Any] = {}
    monkeypatch.setattr("image2image_valis.io.get_reader", lambda path, **kws: seen.update(kws))
    open_modality_reader(Modality(name="a", path=path, pixel_size=0.5, reader_kws={"scene_index": 2}))
    assert seen == {"scene_index": 2, "pixel_size_um": 0.5}


def test_valis_registration_keeps_the_modality_pixel_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Images without a pixel size are registered and exported with the pixel size of their modality."""
    pytest.importorskip("image2image_valis")
    import tifffile

    from image2image_reg.workflows.valis import ValisReg

    big = _blob_tissue()
    obj = ValisReg(name="plain", output_dir=tmp_path, micro_registration=False, non_rigid_registration=False)
    for i, image in enumerate([_crop(big), _crop(big, 9, -6)]):
        path = tmp_path / "slides" / f"s{i}.tif"
        path.parent.mkdir(exist_ok=True)
        tifffile.imwrite(path, image)
        obj.add_modality(f"s{i}", path, pixel_size=0.5, preprocessing=Preprocessing(method="auto"))
    obj.set_reference(name="s0")
    obj.save()
    obj.register()
    assert [slide.pixel_size_um for slide in obj.registrar.slides] == [0.5, 0.5]
    exported = obj.write(write_merged=False)
    with tifffile.TiffFile(exported[0]) as tif:
        assert 'PhysicalSizeX="0.5"' in (tif.ome_metadata or "")


def _square(x: float, y: float, size: float = 40.0) -> list[list[float]]:
    return [[x, y], [x + size, y], [x + size, y + size], [x, y + size], [x, y]]


@pytest.mark.parametrize("pixel_size", [PIXEL_SIZE, 1.0])
def test_valis_clip_modes(tmp_path: Path, pixel_size: float) -> None:
    """`clip` is applied to attached points and shapes, in pixels (pixel size != 1) and in micrometres."""
    pytest.importorskip("image2image_valis")
    import json

    import polars as pl
    from koyo.json import read_json_data

    _height, width = CROP_SHAPE
    scale = 1.0 if pixel_size != 1.0 else PIXEL_SIZE  # units of the files per pixel
    obj, _ = _review_project(tmp_path, [_crop(_blob_tissue()), _crop(_blob_tissue(), 9, -6)], reference="s0")
    inside, partial, outside = _square(100, 100), _square(width - 20, 100), _square(width + 50, 100)
    geometries = [
        {"type": "Polygon", "coordinates": [inside]},
        {"type": "Polygon", "coordinates": [partial]},
        {"type": "MultiPolygon", "coordinates": [[inside], [outside]]},
        {"type": "Point", "coordinates": [width + 10, 5]},
        {"type": "LineString", "coordinates": [[0, 0], [10, 10], [-10, 10]]},
    ]

    def _scale(coordinates: ty.Any) -> ty.Any:
        return [_scale(c) for c in coordinates] if isinstance(coordinates, list) else coordinates * scale

    features = [
        {"type": "Feature", "properties": {}, "geometry": {**g, "coordinates": _scale(g["coordinates"])}}
        for g in geometries
    ]
    shapes, points, cells = tmp_path / "shapes.geojson", tmp_path / "points.csv", tmp_path / "cells.csv"
    shapes.write_text(json.dumps(features))
    points.write_text("x,y\n" + "\n".join(f"{x * scale},{y * scale}" for x, y in [(0, 0), (50, 50), (width + 9, 50)]))
    rows = [(name, *xy) for name, ring in zip("abc", (inside, partial, outside), strict=True) for xy in ring]
    cells.write_text("cell,vertex_x,vertex_y\n" + "\n".join(f"{name},{x * scale},{y * scale}" for name, x, y in rows))
    obj.add_attachment_geojson("s0", "shapes", shapes, pixel_size=pixel_size)
    obj.add_attachment_points("s0", "points", [points, cells], pixel_size=pixel_size)
    obj.save()
    obj.register()

    def _export(clip: str) -> tuple[list[dict], pl.DataFrame, pl.DataFrame]:
        kws = {"write_registered": False, "write_attached_shapes": True, "write_attached_points": True}
        written = {Path(p).name.split(".")[0].split("_")[0]: p for p in obj.write(clip=clip, overwrite=True, **kws)}
        geometries = [feature["geometry"] for feature in read_json_data(written["shapes"])]
        return geometries, pl.read_csv(written["points"]), pl.read_csv(written["cells"])

    shapes_, points_, cells_ = _export("ignore")
    assert (len(shapes_), len(points_), len(cells_)) == (5, 3, 15)

    shapes_, points_, cells_ = _export("clip")
    assert (len(shapes_), len(points_), len(cells_)) == (5, 3, 15)
    assert np.allclose(np.max(shapes_[1]["coordinates"][0], axis=0)[0], (width - 1) * scale)
    assert np.isclose(points_["x"].max(), (width - 1) * scale)

    shapes_, points_, cells_ = _export("remove")
    assert [g["type"] for g in shapes_] == ["Polygon", "MultiPolygon"]
    assert len(shapes_[1]["coordinates"]) == 1
    assert len(points_) == 2  # points that are not part of a shape are removed one by one
    assert cells_["cell"].unique().to_list() == ["a"]
    assert "x_previous" in points_.columns

    shapes_, points_, cells_ = _export("part-remove")
    # the partly outside square has 2 corners left, which is not a polygon; the line keeps 2 of its 3 points
    assert [g["type"] for g in shapes_] == ["Polygon", "MultiPolygon", "LineString"]
    # the closed outline of cell b keeps 3 of its 5 rows, cell c is outside
    assert cells_["cell"].to_list() == ["a"] * 5 + ["b"] * 3
    assert len(points_) == 2

    with pytest.raises(ValueError, match="Invalid clip value"):
        obj.write(write_attached=True, clip="unknown", overwrite=True)


def test_valis_cli_export_with_app_arguments(tmp_path: Path) -> None:
    """The write command of the image2image app runs, also for several projects in parallel."""
    pytest.importorskip("image2image_valis")
    import subprocess

    def _run(*args: str) -> subprocess.CompletedProcess:
        # a separate process, as in the app
        command = [sys.executable, "-c", "from image2image_reg.cli import main; main()", "--debug", "valis", *args]
        return subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)

    projects = []
    for name in ("one", "two"):
        directory = tmp_path / name
        obj, _ = _review_project(directory, [_crop(_blob_tissue()), _crop(_blob_tissue(), 9, -6)], reference="s0")
        points = directory / "points.csv"
        points.write_text("x,y\n10,10\n-50,10\n")
        obj.add_attachment_points("s0", "points", points, pixel_size=PIXEL_SIZE)
        obj.save()
        projects.append(obj)
    args = ["write", "-p", str(projects[0].project_dir), "-p", str(projects[1].project_dir)]
    args += ["--no_write_not_registered", "--write_registered", "--write_attached", "--no_write_merged"]
    args += ["--no_remove_merged", "--no_as_uint8", "--rename", "--clip", "remove", "-j", "2"]
    args += ["--native_resolution", "--overwrite"]

    # exporting a project that is not registered is a failure
    assert _run(*args).returncode == 1

    for obj in projects:
        obj.register()
        (obj.project_dir / "Images").mkdir(exist_ok=True)
        (obj.project_dir / "Images" / "points.csv").write_text("stale")  # --overwrite must reach the workers
    result = _run(*args)
    assert result.returncode == 0, result.stderr
    for obj in projects:
        assert len(list((obj.project_dir / "Images").glob("*.ome.tiff"))) == 2
        assert len(_read_xy_csv(obj.project_dir / "Images" / "points.csv")) == 1


def test_valis_cli_apply_writes_suffixed_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`valis apply` into the directory of the files keeps the originals and adds the suffix to every output."""
    pytest.importorskip("image2image_valis")
    from click.testing import CliRunner

    from image2image_reg.cli.valis import valis

    obj, paths = _review_project(tmp_path, [_crop(_blob_tissue()), _crop(_blob_tissue(), 9, -6)], reference="s0")
    obj.register()
    monkeypatch.chdir(tmp_path / "slides")
    points = tmp_path / "slides" / "points.csv"
    points.write_text("x,y\n10,10\n-50,10\n")
    args = ["apply", "-p", str(obj.project_dir), "-a", "s0", "-f", str(points), "-f", str(paths[0]), "-s", "2.0"]
    result = CliRunner().invoke(valis, [*args, "--clip", "part-remove"], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert points.read_text() == "x,y\n10,10\n-50,10\n"
    assert len(_read_xy_csv(tmp_path / "slides" / "points_transformed.csv")) == 1
    assert (tmp_path / "slides" / "s0_transformed.ome.tiff").exists()

    result = CliRunner().invoke(valis, [*args, "--suffix", ""])
    assert isinstance(result.exception, ValueError)


def test_valis_from_path_without_config(tmp_path: Path) -> None:
    """A `.valis` directory without a configuration is loaded as an empty project."""
    pytest.importorskip("image2image_valis")
    from image2image_reg.workflows.valis import ValisReg

    (tmp_path / "empty.valis").mkdir()
    assert not ValisReg.from_path(tmp_path / "empty.valis").modalities


def test_valis_export_as_uint8(tmp_path: Path) -> None:
    """Registered, attached and merged images are rescaled to uint8, also when merging mixed data types."""
    pytest.importorskip("image2image_valis")
    import tifffile

    big = _blob_tissue()
    narrow = _crop(big, 9, -6) // 257
    obj, paths = _review_project(tmp_path, [_crop(big), narrow.astype(np.uint8)], reference="s0")
    attached = _write(tmp_path / "slides" / "extra.ome.tiff", _crop(big), PIXEL_SIZE)
    obj.add_attachment_images("s0", "extra", attached)
    obj.add_merge_modalities("both", ["s0", "s1"])
    obj.save()
    obj.register()
    written = {Path(p).name: Path(p) for p in obj.write(write_attached=True, remove_merged=False, as_uint8=True)}
    assert set(written) == {"s0.ome.tiff", "s1.ome.tiff", "extra.ome.tiff", "both_merged-registered.ome.tiff"}
    for path in written.values():
        assert tifffile.imread(path).dtype == np.uint8, path

    # the reference is not moved, so its pixels are the rescaled source pixels
    source = _read(paths[0])
    expected = (source - source.min()) / (source.max() - source.min()) * 255
    for name in ("s0.ome.tiff", "extra.ome.tiff"):
        np.testing.assert_allclose(_read(written[name]), expected, atol=1)
    np.testing.assert_allclose(_read(written["both_merged-registered.ome.tiff"])[0], expected, atol=1)
    # images that are uint8 already are not rescaled
    assert _read(written["s1.ome.tiff"]).max() <= narrow.max() + 1


def test_uint8_reader_scales_each_channel() -> None:
    """Every channel uses its own range; constant channels and missing values become 0."""
    pytest.importorskip("image2image_valis")
    from image2image_valis.io import ArrayReader

    from image2image_reg.valis.transform import _as_uint8_reader

    ramp = np.linspace(0, 1, 100 * 80, dtype=np.float32).reshape(100, 80)
    image = np.stack([ramp * 10 - 5, ramp * 4000, np.full_like(ramp, 7)], axis=-1)
    image[3, 4, 0] = np.nan
    reader = _as_uint8_reader(ArrayReader(image), True)
    out = reader.read_region(0, 0, 0, 80, 100)
    assert out.dtype == reader.dtype == np.uint8
    assert out[3, 4, 0] == 0
    np.testing.assert_allclose(out[50:, :, 0], ramp[50:] * 255, atol=1)
    np.testing.assert_allclose(out[..., 1], ramp * 255, atol=1)
    assert not out[..., 2].any()


def test_valis_export_native_resolution(tmp_path: Path) -> None:
    """Images with another pixel size than the reference are also written at their own pixel size."""
    pytest.importorskip("image2image_valis")
    import cv2
    from image2image_valis.io import get_reader

    big = _blob_tissue()
    fine, coarse = _crop(big), _crop(big, 9, -6)
    coarse = cv2.resize(coarse, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    slides = [
        ("s0", _write(tmp_path / "slides" / "s0.ome.tiff", fine, PIXEL_SIZE), PIXEL_SIZE),
        ("s1", _write(tmp_path / "slides" / "s1.ome.tiff", coarse, PIXEL_SIZE * 2), PIXEL_SIZE * 2),
    ]
    obj = _valis(tmp_path, slides)
    obj.save()
    obj.register()
    assert {Path(p).name for p in obj.write()} == {"s0.ome.tiff", "s1.ome.tiff"}

    # existing files are kept and only the missing native image is written
    written = [Path(p) for p in obj.write(write_native_resolution=True)]
    assert [path.name for path in written] == ["s1_native.ome.tiff"]
    with get_reader(written[0]) as reader:
        assert reader.pixel_size_um == pytest.approx(PIXEL_SIZE * 2)
    native = _read(written[0])
    registered = _read(written[0].with_name("s1.ome.tiff"))
    assert native.shape == tuple(round(size / 2) for size in registered.shape)
    resized = cv2.resize(registered, native.shape[::-1], interpolation=cv2.INTER_AREA)
    inner = (slice(20, -20), slice(20, -20))
    assert np.corrcoef(native[inner].ravel(), resized[inner].ravel())[0, 1] > 0.98


def test_valis_export_never_overwrites_the_source(tmp_path: Path, warnings_log: list[str]) -> None:
    """`overwrite` must not replace an attached file that is located in the output directory."""
    pytest.importorskip("image2image_valis")

    obj, _ = _review_project(tmp_path, [_crop(_blob_tissue()), _crop(_blob_tissue(), 9, -6)], reference="s0")
    points = Path(obj.image_dir) / "points.csv"
    points.parent.mkdir(parents=True, exist_ok=True)
    points.write_text("x,y\n10,10\n")
    obj.add_attachment_points("s0", "points", points, pixel_size=PIXEL_SIZE)
    obj.save()
    obj.register()
    obj.write(write_registered=False, write_attached=True, overwrite=True)
    assert points.read_text() == "x,y\n10,10\n"
    assert any("would overwrite a source" in message for message in warnings_log)


def test_valis_export_never_overwrites_other_inputs(tmp_path: Path) -> None:
    """Outputs made from one input must not replace another input located in the output directory."""
    pytest.importorskip("image2image_valis")

    obj, _ = _review_project(tmp_path, [_crop(_blob_tissue()), _crop(_blob_tissue(), 9, -6)], reference="s0")
    image_dir = Path(obj.image_dir)
    points, other_points = image_dir / "points.csv", tmp_path / "other" / "points.csv"
    other_points.parent.mkdir()
    points.write_text("x,y\n10,10\n")
    other_points.write_text("x,y\n99,99\n")
    # same names as the exports of slide `s1` and of the merged images
    image = _write(image_dir / "s1.ome.tiff", _crop(_blob_tissue()), PIXEL_SIZE)
    merged = _write(image_dir / "group_merged-registered.ome.tiff", _crop(_blob_tissue()), PIXEL_SIZE)
    obj.add_attachment_points("s0", "points", points, pixel_size=PIXEL_SIZE)
    obj.add_attachment_points("s1", "other", other_points, pixel_size=PIXEL_SIZE)
    obj.add_attachment_images("s0", "image", image)
    obj.add_attachment_images("s0", "merged", merged)
    obj.add_merge_modalities("group", ["s0", "s1"])
    obj.save()
    obj.register()
    sources = (points, image, merged)
    before = [path.read_bytes() for path in sources]

    written = obj.write(rename=False, write_attached=True, write_merged=True, remove_merged=False, overwrite=True)
    assert [Path(path).name for path in written] == ["s0.ome.tiff"]
    assert [path.read_bytes() for path in sources] == before


@pytest.mark.parametrize("clip", ["remove", "part-remove"])
def test_valis_clip_keeps_points_labelled_with_a_cell(tmp_path: Path, clip: str) -> None:
    """Points that share a cell label (e.g. transcripts) do not outline a shape and are removed one by one."""
    pytest.importorskip("image2image_valis")
    import polars as pl

    obj, _ = _review_project(tmp_path, [_crop(_blob_tissue()), _crop(_blob_tissue(), 9, -6)], reference="s0")
    points = tmp_path / "transcripts.csv"
    points.write_text("cell_id,x,y\na,50,50\na,60,50\na,9000,50\nb,50,60\n")
    obj.add_attachment_points("s0", "points", points, pixel_size=PIXEL_SIZE)
    obj.save()
    obj.register()
    (path,) = obj.write(write_registered=False, write_attached=True, clip=clip)
    assert pl.read_csv(path)["cell_id"].to_list() == ["a", "a", "b"]
