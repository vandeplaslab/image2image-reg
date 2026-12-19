"""Pre-processing tests."""

from __future__ import annotations

import numpy as np
import pytest
import SimpleITK as sitk

from image2image_reg.models import Modality, Preprocessing
from image2image_reg.preprocessing.convert import numpy_to_sitk_image
from image2image_reg.preprocessing.step import (
    PREPROCESSOR_REGISTER,
    BackgroundColorDistancePreprocessor,
    ContrastEnhancePreprocessor,
    DownsamplePreprocessor,
    GrayPreprocessor,
    HandEDeconvolutionPreprocessor,
    InvertIntensityPreprocessor,
    LuminosityPreprocessor,
    MaximumIntensityProcessor,
    Preprocessor,
    StainFlattenerPreprocessor,
    get_preprocessor,
)
from image2image_reg.preprocessing.workflow import Workflow
from image2image_reg.utils.preprocessing import preprocess_spatial


def single_channel_array(as_sitk: bool = False) -> np.ndarray | sitk.Image:
    """Get NumPy array."""
    array = np.random.default_rng().integers(0, 255, size=(100, 100), dtype=np.uint8)
    return numpy_to_sitk_image(array) if as_sitk else array


def rgb_array(as_sitk: bool = False) -> np.ndarray | sitk.Image:
    """Get NumPy array."""
    array = np.random.default_rng().integers(0, 255, size=(100, 100, 3), dtype=np.uint8)
    return numpy_to_sitk_image(array) if as_sitk else array


def multi_channel_array(as_sitk: bool = False) -> np.ndarray | sitk.Image:
    """Get NumPy array."""
    array = np.random.default_rng().integers(0, 255, size=(4, 100, 100), dtype=np.uint8)
    return numpy_to_sitk_image(array) if as_sitk else array


def test_pre_attr_set():
    for pre_cls in PREPROCESSOR_REGISTER.values():
        assert pre_cls.allow_multi_channel is not None, "allow_multi_channel not set"
        assert pre_cls.allow_rgb is not None, "allow_rgb not set"
        assert pre_cls.allow_single_channel is not None, "allow_twod not set"


def test_get_preprocessor():
    for key in PREPROCESSOR_REGISTER:
        pre = get_preprocessor(key)
        assert pre is not None, f"Preprocessor not found for '{key}'"


@pytest.mark.parametrize("array", [single_channel_array(), single_channel_array(True)])
def test_pre_twod(array):
    pre = Preprocessor()
    pre.set_array(array, 1)
    assert pre.is_single_channel, "Single channel image not detected"
    assert not pre.is_multi_channel, "Multichannel image detected as RGB"
    numpy_array = pre.to_array()
    assert isinstance(numpy_array, np.ndarray), "Conversion to NumPy failed"
    sitk_image = pre.to_sitk()
    assert isinstance(sitk_image, sitk.Image), "Conversion to SimpleITK failed"
    with pytest.raises(NotImplementedError):
        pre.apply(array, 1)


@pytest.mark.parametrize("array", [rgb_array(), rgb_array(True)])
def test_pre_rgb(array):
    pre = Preprocessor()
    pre.set_array(array, 1)
    assert pre.is_rgb, "RGB image not detected"
    assert not pre.is_multi_channel, "Multichannel image detected as RGB"
    numpy_array = pre.to_array()
    assert isinstance(numpy_array, np.ndarray), "Conversion to NumPy failed"
    sitk_image = pre.to_sitk()
    assert isinstance(sitk_image, sitk.Image), "Conversion to SimpleITK failed"
    with pytest.raises(NotImplementedError):
        pre.apply(array, 1)


@pytest.mark.parametrize("array", [multi_channel_array(), multi_channel_array(True)])
def test_pre_multichannel(array):
    pre = Preprocessor()
    pre.set_array(array, 1)
    assert not pre.is_rgb, "RGB image not detected"
    assert pre.is_multi_channel, "Multichannel image detected as RGB"
    numpy_array = pre.to_array()
    assert isinstance(numpy_array, np.ndarray), "Conversion to NumPy failed"
    sitk_image = pre.to_sitk()
    assert isinstance(sitk_image, sitk.Image), "Conversion to SimpleITK failed"
    with pytest.raises(NotImplementedError):
        pre.apply(array, 1)


@pytest.mark.parametrize("array", [rgb_array(), rgb_array(True)])
def test_luminosity(array):
    pre = LuminosityPreprocessor()
    image = pre.apply(array, 1)
    assert isinstance(image, sitk.Image), "Conversion to SimpleITK failed"
    array_ = pre.apply(array, 1, to_array=True)
    assert isinstance(array_, np.ndarray), "Conversion to NumPy failed"
    assert array_.shape == (100, 100), "Shape mismatch"
    assert array_.dtype == np.uint8, "Incorrect dtype"


@pytest.mark.parametrize("array", [rgb_array(), rgb_array(True)])
def test_gray(array):
    pre = GrayPreprocessor()
    image = pre.apply(array, 1)
    assert isinstance(image, sitk.Image), "Conversion to SimpleITK failed"
    array_ = pre.apply(array, 1, to_array=True)
    assert isinstance(array_, np.ndarray), "Conversion to NumPy failed"
    assert array_.shape == (100, 100), "Shape mismatch"
    assert array_.dtype == np.uint8, "Incorrect dtype"


@pytest.mark.parametrize("array", [rgb_array(), rgb_array(True)])
def test_background(array):
    pre = BackgroundColorDistancePreprocessor()
    image = pre.apply(array, 1)
    assert isinstance(image, sitk.Image), "Conversion to SimpleITK failed"
    array_ = pre.apply(array, 1, to_array=True)
    assert isinstance(array_, np.ndarray), "Conversion to NumPy failed"
    assert array_.shape == (100, 100), "Shape mismatch"
    assert array_.dtype == np.uint8, "Incorrect dtype"


@pytest.mark.parametrize("array", [single_channel_array(), single_channel_array(True)])
def test_invert(array):
    pre = InvertIntensityPreprocessor()
    image = pre.apply(array, 1)
    assert isinstance(image, sitk.Image), "Conversion to SimpleITK failed"
    array_ = pre.apply(array, 1, to_array=True)
    assert isinstance(array_, np.ndarray), "Conversion to NumPy failed"
    assert array_.shape == (100, 100), "Shape mismatch"
    assert array_.dtype == np.uint8, "Incorrect dtype"


@pytest.mark.parametrize("array", [rgb_array(), multi_channel_array()])
def test_maximum_projection(array):
    pre = MaximumIntensityProcessor()
    image = pre.apply(array, 1)
    assert isinstance(image, sitk.Image), "Conversion to SimpleITK failed"
    array_ = pre.apply(array, 1, to_array=True)
    assert isinstance(array_, np.ndarray), "Conversion to NumPy failed"
    assert array_.shape == (100, 100), "Shape mismatch"
    assert array_.dtype == np.uint8, "Incorrect dtype"


@pytest.mark.parametrize("array", [rgb_array(), rgb_array(True)])
def test_hande(array):
    pre = HandEDeconvolutionPreprocessor()
    image = pre.apply(array, 1)
    assert isinstance(image, sitk.Image), "Conversion to SimpleITK failed"
    array_ = pre.apply(array, 1, to_array=True)
    assert isinstance(array_, np.ndarray), "Conversion to NumPy failed"
    assert array_.shape == (100, 100), "Shape mismatch"
    assert array_.dtype == np.uint8, "Incorrect dtype"


@pytest.mark.parametrize("array", [single_channel_array(), single_channel_array(True)])
def test_contrast_enhance(array):
    pre = ContrastEnhancePreprocessor()
    image = pre.apply(array, 1)
    assert isinstance(image, sitk.Image), "Conversion to SimpleITK failed"
    array_ = pre.apply(array, 1, to_array=True)
    assert isinstance(array_, np.ndarray), "Conversion to NumPy failed"
    assert array_.shape == (100, 100), "Shape mismatch"
    assert array_.dtype == np.uint8, "Incorrect dtype"


@pytest.mark.parametrize("array", [rgb_array(), rgb_array(True)])
def test_stain_flattener(array):
    pre = StainFlattenerPreprocessor()
    image = pre.apply(array, 1)
    assert isinstance(image, sitk.Image), "Conversion to SimpleITK failed"
    array_ = pre.apply(array, 1, to_array=True)
    assert isinstance(array_, np.ndarray), "Conversion to NumPy failed"
    assert array_.shape == (100, 100), "Shape mismatch"
    assert array_.dtype == np.uint8, "Incorrect dtype"


@pytest.mark.parametrize("array", [single_channel_array(), single_channel_array(True)])
def test_downsample_2d(array):
    pre = DownsamplePreprocessor()
    image = pre.apply(array, 1, factor=2)
    assert isinstance(image, sitk.Image), "Conversion to SimpleITK failed"
    array_ = pre.apply(array, 1, to_array=True, factor=2)
    assert isinstance(array_, np.ndarray), "Conversion to NumPy failed"
    assert array_.shape == (50, 50), "Shape mismatch"
    assert array_.dtype == np.uint8, "Incorrect dtype"


@pytest.mark.parametrize("array", [rgb_array(), rgb_array(True)])
def test_all_rgb(array):
    for pre in PREPROCESSOR_REGISTER.values():
        if pre.allow_rgb:
            image = pre.apply(array, 1)
            assert isinstance(image, sitk.Image), "Conversion to SimpleITK failed"
            array_ = pre.apply(array, 1, to_array=True)
            assert isinstance(array_, np.ndarray), "Conversion to NumPy failed"
            assert array_.dtype == np.uint8, "Incorrect dtype"


@pytest.mark.parametrize("array", [single_channel_array(), single_channel_array(True)])
def test_all_single_channel(array):
    for pre in PREPROCESSOR_REGISTER.values():
        if pre.allow_single_channel:
            image = pre.apply(array, 1)
            assert isinstance(image, sitk.Image), "Conversion to SimpleITK failed"
            array_ = pre.apply(array, 1, to_array=True)
            assert isinstance(array_, np.ndarray), "Conversion to NumPy failed"
            assert array_.dtype == np.uint8, "Incorrect dtype"


@pytest.mark.parametrize("array", [multi_channel_array(), single_channel_array(True)])
def test_all_multi_channel(array):
    for pre in PREPROCESSOR_REGISTER.values():
        if pre.allow_multi_channel:
            image = pre.apply(array, 1)
            assert isinstance(image, sitk.Image), "Conversion to SimpleITK failed"
            array_ = pre.apply(array, 1, to_array=True)
            assert isinstance(array_, np.ndarray), "Conversion to NumPy failed"
            assert array_.dtype == np.uint8, "Incorrect dtype"


def test_workflow():
    wf = Workflow(single_channel_array(), 1, ("contrast_enhance",))
    image = wf.run()
    assert isinstance(image, sitk.Image), "Conversion to SimpleITK failed"
    array_ = wf.run(to_array=True)
    assert isinstance(array_, np.ndarray), "Conversion to NumPy failed"
    assert array_.dtype == np.uint8, "Incorrect dtype"


def test_preprocess_spatial_downsamples_mask():
    image = sitk.GetImageFromArray(np.ones((8, 8), dtype=np.uint8))
    mask = sitk.GetImageFromArray(np.ones((8, 8), dtype=np.uint8))
    preprocessing = Preprocessing(downsample=2)

    image, mask, _transforms, _original_size_transform = preprocess_spatial(
        image,
        preprocessing,
        pixel_size=1.0,
        mask=mask,
    )

    assert image.GetSize() == (4, 4)
    assert mask is not None
    assert mask.GetSize() == (4, 4)


def _structured_array(size: int = 1024) -> np.ndarray:
    """Image with a slowly varying background, small bright/dark blobs and noise."""
    rng = np.random.default_rng(0)
    y, x = np.mgrid[:size, :size]
    array = 60 + 80 * x / size + 40 * np.sin(y / size * 3)
    for _ in range(200):
        cx, cy, r = rng.integers(0, size), rng.integers(0, size), rng.integers(4, 15)
        array[max(cy - r, 0) : cy + r, max(cx - r, 0) : cx + r] += rng.choice([-50, 60])
    array += rng.normal(0, 8, array.shape)
    return np.clip(array, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("mode", ["sharp", "smooth", "blackhat", "tophat", "bilateral"])
def test_preprocess_background_subtract(mode):
    from image2image_reg.utils.preprocessing import preprocess

    image = sitk.GetImageFromArray(_structured_array(256))
    result, _mask, _transforms, _original_size_transform = preprocess(
        image, None, Preprocessing(background_subtract=mode), 1.0, False, []
    )
    array = sitk.GetArrayFromImage(result)
    assert array.shape == (256, 256)
    assert array.dtype == np.uint8
    assert array.any(), "background removal should not remove everything"


@pytest.mark.parametrize("mode", ["sharp", "smooth", "blackhat", "tophat"])
def test_remove_background_independent_of_resolution(mode):
    """Removing the background of a downscaled image (preview) matches downscaling the full-resolution result."""
    import cv2

    from image2image_reg.enums import BackgroundSubtractType
    from image2image_reg.utils.preprocessing import remove_background

    factor = 4
    full = _structured_array(1024)
    small = cv2.resize(full, None, fx=1 / factor, fy=1 / factor, interpolation=cv2.INTER_AREA)
    mode = BackgroundSubtractType(mode)
    result_full = sitk.GetArrayFromImage(remove_background(sitk.GetImageFromArray(full), mode, 1.0))
    result_small = sitk.GetArrayFromImage(remove_background(sitk.GetImageFromArray(small), mode, float(factor)))
    result_full = cv2.resize(result_full, result_small.shape[::-1], interpolation=cv2.INTER_AREA)
    assert np.corrcoef(result_full.ravel(), result_small.ravel())[0, 1] > 0.9


def test_preprocess_background_subtract_after_downsample(monkeypatch):
    from image2image_reg.utils import preprocessing as module

    calls = []
    remove_background = module.remove_background

    def _spy(image, mode, pixel_size):
        calls.append((image.GetSize(), pixel_size))
        return remove_background(image, mode, pixel_size)

    monkeypatch.setattr(module, "remove_background", _spy)
    image = sitk.GetImageFromArray(_structured_array(256))
    mask = sitk.GetImageFromArray(np.ones((256, 256), dtype=np.uint8))
    preprocessing = Preprocessing(background_subtract="sharp", downsample=2, use_mask=True, transform_mask=True)
    result, mask, _transforms, _original_size_transform = module.preprocess(image, mask, preprocessing, 0.5, False, [])
    # background removal runs on the downsampled image, with its pixel size
    assert calls == [((128, 128), 1.0)]
    # downsampling must happen exactly once
    assert result.GetSize() == (128, 128)
    assert result.GetSpacing() == (1.0, 1.0)
    assert mask is not None
    assert mask.GetSize() == (128, 128)


def test_preprocessing_hash_includes_background_version(monkeypatch):
    from image2image_reg import wrapper
    from image2image_reg.wrapper import ImageWrapper

    modality = Modality(name="test", path="test.tiff", preprocessing=Preprocessing(background_subtract="sharp"))
    plain = Modality(name="test", path="test.tiff", preprocessing=Preprocessing())
    hash_bg, hash_plain = ImageWrapper.preprocessing_hash(modality), ImageWrapper.preprocessing_hash(plain)
    monkeypatch.setattr(wrapper, "BACKGROUND_SUBTRACT_VERSION", -1)
    assert ImageWrapper.preprocessing_hash(modality) != hash_bg
    assert ImageWrapper.preprocessing_hash(plain) == hash_plain


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_scale_to_uint8_range_lookup_matches_float_path(dtype):
    """The lookup-table path for integer images gives the same result as the per-pixel float arithmetic."""
    from image2image_reg.utils.preprocessing import scale_to_uint8_range

    rng = np.random.default_rng(0)
    image = rng.integers(3, np.iinfo(dtype).max // 2, size=(128, 128)).astype(dtype)
    lower = float(image.min())
    upper = float(np.percentile(image, 99.0))
    expected = np.rint((np.clip(image, lower, upper).astype(np.float32) - lower) * (255.0 / (upper - lower)))
    np.testing.assert_array_equal(scale_to_uint8_range(image, 99.0), expected.astype(np.uint8))


@pytest.mark.parametrize("clip_percentile", [None, 99.0])
def test_preprocess_dask_array_projects_channels_as_uint8(clip_percentile):
    """With maximum intensity projection the channels are reduced to a single uint8 plane on the fly."""
    from image2image_reg.utils.preprocessing import preprocess_dask_array, scale_to_uint8_range

    rng = np.random.default_rng(0)
    image = rng.integers(0, 4000, size=(3, 64, 64)).astype(np.uint16)
    channels = [scale_to_uint8_range(channel, clip_percentile).astype(np.uint8) for channel in image]

    projected = preprocess_dask_array(image, [], preprocessing=Preprocessing(clip_percentile=clip_percentile))
    assert projected.GetPixelID() == sitk.sitkUInt8
    np.testing.assert_array_equal(sitk.GetArrayFromImage(projected), np.max(channels, axis=0))

    stacked = preprocess_dask_array(
        image, [], preprocessing=Preprocessing(clip_percentile=clip_percentile, max_intensity_projection=False)
    )
    assert stacked.GetPixelID() == sitk.sitkUInt8
    np.testing.assert_array_equal(sitk.GetArrayFromImage(stacked), np.asarray(channels))


def test_invert_intensity_keeps_zeros():
    """Inverting a uint8 image keeps zero (background) pixels at zero."""
    from image2image_reg.utils.preprocessing import sitk_inv_int

    image = sitk.GetImageFromArray(np.array([[0, 1, 200], [255, 0, 10]], dtype=np.uint8))
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(sitk_inv_int(image)), np.array([[0, 254, 55], [0, 0, 245]], dtype=np.uint8)
    )
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(sitk_inv_int(image, mask_zeros=False)),
        np.array([[255, 254, 55], [0, 255, 245]], dtype=np.uint8),
    )
