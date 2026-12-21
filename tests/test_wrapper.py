from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import SimpleITK as sitk

from image2image_reg.models import Modality, Preprocessing
from image2image_reg.wrapper import ImageWrapper


class TestImageWrapper:
    @pytest.fixture
    def mock_modality(self):
        modality = MagicMock(spec=Modality)
        modality.name = "test_modality"
        modality.pixel_size = 1.0
        modality.preprocessing = MagicMock(spec=Preprocessing)
        modality.preprocessing.mask = None
        modality.preprocessing.mask_bbox = None
        modality.preprocessing.mask_polygon = None
        modality.preprocessing.use_mask = False
        return modality

    @pytest.fixture
    def wrapper(self, mock_modality):
        return ImageWrapper(modality=mock_modality)

    def test_init(self, wrapper, mock_modality):
        assert wrapper.modality == mock_modality
        assert wrapper.image is None
        assert wrapper._mask is None

    def test_sitk_to_itk(self, wrapper):
        # Create a dummy SimpleITK image
        image = sitk.GetImageFromArray(np.zeros((10, 10), dtype=np.uint8))
        wrapper.image = image

        with patch("image2image_reg.wrapper.sitk_image_to_itk_image") as mock_convert:
            mock_convert.return_value = "itk_image"
            itk_image, mask = wrapper.sitk_to_itk()

            assert itk_image == "itk_image"
            assert mask is None
            mock_convert.assert_called_with(image)

    def test_read_mask_image(self, wrapper):
        # Test reading mask from SimpleITK image
        mask_image = sitk.GetImageFromArray(np.zeros((10, 10), dtype=np.uint8))
        result = wrapper.read_mask(mask_image)
        assert isinstance(result, sitk.Image)

    def test_read_mask_array(self, wrapper):
        # Test reading mask from numpy array
        mask_array = np.zeros((10, 10), dtype=np.uint8)
        result = wrapper.read_mask(mask_array)
        assert isinstance(result, sitk.Image)

    def test_read_mask_invalid(self, wrapper):
        # Test reading mask from invalid type
        with pytest.raises(TypeError, match="Unknown mask type"):
            wrapper.read_mask(123)

    def test_preprocess_intensity_optimization(self):
        # Verify that preprocess_intensity runs without error using the new numpy optimizations
        from image2image_reg.utils.preprocessing import preprocess_intensity

        # Create a small random image
        image = sitk.GetImageFromArray(np.random.default_rng().integers(0, 255, (100, 100), dtype=np.uint8))
        image.SetSpacing((1.0, 1.0))

        preprocessing = MagicMock(spec=Preprocessing)
        preprocessing.max_intensity_projection = False
        # Enabling flags that trigger the new numpy functions
        preprocessing.equalize_histogram = True
        preprocessing.contrast_enhance = True
        preprocessing.invert_intensity = True
        preprocessing.as_uint8 = True
        preprocessing.custom_processing = None
        preprocessing.background_subtract = False

        # Should run without error
        result = preprocess_intensity(image, preprocessing, pixel_size=1.0, is_rgb=False)
        assert isinstance(result, sitk.Image)
        assert result.GetSize() == (100, 100)

    def test_mask_uses_preprocessing_override(self, mock_modality):
        mask_array = np.ones((8, 8), dtype=np.uint8)
        mock_modality.preprocessing = None
        wrapper = ImageWrapper(
            modality=mock_modality,
            preprocessing=Preprocessing(use_mask=True, mask=mask_array),
        )

        mask = wrapper.mask

        assert isinstance(mask, sitk.Image)
        assert mask.GetSize() == (8, 8)

    def test_preprocess_uses_override_transform_mask(self, mock_modality):
        mask_array = np.ones((8, 8), dtype=np.uint8)
        mock_modality.preprocessing = None
        wrapper = ImageWrapper(
            modality=mock_modality,
            preprocessing=Preprocessing(use_mask=True, mask=mask_array, transform_mask=True),
        )
        reader = MagicMock()
        reader.pyramid = [np.ones((8, 8), dtype=np.uint8)]
        reader.channel_names = []
        reader.resolution = 1.0
        reader.is_rgb = False
        reader.image_shape = (8, 8)
        wrapper._reader = reader

        wrapper.preprocess()

        assert isinstance(wrapper.image, sitk.Image)
        assert isinstance(wrapper.mask, sitk.Image)

    def test_preprocess_uses_capped_pyramid_level(self, mock_modality):
        mock_modality.preprocessing = None
        wrapper = ImageWrapper(modality=mock_modality)
        reader = MagicMock()
        reader.pyramid = [
            np.ones((20, 20), dtype=np.uint8),
            np.ones((8, 8), dtype=np.uint8),
        ]
        reader.channel_names = []
        reader.resolution = 1.0
        reader.is_rgb = False
        reader.image_shape = (20, 20)
        reader.scale_for_pyramid.return_value = (2.5, 2.5)
        wrapper._reader = reader

        wrapper.preprocess(max_registration_pixels=100)

        assert isinstance(wrapper.image, sitk.Image)
        assert wrapper.image.GetSize() == (8, 8)
        assert wrapper.image.GetSpacing() == (2.5, 2.5)
        assert wrapper.registration_pixel_cap_factor == 2.5

    def test_preprocess_strides_when_pyramid_level_exceeds_cap(self, mock_modality):
        mock_modality.preprocessing = None
        wrapper = ImageWrapper(modality=mock_modality)
        reader = MagicMock()
        reader.pyramid = [np.ones((20, 20), dtype=np.uint8)]
        reader.channel_names = []
        reader.resolution = 1.0
        reader.is_rgb = False
        reader.image_shape = (20, 20)
        reader.scale_for_pyramid.return_value = (1.0, 1.0)
        wrapper._reader = reader

        wrapper.preprocess(max_registration_pixels=25)

        assert isinstance(wrapper.image, sitk.Image)
        assert wrapper.image.GetSize() == (5, 5)
        assert wrapper.image.GetSpacing() == (4.0, 4.0)
        assert wrapper.registration_pixel_cap_factor == 4.0

    def test_preprocess_disabled_cap_keeps_base_level(self, mock_modality):
        mock_modality.preprocessing = None
        wrapper = ImageWrapper(modality=mock_modality)
        reader = MagicMock()
        reader.pyramid = [
            np.ones((20, 20), dtype=np.uint8),
            np.ones((8, 8), dtype=np.uint8),
        ]
        reader.channel_names = []
        reader.resolution = 1.0
        reader.is_rgb = False
        reader.image_shape = (20, 20)
        wrapper._reader = reader

        wrapper.preprocess(max_registration_pixels=0)

        assert isinstance(wrapper.image, sitk.Image)
        assert wrapper.image.GetSize() == (20, 20)
        assert wrapper.image.GetSpacing() == (1.0, 1.0)
        assert wrapper.registration_pixel_cap_factor == 1.0

    def test_preprocess_sets_stack_spacing_for_channel_first_image(self, mock_modality):
        mock_modality.preprocessing = None
        wrapper = ImageWrapper(modality=mock_modality)
        reader = MagicMock()
        reader.pyramid = [np.ones((3, 20, 20), dtype=np.uint8)]
        reader.channel_names = []
        reader.resolution = 2.0
        reader.is_rgb = False
        reader.image_shape = (20, 20)
        wrapper._reader = reader

        wrapper.preprocess(max_registration_pixels=0)

        assert isinstance(wrapper.image, sitk.Image)
        assert wrapper.image.GetDimension() == 3
        assert wrapper.image.GetSpacing() == (2.0, 2.0, 1.0)

    def test_get_capped_image_preserves_rgb_channel_axis(self, mock_modality):
        mock_modality.preprocessing = None
        wrapper = ImageWrapper(modality=mock_modality)
        reader = MagicMock()
        reader.pyramid = [np.ones((20, 20, 3), dtype=np.uint8)]
        reader.channel_names = ["R", "G", "B"]
        reader.resolution = 1.0
        reader.is_rgb = True
        reader.image_shape = (20, 20)
        reader.scale_for_pyramid.return_value = (1.0, 1.0)
        wrapper._reader = reader

        image, pixel_size = wrapper._get_capped_image(max_registration_pixels=25)

        assert image.shape == (5, 5, 3)
        assert pixel_size == 4.0

    def test_preprocess_handles_rgb_channel_first_image(self, mock_modality):
        mock_modality.preprocessing = None
        wrapper = ImageWrapper(modality=mock_modality)
        reader = MagicMock()
        reader.pyramid = [np.ones((3, 20, 20), dtype=np.uint8)]
        reader.channel_names = ["R", "G", "B"]
        reader.resolution = 1.0
        reader.is_rgb = True
        reader.image_shape = (20, 20)
        reader.scale_for_pyramid.return_value = (1.0, 1.0)
        wrapper._reader = reader

        wrapper.preprocess(max_registration_pixels=25)

        assert isinstance(wrapper.image, sitk.Image)
        assert wrapper.image.GetDimension() == 2
        assert wrapper.image.GetNumberOfComponentsPerPixel() == 3
        assert wrapper.image.GetSize() == (5, 5)
        assert wrapper.image.GetSpacing() == (4.0, 4.0)

    def test_get_capped_image_preserves_channel_first_axis(self, mock_modality):
        mock_modality.preprocessing = None
        wrapper = ImageWrapper(modality=mock_modality)
        reader = MagicMock()
        reader.pyramid = [np.ones((3, 20, 20), dtype=np.uint8)]
        reader.channel_names = ["C1", "C2", "C3"]
        reader.resolution = 1.0
        reader.is_rgb = False
        reader.image_shape = (20, 20)
        reader.scale_for_pyramid.return_value = (1.0, 1.0)
        wrapper._reader = reader

        image, pixel_size = wrapper._get_capped_image(max_registration_pixels=25)

        assert image.shape == (3, 5, 5)
        assert pixel_size == 4.0

    def test_get_capped_image_preserves_channel_last_axis(self, mock_modality):
        mock_modality.preprocessing = None
        wrapper = ImageWrapper(modality=mock_modality)
        reader = MagicMock()
        reader.pyramid = [np.ones((20, 16, 5), dtype=np.uint8)]
        reader.channel_names = ["C1", "C2", "C3", "C4", "C5"]
        reader.resolution = 1.0
        reader.is_rgb = False
        reader.image_shape = (20, 16)
        reader.scale_for_pyramid.return_value = (1.0, 1.0)
        wrapper._reader = reader

        image, pixel_size = wrapper._get_capped_image(max_registration_pixels=20)

        assert image.shape == (5, 4, 5)
        assert pixel_size == 4.0

    @staticmethod
    def _pyramid_reader(resolution: float = 0.5) -> MagicMock:
        reader = MagicMock()
        reader.pyramid = [
            np.ones((40, 40), dtype=np.uint8),
            np.ones((20, 20), dtype=np.uint8),
            np.ones((10, 10), dtype=np.uint8),
        ]
        reader.channel_names = []
        reader.resolution = resolution
        reader.is_rgb = False
        reader.image_shape = (40, 40)
        reader.scale_for_pyramid.side_effect = lambda idx: (resolution * 2**idx, resolution * 2**idx)
        return reader

    @pytest.mark.parametrize(
        ("registration_pixel_size", "expected_shape", "expected_pixel_size"),
        [
            (None, (40, 40), 0.5),  # native
            (0.25, (40, 40), 0.5),  # finer than native keeps native
            (0.5, (40, 40), 0.5),
            (1.0, (20, 20), 1.0),
            (1.5, (20, 20), 1.0),  # never coarser than requested
            (10.0, (10, 10), 2.0),  # coarsest available level
        ],
    )
    def test_get_capped_image_registration_pixel_size(
        self, mock_modality, registration_pixel_size, expected_shape, expected_pixel_size
    ):
        mock_modality.preprocessing = None
        wrapper = ImageWrapper(modality=mock_modality)
        wrapper._reader = self._pyramid_reader()

        image, pixel_size = wrapper._get_capped_image(None, registration_pixel_size=registration_pixel_size)

        assert image.shape == expected_shape
        assert pixel_size == expected_pixel_size
        assert wrapper.registration_pixel_cap_factor == expected_pixel_size / 0.5

    def test_get_capped_image_pixel_cap_applies_on_top_of_pixel_size(self, mock_modality):
        mock_modality.preprocessing = None
        wrapper = ImageWrapper(modality=mock_modality)
        wrapper._reader = self._pyramid_reader()

        # 1 um selects the 20x20 level, the cap then moves on to the 10x10 level
        image, pixel_size = wrapper._get_capped_image(150, registration_pixel_size=1.0)
        assert image.shape == (10, 10)
        assert pixel_size == 2.0
        # a cap that the selected level already meets does not move to a finer level
        image, pixel_size = wrapper._get_capped_image(10_000, registration_pixel_size=1.0)
        assert image.shape == (20, 20)
        assert pixel_size == 1.0

    def test_preprocess_registration_pixel_size(self, mock_modality):
        mock_modality.preprocessing = None
        wrapper = ImageWrapper(modality=mock_modality)
        wrapper._reader = self._pyramid_reader()

        wrapper.preprocess(max_registration_pixels=0, registration_pixel_size=1.0)

        assert wrapper.image.GetSize() == (20, 20)
        assert wrapper.image.GetSpacing() == (1.0, 1.0)
        assert wrapper.registration_pixel_cap_factor == 2.0

    def test_preprocess_handles_channel_last_image(self, mock_modality):
        mock_modality.preprocessing = None
        wrapper = ImageWrapper(modality=mock_modality)
        reader = MagicMock()
        reader.pyramid = [np.ones((20, 16, 5), dtype=np.uint8)]
        reader.channel_names = ["C1", "C2", "C3", "C4", "C5"]
        reader.resolution = 1.0
        reader.is_rgb = False
        reader.image_shape = (20, 16)
        reader.scale_for_pyramid.return_value = (1.0, 1.0)
        wrapper._reader = reader

        wrapper.preprocess(max_registration_pixels=20)

        assert isinstance(wrapper.image, sitk.Image)
        assert wrapper.image.GetDimension() == 3
        assert wrapper.image.GetSize() == (4, 5, 5)
        assert wrapper.image.GetSpacing() == (4.0, 4.0, 1.0)


@pytest.mark.parametrize("kind", ["polygon", "bbox"])
@pytest.mark.parametrize("transform_mask", [False, True])
@pytest.mark.parametrize(
    ("downsample", "max_registration_pixels"),
    [(1, None), (2, None), (4, None), (1, 30_000)],
)
def test_mask_in_full_resolution_pixels_matches_downsampled_image(
    tmp_path, kind: str, transform_mask: bool, downsample: int, max_registration_pixels: int | None
) -> None:
    """Masks are stored in full-resolution pixels and must cover the same region after downsampling or capping."""
    import tifffile

    path = tmp_path / "tissue.tiff"
    array = np.zeros((400, 600), dtype=np.uint8)
    array[80:240, 120:360] = 200
    tifffile.imwrite(path, array)
    if kind == "polygon":
        mask_kws = {"mask_polygon": [np.array([[120, 80], [360, 80], [360, 240], [120, 240]])]}
    else:
        mask_kws = {"mask_bbox": (120, 80, 240, 160)}
    preprocessing = Preprocessing.fluorescence(
        use_mask=True, transform_mask=transform_mask, downsample=downsample, **mask_kws
    )
    modality = Modality(name="tissue", path=path, pixel_size=1.0, preprocessing=preprocessing)

    wrapper = ImageWrapper(modality, quiet=True)
    wrapper.preprocess(max_registration_pixels=max_registration_pixels)

    image = sitk.GetArrayFromImage(wrapper.image)
    tissue = image > image.max() / 2
    mask = sitk.GetArrayFromImage(wrapper.mask) > 0
    assert mask.shape == tissue.shape
    assert wrapper.image.GetSpacing()[0] > 1 or (downsample == 1 and max_registration_pixels is None)
    assert (tissue & mask).sum() / (tissue | mask).sum() > 0.95


@pytest.mark.parametrize("kind", ["bbox", "polygon"])
@pytest.mark.parametrize("pixel_size", [1.0, 0.5])
@pytest.mark.parametrize(
    ("downsample", "max_registration_pixels"),
    [(1, None), (2, None), (4, None), (1, 30_000)],
)
def test_crop_in_micrometers_matches_downsampled_image(
    tmp_path, kind: str, pixel_size: float, downsample: int, max_registration_pixels: int | None
) -> None:
    """Crops are stored in micrometers of the modality pixel size, even if the file reports a different one.

    A polygon crops to its bounding box and blanks the pixels outside the polygon.
    """
    import tifffile

    from image2image_reg.models.bbox import Polygon

    path = tmp_path / "tissue.tiff"  # no pixel size metadata, so the reader reports 1.0
    array = np.zeros((400, 600), dtype=np.uint8)
    array[80:240, 120:360] = 200
    tifffile.imwrite(path, array)
    x, y, width, height = 100, 60, 280, 200  # full-resolution pixels
    expected_full = array[y : y + height, x : x + width] > 100
    if kind == "bbox":
        crop_kws = {"crop_bbox": tuple(int(value * pixel_size) for value in (x, y, width, height))}
    else:
        # triangle with the same bounding box as the rectangle above
        triangle = np.array([[x, y], [x + width, y], [x, y + height]])
        crop_kws = {"crop_polygon": [triangle * pixel_size]}
        expected_full &= Polygon(triangle - (x, y)).to_mask((height, width))
    preprocessing = Preprocessing.fluorescence(use_crop=True, downsample=downsample, **crop_kws)
    modality = Modality(name="tissue", path=path, pixel_size=pixel_size, preprocessing=preprocessing)

    wrapper = ImageWrapper(modality, quiet=True)
    wrapper.preprocess(max_registration_pixels=max_registration_pixels)

    image = sitk.GetArrayFromImage(wrapper.image)
    factor = wrapper.image.GetSpacing()[0] / pixel_size
    assert image.shape == pytest.approx((height / factor, width / factor), abs=1)
    assert wrapper.original_size_transform is not None
    rows = (np.arange(image.shape[0]) * factor).astype(int).clip(0, height - 1)
    cols = (np.arange(image.shape[1]) * factor).astype(int).clip(0, width - 1)
    expected = expected_full[np.ix_(rows, cols)]
    tissue = image > image.max() / 2
    assert (tissue & expected).sum() / (tissue | expected).sum() > 0.95


@pytest.mark.parametrize(
    ("max_registration_pixels", "registration_pixel_size", "expected"),
    [
        (None, None, None),
        (0, 0, None),
        (100, None, "regpx=100"),
        (None, 1.0, "regum=1"),
        (100, 0.5, "regpx=100-regum=0.5"),
    ],
)
def test_registration_cache_extra(max_registration_pixels, registration_pixel_size, expected) -> None:
    from image2image_reg.wrapper import registration_cache_extra

    assert registration_cache_extra(max_registration_pixels, registration_pixel_size) == expected


@pytest.mark.parametrize("extra", [None, "regpx=100", "regum=1", "regum=1e-05", "regpx=100-regum=0.5"])
def test_parse_registration_cache_extra(extra) -> None:
    from image2image_reg.wrapper import parse_registration_cache_extra, registration_cache_extra

    assert registration_cache_extra(*parse_registration_cache_extra(extra)) == extra


@pytest.mark.parametrize("pixel_size", [1.0, 0.2201])
def test_cache_keeps_exact_spacing(tmp_path, pixel_size: float) -> None:
    """The cached image and mask keep their exact spacing, which TIFF alone rounds (e.g. 1.0 -> 1.000000015)."""
    import tifffile

    path = tmp_path / "tissue.tiff"
    array = np.zeros((400, 600), dtype=np.uint8)
    array[80:240, 120:360] = 200
    tifffile.imwrite(path, array)
    preprocessing = Preprocessing.fluorescence(use_mask=True, mask_bbox=(120, 80, 240, 160))
    modality = Modality(name="tissue", path=path, pixel_size=pixel_size, preprocessing=preprocessing)
    wrapper = ImageWrapper(modality, quiet=True)
    wrapper.preprocess()
    wrapper.save_cache(tmp_path)

    cached = ImageWrapper(modality, quiet=True)
    cached.load_cache(tmp_path)
    assert cached.image.GetSpacing() == wrapper.image.GetSpacing()
    assert cached.mask.GetSpacing() == wrapper.image.GetSpacing()
    np.testing.assert_array_equal(sitk.GetArrayFromImage(cached.image), sitk.GetArrayFromImage(wrapper.image))
