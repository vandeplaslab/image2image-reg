"""Memory-bounded resampling of 2D readers into a physical output grid."""

from __future__ import annotations

import typing as ty

import numpy as np
import SimpleITK as sitk

if ty.TYPE_CHECKING:
    from image2image_io.readers import BaseReader

    from image2image_reg.elastix.transform_sequence import TransformSequence

# source pixels added around a B-spline crop; its pre-filter decays by ~0.27 per pixel, so this is exact to ~1e-9
_BSPLINE_HALO = 16
# output pixels between the nodes at which a non-linear transform is evaluated, coarsest first, see `_coarse_warp`
_WARP_STEPS = (8, 4)
# largest error, in source pixels, of a warp interpolated from every second node; from all nodes it is ~4x smaller
_WARP_TOLERANCE = 0.04
# a region without an accurate warp is halved down to this many pixels, so that only the parts that need it are exact
_WARP_MIN_SIZE = 256


def _coarse_warp(
    transform: sitk.Transform,
    origin: tuple[float, float],
    spacing: tuple[float, float],
    region: tuple[int, int, int, int],
    source_spacing: tuple[float, float],
) -> tuple[sitk.Transform, np.ndarray] | None:
    """Return a fast approximation of a non-linear transform within a region, and the positions its nodes map to.

    The transform is evaluated on a grid of nodes and interpolated linearly in between, instead of evaluating it for
    every pixel. The nodes are shared by neighbouring regions, so there are no seams. The error is measured halfway
    between every second node; a finer grid is used when it is too large, and None is returned when none is accurate
    enough, e.g. where the grid of a B-spline ends and its displacement jumps to zero.
    """
    y, x, height, width = region
    for step in _WARP_STEPS:
        cell = 2 * step
        if min(height, width) < 2 * cell:
            continue
        # the region starts in the second cell and ends before the last one, so that it is within the nodes
        first = [(start // cell - 1) * cell for start in (x, y)]
        n_cells = [(start + size - 1 - low) // cell + 2 for start, size, low in zip((x, y), (width, height), first)]
        node_origin = [o + low * s for o, low, s in zip(origin, first, spacing)]
        node_spacing = [step * s for s in spacing]
        field = sitk.TransformToDisplacementField(
            transform, sitk.sitkVectorFloat64, [2 * n + 1 for n in n_cells], node_origin, node_spacing
        )
        nodes = sitk.GetArrayFromImage(field)
        inside = nodes[2:-2, 2:-2]
        expected = inside.copy()
        expected[::2, 1::2] = (expected[::2, :-2:2] + expected[::2, 2::2]) / 2
        expected[1::2] = (expected[:-2:2] + expected[2::2]) / 2
        # not accurate enough, or not finite
        if not np.abs((expected - inside) / source_spacing).max() <= _WARP_TOLERANCE:
            continue
        nodes[..., 0] += node_origin[0] + np.arange(nodes.shape[1]) * node_spacing[0]
        nodes[..., 1] += node_origin[1] + np.arange(nodes.shape[0])[:, None] * node_spacing[1]
        return sitk.DisplacementFieldTransform(field), inside
    return None


def resample_region(
    reader: BaseReader,
    transform: sitk.Transform,
    channel: int,
    *,
    origin: tuple[float, float],
    spacing: tuple[float, float],
    region: tuple[int, int, int, int],
    max_source_bytes: int = 64 * 1024 * 1024,
    source_spacing: tuple[float, float] | None = None,
    interpolator: int = sitk.sitkLinear,
    rgb: bool = False,
) -> np.ndarray:
    """Resample a YX region using an output-to-input physical XY transform.

    ``region`` is (y, x, height, width); ``origin`` and ``spacing`` use XY order.
    Source crops include the interpolation halo. Nonlinear bounds use all
    output sample positions, rather than corners, to preserve curved interiors.
    A nonlinear transform is interpolated from a grid of nodes where that is
    accurate to about 0.01 source pixels, see ``_coarse_warp``.
    B-spline interpolation pre-filters the whole crop, so it gets a wider halo
    to match resampling the full image (the filter decays well within it).
    ``rgb`` resamples every sample of an interleaved RGB reader at once and
    returns a (Y, X, S) block; ``channel`` is then ignored. The values are the
    same as resampling each sample on its own.
    """
    y, x, height, width = region
    source_spacing = source_spacing or (reader.resolution, reader.resolution)
    if min(height, width) <= 0 or min(*spacing, *source_spacing) <= 0 or max_source_bytes <= 0:
        message = "Region size, spacing and memory limit must be positive."
        raise ValueError(message)
    dtype = np.dtype(reader.dtype)
    block_shape = (height, width, reader.get_channel(0, split_rgb=False).shape[-1]) if rgb else (height, width)
    output_origin = (origin[0] + x * spacing[0], origin[1] + y * spacing[1])
    warp = None if transform.IsLinear() else _coarse_warp(transform, origin, spacing, region, source_spacing)

    def _resample_halves() -> np.ndarray:
        """Resample the two halves of the region on their own, starting from the exact transform."""
        result = np.empty(block_shape, dtype=dtype)
        if height >= width:
            split = height // 2
            regions = [(y, x, split, width), (y + split, x, height - split, width)]
        else:
            split = width // 2
            regions = [(y, x, height, split), (y, x + split, height, width - split)]
        for part_y, part_x, part_h, part_w in regions:
            result[part_y - y : part_y - y + part_h, part_x - x : part_x - x + part_w] = resample_region(
                reader,
                transform,
                channel,
                origin=origin,
                spacing=spacing,
                region=(part_y, part_x, part_h, part_w),
                max_source_bytes=max_source_bytes,
                source_spacing=source_spacing,
                interpolator=interpolator,
                rgb=rgb,
            )
        return result

    region_transform = transform
    if warp is not None:
        region_transform, coords = warp
    elif transform.IsLinear():
        coords = np.asarray(
            [
                transform.TransformPoint((output_origin[0] + i * spacing[0], output_origin[1] + j * spacing[1]))
                for j in (0, height - 1)
                for i in (0, width - 1)
            ]
        ).reshape(2, 2, 2)
    elif max(height, width) > _WARP_MIN_SIZE:
        return _resample_halves()
    else:
        field = sitk.TransformToDisplacementField(
            transform,
            sitk.sitkVectorFloat64,
            [width, height],
            output_origin,
            spacing,
        )
        coords = sitk.GetArrayFromImage(field)
        del field
        coords[..., 0] += output_origin[0] + np.arange(width) * spacing[0]
        coords[..., 1] += output_origin[1] + np.arange(height)[:, None] * spacing[1]
    coords = coords / source_spacing
    if not np.all(np.isfinite(coords)):
        message = "Transformation produced non-finite source coordinates."
        raise ValueError(message)
    halo = _BSPLINE_HALO if interpolator == sitk.sitkBSpline else 1
    low = np.floor(coords.min(axis=(0, 1))).astype(np.int64) - halo
    high = np.ceil(coords.max(axis=(0, 1))).astype(np.int64) + halo + 1
    source_height, source_width = reader.image_shape
    left, top = max(0, int(low[0])), max(0, int(low[1]))
    right, bottom = min(source_width, int(high[0])), min(source_height, int(high[1]))
    if right <= left or bottom <= top:
        return np.zeros(block_shape, dtype=dtype)
    # Account for both the materialized NumPy crop and its SimpleITK copy.
    n_samples = block_shape[2] if rgb else 1
    if (right - left) * (bottom - top) * n_samples * dtype.itemsize * 2 > max_source_bytes:
        if height == width == 1:
            message = "Source interpolation footprint exceeds the memory limit."
            raise MemoryError(message)
        return _resample_halves()
    if rgb:
        pixels = reader.get_channel(0, split_rgb=False)[top:bottom, left:right]
    elif channel >= 3 and reader.is_rgb:
        pixels = reader.get_channel(0, split_rgb=False)[top:bottom, left:right, channel]
    else:
        pixels = reader.get_channel(channel, split_rgb=True)[top:bottom, left:right]
    if hasattr(pixels, "compute"):
        pixels = pixels.compute()
    image = sitk.GetImageFromArray(np.asarray(pixels), isVector=rgb)
    image.SetSpacing(source_spacing)
    image.SetOrigin((left * source_spacing[0], top * source_spacing[1]))
    resampled = sitk.Resample(
        image,
        [width, height],
        region_transform,
        interpolator,
        output_origin,
        spacing,
        [1.0, 0.0, 0.0, 1.0],
        0.0,
        image.GetPixelID(),
    )
    return sitk.GetArrayFromImage(resampled)


class TransformedImageArray:
    """Sliceable view of a reader on the output grid of a transform sequence, resampled one block at a time.

    Slicing returns (Y, X) or (Y, X, 3) numpy blocks and reads only the source region the block maps onto, so the
    image is never materialized as a whole plane. The layout follows `OmeTiffTileWriter`: (C, Y, X) for multichannel
    images, indexed `array[c, y0:y1, x0:x1]`, and (Y, X, 3) for RGB images, indexed `array[y0:y1, x0:x1]`. The values
    match resampling the full image with the sequence's resampler (and are the source pixels when there is none), up to
    the accuracy of non-linear transforms, see `resample_region`.

    Parameters
    ----------
    reader : BaseReader
        Source image.
    transform : TransformSequence, optional
        Output-to-source transform and output grid. None passes the image through at its own grid.
    channel_ids : list of int or tuple of int, optional
        Channels to export, in order. A tuple exports the maximum intensity projection of its channels. Defaults to
        every channel. RGB images export up to three channels as samples, missing samples are zero.
    max_source_bytes : int
        Memory limit of a single source read, see `resample_region`.
    """

    def __init__(
        self,
        reader: BaseReader,
        transform: TransformSequence | None = None,
        channel_ids: list[int | tuple[int, ...]] | None = None,
        max_source_bytes: int = 64 * 1024 * 1024,
    ):
        from image2image_reg.constants import ELX_TO_ITK_INTERPOLATORS

        self.reader = reader
        self.channel_ids = list(channel_ids) if channel_ids else list(range(reader.n_channels))
        self.is_rgb = bool(reader.is_rgb)
        self.dtype = np.dtype(reader.dtype)
        self.max_source_bytes = max_source_bytes
        self.source_spacing = (float(reader.resolution), float(reader.resolution))
        if transform is None:
            self.transform = None
            height, width = (int(i) for i in reader.image_shape)
            self.origin, self.spacing = (0.0, 0.0), self.source_spacing
        else:
            if not is_identity_direction(transform.output_direction):
                message = "Tiled export needs an identity output direction."
                raise ValueError(message)
            self.transform = transform.final_transform if not transform.inverse else transform.inverse_final_transform
            self.interpolator = ELX_TO_ITK_INTERPOLATORS[transform.resample_interpolator]
            width, height = (int(i) for i in transform.output_size)
            self.origin = tuple(float(i) for i in transform.output_origin)
            self.spacing = tuple(float(i) for i in transform.output_spacing)
        self.image_shape = (height, width)
        if self.is_rgb:
            if len(self.channel_ids) > 3:
                message = "RGB images can export at most three channels."
                raise ValueError(message)
            self.shape: tuple[int, ...] = (height, width, 3)
        else:
            self.shape = (len(self.channel_ids), height, width)

    def __getitem__(self, key: tuple) -> np.ndarray:
        """Return the (Y, X) block of a channel, or the (Y, X, 3) block of an RGB image."""
        if self.is_rgb:
            y_slice, x_slice = key
            block = np.zeros((*_slice_size(y_slice, x_slice, self.image_shape), 3), dtype=self.dtype)
            pixels = self._read_rgb(y_slice, x_slice)
            for sample, channel_id in enumerate(self.channel_ids):
                if pixels is not None and isinstance(channel_id, int):
                    block[..., sample] = pixels[..., channel_id]
                else:
                    block[..., sample] = self.read_channel(channel_id, y_slice, x_slice)
            return block
        channel, y_slice, x_slice = key
        return self.read_channel(self.channel_ids[channel], y_slice, x_slice)

    def _read_rgb(self, y_slice: slice, x_slice: slice) -> np.ndarray | None:
        """Read (and resample) the interleaved RGB block once, rather than once per sample."""
        rgb = self.reader.get_channel(0, split_rgb=False)
        if rgb.ndim != 3:
            return None
        y0, x0 = y_slice.start or 0, x_slice.start or 0
        height, width = _slice_size(y_slice, x_slice, self.image_shape)
        if self.transform is None:
            return _to_numpy(rgb[y0 : y0 + height, x0 : x0 + width], self.dtype)
        return resample_region(
            self.reader,
            self.transform,
            0,
            origin=self.origin,
            spacing=self.spacing,
            region=(y0, x0, height, width),
            max_source_bytes=self.max_source_bytes,
            source_spacing=self.source_spacing,
            interpolator=self.interpolator,
            rgb=True,
        )

    @property
    def resolution(self) -> float:
        """Pixel size of the output grid."""
        return self.spacing[0]

    def read_channel(self, channel_id: int | tuple[int, ...], y_slice: slice, x_slice: slice) -> np.ndarray:
        """Return the (Y, X) block of a channel of the reader (not an index into `channel_ids`) on the output grid."""
        # the projection is taken before resampling, as interpolating the maximum differs from the maximum of the
        # interpolated channels
        source, channel = (
            (self.reader, channel_id) if isinstance(channel_id, int) else (_MaxProjection(self.reader, channel_id), 0)
        )
        y0, x0 = y_slice.start or 0, x_slice.start or 0
        height, width = _slice_size(y_slice, x_slice, self.image_shape)
        if self.transform is None:
            return _to_numpy(source.get_channel(channel, split_rgb=True)[y0 : y0 + height, x0 : x0 + width], self.dtype)
        return resample_region(
            source,
            self.transform,
            channel,
            origin=self.origin,
            spacing=self.spacing,
            region=(y0, x0, height, width),
            max_source_bytes=self.max_source_bytes,
            source_spacing=self.source_spacing,
            interpolator=self.interpolator,
        )


class _MaxProjection:
    """Reader-like maximum intensity projection of channels of a reader, computed for each region that is read."""

    is_rgb = False

    def __init__(self, reader: BaseReader, channels: tuple[int, ...]):
        self.reader = reader
        self.channels = channels
        self.dtype = np.dtype(reader.dtype)
        self.image_shape = reader.image_shape
        self.resolution = reader.resolution

    def get_channel(self, channel: int, split_rgb: bool = True) -> _MaxProjection:
        """Return the projection, sliceable like a channel."""
        return self

    def __getitem__(self, key: tuple[slice, slice]) -> np.ndarray:
        block = _to_numpy(self.reader.get_channel(self.channels[0], split_rgb=True)[key], self.dtype)
        for index in self.channels[1:]:
            np.maximum(block, _to_numpy(self.reader.get_channel(index, split_rgb=True)[key], self.dtype), out=block)
        return block


def _to_numpy(pixels: ty.Any, dtype: np.dtype) -> np.ndarray:
    """Return a writable numpy copy of an array-like (numpy, dask or zarr) region."""
    if hasattr(pixels, "compute"):
        pixels = pixels.compute()
    return np.array(pixels, dtype=dtype)


def is_identity_direction(direction: ty.Sequence[float] | None) -> bool:
    """Whether a 2D direction matrix is the identity (or unset)."""
    return direction is None or np.allclose(np.asarray(direction, dtype=float), (1.0, 0.0, 0.0, 1.0))


def _slice_size(y_slice: slice, x_slice: slice, shape: tuple[int, int]) -> tuple[int, int]:
    y0, y1, _ = y_slice.indices(shape[0])
    x0, x1, _ = x_slice.indices(shape[1])
    return max(0, y1 - y0), max(0, x1 - x0)
