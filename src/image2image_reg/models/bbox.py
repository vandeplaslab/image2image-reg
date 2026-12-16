"""Bounding box module."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk
from koyo.typing import PathLike
from loguru import logger


class MaskMixin:
    """Mask mixin."""

    mask_type: str

    def to_mask(self, image_shape: tuple[int, int], dtype: type = bool, value: bool | int = True) -> np.ndarray:
        """Return mask."""
        raise NotImplementedError("Must implement method")

    def to_sitk_image(self, image_shape: tuple[int, int], pixel_size: float = 1.0) -> sitk.Image:
        """Return image."""
        mask = self.to_mask(image_shape, dtype=np.uint8, value=255)
        image = sitk.GetImageFromArray(mask, isVector=False)
        image.SetSpacing((pixel_size, pixel_size))  # type: ignore[no-untyped-call]
        return image

    def to_file(self, name: str, output_dir: PathLike, image_shape: tuple[int, int]) -> Path:
        """Save bounding box to file."""
        from tifffile import imwrite

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        mask = self.to_mask(image_shape, dtype=np.uint8, value=255)
        imwrite(output_dir / f"{name}_{self.mask_type}.tiff", mask, compression="deflate")
        return output_dir / f"{name}_{self.mask_type}.tiff"


def _transform_to_polygon(v: np.ndarray | list | Polygon | None) -> Polygon | None:
    """Transform to polygon.

    A list can either be a single polygon (list of xy points) or a list of polygons (list of lists of xy points).
    """
    if v is None:
        return None
    if isinstance(v, list):
        if not v:
            raise ValueError("Polygon must have at least 1 value")
        # list of polygons - each item is an array of xy points
        if isinstance(v[0], (list, np.ndarray)) and np.asarray(v[0]).ndim == 2:
            return Polygon([np.asarray(v_) for v_ in v])
        return Polygon([np.asarray(v)])
    if isinstance(v, Polygon):
        return v
    return Polygon(v)


class Polygon(MaskMixin):
    """Polygon where data is in xy format."""

    xy: np.ndarray
    mask_type: str = "polygon"

    def __init__(self, xy: np.ndarray | list[np.ndarray]):
        self.xy = xy if isinstance(xy, list) else [xy]

    def to_dict(self, as_wsireg: bool = False) -> list:
        """Return dict."""
        if isinstance(self.xy, list):
            return [xy.tolist() for xy in self.xy]
        return self.xy.tolist()  # type: ignore[no-any-return]

    def to_mask(self, image_shape: tuple[int, int], dtype: type = bool, value: bool | int = True) -> np.ndarray:
        """Return mask."""
        import cv2

        filled = np.zeros(image_shape, dtype=np.uint8)
        for xy in self.xy:
            filled = cv2.fillPoly(filled, pts=[np.asarray(xy).astype(np.int32)], color=1)
        mask: np.ndarray = np.zeros(image_shape, dtype=dtype)
        mask[filled > 0] = value
        return mask

    def scaled(self, factor: float) -> Polygon:
        """Return a copy with coordinates multiplied by `factor` (e.g. to convert between pixel sizes)."""
        return Polygon([np.asarray(xy) * factor for xy in self.xy])

    def as_str(self) -> str:
        """Stringify bounding box."""
        return f"Polygon({len(self.xy)})"


class BoundingBox(MaskMixin):
    """Bounding box named tuple."""

    mask_type: str = "bbox"

    def __init__(self, x: int | list[int], y: int | list[int], width: int | list[int], height: int | list[int]):
        self.x = x if isinstance(x, list) else [x]
        self.y = y if isinstance(y, list) else [y]
        self.width = width if isinstance(width, list) else [width]
        self.height = height if isinstance(height, list) else [height]
        if not self.x or not (len(self.x) == len(self.y) == len(self.width) == len(self.height)):
            raise ValueError("Bounding box coordinates must have matching lengths")
        for x_value, y_value, width_value, height_value in zip(self.x, self.y, self.width, self.height, strict=False):
            if x_value < 0 or y_value < 0:
                raise ValueError("Bounding box coordinates must be non-negative")
            if width_value <= 0 or height_value <= 0:
                raise ValueError("Bounding box width and height must be greater than 0")

    def __repr__(self) -> str:
        """Repr."""
        return f"{self.__class__.__name__}<(x={self.x}, y={self.y}, width={self.width}, height={self.height}>"

    def to_dict(self, as_wsireg: bool = False) -> dict:
        """Return dict."""
        if as_wsireg:
            return {"X:": self.x, "Y": self.y, "Width": self.width, "Height": self.height}
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}

    def to_mask(self, image_shape: tuple[int, int], dtype: type = bool, value: bool | int = True) -> np.ndarray:
        """Return mask."""
        mask: np.ndarray = np.zeros(image_shape, dtype=dtype)
        for index in range(len(self.x)):
            mask = self._draw_bbox(mask, index, image_shape, value)
        return mask

    def _draw_bbox(self, mask: np.ndarray, index: int, image_shape: tuple[int, int], value: bool | int) -> np.ndarray:
        """Draw bounding box."""
        x = self.x[index]
        y = self.y[index]
        width = min(self.width[index], image_shape[1] - x)
        height = min(self.height[index], image_shape[0] - y)
        if width != self.width[index]:
            logger.trace(f"Bounding box width exceeds image width. Using clipped width {width}")
        if height != self.height[index]:
            logger.trace(f"Bounding box height exceeds image height. Using clipped height {height}")
        if width <= 0 or height <= 0:
            logger.trace("Bounding box is outside the image bounds. Skipping mask drawing.")
            return mask
        mask[y : y + height, x : x + width] = value
        return mask

    def scaled(self, factor: float) -> BoundingBox:
        """Return a copy with coordinates multiplied by `factor` (e.g. to convert between pixel sizes)."""
        return BoundingBox(
            x=[round(x * factor) for x in self.x],
            y=[round(y * factor) for y in self.y],
            width=[max(1, round(width * factor)) for width in self.width],
            height=[max(1, round(height * factor)) for height in self.height],
        )

    def as_str(self) -> str:
        """Stringify bounding box."""
        if len(self.x) == 1:
            return f"Bbox({self.x[0]}, {self.y[0]}, {self.width[0]}, {self.height[0]})"
        return f"Bbox({self.x}, {self.y}, {self.width}, {self.height})"


def _transform_to_bbox(v: tuple[int, int, int, int] | list[int]) -> BoundingBox:
    """Transform to bounding box."""
    if v is None:
        return None
    if isinstance(v, dict):
        return BoundingBox(**v)
    if isinstance(v, (list, tuple)):
        if isinstance(v, tuple):
            v = list(v)
        if not v:
            raise ValueError("Bounding box must have at least 1 value")
        if isinstance(v[0], (int, float)):
            return BoundingBox(*v)
        x = [v_[0] for v_ in v]
        y = [v_[1] for v_ in v]
        width = [v_[2] for v_ in v]
        height = [v_[3] for v_ in v]
        return BoundingBox(x, y, width, height)
    if isinstance(v, BoundingBox):
        return v
    return BoundingBox(*v)
