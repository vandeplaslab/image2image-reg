"""Enums."""

from __future__ import annotations

import typing as ty
from enum import Enum


class ImageType(str, Enum):
    """Set the photometric interpretation of the image
    * "FL": background is black (fluorescence)
    * "BF": Background is white (brightfield).
    """

    DARK = "FL"
    LIGHT = "BF"


class CoordinateFlip(str, Enum):
    """Coordinate flip options
    * "h" : horizontal flip
    * "v" : vertical flip.
    """

    HORIZONTAL = "h"
    VERTICAL = "v"


class BackgroundSubtractType(str, Enum):
    """Background subtraction mode."""

    NONE = "none"
    SHARP = "sharp"
    SMOOTH = "smooth"
    BLACKHAT = "blackhat"
    TOPHAT = "tophat"
    BILATERAL = "bilateral"


ProcessingDefaults = ty.Literal["none", "basic", "light", "dark", "he", "pas", "postaf", "mip"]
PreprocessingOptionsWithNone = ty.get_args(ProcessingDefaults)
PreprocessingOptions = PreprocessingOptionsWithNone[1::]

NetworkTypes = ty.Literal[
    "random",
    "kk",
    "planar",
    "spring",
    "spectral",
    "shell",
    "circular",
    "spiral",
    "arf",
]
WriterMode = ty.Literal["sitk", "ome-zarr", "ome-tiff", "ome-tiff-by-plane", "ome-tiff-by-tile"]
ValisPreprocessingMethod = ty.Literal[
    "auto",
    # short-name
    "cs",
    "lum",
    "he",
    "mip",
    "i2r",
    # long-name
    "OD",
    "ChannelGetter",
    "ColorfulStandardizer",  # cs
    "Luminosity",  # lum
    "BgColorDistance",
    "StainFlattener",
    "Gray",
    "HEDeconvolution",
    "JCDist",
    "ColorDeconvolver",
    "NoProcessing",
    "HEPreprocessing",  # he
    "MaxIntensityProjection",  # mip
    "I2RegPreprocessor",  # i2r
]
# feature detectors of `image2image_valis`; `disk` and `dedode` need the `torch` extra of image2image-valis
ValisDetectorMethod = ty.Literal[
    # long-name
    "vgg",  # BRISK + VGG
    "sensitive_vgg",
    "very_sensitive_vgg",
    "orb_vgg",
    "boost",
    "latch",
    "daisy",
    "kaze",
    "akaze",
    "brisk",
    "orb",
    "disk",
    "dedode",
    # short-name
    "svgg",
    "vsvgg",
]
# `ransac` and `gms` filter descriptor matches; the others re-match aligned pairs (`lightglue_*` need the `torch` extra
# of image2image-valis, `superglue` a user-supplied copy of SuperGluePretrainedNetwork)
ValisMatcherMethod = ty.Literal["ransac", "gms", "lightglue_disk", "lightglue_dedode", "superglue"]
# non-rigid methods of `image2image_valis`; `raft` needs the `torch` extra of image2image-valis
ValisNonRigidMethod = ty.Literal["deepflow", "elastix", "raft"]
ValisInterpolation = ty.Literal["linear", "bicubic"]
ValisCrop = ty.Literal[True, False, "overlap", "reference"]
