# image2image-reg

[![License](https://img.shields.io/pypi/l/image2image-reg.svg?color=green)](https://github.com/vandeplaslab/image2image-reg/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/image2image-reg.svg?color=green)](https://pypi.org/project/image2image-reg)
[![Python Version](https://img.shields.io/pypi/pyversions/image2image-reg.svg?color=green)](https://python.org)
[![CI](https://github.com/vandeplaslab/image2image-reg/actions/workflows/ci.yml/badge.svg)](https://github.com/vandeplaslab/image2image-reg/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/vandeplaslab/image2image-reg/branch/main/graph/badge.svg)](https://codecov.io/gh/vandeplaslab/image2image-reg)

Whole slide image registration using elastix and/or Valis-WSI.

## Overview

`image2image-reg` is a library for whole-slide image registration. It provides a command-line interface for performing
registration, transformation and evaluation of whole-slide image registrations. The library is inspired by `wsireg` and
`valis`. In fact, the registration workflow is a complete rewrite of the `wsireg` library to provide more flexibility
and control over the registration process.

## Differences from `wsireg`

- [DONE] Registrations are organized into `projects`. Project is a collection of configuration, logs, visualisations and images.
This should provide a more structured way of organizing your images and not cluttering the working directory.
- [WIP] Registrations can be initialized with `affine` matrix (to get a good starting point) - this will allow for faster
registration and hopefully better results.
- [WIP] Registrations can be focused on specific region of interest (mask) - while it's possible to do this in `wsireg`,
it's not as straightforward as it should be.
- [DONE] Better support for point and GeoJSON data.
- [DONE] Better CLI interface - more structured and easier to use.
- [DONE] Better logging - more informative and easier to debug.
- [DONE] Reusable registrations - since all registration data is contained within the project, it's much easier to re-run
certain tasks (such as export images) without having to re-run the registration process.

## Planned features:

- [WIP] Better support for `Valis` registrations.
- [WIP] Better support for masks.
- Add better measures and means of testing effectiveness of registration.
- Add better multi-processing support.
- Add 3D module for elastiX registrations.

## Valis registration

Valis registration is provided by the `image2image-valis` package. The `valis` and `simple-valis` commands are only
available when it is installed:

```bash
pip install "image2image-reg[valis]"        # BRISK/ORB/KAZE/... detectors, RANSAC/GMS matching, DeepFlow/elastix
pip install "image2image-reg[valis-torch]"  # adds DISK/DeDoDe, LightGlue/SuperGlue and RAFT (needs torch)
```

- feature detectors (`-D`): `vgg`, `sensitive_vgg`, `very_sensitive_vgg`, `orb_vgg`, `brisk`, `orb`, `kaze`, `akaze`,
  `daisy`, `latch`, `boost`, `disk`, `dedode`
- feature matchers (`-M`): `ransac`, `gms`, `lightglue_disk`, `lightglue_dedode`, `superglue` (SuperGlue needs a clone
  of SuperGluePretrainedNetwork set in `VALIS_SUPERGLUE_PATH`)
- non-rigid methods (`--non_rigid_method`): `deepflow`, `elastix`, `raft`

## Getting started

The library provides a command-line interface which can be invoked:

```bash
i2reg --help
```

Will generate output like this:

```bash
Usage: i2reg [OPTIONS] COMMAND1 [ARGS]... [COMMAND2 [ARGS]...]...

  Launch registration app.

Options:
  --version      Show the version and exit.
  --dev          Flag to indicate that CLI should run in development mode and catch all errors.
  --no_color     Flag to disable colored logs (essential when logging to file).
  -q, --quiet    Minimal output - only errors and exceptions will be shown.
  --debug        Maximum output - all messages will be shown.
  -v, --verbose  Verbose output. This is additive flag so `-vvv` will print `INFO` messages and -vvvv will print
                 `DEBUG` information.
  --log FILE     Write logs to file (specify log path).
  -h, --help     Show this message and exit.

Registration:
  elastix       Elastix whole-slide image registration.
  fiducial      Register whole-slide images using natural landmarks.
  valis         Valis registration.
  simple-valis  Valis registration.

Utility:
  convert    Convert images to pyramidal OME-TIFF or OME-Zarr.
  merge      Export images.
  transform  Transform command.
```

## Elastix registration

Register one or more images to a reference in one step:

```bash
i2reg elastix quick --reference he.ome.tiff --output_dir registration af.ome.tiff ihc.ome.tiff
```

This creates the project `registration/he.elastix` and pre-processes RGB images on a light background as brightfield
and all others as fluorescence. It then registers each image, exports it on the grid of the reference and writes
`registration-quality.html` to the project. Rigid and affine registration are used by default. Add a non-linear step
with `-R rigid -R affine -R nl`.

The same can be done step by step, which gives access to all settings:

```bash
i2reg elastix new -n sample -o projects
i2reg elastix add-image -p projects/sample.elastix -n he -i he.ome.tiff -P brightfield
i2reg elastix add-image -p projects/sample.elastix -n af -i af.ome.tiff -P fluorescence
i2reg elastix add-path -p projects/sample.elastix -s af -t he -R rigid -R affine
i2reg elastix register -p projects/sample.elastix
```

Every registration is saved when it finishes. Running `register` again only runs those that are missing, or whose
images, pre-processing or registration steps changed. Use `--overwrite` to run them all. A registration that
leaves the images misaligned is repeated once from an automatic start and the better of the two is kept, unless
`--no_retry` is given.

Reuse the settings of a project for other samples, each in its own directory. Then register them and review the
results on one page, worst first:

```bash
i2reg elastix from-template -t projects/sample.elastix -o projects -f "he=*_HE.ome.tiff" -f "af=*_AF.ome.tiff" samples/*
i2reg elastix register -p "projects/*.elastix"
i2reg elastix report -p "projects/*.elastix" -o report.html
```

Masks, crops, manual alignments, landmarks and attached files are not taken from the template, as they fit only its
own images. Pixel sizes are read from the new images. One of exactly 1 um cannot be told from a missing one, so the
template's is used instead with a warning; use e.g. `--pixel_size he=1` to set it. The report also writes `report.csv`
with the same measures. Registrations whose images or settings changed since they were run are listed as not
registered.

## Fiducial registration

Register each moving image directly to a common 2D reference. Use pyramidal TIFF or OME-Zarr for large slides so
coarse registration reads an existing pyramid level and fine registration reads only selected windows.

```bash
i2reg fiducial register --reference fixed.ome.tif --output_dir registration \
  --nonlinear --export slide-a.ome.tif slide-b.ome.tif

i2reg fiducial apply --transform registration/001-slide-a.ome.transform.json \
  --output registered.ome.tif slide-a.ome.tif
```

The default combination is SIFT, ratio matching, affine RANSAC and local displacement filtering. Select
`--detector orb`, `--matcher mutual`, `--model similarity` or `--selection ransac` to change those choices.
For fluorescence against H&E, use the DAPI channel by name or zero-based index and select hematoxylin
preprocessing on the H&E image.

```bash
i2reg fiducial register --reference fluorescence.ome.tif --reference_channel DAPI \
  --moving_preprocessing hematoxylin -o registration brightfield.ome.tif
```

The Python API is `register_fiducial` in `image2image_reg.workflows.fiducial`. Pass a path or a
`FiducialImage` for each input to configure its registration channel, preprocessing or XY pixel spacing.
The transform maps reference XY pixels to moving XY pixels for resampling. Use `FiducialTransform.load`
and `map_reference_points` to reuse it from Python. Export writes a full-resolution tiled OME-TIFF on the
reference grid. Per-image landmark CSVs give matching stages, inliers and errors in moving pixels. The
batch report records failures and any reason a requested nonlinear fit was declined. The affine remains
available in every successful transform. Use `--nonlinear` for B-spline or `--nonlinear_model tps` for a
smoothed thin-plate spline. In Python, set `nonlinear_model="tps"`. TPS uses up to 128 spatially spread
control points and evaluates the warp one export tile at a time.

The [public Xenium validation pair](https://www.10xgenomics.com/analysis-guides/he-to-xenium-dapi-image-registration-with-fiji)
can be evaluated with `benchmarks/fiducial_xenium.py`. Download the full-size `morphology_mip.ome.3.invert.tif`
and `morphology_he-shlee.png` files from section 1. Run registration and export in separate processes to measure
wall time and peak resident memory for each stage. The benchmark reports error at ten visually annotated locations
that are held out of the fit.

```bash
uv run python benchmarks/fiducial_xenium.py register morphology_mip.ome.3.invert.tif morphology_he-shlee.png benchmark-output
uv run python benchmarks/fiducial_xenium.py export morphology_mip.ome.3.invert.tif morphology_he-shlee.png benchmark-output
```

## Contributing

Contributions are always welcome. Please feel free to submit PRs with new features, bug fixes, or documentation improvements.

```bash
git clone https://github.com/vandeplaslab/image2image-reg.git

uv sync --group dev
uv run pytest
```

The project depends on `image2image-io`, which can pull geospatial packages such as `rasterio`. If your platform cannot
use a prebuilt wheel, install GDAL development headers first so `gdal-config` is available before syncing dependencies.
