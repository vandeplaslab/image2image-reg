# Current elastix registration workflow in image2image-reg - code review

Scope and method: read-only review of `/Users/lgmigas/Documents/GitHub/image2image-reg` (branch `main`, commit 412a399).
All paths below are relative to `src/image2image_reg/` unless they start with `tests/`, `venv/`, `pyproject.toml` or `CODE_REVIEW.md` (those are relative to the repo root).
Nothing was executed: no registration was run, so every statement is about what the code says, not about measured behaviour.
In each section, "Cited Findings" are verified facts about the code; "Inferences" are my own assessment (weaknesses, arithmetic,
and statements about elastix defaults that come from my knowledge of elastix, not from this repo).
Pinned engine: `itk==5.4.0`, `itk-elastix==0.19.2` (`pyproject.toml:46-47`).

## 1. What happens to an image between loading and elastix (preprocessing order and defaults)

### Takeaway
Every image is reduced to one uint8 plane (min-max scaled per channel, then max-projected, optionally CLAHE / x7 gain / inverted)
at full native resolution unless the user sets `downsample` or a pixel cap; the cap is disabled by default. There is no
modality-aware feature extraction (no stain deconvolution, no percentile clipping by default, no smoothing), so the image
handed to elastix is essentially a rescaled grey copy of the raw data.

### Cited Findings
- Entry point is `ImageWrapper.preprocess` (`wrapper.py:438-486`). Order: `_get_capped_image` (446) -> `_normalize_channel_axis_for_preprocessing` (452) -> `preprocess_dask_array` (453-458) -> `convert_and_cast` (461) -> `_set_registration_spacing` (463) -> `utils.preprocessing.preprocess` (470-478) -> mask resampled onto the final image grid (482-483).
- Reader is created with `get_simple_reader(..., init_pyramid=False)` (`wrapper.py:208`); `Modality.pixel_size` defaults to 1.0 (`models/modality.py`), `auto_add_modality` uses `reader.resolution or 1.0` (`workflows/_base.py:518`).
- Pixel cap: `DEFAULT_MAX_REGISTRATION_PIXELS = 0  # 1_000_000_000` (`constants.py:8`); 0/None/negative are normalised to "no cap" (`wrapper.py:29-33`). With no cap `_get_capped_image` returns `reader.pyramid[0]` at native pixel size (`wrapper.py:265-271`). With a cap it takes the first pyramid level whose pixel count is <= cap (275-282), otherwise the last level (284-287) followed by strided subsampling `factor = ceil(sqrt(n_pixels / cap))` (289-294; `_slice_spatial_axes`, `wrapper.py:134-140`, plain `[::factor]` slicing, no low-pass filter).
- `preprocess_dask_array` (`utils/preprocessing.py:122-164`):
  - 2D image: `scale_to_uint8_range(array, clip_percentile)` (135-136).
  - RGB image: `grayscale(array)` from image2image-io when a preprocessing exists (141-143). That function is a fixed luma `0.2125 R + 0.7154 G + 0.0721 B`, each term truncated to uint8 before summing (`venv/lib/python3.12/site-packages/image2image_io/utils/utilities.py:399-427`).
  - Multi-channel: select `channel_indices` (or `channel_names`) (153-156), then scale EACH channel independently with `scale_to_uint8_range` (158-161).
- `scale_to_uint8_range` (`utils/preprocessing.py:97-119`): if `clip_percentile` is None or >= 100 it is plain min-max `cv2.normalize(..., alpha=0, beta=255, NORM_MINMAX)` (109-110); otherwise lower bound = `array.min()`, upper bound = that percentile (estimated on a regular subsample above `_PERCENTILE_SAMPLE_PIXELS`), clip, rint to uint8 (111-119). `Preprocessing.clip_percentile` defaults to None (`models/preprocessing.py:104`).
- `convert_and_cast` (`utils/preprocessing.py:230-237`): `sitk.RescaleIntensity` then cast to uint8 when not already uint8.
- `utils.preprocessing.preprocess` (`utils/preprocessing.py:847-901`): deep-copies the model (862); `preprocessing.as_uint8 = True` is always forced (873); if `downsample > 1` AND background subtraction is requested the image is downsampled BEFORE intensity processing (875-880), otherwise intensity processing runs at the full (capped) resolution and downsampling happens afterwards in `preprocess_spatial`; then `preprocess_intensity` (882) and `preprocess_spatial` (884-893); raises if the result is not a single plane (895-900).
- The `check` argument of `preprocess` (855, 864-871) would force DARK -> no invert, LIGHT -> no MIP, no contrast enhance, invert if RGB. No caller in `src` passes `check=True` (grep), and `image_type` is read nowhere else in the elastix path (only `utils/preprocessing.py:865,867` and a Valis key list `valis/utilities.py:29`). So DARK vs LIGHT has no automatic effect at registration time; only the explicit boolean flags matter.
- `preprocess_intensity` order (`utils/preprocessing.py:552-584`): (1) `reduce_to_single_plane` (562; max-intensity projection if `max_intensity_projection` and depth > 1, else mean projection with a warning, 536-549); (2) background subtraction if requested (564-566); (3) `equalize_histogram` -> CLAHE `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16))` (568-571, 344-349; global `cv2.equalizeHist` is commented out at 569); (4) `contrast_enhance` -> `cv2.convertScaleAbs(image, alpha=7, beta=1)` (572-574, 319-323); (5) `invert_intensity` -> `sitk.InvertIntensity`, after which pixels that were `< 1` before inversion are set back to 0 (575-577, 304-316); (6) user `custom_processing` callables (579-582); (7) spacing set to `pixel_size` (583).
- Background subtraction modes (`utils/preprocessing.py:478-500`): `sharp`, `smooth`, `blackhat`, `tophat`, `bilateral`; kernel diameters are in micrometres: noise 250, blackhat 100, tophat 40, with the morphological kernel capped at 15 px on an area-averaged downscaled copy (`utils/preprocessing.py:32-36`, `_estimate_background` 386-426). Default is `BackgroundSubtractType.NONE` (`models/preprocessing.py:105`).
- `preprocess_spatial` order (`utils/preprocessing.py:651-788`): downsample by integer `sitk.Shrink` (685-686, `downsample_image` 639-648) -> `affine` (692) -> `flip` (711) -> `rotate_counter_clockwise` (726) -> `translate_x/translate_y` (741) -> crop by `crop_bbox` / `crop_polygon` when `use_crop` (761-785; polygon crop zeroes pixels outside the polygon via `_zero_outside_polygon`, 791). Each step is recorded as an elastix-style "initial" transform and the crop as `original_size_transform`.
- Model defaults (`models/preprocessing.py:96-129`): `image_type=DARK`, `max_intensity_projection=True`, `equalize_histogram=False`, `contrast_enhance=False`, `invert_intensity=False`, `channel_indices=None`, `channel_names=None`, `as_uint8=True`, `clip_percentile=None`, `background_subtract=NONE`, `affine=None`, `rotate_counter_clockwise=0`, `flip=None`, `translate_x=0`, `translate_y=0` (typed `int`), `downsample=1`, `use_crop=False`, `transform_mask=False`, `use_mask=True`.
- Presets (`models/preprocessing.py`): `basic` (410-425) DARK + MIP; `fluorescence` (428-445) DARK + MIP + `contrast_enhance=True`; `postaf` (448-484) picks a "bright/brightfield" channel -> invert + CLAHE, else "egfp" -> CLAHE, else all-but-brightfield -> CLAHE, but ONLY if `channel_names` is passed as a kwarg; `dapi` (487-507) selects a channel whose name contains "dapi" (same kwarg condition), CLAHE on, contrast enhance off; `brightfield` (510-527) and `he` (530-547) LIGHT, no MIP, `invert_intensity=True`; `pas` (550-569) LIGHT, invert + CLAHE.
- CLI mapping (`cli/_common.py:352-394`): "dark"/"fluorescence" -> `Preprocessing.fluorescence()` (362-363); "light"/"brightfield" -> `brightfield()` (364-365); "basic" (366-367); "postaf" (368-369); "pas" (370-371); "he" (372-373); "mip" -> `Preprocessing.dapi()` (374-375). All are called with NO kwargs, so the channel-name matching in `postaf()`/`dapi()` never triggers from the CLI (`utils/utilities.py:83-85` returns unchanged when `channel_names` is absent). The CLI default preprocessing is `["basic"]` (`cli/_common.py:315-316`).
- `auto_add_modality` (the only CLI route, `cli/elastix.py:369`) then overwrites `preprocessing.channel_names = reader.channel_names` and `preprocessing.channel_indices = reader.channel_ids`, i.e. ALL channels (`workflows/_base.py:509-510`). `cli/elastix.py` has no channel option (grep for "channel" returns nothing).
- Per-edge overrides: a registration path can carry its own `source_preprocessing` / `target_preprocessing` (`workflows/elastix.py:724-767`), used at `workflows/elastix.py:1051-1065`.
- Cache: preprocessed image is written as `{name}[-regpx=N]_hash={6 chars}.tiff` plus a 512 px PNG thumbnail, the initial / original-size transforms and the mask (`wrapper.py:318-372`).
- A second, richer preprocessing framework exists in `preprocessing/step.py` / `preprocessing/workflow.py` (colour standardiser, luminosity, background colour distance, stain flattener, Macenko H&E deconvolution, etc.) but it is not called by the elastix workflow; `CODE_REVIEW.md` records it as test-only and "future migration target".

### Inferences
- From the CLI, a multi-channel fluorescence image (CODEX / IF / multi-channel AF) is always reduced to a max projection over ALL channels after each channel was min-max stretched to 0-255 independently. A dim, noisy or empty channel is therefore amplified to full range and can dominate the projection; the "mip"/dapi preset does not actually isolate DAPI on this route. Channel selection is only reachable from the Python API or the GUI.
- Min-max scaling with `clip_percentile=None` means one hot pixel (debris, saturated bead, ablation-mark glare) sets the top of the 8-bit range and compresses the tissue signal into a few grey levels. Mutual information then runs on 32 bins (16 for rigid) of an already compressed histogram.
- `contrast_enhance` (default ON for the "dark"/"fluorescence" preset) is a x7 linear gain with saturation: everything above grey level 36 becomes 255. On dense AF this yields a near-binary tissue silhouette (good for coarse alignment, poor for fine detail); on sparse DAPI it turns nuclei into saturated dots on black.
- CLAHE uses a fixed 16 x 16 tile grid independent of image size or pixel size. On a 40,000 px slide each tile is about 2,500 px (1.25 mm at 0.5 um/px), on a small image it is a few tens of pixels, so the same preset gives very different local contrast across images of different size. It also amplifies background noise in empty regions.
- RGB brightfield is reduced to luma and inverted. PAS (magenta) and H&E (pink/purple) differ mostly in chroma and saturation, which luma underweights; nuclei are not separated from eosin/PAS-positive material, so the brightfield image does not resemble DAPI. The `sitk_inv_int` re-zeroing only affects pixels that were exactly 0 before inversion (black padding of stitched mosaics); white glass (about 255) becomes about 0 by inversion itself.
- Order issue: intensity processing (CLAHE, gain) runs at full resolution and the integer `sitk.Shrink` downsample happens afterwards (except when background subtraction is on). `sitk.Shrink` averages over the shrink block (my understanding of SimpleITK; not verified here); the cap path's `[::factor]` slicing does not, so it aliases.
- With the cap disabled and `downsample=1`, a 0.5 um/px whole slide (for example 40,000 x 40,000 = 1.6e9 px) is passed to elastix at full size. Elastix converts to float internally (`FixedInternalImagePixelType float`), i.e. roughly 6.4 GB per image before pyramids. Registration at 0.5 um/px with a random sampler of 10,000 points is also dominated by pixel noise rather than tissue structure.

### Gaps
- `image2image_io` reader internals (what `reader.pyramid` contains with `init_pyramid=False`, how `reader.resolution` is derived) were not inspected.
- What defaults the image2image GUI passes (channels, downsample, cap) was not inspected; only the library and its CLI were read.
- No timing or memory measurement was made.

## 2. Mask handling

### Takeaway
User-supplied masks are passed to elastix as fixed/moving masks, but there is no automatic tissue detection in `register`, and
a target mask silently switches off elastix's automatic initialization unless `--initialize_with_mask` is given.

### Cited Findings
- Mask sources: `preprocessing.mask` (file / array / GeoJSON), `mask_bbox`, `mask_polygon`, only when `use_mask` is True (`wrapper.py:224-238`); exactly one source is allowed (`workflows/_base.py:40-47`, `569-573`). Bbox/polygon coordinates are in full-resolution pixels and rescaled to the registration grid (`wrapper.py:525-553`).
- `add_modality(..., transform_mask=True)` sets `preprocessing.transform_mask = True` unless the user set it explicitly (`workflows/_base.py:534`, `589-591`), whereas the model default is False (`models/preprocessing.py:122`). With `transform_mask` the mask goes through the same spatial steps as the image; otherwise it is resampled onto the final image grid with an identity transform and nearest neighbour (`wrapper.py:157-162`, `467`, `482-483`).
- In `register_2d_images` masks are shrunk with the image when a cap applies and resampled to the image grid (`elastix/registration_utils.py:199-209`), then passed to elastix: `registrar.SetMovingMask(moving_mask)` / `registrar.SetFixedMask(fixed_mask)` (246-249). Target = fixed, source = moving (239).
- Initialization coupling (`elastix/registration_utils.py:272-277`): for the first parameter map, `if fixed_mask is not None and not initialize_with_mask: AutomaticTransformInitialization = false, else true`. Docstring in `workflows/elastix.py:1015-1018`: with the flag on, "Elastix then maps the centre of the target mask onto the centre of the moving image (or of its mask). Off by default, which starts the first registration from the identity whenever the target has a mask."
- A test pins this: target with two blobs and a mask over one; `initialize_with_mask=False` gives initial translation (0, 0), `True` gives about (60, 60) (`tests/test_registration_chains.py:192-224`).
- All presets set `ErodeMask = false`, with the comment "could also be true - need to experiment" (`elastix/registration_map.py:32`).
- Automatic tissue masking exists as `utils/mask.generate_tissue_mask` (Gaussian smoothing, Otsu threshold, closing, small-object removal, hole filling, dilation; `utils/mask.py:25-75`) but nothing in `src/image2image_reg` calls it (grep); it is used by a GUI dialog in the sibling image2image repo (`image2image/src/.../qt/_wsi/_mask.py:605`). `compute_mask_to_bbox` (`utils/preprocessing.py:587`) is unused.
- Crop is a separate mechanism (`use_crop` + `crop_bbox` / `crop_polygon`, `utils/preprocessing.py:761-785`); a mask is never converted into a crop automatically. The model docstring says "At times it is better to use the mask to find a cropping area then use the mask during the registration process as errors are frequent" (`models/preprocessing.py:86-87`).

### Inferences
- Without a mask, elastix samples uniformly over the whole fixed canvas. For a small tissue on a large slide, or sparse DAPI on black, most of the 10,000 samples are background-background pairs that carry no alignment information; with MI this biases towards "overlap the backgrounds".
- The default (target mask -> identity start) is only correct when both images already share a physical frame. For images with different canvas sizes / FOV origins the identity start can be millimetres off, and the user gets no warning. Conversely, with no mask the start is whatever elastix's automatic initialization does (see section 4).
- With a fixed mask and `ErodeMask=false`, elastix's multi-resolution smoothing mixes outside-mask intensities into the mask border at coarse levels (elastix manual recommends `ErodeMask true` when the mask border is artificial, for example a bbox or hand-drawn polygon). This is elastix knowledge, not verified in this repo.
- Masks are binary nearest-neighbour resamples of user shapes; there is no moving-mask/fixed-mask overlap check before registration.

### Gaps
- Not verified at runtime how elastix 0.19.2 combines `AutomaticTransformInitialization true` with a fixed and a moving mask (the docstring and the test only cover the fixed-mask centre).
- GUI mask workflow (how often users create masks) not inspected.

## 3. Exact elastix parameters of every preset

### Takeaway
All presets derive from one base: single-channel Mattes mutual information, random sampler with 10,000 samples, ASGD, 10
recursive pyramid levels, 200 iterations per level, with hand-set `MaximumStepLength` lists; non-rigid presets are plain
B-spline with no regulariser. "ams" / "anc" variants swap the metric; nothing else differs.

### Cited Findings
- Base (`elastix/registration_map.py:26-61`), shared by every preset unless overridden:

| Parameter | Value |
| --- | --- |
| Registration | MultiResolutionRegistration |
| Metric | AdvancedMattesMutualInformation |
| NumberOfHistogramBins | 32 |
| ImageSampler | Random |
| NumberOfSpatialSamples | 10000 |
| NewSamplesEveryIteration | true |
| MaximumNumberOfSamplingAttempts | 25 |
| RequiredRatioOfValidSamples | 0.05 |
| Optimizer | AdaptiveStochasticGradientDescent |
| MaximumNumberOfIterations | 200 |
| MaximumStepLength | 100, 75, 66, 50, 25, 15, 10, 10, 5, 1 (line 18) |
| NumberOfResolutions | 10 |
| FixedImagePyramid / MovingImagePyramid | FixedRecursiveImagePyramid / MovingRecursiveImagePyramid |
| Interpolator | LinearInterpolator |
| BSplineInterpolationOrder / FinalBSplineInterpolationOrder | 1 / 1 |
| ResampleInterpolator | FinalNearestNeighborInterpolator |
| AutomaticScalesEstimation | true |
| AutomaticTransformInitialization | true (overridden at run time, see section 4) |
| HowToCombineTransforms | Compose |
| ErodeMask | false |
| Fixed/MovingInternalImagePixelType | float |
| DefaultPixelValue | 0 |
| UseDirectionCosines | true |
| WriteResultImage / WriteTransformParametersEachResolution | false / true |
| ResultImagePixelType / ResultImageFormat | short / mha |

- Keys that appear nowhere in the file (verified by reading all 152 lines): `ImagePyramidSchedule` (except `fi_correction` and `nl3`), `AutomaticTransformInitializationMethod`, `AutomaticParameterEstimation`, `SP_a` / `SP_A` / `SP_alpha`, `NumberOfSamplesForExactGradient`, `UseRandomSampleRegion` / `SampleRegionSize`, `FixedLimitRangeRatio` / `MovingLimitRangeRatio`, any second metric or `Metric0Weight`, `TransformBendingEnergyPenalty`, `TransformRigidityPenalty`, `CorrespondingPointsEuclideanDistanceMetric`, `MultiMetricMultiResolutionRegistration`, `RandomCoordinate` sampler, `Scales`.
- Presets (`elastix/registration_map.py:63-132`); only differences from the base are listed:

| Preset | Transform | Bins | Res. | Iter. | Samples | MaximumStepLength | B-spline grid | Other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rigid | EulerTransform | 16 | 10 | 200 | 10000 | base list | - | - |
| rigid_expanded | Euler | 16 | 10 | 500 | 30000 | base | - | - |
| rigid_extreme | Euler | 16 | 10 | 500 | 75000 | base | - | - |
| affine | AffineTransform | 32 | 10 | 200 | 10000 | base | - | - |
| affine_expanded | Affine | 32 | 10 | 500 | 30000 | base | - | - |
| affine_extreme | Affine | 32 | 10 | 500 | 75000 | base | - | - |
| similarity | SimilarityTransform | 32 | 10 | 200 | 10000 | base | - | - |
| similarity_expanded | Similarity | 32 | 10 | 200 | 30000 | base | - | keeps 200 iterations (comment line 84) |
| similarity_extreme | Similarity | 32 | 10 | 200 | 75000 | base | - | keeps 200 iterations |
| nl | BSplineTransform | 32 | 10 | 200 | 50000 | 100, 90, 70, 50, 40, 30, 20, 10, 1, 1 | FinalGridSpacingInPhysicalUnits 100; GridSpacingSchedule 512, 392, 256, 128, 64, 32, 16, 4, 2, 1 (each given for x and y) | AutomaticTransformInitialization false |
| nl_reduced | BSpline | 32 | 5 | 150 | 50000 | 50, 40, 30, 20 (4 values for 5 levels) | final 100; schedule 392, 256, 128, 64, 32 | - |
| nl_mid | BSpline | 32 | 5 | 200 | 50000 | 100, 70, 50, 30, 10 | final 150; schedule 512, 128, 64, 32, 2 | - |
| nl_expanded | BSpline | 32 | 10 | 1000 | 30000 | nl list | final 50; nl schedule | fewer samples than `nl` |
| nl_extreme | BSpline | 32 | 10 | 1000 | 75000 | nl list | final 50; nl schedule | - |
| nl2 | BSpline | 32 | 10 | 200 | 15000 | 25, 20, 15, 10, 10, 8, 5, 5, 5, 2 | final 75; nl schedule | - |
| nl3 | BSpline | 32 | 1 | 1000 | 125000 | 10 | final 200; schedule 8 | Fixed/MovingImagePyramidSchedule 4 4 (single level at 4x) |
| fi_correction | Euler | 16 | 4 | 75 | 10000 | 100, 50, 20, 10 | - | ImagePyramidSchedule 8 8 4 4 2 2 1 1; AutomaticTransformInitialization false; WriteResultImage true; WriteTransformParametersEachResolution false |

- Metric variants (`elastix/registration_map.py:135-141`): `rigid_ams`, `affine_ams`, `similarity_ams`, `nl_ams` set `Metric = AdvancedMeanSquares`; `*_anc` set `Metric = AdvancedNormalizedCorrelation`. `*_test` variants set `MaximumNumberOfIterations = 10` and are excluded from `AVAILABLE_REGISTRATIONS` (144-152).
- A registration path may also name an elastix parameter text file instead of a preset (`elastix/registration.py:47-74`; validated in `workflows/elastix.py:623-680`).
- A path such as `["rigid", "affine", "nl"]` becomes one elastix run with several parameter maps (`elastix/registration_utils.py:254-285`), i.e. the standard elastix multi-stage chain with `HowToCombineTransforms = Compose`.

### Inferences
- Pyramid: with no `ImagePyramidSchedule`, elastix defaults to factor 2 per level (elastix knowledge), so 10 levels start at 512x downsampling. A 40,000 px side becomes about 78 px at the coarsest level; a 5,000 px side becomes about 10 px; a 2,000 px side becomes about 4 px. The first levels on small images are therefore meaningless or harmful (the transform can drift on a 4 to 10 px image for 200 iterations and the later levels have to recover with shrinking step lengths). `minimum_pyramid_size` (section 5) was added for this but is off by default.
- Units: `MaximumStepLength` is in physical units (elastix manual: default is the mean voxel spacing). Image spacing is set in micrometres (`wrapper.py:463`), so the base list means 100 um at the coarsest level down to 1 um at the finest. At 0.5 um/px the final cap is 2 px per iteration; at 5 um/px it is 0.2 px. The lists are therefore tuned to one unstated pixel size and are not adapted to the image.
- `FinalGridSpacingInPhysicalUnits = 100` is 100 um when spacing is in um. With the `nl` schedule the control-point spacing per level is 51.2 mm, 39.2 mm, 25.6 mm, 12.8 mm, 6.4 mm, 3.2 mm, 1.6 mm, 400 um, 200 um, 100 um. The first three levels are coarser than a 25 mm slide (effectively a low-order global warp) and the jump from 1.6 mm to 400 um is 4x in one level.
- No regularisation in any `nl*` preset (no bending-energy or rigidity penalty) combined with MI on mismatched textures (dense AF vs punctate DAPI), 50 to 100 um control spacing and up to 1000 iterations per level (`nl_expanded`, `nl_extreme`) gives the optimiser freedom to create non-physical local deformation in low-information regions. No folding check follows (section 8).
- `nl_expanded` (30,000 samples) samples less than `nl` (50,000) while having 4x the parameters at the finest level and 5x the iterations; the naming suggests the opposite.
- `nl_reduced` gives 4 step lengths for 5 resolutions. My recollection of elastix's `ReadParameter` fallback is that a missing per-level entry falls back to entry 0, which would give the FINEST level the largest step (50 um). Unverified; see Gaps.
- 10,000 random samples out of up to about 1e9 pixels is a sampling fraction near 1e-5; with `NewSamplesEveryIteration` the stochastic gradient is noisy, and with 32 x 32 joint-histogram bins the MI estimate per iteration is coarse. Rigid uses 16 bins.
- `Random` sampler picks voxel centres only; `RandomCoordinate` (off-grid, recommended in the elastix manual for MI with B-splines to avoid grid artefacts) is not used. `BSplineInterpolationOrder 1` is irrelevant because the interpolator is `LinearInterpolator`.
- `ResampleInterpolator = FinalNearestNeighborInterpolator` only affects elastix's own result image (not written by default); export uses the library's own resampling.

### Gaps
- Elastix defaults for unspecified keys (pyramid schedule, `AutomaticTransformInitializationMethod`, `AutomaticParameterEstimation`, whether ASGD uses `AutomaticScalesEstimation`, behaviour for a too-short per-level list) are from my memory of the elastix manual/source, not verified against itk-elastix 0.19.2 in this review.
- The effective parameters written by elastix (`TransformParameters*.txt`, `elastix.log` in `{source}-{target}_reg_output`) were not inspected because nothing was run.

## 4. Initialization before elastix

### Takeaway
The elastix path has no automatic coarse alignment of its own: it relies on elastix's built-in centre alignment (or identity
when a target mask exists) plus whatever the user typed in as rotate / flip / translate / affine. Phase correlation exists
only as an interactive GUI helper for translation; there is no rotation, flip or scale search and no feature-based
pre-alignment.

### Cited Findings
- Run-time override (`elastix/registration_utils.py:272-283`): first parameter map gets `AutomaticTransformInitialization = true` unless a fixed (target) mask exists and `initialize_with_mask` is False, in which case `false`; all later maps get `false`. The preset's own value is overwritten, so an `nl`-first path without a target mask also gets `true`.
- No `AutomaticTransformInitializationMethod` is set in any preset (`elastix/registration_map.py`, full read).
- Manual pre-transforms, applied to the moving (and/or fixed) image during preprocessing and stored as "initial" transforms (`utils/preprocessing.py:692-760`): `affine` (3x3 matrix or JSON path; docstring: "Slightly broken so please avoid for the time being", `models/preprocessing.py:69-70`), `flip` (h/v), `rotate_counter_clockwise` (rotation about the image centre with expanded bounds, `elastix/transform_utils.py:431-462`), `translate_x` / `translate_y` (integers, `models/preprocessing.py:112-113`).
- `elastix/auto_translate.estimate_translation` (`elastix/auto_translate.py`, 134 lines): preprocesses both images with a cap of `AUTO_TRANSLATE_MAX_REGISTRATION_PIXELS = 1_000_000` (18), resamples them on a common physical grid, computes Sobel gradient magnitude after 1/99 percentile normalisation (83-88) with a Hann window, runs `cv2.phaseCorrelate` (131) and rejects a response below `AUTO_TRANSLATE_MIN_PHASE_RESPONSE = 0.1` (21, 132). It returns a translation only. It is not called from `ElastixReg.register` or the CLI (grep); the caller is a GUI dialog in the sibling repo (`image2image/src/.../qt/_wsi/_auto_translate.py:58`).
- `fi_correction` preset (rigid, no auto-init, 4 levels) is the only "refine from current position" preset (`elastix/registration_map.py:122-131`).
- Fiducial (SIFT/ORB + RANSAC) registration exists as a separate workflow (`fiducial.py`, `workflows/fiducial.py`; section 10) and is not used to initialise elastix: grep for `from_i2r|i2r` in `workflows/elastix.py`, `workflows/_base.py`, `cli/elastix.py` finds nothing.
- Chains: in a source -> through -> target chain only the first modality's initial transform is applied; intermediates must share the spatial frame of both hops (`workflows/elastix.py:294-320`).

### Inferences
- Elastix's default `AutomaticTransformInitializationMethod` is `GeometricalCenter` (elastix knowledge): it aligns the centres of the image canvases, not of the tissue. For two scans of the same section with different canvas size / FOV (a CODEX crop vs a full-slide AF, or a non-rectangular brightfield mosaic with padding) the tissue offset after centre alignment can be millimetres. `CenterOfGravity` (intensity-weighted) is not offered.
- A gradient-descent optimiser on MI has a small capture range for rotation (commonly quoted about 15 to 20 degrees) and none for flips. Slides mounted rotated by 90/180 degrees or mirrored will fail unless the user enters the rotation/flip by hand; nothing detects this.
- Scale: `rigid` cannot correct a wrong pixel size. `Modality.pixel_size` defaults to 1.0 and `auto_add_modality` falls back to 1.0 when the reader has no resolution, so missing or wrong metadata silently produces a scale error that only `affine` / `similarity` can absorb, starting from a wrong centre alignment.
- Integer `translate_x` / `translate_y` and the `int()` truncation noted in `CODE_REVIEW.md` (transform_utils crop / translation) are sub-pixel-to-one-pixel effects, negligible next to the issues above.
- The 512x coarsest level acts as the only "global search": it is a blurred thumbnail on which ASGD takes 200 stochastic steps of up to 100 um. For large slides 100 um per step x 200 steps bounds the travel at that level to about 20 mm in the best case, but in practice the stochastic gradient on a 78 px image is weak.

### Gaps
- Runtime behaviour of elastix's automatic initialization with masks in 0.19.2 not verified.
- Whether the GUI applies `estimate_translation` automatically or only on request was not checked.

## 5. `histogram_match`, `minimum_pyramid_size`, `max_registration_pixels` and the effective pixel size

### Takeaway
All three are off by default. By default a 0.5 um/px slide is registered at 0.5 um/px with the full 10-level pyramid; the cap
only changes resolution when the user passes `-X`, and it is applied once, in preprocessing, not again inside
`register_2d_images`.

### Cited Findings
- Defaults: `register_2d_images(..., histogram_match=False, return_image=False, max_registration_pixels=DEFAULT_MAX_REGISTRATION_PIXELS, minimum_pyramid_size=None, initialize_with_mask=False)` (`elastix/registration_utils.py:150-160`); `ElastixReg.register` has the same defaults (`workflows/elastix.py:992-1000`); CLI: `--initialize_with_mask/--no_initialize_with_mask` (`cli/elastix.py:707`), `--minimum_pyramid_size` (716, "Off by default"), `--histogram_match/--no_histogram_match` (723), `-X/--max_registration_pixels` (731; accepts K/M/B suffixes and 0/off, parser at 87-114).
- `max_registration_pixels`: applied in `ImageWrapper._get_capped_image` (section 1). `ElastixReg._coregister_images` then calls `register_2d_images(..., max_registration_pixels=None, ...)` (`workflows/elastix.py:867`), so `_cap_sitk_image` (`elastix/registration_utils.py:134-147`, `factor = ceil(sqrt(n_pixels / cap))`, `sitk.Shrink`) is a no-op in the workflow and only matters for direct callers. The cap factor is recorded (`workflows/elastix.py:835-837`) and undone when building the output grid (`workflows/elastix.py:2086-2096`), so export is at full resolution.
- `histogram_match` (`elastix/registration_utils.py:211-218`): `sitk.HistogramMatchingImageFilter` with 64 histogram levels, 7 match points, `ThresholdAtMeanIntensityOn`, executed as `matcher.Execute(source_image, target_image)`, i.e. the moving image is matched to the fixed image, on the already preprocessed uint8 images, over the whole image (masks are not used).
- `minimum_pyramid_size` (`elastix/registration_utils.py:256-271`): `smallest_side = min(all four image sides in pixels)` (221); `levels = max(1, 1 + floor(log2(smallest_side / max(1, minimum_pyramid_size))))`, capped at the preset's `NumberOfResolutions`; if fewer, every per-level list of length `original_levels` keeps its LAST `levels` entries, `*Schedule` lists of length `2 * original_levels` keep their last `2 * levels`, `NumberOfResolutions` is rewritten, and for `BSplineTransform` `MaximumStepLength` is removed entirely (comment: "Whole-slide steps can move across a small image in one iteration. Use Elastix's voxel-spacing default for the shortened pyramid.").
- Tests: `tests/test_register.py:133-142` checks that a cap of 1,000,000 reduces the registration image and records a cap factor > 1.

### Inferences
- Effective registration pixel size for a 0.5 um/px slide of 40,000 x 40,000 px (1.6e9 px), using `factor = ceil(sqrt(n / cap))` when no suitable pyramid level exists:
  - default (cap 0 = off, `downsample=1`): 0.5 um/px, 1.6e9 px.
  - cap 1e9 (the commented-out former default): factor 2 -> 1.0 um/px, 4e8 px.
  - cap 1e8: factor 4 -> 2.0 um/px.
  - cap 1e7: factor 13 -> 6.5 um/px.
  - cap 1e6 (the auto-translate value): factor 40 -> 20 um/px.
  When the file has a pyramid, the first level under the cap is used instead, so the result depends on the file's pyramid layout (for example levels at 2x steps: cap 1e8 -> level 2 at 2.0 um/px).
- Source and target are capped independently, so the two images can end up at different pixel sizes (elastix handles this through spacing, but the pyramid levels then correspond to different physical blur for each image, and `minimum_pyramid_size` uses the smaller pixel count of the two).
- `minimum_pyramid_size` example: smallest side 5,000 px, value 64 -> `1 + floor(log2(78.1)) = 7` levels (coarsest 64x -> 78 px). Without it the coarsest level is 5000 / 512 = about 10 px.
- Because the trimmed linear presets keep the LAST step lengths, a 7-level rigid run starts at 50 um instead of 100 um per iteration: trimming also shrinks the capture range.
- Histogram matching moving -> fixed across modalities (for example inverted PAS luma vs DAPI) forces the moving histogram into the fixed one including the background mode; MI is already invariant to monotone remapping, so the benefit is limited to the `ams` / `anc` metrics, and `ThresholdAtMeanIntensity` assumes a dark background in both images.

### Gaps
- No measurement of which pyramid levels the readers expose for typical CZI / OME-TIFF / SVS inputs.

## 6. Multi-scale / multi-resolution strategy beyond elastix's own pyramid

### Takeaway
There is none: one elastix run on one whole-slide grey image per graph edge. `elastix/tiles.py` is tile-wise resampling for
previews and export, not tile-wise registration.

### Cited Findings
- `elastix/tiles.py` (114 lines) provides `resample_region`: memory-bounded resampling of a region through an existing transform; used for zoom previews (`workflows/elastix.py:1378+`) and by the fiducial export.
- `ElastixReg.register` performs exactly one `_coregister_images` call per edge (`workflows/elastix.py:1037-1087`); there is no second pass at higher resolution, no ROI / patch refinement and no coarse-to-fine re-preprocessing.
- The only multi-scale mechanism is elastix's `NumberOfResolutions` with recursive pyramids (`elastix/registration_map.py:35,45,49`), plus the B-spline `GridSpacingSchedule`.
- By contrast the fiducial workflow does a coarse pass at `max_side=2048` followed by tile-wise refinement at `max_side * 4` with `refine_tiles=6` (`fiducial.py:186-239`, `workflows/fiducial.py:253-367`), and the Valis path has an explicit micro-registration stage (`valis/utilities.py:446-474`).

### Inferences
- The same preprocessed image serves both the global search and the fine non-rigid stage. Features that help coarse alignment (tissue outline, saturated silhouette from the x7 gain) are not the ones that help fine alignment (nuclei, fibres), and there is no way to give different preprocessing to different stages of one path.
- Because the default has no cap, the "fine" stage runs at native resolution, where cross-modality correspondence at the single-pixel scale is weakest (DAPI puncta vs AF texture) and the 10,000-sample MI estimate is noisiest; an intermediate working resolution (several um/px) followed by local refinement is not available.

### Gaps
- None beyond the general caveat that nothing was run.

## 7. Multi-channel / multi-metric registration

### Takeaway
Not supported in the elastix path: one fixed and one moving single-plane uint8 image, one metric per stage.

### Cited Findings
- `utils.preprocessing.preprocess` raises if the result is not a single plane or has more than one component (`utils/preprocessing.py:895-900`).
- `itk.ElastixRegistrationMethod.New(fixed_image, moving_image)` is called with exactly one image each (`elastix/registration_utils.py:239`); no `AddFixedImage` / `AddMovingImage`, no point sets.
- Every preset has `Registration = MultiResolutionRegistration` and a single `Metric` (`elastix/registration_map.py:43,52`); no preset uses `MultiMetricMultiResolutionRegistration`, metric weights or a penalty term.
- Available single metrics: AdvancedMattesMutualInformation (default), AdvancedMeanSquares (`*_ams`), AdvancedNormalizedCorrelation (`*_anc`) (`elastix/registration_map.py:135-141`). No NormalizedMutualInformation, no gradient / edge-based or MIND-like representation.
- Multi-channel images are collapsed by max (or mean) projection (`utils/preprocessing.py:536-549`).

### Inferences
- A multi-channel IF image cannot contribute, say, DAPI and an AF-like channel as separate metric terms, and an RGB brightfield image cannot contribute separate stain channels. The user must pick one representation per image, and from the CLI cannot even pick the channel (section 1).
- Because there is no penalty metric, the non-rigid stage cannot be regularised without a custom parameter file, and a custom file with multiple metrics would still receive only one image pair.

### Gaps
- Whether a user-supplied parameter file with `MultiMetricMultiResolutionRegistration` plus `TransformBendingEnergyPenalty` (which needs no extra image) runs through `register_2d_images` unchanged was not tested.

## 8. Automatic QC, failure detection and generated figures

### Takeaway
There is no numeric QC and no failure handling: an edge is marked registered as soon as elastix returns, and the only outputs
for judging quality are per-resolution optimiser plots, overlap PNGs and optional zoom crops for the user to look at.

### Cited Findings
- After `register_2d_images` returns, the edge is unconditionally marked `edge["registered"] = True` (`workflows/elastix.py:1082-1084`). There is no try/except, retry or fallback preset around the call (`workflows/elastix.py:1071-1081`; `elastix/registration_utils.py:289-312`).
- `_generate_figures` (`workflows/elastix.py:882-900`) parses elastix's `TransformParameters*` and `IterationInfo*` files and writes `IterationPlot.{model}.R{res}.png` (metric, step size, gradient, time; `elastix/figures.py`). Both blocks are wrapped in `suppress(ValueError, IndexError, TypeError)`; the parsed data is stored in `preprocessed_cache` and never evaluated.
- `preview` (`workflows/elastix.py:1208-1241`) writes `Overlap/overlap_{source}_to_{target}.png` (min 1024, max 2048 px; `1283-1289`), `grey_{name}.png` and `overlap_all.png` (1264-1281), built by `utils/visuals.create_overlap_img` (hot-spot clipping, rescale, colour blend; `utils/visuals.py:255-327`). With `zoom=True` it adds full-resolution crops for `n_zoom=4` regions of `zoom_size=512` px chosen by gradient content inside an Otsu tissue mask (`utils/zoom.py:24-121`). The CLI `register` command calls `obj.preview(zoom=zoom)` right after registering (`cli/elastix.py:898-904`).
- grep over `src/image2image_reg` for `Jacobian` finds it only in the fiducial B-spline check (`fiducial.py:347-387`, `jacobian.min() < 0.1` rejects the non-linear fit); nothing in the elastix path computes a Jacobian determinant, an overlap / Dice score of tissue masks, a post-registration metric (MI / NCC / edge agreement), a transform sanity check (scale, shear, translation magnitude) or a comparison between stages.
- Tests: `test_register` asserts only `obj.is_registered` and that a tiff was written (`tests/test_register.py:125-130`); accuracy is checked only on synthetic 96 px translated Gaussians (`tests/test_register.py:62-110`). `CODE_REVIEW.md` section 7 states the same ("most `test_register_*` only assert `is_registered` + a tiff exists, no accuracy check").
- The Valis path calls `write_qc(project)` after registering (`workflows/valis.py:438,486`); the fiducial path writes `fiducial-report.json` with inlier counts and hold-out error (`workflows/fiducial.py`).

### Inferences
- A diverged run (for example the moving image pushed out of the fixed FOV until `RequiredRatioOfValidSamples 0.05` is barely met, or a B-spline that folds) is indistinguishable from a good one in the project state; downstream export proceeds. Users only find out by opening the overlap image.
- The overlap PNG is at most 2048 px, so for a 20 mm slide one pixel is about 10 um: errors of a few cells are invisible unless zoom crops are requested.
- All ingredients for cheap automatic QC already exist in the repo but are not connected: Otsu tissue masks (`utils/mask.py`, `utils/zoom.py`), iteration metric traces (`elastix/figures.py`), a Jacobian fold check and hold-out landmark error (`fiducial.py`), SIFT matching (`fiducial.py`).

### Gaps
- `elastix/figures.py` plot contents were only outlined; `_generate_overlap_image_for_modality` and `_generate_zoom_images` bodies were read only in part.
- `image2image_valis.pipeline.write_qc` output was not inspected.

## 9. How registration graphs (source -> through -> target) are composed

### Takeaway
Each edge is registered independently on its own preprocessed pair and the per-edge transform sequences are concatenated;
the image is warped once through the composite, but geometric errors of the hops add up and nothing checks the composed
result against the final target.

### Cited Findings
- `add_registration_path(source, target, through=None, transform=[...], preprocessing overrides)` (`workflows/elastix.py:623-680`) creates one node per source with `modalities = {source, target = through or target}` (`724-767`); a source has exactly one outgoing edge.
- `_create_transformation_paths` / `find_registration_path` (`workflows/elastix.py:769-803`) do a depth-first search from each source to its final target and store the ordered list of edges; with `pairwise=True` only the first hop is kept.
- Validation before registering: `_check_through_modalities` (276-292) and `_check_chain_spatial_frames` (294-320): an intermediate modality must have the same crop / flip / rotate / translate / affine as target of one hop and as source of the next, because "Only the initial transform of the first modality in a chain is applied".
- `register` iterates `reversed(self.registration_nodes)` serially (`workflows/elastix.py:1037-1041`; `n_parallel` is documented but the body says "TODO: add multi-core support", 1020) and registers each edge independently.
- `_collate_transformations` (`workflows/elastix.py:902-933`): for each modality the full sequence is `initial transforms of the first edge's source` + `registration sequence of edge 0` + `edge 1` + ...; a missing hop raises with `strict=True` (916-922).
- Within one edge all parameter maps share one sequence index so they are composed as elastix does (`workflows/elastix.py:876-877`); `CODE_REVIEW.md` item O1 records an earlier ordering bug with differences up to 0.98 px (rigid + affine) and 1.73 px (rigid + nl), now fixed.
- The target's crop is stored as `original_size_transforms[target]` (`workflows/elastix.py:878`) and the output grid undoes the registration-only cap / downsample (`workflows/elastix.py:2086-2096`, `2109-2155`).

### Inferences
- Error accumulation: for A -> B -> C the error of A in C is roughly the sum (in the worst case) of both hop errors, and a failed B -> C hop silently ruins A as well. No final "A vs C" refinement or consistency check exists, although it would be cheap once A is near C.
- Each hop may be registered at a different effective pixel size (independent caps) and with different preprocessing, which is fine geometrically but means the fine-scale accuracy of the chain is bounded by the coarsest hop.
- The single composite resampling avoids repeated interpolation blur, so image quality does not degrade along a chain; only geometry does.
- The graph is a tree per source (one outgoing edge); there is no support for redundant paths / cycle consistency (for example registering A to C both directly and via B and comparing).

### Gaps
- Export / write code (`workflows/elastix.py` about 1500-2020 and 2260-2581) was not read in full; the statement that the image is resampled once is based on `TransformSequence` building a single `sitk.CompositeTransform` (`elastix/transform_sequence.py:656-661`).
- `tests/test_registration_chains.py::test_register_through_chain_composes_both_hops` body not read.

## 10. Bidirectional / inverse registration and landmark support

### Takeaway
Registration is one-directional (moving = source, fixed = target); inverses are derived numerically from the forward
transform. Landmarks cannot be used inside elastix; landmark- and feature-based alignment live in a separate fiducial
workflow whose result is not fed into `ElastixReg`.

### Cited Findings
- Direction: `itk.ElastixRegistrationMethod.New(fixed_image, moving_image)` with target = fixed, source = moving (`elastix/registration_utils.py:222-239`); tests pin the direction (`tests/test_register.py`, `test_coregister_images_keeps_source_as_moving_and_target_as_fixed`).
- Inverse: `Transform.inverse_transform` uses `itk_transform.GetInverse()` for Euler / Affine / Similarity (`elastix/transform_sequence.py:414-426`) and, for B-splines, converts the transform to a displacement field on the output grid and calls `sitk.InvertDisplacementField` with default settings (`elastix/transform_sequence.py:428-441`). `TransformSequence` composes per-transform inverses in reversed order (`elastix/transform_sequence.py:667-682`). These are used for transforming points / shapes; there is no backward registration and no symmetric or inverse-consistent metric.
- Landmarks in elastix: grep for `CorrespondingPoints|SetFixedPointSet|SetMovingPointSet` in `src/image2image_reg` returns nothing; `register_2d_images` passes only images and masks (`elastix/registration_utils.py:239-249`).
- Separate fiducial workflow (`fiducial.py`, `workflows/fiducial.py:253-367`): defaults detector "sift" (or "orb"), matcher "ratio" (0.8) or "mutual", selection "neighborhood" or "ransac", model "affine" or "similarity", `nonlinear=False` (B-spline or TPS optional), `max_side=2048`, `max_features=5000`, `refine_tiles=6`, `ransac_threshold=4.0`, `min_inliers=10`. Pipeline: coarse features on a <= 2048 px preview -> RANSAC (`cv2.estimateAffine2D`, 5000 iterations, inlier-fraction and convex-hull coverage checks, `fiducial.py:162-183`) -> tile-wise refinement at 4x (`fiducial.py:186-239`) -> local consistency filter -> optional B-spline via `sitk.LandmarkBasedTransformInitializer` (needs >= 24 landmarks, 20 percent hold-out validation, Jacobian fold check, `fiducial.py:347-387`) or TPS (<= 128 landmarks, smoothing 0.001). Preprocessing options there: "intensity", "invert", "hematoxylin" (`rgb2hed`), with 99.8 percentile scaling. Manual landmarks: `fit_landmarks` (`workflows/fiducial.py:429-485`).
- `TransformSequence.from_i2r` (`elastix/transform_sequence.py:737-748`) can read an image2image landmark (`.i2r`) transform into a transform sequence, but `workflows/elastix.py`, `workflows/_base.py` and `cli/elastix.py` never reference it (grep), so a fiducial / manual-landmark result cannot be set as the initial transform of an elastix edge except by converting it by hand into `Preprocessing.affine` (documented as "Slightly broken").

### Inferences
- The numeric B-spline inverse is only as good as `InvertDisplacementField` defaults on a possibly folded field; with no regulariser and no fold check in the elastix path the inverse can be poorly defined exactly where the forward transform is worst.
- The repo already contains a robust global initialiser (SIFT + RANSAC with coverage checks, percentile scaling, haematoxylin channel) that addresses the main weakness of the elastix path (section 4), but the two are not connected: fiducial -> elastix refinement is not a supported pipeline.
- Feature matching with SIFT/ORB on raw cross-modality pairs (DAPI vs H&E) is itself fragile; the fiducial defaults were benchmarked on Xenium (`benchmarks/fiducial_xenium.py` exists) but I did not read the benchmark.

### Gaps
- `benchmarks/fiducial_xenium.py` and the fiducial tests were not read; fiducial accuracy claims are not assessed.
- `from_i2r` internals (`_read_i2r_transform`, `elastix/transform_sequence.py:786-799`) were not read in detail.

## 11. What the Valis workflow provides that the elastix path lacks

### Takeaway
The Valis path (via the separate `image2image-valis` package) has what the elastix path is missing at the global stage:
feature-based rigid alignment with outlier rejection, optional reflection checks, purpose-built brightfield processors, a
separate high-resolution micro-registration, and a QC writer.

### Cited Findings
- `ValisReg.__init__` defaults (`workflows/valis.py:39-98`): `check_for_reflections=False`, `non_rigid_registration=False`, `micro_registration=True`, `micro_registration_fraction=0.125`, `feature_detector="sensitive_vgg"`, `feature_matcher="RANSAC"`, `non_rigid_method="deepflow"`.
- Options mapped in `valis/utilities.py` (1-476) and `enums.py:81-104`: detectors brisk_vgg (with "sensitive" / "very sensitive" threshold overrides 5 / 2), orb_vgg, boost, latch, daisy, kaze, akaze, brisk, orb, disk, dedode; matchers RANSAC, GMS, lightglue_disk, lightglue_dedode, superglue; non-rigid deepflow, elastix, raft.
- Image processors available to Valis: od, channel, colorful_standardizer (c=0.2, h=0), luminosity, bg_color_distance, stain_flattener, gray, he_deconvolution, jc_dist, color_deconvolver, max_intensity_projection, plus an `i2reg` processor that reuses this library's intensity preprocessing. CLI `method="auto"` maps DARK -> MaxIntensityProjection, LIGHT -> ColorfulStandardizer (`cli/_common.py:385-391`).
- `build_settings` (`valis/utilities.py:328-387`): ordered / reference alignment, `check_reflections`, crop "reference" / "all" / "overlap". `run_micro_registration` (`valis/utilities.py:446-474`): non-rigid refinement at a fraction of the smallest full-resolution image.
- `ValisReg.register` calls `write_qc(project)` (`workflows/valis.py:438,486`).
- Spatial and mask options of `Preprocessing` do not apply to Valis (comment at `valis/utilities.py:27`; `downsample` is unused by the Valis processors, `utils/preprocessing.py:1007`).
- Valis is an optional extra (`pyproject.toml:76-81`); `ValisReg` raises when the package is missing (project `CLAUDE.md`).

### Inferences
- Missing from the elastix path relative to Valis: (a) feature-based global initialisation that is insensitive to canvas size, large rotation and (optionally) reflection; (b) brightfield-specific single-channel representations (colourfulness, optical density, stain deconvolution); (c) a distinct coarse rigid stage on small processed images followed by non-rigid refinement at higher resolution; (d) automatic QC output; (e) dense optical-flow non-rigid alternatives.
- Missing from the Valis path relative to elastix: user masks / crops / manual pre-transforms, per-edge graph with through-modalities, MI-based intensity metric for strongly different modalities.
- A hybrid (feature-based or mask-based global init, then elastix MI refinement inside a tissue mask) is not implemented in either workflow.

### Gaps
- `image2image_valis` internals (actual matching thresholds, how masks are estimated, what `write_qc` reports) were not inspected; statements are limited to the option mapping in this repo.

## 12. Bugs and questionable defaults that plausibly hurt registration quality

### Takeaway
No single crash-level bug was found in the core path; the quality problems come from a stack of defaults: no pixel cap, no
tissue mask, canvas-centre (or identity) initialisation, crude intensity normalisation, a 10-level pyramid with fixed
micrometre step lengths, sparse sampling and unregularised B-splines, all without any QC.

### Cited Findings
Verified code facts only; why they matter is under Inferences.
- F1. Cap disabled by default: `DEFAULT_MAX_REGISTRATION_PIXELS = 0  # 1_000_000_000` (`constants.py:8`); `downsample=1` (`models/preprocessing.py:114`).
- F2. First-map `AutomaticTransformInitialization` is `true` without a target mask and `false` with one unless `initialize_with_mask` (`elastix/registration_utils.py:274-277`); no initialization method key in any preset.
- F3. No automatic mask: `generate_tissue_mask` is never called in `src` (`utils/mask.py:25`; grep).
- F4. CLI ignores channel selection: `get_preprocessing` builds presets without `channel_names` (`cli/_common.py:362-375`), `auto_add_modality` sets all channels (`workflows/_base.py:509-510`), each channel is min-max scaled separately before MIP (`utils/preprocessing.py:158-161`).
- F5. `clip_percentile=None` by default -> plain min-max (`models/preprocessing.py:104`, `utils/preprocessing.py:109-110`).
- F6. `contrast_enhance` = `convertScaleAbs(alpha=7, beta=1)` (`utils/preprocessing.py:319-323`), default True in `Preprocessing.fluorescence()` (`models/preprocessing.py:434`), which is what "dark" / "fluorescence" map to (`cli/_common.py:362-363`).
- F7. CLAHE with fixed `tileGridSize=(16, 16)`, `clipLimit=2.0` (`utils/preprocessing.py:347`), run before downsampling unless background subtraction is requested (`utils/preprocessing.py:875-882`).
- F8. RGB -> fixed luma (`utils/preprocessing.py:141-143`; image2image-io `grayscale`), then global inversion (`utils/preprocessing.py:304-316`); stain deconvolution exists only in the unused `preprocessing/step.py` and in the fiducial "hematoxylin" option.
- F9. `image_type` (DARK / LIGHT) has no effect at registration time because `preprocess(check=...)` is never True (`utils/preprocessing.py:855,864-871`).
- F10. Cap fallback subsamples by striding without anti-alias filtering (`wrapper.py:134-140`, `289-294`).
- F11. 10 resolutions for every linear and most non-linear presets with no pyramid schedule (`elastix/registration_map.py:49`); `minimum_pyramid_size` defaults to None (`workflows/elastix.py:998`).
- F12. `MaximumStepLength` lists are constants in physical units (`elastix/registration_map.py:18-19`), independent of pixel size and image extent.
- F13. `NumberOfSpatialSamples = 10000`, `ImageSampler = Random`, `NumberOfHistogramBins = 32` (16 for rigid) (`elastix/registration_map.py:38,48,50,63`).
- F14. No penalty term in any `nl*` preset; `nl_expanded` / `nl_extreme` use 50 um final grid spacing and 1000 iterations per level (`elastix/registration_map.py:66-75,103-104`).
- F15. `nl_expanded` has 30000 samples vs 50000 for `nl` (`elastix/registration_map.py:72,103`).
- F16. `nl_reduced` has 4 `MaximumStepLength` values for 5 resolutions (`elastix/registration_map.py:93-94`).
- F17. `similarity_expanded` / `similarity_extreme` keep 200 iterations, unlike rigid / affine (comment, `elastix/registration_map.py:84-87`).
- F18. `ErodeMask = false` with the comment "could also be true - need to experiment" (`elastix/registration_map.py:32`).
- F19. `histogram_match` matches moving to fixed on whole preprocessed images, ignoring masks (`elastix/registration_utils.py:211-218`).
- F20. Edge marked registered unconditionally; no QC, no fallback (`workflows/elastix.py:1082-1083`); figure parsing errors are suppressed (`workflows/elastix.py:890,896`).
- F21. `Preprocessing.affine` docstring: "Slightly broken so please avoid for the time being" (`models/preprocessing.py:69-70`); `translate_x` / `translate_y` are ints (`models/preprocessing.py:112-113`).
- F22. `add_modality` default `transform_mask=True` differs from the model default `False` (`workflows/_base.py:534,589-591` vs `models/preprocessing.py:122`).
- F23. `Transform.compute_inverse_linear` stores a typed inverse in `self._inverse_transform` but returns the untyped `GetInverse()` result, which the caller then stores over it (`elastix/transform_sequence.py:406-426`).
- F24. Registration is serial and `n_parallel` is unused in `register` (`workflows/elastix.py:1020,1037`).
- F25. Tests do not measure accuracy on real multimodal data (`tests/test_register.py:125-130`; `CODE_REVIEW.md` section 7).

### Inferences
Ranked by how likely each is to explain "registration fails although the images look similar":
1. Initialisation (F2, F3): canvas-centre alignment (or identity when a target mask exists) on images with different FOV, plus no rotation / flip / scale search. If the starting overlap of TISSUE is poor, MI + ASGD converges to a background-overlap optimum. This is the most probable cause of outright failures.
2. No foreground restriction (F3, F13): samples are spent on background; for sparse DAPI on black the joint histogram is dominated by the (0, 0) bin, MI gradients are weak and noisy.
3. Working resolution and pyramid (F1, F11, F12): native-resolution registration with a 512x coarsest level and fixed micrometre step lengths. Small images get a degenerate coarse stage; large images get a fine stage on pixel noise with a 2 px step cap; nothing adapts to pixel size.
4. Representation mismatch (F4-F9): per-channel min-max + MIP over all channels, x7 saturating gain, size-dependent CLAHE, luma-only brightfield. The two images of a pair are not brought into a common "structure" representation (for example nuclei density or tissue edges at a few um/px), so even MI has little shared signal between dense AF and punctate DAPI, or between PAS luma and DAPI.
5. Non-rigid stage (F14-F16): unregularised B-spline down to 50 to 100 um control spacing driven by MI on mismatched texture; likely to produce local distortions on serial sections (Xenium DAPI vs H&E) where true correspondence is only approximate. F16 may additionally give the finest level of `nl_reduced` the wrong step length.
6. No QC (F20, F25): failures are not detected, so presets and defaults have never been validated against a target-registration-error benchmark in this repo; chain errors accumulate unnoticed (section 9).
7. Minor / unlikely to matter for accuracy: F10 (aliasing only when a cap is used and no pyramid level fits), F17, F19 (off by default), F21-F24.

### Gaps
- None of the ranked causes was confirmed experimentally; the ranking is my judgement from reading the code and from general elastix behaviour. A small benchmark with known landmarks (the fiducial workflow already computes hold-out error) would be needed to confirm which defaults matter most.
- Elastix-internal behaviour cited in Inferences (default initialisation method, default pyramid schedule, fallback for short per-level lists, mask erosion semantics, ASGD scale handling) should be checked against the elastix 5.x manual / itk-elastix 0.19.2 source by the literature reviewers.
- Files not read in full: `workflows/elastix.py` export/write sections (about 1500-2020, 2260-2581), `elastix/transform.py`, `elastix/visuals.py`, most of `utils/visuals.py`, test bodies other than those cited, `benchmarks/`, `scripts/`, and the external packages `image2image_io` (except `grayscale`), `image2image_valis`, and the image2image GUI.
