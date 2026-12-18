# Elastix parameters and initialization for 2D multimodal histology / whole-slide registration

Research date: 2026-12-18. Scope: elastix 5.x (latest release 5.3.1, March 2026), ITKElastix, SimpleITK.

Verification status: quotes from the manual, elastix / ITKElastix source and notebooks, the elastix FAQ, GitHub
issue threads, the Model Zoo, wsireg, BIRL, the ANHIR paper, the hierarchical WSI paper and the Klein / Shamonin /
Qiao papers were re-checked against local copies after drafting. Not re-checked (taken from a single web fetch or
search summary): the Warpy paper quotes and the Slicer forum item.

How to read the evidence labels used below:

- [OFFICIAL-MANUAL] = elastix manual 5.3.0 (dated February 5, 2026), section number given. I read the 5.2.0 and 5.3.0
  PDFs as text and diffed them: the only differences are date, version, required ITK version and the Model Zoo URL, so
  section numbers and wording are identical in both.
- [OFFICIAL-SOURCE] = parameter documentation in the elastix source headers (the text that generates the doxygen
  parameter pages), repository HEAD of 2026-12-15.
- [OFFICIAL-DEV] = statement by an elastix / ITKElastix developer in an issue thread.
- [PUBLISHED] = peer-reviewed empirical finding.
- [COMMUNITY] = practice found in third-party code or forum threads, not validated by the elastix team.

Baseline that was checked directly (so the report writer does not have to): the pipeline file
`src/image2image_reg/elastix/registration_map.py` currently sets, for all stages, `FixedImagePyramid
"FixedRecursiveImagePyramid"`, `ImageSampler "Random"`, `ErodeMask "false"`, `Interpolator "LinearInterpolator"`,
`NumberOfResolutions 10`, `MaximumNumberOfIterations 200`, `NumberOfSpatialSamples 10000` (50000 for `nl`),
`NumberOfHistogramBins 32` (16 for rigid), `RequiredRatioOfValidSamples 0.05`, `MaximumNumberOfSamplingAttempts 25`,
explicit per-level `MaximumStepLength` lists (100 ... 1), `ResampleInterpolator "FinalNearestNeighborInterpolator"`.
It does not set `ASGDParameterEstimationMethod`, `AutomaticTransformInitializationMethod`, any penalty term, or
`ImagePyramidSchedule`. These values are inherited almost verbatim from wsireg
([wsireg reg_params.py](https://github.com/NHPatterson/wsireg/blob/HEAD/wsireg/parameter_maps/reg_params.py)).

## 1. What do the manual and the primary papers recommend for the core parameters?

### Takeaway
The official recommendation set is: `MultiResolutionRegistration`, `AdvancedMattesMutualInformation` with 32 bins,
`RandomCoordinate` sampler with about 2000 to 5000 new samples every iteration, `LinearInterpolator`, smoothing (not
recursive) pyramids with about 3 levels (5 or 6 if far apart), `AdaptiveStochasticGradientDescent` with
`ASGDParameterEstimationMethod "DisplacementDistribution"`, 500 iterations, and `AutomaticScalesEstimation "true"`.
The pipeline deviates from this on sampler type (`Random`), pyramid type (recursive), number of levels (10),
iterations (200) and by hard-coding `MaximumStepLength`.

### Cited Findings
Component table and metric
- [OFFICIAL-MANUAL 5.1, Table 5.1] Recommended components: Registration `MultiResolutionRegistration`; Metric
  `AdvancedMattesMutualInformation`; Sampler `RandomCoordinate`; Interpolator `LinearInterpolator`;
  ResampleInterpolator `FinalBSplineInterpolator`; Optimizer `AdaptiveStochasticGradientDescent`; pyramids
  `FixedSmoothingImagePyramid` / `MovingSmoothingImagePyramid` -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-MANUAL 5.3.2] "The AdvancedMattesMutualInformation usually works well, both for mono- and multi-modal
  images." Number of bins: "A good value for this depends on the dynamic range of your input images, but in our
  experience 32 is usually ok: (NumberOfHistogramBins 32)" -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)

Sampler
- [OFFICIAL-MANUAL 5.3.3] "The RandomCoordinate sampler works well in conjunction with the StandardGradientDescent and
  AdaptiveStochasticGradientDescent optimisers ... Set the NumberOfSpatialSamples to 3000. Don't go lower than 2000.
  Compared to samplers that draw samples on the voxel-grid (such as the Random sampler), the RandomCoordinate sampler
  avoids what is known as the grid-effect." -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-MANUAL 2.4] Random sampler: "Every voxel has equal chance to be selected. A sample is not necessarily
  selected only once." RandomCoordinate: "not limited to voxel positions ... makes the cost function C a more smooth
  function of mu, which makes the optimisation problem easier to solve." Grid sampler "effectively ... downsamples the
  fixed image (not preceded by smoothing)". -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-MANUAL 5.3.3 and 5.3.6] `(NewSamplesEveryIteration "true")` is called "important"; "Typically, 2000-5000
  is enough" samples. Manual 2.7 explains why: a new subset every iteration is needed "so that the approximation error
  has zero mean". -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-SOURCE] `NumberOfSpatialSamples` default is 5000 for Random, RandomCoordinate and RandomSparseMask.
  RandomCoordinate also has `FixedImageBSplineInterpolationOrder` (default 1). -
  [elxRandomCoordinateSampler.h](https://github.com/SuperElastix/elastix/blob/main/Components/ImageSamplers/RandomCoordinate/elxRandomCoordinateSampler.h)
- [PUBLISHED] Klein, Staring, Pluim 2007 (IEEE TIP 16(12):2879): over CT chest, MR prostate and MR T1-T2 experiments,
  "In all cases the minimum number of samples required was found to be around 2000." The manual summarises the paper
  as: a small random subset (about 2000) "accelerates registration significantly, without compromising registration
  accuracy". - [Klein 2007 PDF](https://elastix.dev/marius/downloads/2007_j_TIP.pdf)
- [OFFICIAL-MANUAL 5.3.3] Local sampling: with `(UseRandomSampleRegion "true")` the sampler picks one random voxel and
  draws all samples in a square neighbourhood of `SampleRegionSize` (physical units) around it; "Effectively, a kind
  of localised similarity measure is obtained, which sometimes gives better registration results ... For the sample
  region size a reasonable value to try is about 1/3 of the image size." Example: `(SampleRegionSize 50.0 50.0 50.0)`
  with `(NumberOfSpatialSamples 2000)`. -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-SOURCE] `UseRandomSampleRegion` "can give better performance in case of the presence of large
  inhomogeneities in the image". Default `SampleRegionSize` is about 1/3 of the fixed image size; it can be given per
  resolution. Side effect: with `UseRandomSampleRegion "true"` "the adaptive step size mechanism is turned off, no
  matter the user setting." -
  [elxRandomCoordinateSampler.h](https://github.com/SuperElastix/elastix/blob/main/Components/ImageSamplers/RandomCoordinate/elxRandomCoordinateSampler.h);
  [elxAdaptiveStochasticGradientDescent.h](https://github.com/SuperElastix/elastix/blob/main/Components/Optimizers/AdaptiveStochasticGradientDescent/elxAdaptiveStochasticGradientDescent.h)

Pyramids
- [OFFICIAL-MANUAL 5.3.7] "Use the FixedSmoothingImagePyramid, since it will not throw away valuable information, and
  since you are not using the FullSampler anyway, down-sampling will not save you any time. It may consume quite some
  memory though for large images and many resolution levels." -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-MANUAL 2.8.1] Three types: `FixedRecursiveImagePyramid` (smoothing and down-sampling),
  `FixedSmoothingImagePyramid` (smoothing only), `FixedShrinkingImagePyramid` (down-sampling only, no smoothing).
  "In combination with a Random sampler, or RandomCoordinate, the downsampling step is not necessary, since the random
  samplers select a user-defined number of samples anyway, independent of the image size." -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-SOURCE] A fourth pyramid, `FixedGenericImagePyramid`, separates rescaling
  (`ImagePyramidRescaleSchedule`) from smoothing (`ImagePyramidSmoothingSchedule`, default 0.5 x rescale factor x
  spacing), and has `ComputePyramidImagesPerResolution` ("saves memory") and `ImagePyramidUseShrinkImageFilter`. -
  [elxFixedGenericPyramid.h](https://github.com/SuperElastix/elastix/blob/main/Components/FixedImagePyramids/FixedGenericPyramid/elxFixedGenericPyramid.h)

Optimizer
- [OFFICIAL-MANUAL 5.3.6] ASGD "works in many applications with its default settings. Only the number of iterations
  must be specified by the user", with the recommended block `(Optimizer "AdaptiveStochasticGradientDescent")`,
  `(ASGDParameterEstimationMethod "DisplacementDistribution")`, `(MaximumNumberOfIterations 500)`. The older
  estimation method ("Original") "is relatively time-consuming ... in case of a large degree of freedom". -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-SOURCE] `ASGDParameterEstimationMethod` default is "Original", so the faster method must be requested
  explicitly. `AutomaticParameterEstimation` default/recommended "true" (then `SP_a`, `SP_alpha`, `SigmoidMax`,
  `SigmoidMin`, `SigmoidScale` are computed and user values for them are ignored). `SP_A` default/recommended 20.0.
  `NumberOfGradientMeasurements` default 0 = automatic ("In practice N=10 is usually sufficient. But the automatic
  estimation achieved by N=0 also works good"). `NumberOfSamplesForExactGradient` default/recommended 100000.
  `NumberOfJacobianMeasurements` default max(1000, number of parameters). `UseAdaptiveStepSizes` default/recommended
  "true, because it makes the registration more robust". `SigmoidInitialTime` default 0.0 ("When increased, the
  optimization starts with smaller steps"). -
  [elxAdaptiveStochasticGradientDescent.h](https://github.com/SuperElastix/elastix/blob/main/Components/Optimizers/AdaptiveStochasticGradientDescent/elxAdaptiveStochasticGradientDescent.h)
- [OFFICIAL-SOURCE] `MaximumStepLength` (delta): "can be considered as the maximum voxel displacement between two
  iterations. The larger this parameter, the more aggressive the optimization ... Default: mean voxel spacing of fixed
  and moving image. This seems to work well in general." It is in physical units and can be given per resolution. -
  [elxAdaptiveStochasticGradientDescent.h](https://github.com/SuperElastix/elastix/blob/main/Components/Optimizers/AdaptiveStochasticGradientDescent/elxAdaptiveStochasticGradientDescent.h)
- [PUBLISHED] Klein et al. 2009 (IJCV 81:227, DOI 10.1007/s11263-008-0168-y): "the registration results are relatively
  insensitive to the value of delta, as long as V/4 <= delta <= 4V, with V the (average) voxel size"; recommended use
  is "A = 20 and delta equal to the average voxel size of the images"; "A = 20 works well in general, both for rigid
  and nonrigid registration"; "Increasing the number of iterations from K = 250 to K = 2000 improved the robustness of
  both RM and ASGD." - [Klein 2009 PDF](https://elastix.dev/marius/downloads/2009_j_IJCV.pdf)
- [OFFICIAL-MANUAL 5.3.6] Iterations: "A value of 500 is a good start. Use 2000 if computation time is not such an
  issue. You may try to go down to 200 iterations if you are in a hurry. For small 2D images, and rigid registration,
  even less iterations may suffice." The source header says the same: "Default/recommended value: 500 ... you may go
  down to 250 ... a setting of 2000 is reasonable." -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-MANUAL 5.3.6] For `StandardGradientDescent` there is no stopping criterion other than the iteration count
  ("not only the maximum, but also the minimum"). For ASGD the source lists three stop conditions: "Maximum number of
  iterations has been reached", "Error in metric", "The minimum step length has been reached". -
  [elxAdaptiveStochasticGradientDescent.hxx](https://github.com/SuperElastix/elastix/blob/main/Components/Optimizers/AdaptiveStochasticGradientDescent/elxAdaptiveStochasticGradientDescent.hxx)
- [PUBLISHED] Qiao et al. 2016 (IEEE TMI 35(2):391), the basis of "DisplacementDistribution": step-size estimation
  time drops "from 40 s to less than 1 s" at about 1e5 parameters ("almost 40 times faster"; the exponent was lost in
  my text extraction of the PDF), complexity is linear instead of quadratic in the number of parameters, and "For all
  experiments, we obtained similar accuracy as ASGD." - [Qiao 2016 PDF](https://elastix.dev/marius/downloads/2016_j_TMIa.pdf)

Scales and interpolation
- [OFFICIAL-MANUAL 5.3.5] "We recommend to let elastix compute it automatically: (AutomaticScalesEstimation "true")"
  and "Always start with a rigid or affine transformation before doing a nonrigid one". The source header marks
  `AutomaticScalesEstimation` as 'Default: "false" (for backwards compatibility). Recommended: "true".' Without it,
  rotations are scaled by a fixed 100000.0. -
  [elxEulerTransform.h](https://github.com/SuperElastix/elastix/blob/main/Components/Transforms/EulerTransform/elxEulerTransform.h)
- [OFFICIAL-MANUAL 5.3.4] "During the registration, use the LinearInterpolator ... much faster than the first order
  B-spline interpolator"; for the final resampled image use `FinalBSplineInterpolator` with
  `(FinalBSplineInterpolationOrder 3)`. The FAQ says to use order 0 when warping binary segmentations. -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf);
  [elastix FAQ](https://github.com/SuperElastix/elastix/wiki/FAQ)

What elastix itself ships as defaults
- [OFFICIAL-SOURCE] `ParameterObject::GetDefaultParameterMap(name, numberOfResolutions = 4,
  finalGridSpacingInPhysicalUnits = 10.0)` uses: Smoothing pyramids, `LinearInterpolator`, ASGD,
  `MaximumNumberOfIterations 256`, `ImageSampler RandomCoordinate`, `NumberOfSpatialSamples 2048`,
  `MaximumNumberOfSamplingAttempts 8`, `NewSamplesEveryIteration true`, `NumberOfSamplesForExactGradient 4096`,
  `AutomaticParameterEstimation true`. "translation" adds `AutomaticTransformInitialization true`; "rigid" and
  "affine" add `AutomaticScalesEstimation true`; "bspline" uses `MultiMetricMultiResolutionRegistration` with
  `AdvancedMattesMutualInformation` + `TransformBendingEnergyPenalty` at weights 1.0 / 1.0 and a grid schedule of
  2^((nRes - r - 1)/2). -
  [elxParameterObject.cxx](https://github.com/SuperElastix/elastix/blob/main/Core/Main/elxParameterObject.cxx)
- [OFFICIAL-SOURCE] The example parameter files shipped in the elastix repository (`dox/exampleinput/
  parameters_Rigid.txt`, `_Affine`, `_BSpline`, `_Translation`) contain the only histology remark I found in official
  material, on `MaximumStepLength`: "The step size of the optimizer, in mm. By default the voxel size is used. which
  usually works well. In case of unusual high-resolution images (eg histology) it is necessary to increase this value
  a bit, to the size of the "smallest visible structure" in the image: //(MaximumStepLength 1.0)". The same file uses
  `NumberOfResolutions 4`, `MaximumNumberOfIterations 250` ("200-500 works usually fine for rigid registration. For
  more robustness, you may increase this to 1000-2000."), `NumberOfSpatialSamples 2048`, `ImageSampler "Random"`,
  recursive pyramids, `AutomaticScalesEstimation "true"`, `AutomaticTransformInitialization "true"`,
  `ErodeMask "false"`. -
  [parameters_Rigid.txt](https://github.com/SuperElastix/elastix/blob/main/dox/exampleinput/parameters_Rigid.txt)
- [COMMUNITY, derived by me from the files] Statistics over the official Model Zoo repository. Method: every file
  under `models/` that defines `Transform` plus `Metric` or `Optimizer` and is not a result file (287 files in 64
  entries); first value of each key. `ImageSampler` RandomCoordinate 122 / Random 79 / RandomSparseMask 45 / Full 20
  / MultiInputRandomCoordinate 14; `NumberOfSpatialSamples` 2048 (84), 2000 (80), 5000 (61), 4000 (8), 10000 (6),
  largest 100000 (2); `MaximumNumberOfIterations` 1000 (89), 2000 (64), 500 (49), 300 (32), 200 (3);
  `NumberOfHistogramBins` 32 in 141 files, 64 in 7, 16 in 6; pyramids Smoothing 171 vs Recursive 115; optimizer
  ASGD 196, StandardGradientDescent 67; `ASGDParameterEstimationMethod` Original 33, DisplacementDistribution 4;
  `UseRandomSampleRegion` true in 25. -
  [ElastixModelZoo repository](https://github.com/SuperElastix/ElastixModelZoo)

### Inferences
- The pipeline's `ImageSampler "Random"` is a wsireg inheritance, not an elastix recommendation. Switching the linear
  and B-spline stages to `RandomCoordinate` is the lowest-risk change with direct manual backing. The one constraint
  is with sparse masks (see section 4): `RandomSparseMask` only draws on the voxel grid.
- 10000 to 75000 samples is 2 to 15 times above the documented sufficient range (2000 to 5000). The papers show no
  accuracy gain above about 2000 for 3D medical data; whether sparse, high-frequency histology benefits from more
  samples is untested in these sources. The compute saved could instead buy iterations (200 -> 500), which the manual
  and Klein 2009 both tie to robustness.
- Adding `(ASGDParameterEstimationMethod "DisplacementDistribution")` is officially recommended and matters mostly for
  the B-spline stage, where the default "Original" estimator scales quadratically with the number of parameters.
- The pipeline's hard-coded `MaximumStepLength` lists (100 ... 1) are in physical units, so their meaning in pixels
  changes with the registration pixel size. Klein 2009's validated window is 0.25 to 4 voxel sizes. If the registration
  image is at 5 um/px, a value of 100 is 20 voxels (5 times above the window) and a value of 1 is 0.2 voxels (below
  it). Expressing the list as multiples of the registration pixel spacing would make behaviour resolution-independent.
  The large early values may be compensating for poor initialization; see section 3.
- The sources do not fully agree on step size for histology. Klein 2009 validates 0.25 to 4 voxel sizes (3D medical
  data); the elastix example parameter file says to raise it for histology "to the size of the smallest visible
  structure"; Staring suggested "2 or 3" (times the default of one voxel) for a failing histology pair. All three
  point to a few voxels, or one structure size, at the level being optimised. None supports 100 physical units
  regardless of pixel size, but the direction of wsireg's choice (larger than the default) does have official
  backing.

### Gaps
- None of the primary papers (Klein 2007, Klein 2009, Klein 2010, Shamonin 2014, Qiao 2016) evaluates 2D histology;
  all experiments are 3D CT / MR. Transfer to histology is an assumption.
- I did not find an official statement on whether `MaximumStepLength`'s default "mean voxel spacing" refers to the
  full-resolution image or the current pyramid level when a recursive (down-sampling) pyramid is used.
- Shamonin et al. 2014 was only skimmed by keyword; see section 9 for the numbers extracted.

## 2. Is NumberOfResolutions 10 sensible for images of a few thousand pixels per side?

### Takeaway
No source supports 10 levels: the manual says start with 3 and go to "5 or 6" when images are far apart, the Model Zoo
never exceeds 8, and with the default power-of-two schedule plus a recursive pyramid the first levels of a 2000 to
4000 px image contain only a handful of pixels. The schedule should be set explicitly from the image size.

### Cited Findings
- [OFFICIAL-MANUAL 5.3.7] "In general 3 resolutions is a good starting point. If the fixed and moving image are
  initially far away, you can increase the number of resolution levels to, say, 5 or 6. This way the images are more
  blurred and more attention is paid to register large, dominant structures." -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-MANUAL 5.3.7] "If you only set the NumberOfResolutions, a default schedule will be used that smoothes the
  fixed image by a factor of 2 in each dimension, starting from sigma = 0.5 in the last resolution." Sigma is half the
  schedule value: with `(FixedImagePyramidSchedule 8 8 4 4 2 2 1 1)` level 0 is blurred with sigma = 8/2 voxels. -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-SOURCE] Default schedule: "isotropic, halved in each resolution". Explicit control is via
  `FixedImagePyramidSchedule`, `MovingImagePyramidSchedule`, or `ImagePyramidSchedule` (applies to both), one value per
  dimension per level, e.g. `(ImagePyramidSchedule 4 4 2 2 1 1)`. -
  [elxFixedImagePyramidBase.h](https://github.com/SuperElastix/elastix/blob/main/Core/ComponentBaseClasses/elxFixedImagePyramidBase.h)
- [OFFICIAL-MANUAL 5.5.2] For bad initial alignment: "You need a good multi-resolution strategy, i.e. quite a bit of
  resolution levels. This way a lot of smoothing is going on, blurring away all the details and thereby focussing the
  registration on the major structures." -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-DEV] On a histology registration that failed with `NumberOfResolutions 2`, Matt McCormick (ITKElastix
  maintainer): "Given the high frequency content of the images, this should likely be increased." Marius Staring
  agreed ("All of those"). - [ITKElastix issue 252](https://github.com/InsightSoftwareConsortium/ITKElastix/issues/252)
- [COMMUNITY, derived by me] Model Zoo `NumberOfResolutions` distribution over 287 parameter files: 4 (106 files),
  3 (62), 2 (55), 1 (30), 5 (20), 6 (9), 7 (3), 8 (2). No file uses 9 or 10. -
  [ElastixModelZoo repository](https://github.com/SuperElastix/ElastixModelZoo)
- [COMMUNITY] The ANHIR benchmark framework's elastix configs use `(NumberOfResolutions 6)` with recursive pyramids;
  elastix's own example parameter files use `(NumberOfResolutions 4)`. -
  [BIRL elastix_affine.txt](https://github.com/Borda/BIRL/blob/HEAD/configs/elastix_affine.txt);
  [parameters_Rigid.txt](https://github.com/SuperElastix/elastix/blob/main/dox/exampleinput/parameters_Rigid.txt)
- [COMMUNITY] wsireg uses `NumberOfResolutions 10` with `FixedRecursiveImagePyramid` and no explicit schedule for
  rigid / affine / similarity / nl, but 4 levels with `ImagePyramidSchedule 8 8 4 4 2 2 1 1` for its `fi_correction`
  preset and 5 levels for `nl-reduced` / `nl-mid`. -
  [wsireg reg_params.py](https://github.com/NHPatterson/wsireg/blob/HEAD/wsireg/parameter_maps/reg_params.py)
- [OFFICIAL-SOURCE, ITK] ITK's shrink logic computes output size as floor(inputSize / shrinkFactor) and clamps it to
  at least 1 pixel. -
  [itkShrinkImageFilter.hxx](https://github.com/InsightSoftwareConsortium/ITK/blob/master/Modules/Filtering/ImageGrid/include/itkShrinkImageFilter.hxx)

### Inferences
- Arithmetic for the pipeline's setting (10 levels, default schedule 512, 256, ..., 1, recursive pyramid): a 2000 px
  side becomes about 3, 7, 15, 31, 62, 125, 250, 500, 1000, 2000 px; a 4000 px side becomes 7, 15, 31, 62, 125, ...
  Level 0 of a 2000 x 2000 image therefore has on the order of 9 pixels, from which 10000 samples are drawn with
  replacement (the Random sampler allows repeats) to fill a 32 x 32 joint histogram. The first 3 to 4 levels cannot
  carry tissue shape information; they cost 600 to 800 iterations and, worse, can move the transform away from a good
  initialization before any informative level is reached. This is an inference from the documented schedule and
  sampler behaviour; I found no source that tested it directly.
- With a smoothing pyramid instead, level 0 would use sigma = 256 px, i.e. a blur wider than 1/8 of a 2000 px image,
  which is similarly uninformative, and each level would hold a full-size float image in memory (the manual's memory
  warning).
- A defensible rule derived from the manual's "3, or 5 to 6 if far apart": choose the coarsest schedule factor so the
  coarsest level still has roughly 32 to 64 px on the short side (or, with a smoothing pyramid, sigma no larger than
  about a tenth of the tissue extent), then halve down to 1. For 2000 to 4000 px registration images this gives 6 to 7
  levels (for example `(ImagePyramidSchedule 64 64 32 32 16 16 8 8 4 4 2 2 1 1)`), and fewer for later stages that
  start from an already good transform (affine after rigid: 3 to 4; B-spline: 3 to 5). The exact threshold is my
  suggestion, not a sourced number.
- The same problem affects the B-spline stage: wsireg's `GridSpacingSchedule 512 392 256 128 64 32 16 4 2 1` times
  `FinalGridSpacingInPhysicalUnits 100` (um) gives control-point spacings of 51.2, 39.2, 25.6 and 12.8 mm in the first
  four levels, larger than or comparable to a whole slide (25 x 75 mm), so those levels are near-global transforms
  evaluated on tiny images.

### Gaps
- No published or developer statement was found that names an upper limit for levels relative to image size.
- I did not run elastix to confirm what the recursive pyramid produces at level 0 for a given size; the pixel counts
  above come from the documented ITK size formula.

## 3. Initialization: what do the automatic options do, when do they fail, and what are robust alternatives?

### Takeaway
`AutomaticTransformInitialization` only estimates a translation (image centres or grey-value centre of mass); elastix
has no built-in rotation or scale initialization, and its developers state that the optimizers "do rely on proper
initialization". The documented robust strategies are an external pre-alignment passed as an initial transform, or a
rotation search (elastix `FullSearch`, SimpleITK exhaustive / multi-start), which is exactly what separated the ANHIR
winners (robustness above 98 percent) from stock elastix (about 85 percent).

### Cited Findings
What the built-in options do
- [OFFICIAL-SOURCE] `AutomaticTransformInitialization`: "whether or not the initial translation between images should
  be estimated as the distance between their centers ... By default "false" is assumed." -
  [elxEulerTransform.h](https://github.com/SuperElastix/elastix/blob/main/Components/Transforms/EulerTransform/elxEulerTransform.h)
- [OFFICIAL-SOURCE] The affine transform's initializer comment: "It is not yet possible to enter an initial rotation
  angle or scaling." -
  [elxAdvancedAffineTransform.h](https://github.com/SuperElastix/elastix/blob/main/Components/Transforms/AdvancedAffineTransform/elxAdvancedAffineTransform.h)
- [OFFICIAL-MANUAL 5.5.2] Three methods: `"GeometricalCenter"` (default, aligns image centres), `"CenterOfGravity"`,
  `"Origins"`; "Note that "Origins" is currently only available for the affine transformation." -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-SOURCE] Allowed values differ per transform: EulerTransform and SimilarityTransform accept
  {GeometricalCenter, CenterOfGravity}; AffineTransform accepts {GeometricalCenter, CenterOfGravity, Origins,
  GeometryTop}. `GeometryTop` throws for 2D ("The GeometryTop intialization method does not make sense for 2D
  images"). -
  [elxAdvancedAffineTransform.hxx](https://github.com/SuperElastix/elastix/blob/main/Components/Transforms/AdvancedAffineTransform/elxAdvancedAffineTransform.hxx)
- [OFFICIAL-SOURCE] Semantics: Geometrical mode "basically assumes that the anatomical objects to be registered are
  centered in their respective images". Centre-of-mass mode: "the moments of gray level values are computed for both
  images ... assumes that the moments of the anatomical objects are similar for both images ... Note that this
  assumption will probably not hold in multi-modality registration." -
  [itkCenteredTransformInitializer2.h](https://github.com/SuperElastix/elastix/blob/main/Components/Transforms/AdvancedAffineTransform/itkCenteredTransformInitializer2.h)
- [OFFICIAL-SOURCE] Implementation difference: Euler and Similarity use ITK's plain `CenteredTransformInitializer`
  (image grey-value moments, no mask). Only the affine transform uses elastix's `CenteredTransformInitializer2`, which
  passes the fixed and moving masks to the moments calculator and has an optional lower intensity threshold. -
  [elxEulerTransform.h](https://github.com/SuperElastix/elastix/blob/main/Components/Transforms/EulerTransform/elxEulerTransform.h);
  [itkCenteredTransformInitializer2.hxx](https://github.com/SuperElastix/elastix/blob/main/Components/Transforms/AdvancedAffineTransform/itkCenteredTransformInitializer2.hxx)
- [OFFICIAL-SOURCE] Undocumented affine-only keys read when the method is "CenterOfGravity":
  `CenterOfGravityUsesLowerThreshold` (default false), `LowerThresholdForCenterGravity` (default 500, only read when
  the previous key is true) and `NumberOfSamplesForCenteredTransformInitialization` (default 10000). They appear in
  the code but not in the manual or the header's parameter list. -
  [elxAdvancedAffineTransform.hxx](https://github.com/SuperElastix/elastix/blob/main/Components/Transforms/AdvancedAffineTransform/elxAdvancedAffineTransform.hxx)
- [OFFICIAL-MANUAL 5.3.5] Centre of rotation: "By default the geometric centre of the fixed image is taken, which is
  recommended." With an initial transform and `HowToCombineTransforms "Compose"`, the centre is mapped through the
  initial transform (source comment in elxEulerTransform.hxx). -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [COMMUNITY, derived by me] Model Zoo usage of `AutomaticTransformInitializationMethod`: CenterOfGravity 10 files,
  GeometricalCenter 5, Origins 2. - [ElastixModelZoo repository](https://github.com/SuperElastix/ElastixModelZoo)

What the manual offers when alignment is bad
- [OFFICIAL-MANUAL 5.5.2] In order: start with a low-degree-of-freedom transform and
  `AutomaticTransformInitialization`; use "quite a bit of resolution levels"; "Use more iterations"; "Take larger
  steps"; and "In case you need to find a large rotation, you might want to take larger steps for the rotation, but
  not for the translation. This can be achieved by modifying the scales parameter ... (Scales 10000.0). You can set it
  lower to take larger rotation steps ... You probably don't need to go lower than 1000.0." -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)

Developer statements on large rotations
- [OFFICIAL-DEV] Marius Staring, on failures that are "more often when the initial rotation is large, or sometimes I
  need 180 degree": "Most elastix optimizers do rely on proper initialization. You could specify this initial rotation
  in an InitialTransform via the -t0 commandline argument. You could also try to use the full search optimizer to loop
  over a number of rotations and find a reasonable starting point." -
  [elastix issue 478](https://github.com/SuperElastix/elastix/issues/478)
- [OFFICIAL-DEV] ITKElastix issue "Histology image registration" (October 2023): two crops of the same section, one
  rotated by 30 degrees, could not be registered with default affine or rigid maps (the user's follow-up: "there is
  just no improvement no matter what parameter / optimizer / metric I choose"). Advice given: optimise Euler before affine before B-spline (McCormick);
  increase `NumberOfResolutions` above 2 "given the high frequency content"; "try a different similarity metric";
  "fiddle with parameter scales to get the optimization more rotation-prone" (Dzenan Zukic); and Staring: "All of
  those, and also increase (MaximumStepLength 1.0) the default is 1, try 2 or 3. I often look at the column stepsize
  and the column ||gradient|| and aim for the product to be ~1 in the beginning." The thread ends there without a
  confirmed fix. - [ITKElastix issue 252](https://github.com/InsightSoftwareConsortium/ITKElastix/issues/252)
- [OFFICIAL-SOURCE] `FullSearch` optimizer syntax: `(FullSearchSpace<r> <name> <parameter_nr> <min> <max> <stepsize>
  ...)`, e.g. `(FullSearchSpace0 "translation_x" 2 -4.0 3.0 1.0 "rotation_y" 3 -1.0 1.0 0.5)`; it evaluates the metric
  on that grid. The manual only lists it by name (sections 2.7 and 6.5). -
  [elxFullSearchOptimizer.h](https://github.com/SuperElastix/elastix/blob/main/Components/Optimizers/FullSearch/elxFullSearchOptimizer.h)
- [OFFICIAL-MANUAL FAQ] An initial transform is supplied with `-t0 TransformParameters.txt`; this is the first listed
  remedy for "Too many samples map outside moving image buffer". - [elastix FAQ](https://github.com/SuperElastix/elastix/wiki/FAQ)
- [OFFICIAL-DEV] Semantics of a run started from an initial transform: the new transform's parameters "are relative
  to the initial transform parameters - not the sum" (user's wording, confirmed by Niels Dekker: "Yes, that is
  correct"); the log line "Transform parameters are initialized as: [0, 0, 0, ...]" describes the new transform, not
  the initial one (Staring). - [elastix issue 1216](https://github.com/SuperElastix/elastix/issues/1216)
- [OFFICIAL-SOURCE] The only rotation capture test in the elastix test suite (`EulerDiscRotation2D`, added in PR 744)
  checks that rotations of -2, 0, 1 and 30 degrees are recovered to the nearest degree on a synthetic 128 px disc
  with an angular intensity ramp, using `ImageSampler "Full"`, `AdvancedNormalizedCorrelation`,
  `RegularStepGradientDescent`, 16 iterations, `AutomaticScalesEstimation "true"` and
  `AutomaticTransformInitialization "false"`. Nothing larger than 30 degrees is tested. -
  [itkElastixRegistrationMethodGTest.cxx](https://github.com/SuperElastix/elastix/blob/main/Core/Main/GTesting/itkElastixRegistrationMethodGTest.cxx)

Evidence from histology benchmarks
- [PUBLISHED] ANHIR (Borovec et al., IEEE TMI 2020, DOI 10.1109/TMI.2020.2986331), abstract: "The best methods used
  coarse but robust initial alignment, followed by non-rigid registration, used multiresolution, and were carefully
  tuned for the data at hand." Discussion: winners were "a carefully designed multi-step pipeline, which typically
  started with a coarse but robust prealignment". - [ANHIR paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7584382/)
- [PUBLISHED] How the top ANHIR teams initialised: MEVIS (rank 1) "First, centers of mass are aligned and a number of
  different rotations are tried"; UPENN (rank 2) rescaled to 4% of original size, padded with random noise, and "For
  robustness, 5000 random initial rigid transformations are evaluated"; AGH (rank 3) "An initial similarity or rigid
  transformation was determined by RANSAC from feature points detected by SIFT, ORB, or SURF. If it failed, the
  initial transformation was found by aligning binary tissue masks"; CKVST estimated a rigid transform with scaling on
  downsampled hematoxylin-channel images, then refined on high-resolution patches; TUNI used RANSAC on SIFT features
  after CLAHE. The paper's method table ticks "Exhaustive search" for MEVIS, AGH and UPENN only. -
  [ANHIR paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7584382/)
- [PUBLISHED] ANHIR outcome for stock elastix (affine then B-spline, ASGD, no rotation search): average robustness
  0.8477 (median 0.9722), average of median rTRE 0.0956 (median of median rTRE 0.0054), average rank 10.04, 3.50 min
  per pair. The top six methods had average robustness 0.9821 to 0.9898 and average-median rTRE 0.0027 to 0.0078. The
  unregistered baseline was 0.1354 average-median rTRE. "the best six methods have a very high robustness (> 98%),
  while others completely fail on some of the datasets (e.g. Elastix or TUNI)". -
  [ANHIR paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7584382/)
- [PUBLISHED] A 2025 elastix-based WSI method states that a rough pre-registration "is indispensable for using
  Elastix", that "significant orientation discrepancies, such as 90-degree rotations or vertical and horizontal flips
  of the WSI, as well as major magnification differences, need to be configured as application runtime parameters",
  and that "Right angle rotations or mirrored image data are challenging to detect with conventional image processing
  algorithms". Its coarse stage is a similarity transform "initialized at the geometrical center of the fixed image".
  - [Hierarchical elastix WSI registration, DOI 10.1007/s13755-025-00353-7](https://pmc.ncbi.nlm.nih.gov/articles/PMC12102413/)
- [PUBLISHED] Warpy (Chiaruttini et al. 2022, QuPath + Fiji + elastix): step 1 is a manual rigid move when images are
  not roughly aligned, before any elastix call; rotation and flipped slides are not handled automatically. -
  [Warpy paper](https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2021.780026/full)

SimpleITK's documented strategies (transferable recipe)
- [OFFICIAL, SimpleITK notebook 63] "Rule of thumb: use as much prior information (external to the image content) as
  you can to initialize your registration." Listed strategies: identity; "CenteredTransformInitializer (GEOMETRY or
  MOMENTS) - translation based initialization"; "Use a sampling of the parameter space (useful mostly for low
  dimensional parameter spaces)"; manual initialization from corresponding points. The centred initializer section is
  titled "(assumes orientation is similar)". -
  [SimpleITK 63_Registration_Initialization](https://github.com/InsightSoftwareConsortium/SimpleITK-Notebooks/blob/main/Python/63_Registration_Initialization.ipynb)
- [OFFICIAL, SimpleITK notebook 63] Two ways to sample orientations: loop over candidates with
  `ImageRegistrationMethod.MetricEvaluate()`, or `ExhaustiveOptimizer`, which evaluates the metric on the grid
  "initial_parameters +/- numberOfSteps x stepLength x optimizerScales" and returns the best. The notebook warns that
  the best-scoring sample does not guarantee convergence ("It Ain't Necessarily So") and recommends an
  explore-then-exploit scheme: "run final registration for each of the k most promising solutions". -
  [SimpleITK 63_Registration_Initialization](https://github.com/InsightSoftwareConsortium/SimpleITK-Notebooks/blob/main/Python/63_Registration_Initialization.ipynb)

### Inferences
- When each built-in method fails for whole-slide data. GeometricalCenter fails when the tissue is off-centre in
  either canvas or the canvases differ in size (typical for MALDI or IF acquisitions of a sub-region versus a full
  H&E scan). CenterOfGravity on the Euler / Similarity transforms uses raw grey values with no mask, so on brightfield
  images the white background dominates and the "centre of gravity" is close to the image centre; it is only
  meaningful if tissue is bright on a dark background in both images (invert brightfield first) and the two
  modalities weight tissue similarly, which the ITK documentation itself says "will probably not hold in
  multi-modality registration". Neither method addresses rotation, flips or scale.
- Because the pipeline already computes tissue masks, the most robust translation initialization is outside elastix:
  centroid of the fixed and moving tissue masks, written into an initial Euler transform. This avoids the
  no-mask limitation of the Euler initializer.
- Rotation and flips need a search. The cheapest scheme consistent with the sources (MEVIS, SimpleITK notebook,
  Staring's FullSearch hint): on heavily downsampled tissue masks or preprocessed images (roughly 256 to 512 px),
  align centroids, evaluate a similarity metric for a set of rotations (and the mirrored image), keep the best k
  candidates, run the normal rigid stage from each, and keep the result with the best final metric. The candidate
  spacing (e.g. every 10 to 30 degrees) is a design choice; the only quantitative anchors found are MEVIS "a number of
  different rotations", UPENN's 5000 random rigid starts, and the 30 degree failure in ITKElastix issue 252, which
  suggests the spacing should be well below 30 degrees for high-frequency images.
- Doing the search outside elastix (NumPy / scikit-image on masks, or SimpleITK `MetricEvaluate`) and passing the
  winner as an initial Euler transform is simpler than elastix `FullSearch`: `FullSearch` needs a separate parameter
  map and elastix run, has almost no documentation, and cannot test flips.
- A moments / principal-axes alignment of the tissue masks gives rotation only up to a 180 degree ambiguity (and is
  unstable for near-round tissue), so it reduces the search to 2 candidates (4 with flips) rather than replacing it.
  This is general image-moments reasoning; none of the fetched sources evaluates it for histology.
- Landmark- or feature-based pre-alignment (AGH's SIFT / ORB / SURF + RANSAC with a mask-alignment fallback) can be
  passed to elastix in the same way. The repository already has manual landmark fitting helpers (recent commits), so
  the missing piece is only the plumbing into an initial transform.

### Gaps
- Capture range: I found no published measurement, for ASGD with mutual information, of how many degrees of rotation
  or what fraction of image size in translation can be recovered. The evidence is qualitative (developer statements,
  the 30 degree failure on real histology in issue 252, a 30 degree success on a smooth synthetic disc in the unit
  test, the ANHIR robustness gap).
- Phase correlation and log-polar (Fourier-Mellin) rotation / scale estimation: no elastix-related or
  histology-specific source was retrieved in this pass. Not assessed.
- Whether `CenterOfGravityUsesLowerThreshold` behaves usefully on brightfield images (where tissue is darker than
  background, so a lower threshold selects background) was not tested.
- The image.sc forum search API returned HTTP 403, so forum threads were not searched; elastix GitHub Discussions
  were not searched either (only Issues).

## 4. Masks: semantics, erosion, samplers, and the "too many samples map outside" error

### Takeaway
A mask restricts where samples are drawn (fixed mask) or which mapped samples count (moving mask); the manual advises
a fixed mask alone in most cases. The main traps are `ErodeMask` defaulting to "true" with an erosion radius tied to
the pyramid schedule, sparse masks starving the default samplers, and moving masks or poor initialization triggering
"Too many samples map outside moving image buffer".

### Cited Findings
- [OFFICIAL-MANUAL 5.4] "If you use a mask, you only perform registration on the part of the image that is within the
  masks". Cropping is the alternative but "restricts the region of interest (ROI) to be a square (2D) or cube (3D)
  only. If you need an irregular shaped ROI, you can use masks." -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-MANUAL 5.4] "A fixed image mask is sufficient to focus the registration on a ROI, since samples are drawn
  from the fixed image. You only want to use a mask for the moving image when your moving image contains nonsense grey
  values near the ROI." -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-MANUAL 5.4] Use a mask when the image "contains an artificial edge that has no real meaning" or when
  nearby structures "may influence the registration within your ROI". For an artificial edge set `(ErodeMask "true")`:
  "If not, then when performing multi-resolution, information from the artificial edge will flow into you ROI due to
  the smoothing step. In case the edge around your ROI is meaningful ... you should set it to false, because this edge
  will help to guide the registration." -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-SOURCE] `ErodeMask`: 'The default is "true". The parameter may be specified for each resolution
  differently ... The actual amount of erosion depends on the image pyramid.' Finer control: `ErodeFixedMask`,
  `ErodeMovingMask`, `ErodeFixedMask<i>`, `ErodeMovingMask<i>`, each per resolution. -
  [elxRegistrationBase.h](https://github.com/SuperElastix/elastix/blob/main/Core/ComponentBaseClasses/elxRegistrationBase.h)
- [OFFICIAL-SOURCE] Erosion radius: for a fixed mask `radius = schedule + 1` voxels; for a moving mask
  `radius = 2 * schedule + 1` ("the size of the eroding element is doubled ... because the gradient of the moving image
  is used for calculating the derivative of the metric"). -
  [itkErodeMaskImageFilter.h](https://github.com/SuperElastix/elastix/blob/main/Common/itkErodeMaskImageFilter.h)
- [OFFICIAL-MANUAL 6.2] `RandomSparseMask`: "This variant of the random sampler is useful if the fixed image mask is
  sparse (i.e. consists of many zeros)." -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-MANUAL FAQ] "Could not find enough image samples within reasonable time. Probably the mask is too small":
  sampling stops "after drawing 10 times the desired number of samples" without success. "Solution: You can use the
  RandomSamplerSparseMask by adding (ImageSampler "RandomSparseMask") ... This sampler walks over the fixed image mask
  to draw samples. Note that for this sampler, samples are drawn from the voxel grid, no
  RandomCoordinateSamplerSparseMask is currently available." - [elastix FAQ](https://github.com/SuperElastix/elastix/wiki/FAQ)
- [OFFICIAL-MANUAL FAQ] "Too many samples map outside moving image buffer" has four listed causes and remedies:
  (1) wrong initialization, images "for a large part or completely non-overlapping": supply `-t0` or
  `(AutomaticTransformInitialization "true")`; (2) too large steps: decrease the optimizer step size, or increase
  `(Scales ...)` if only rotation / matrix parameters overshoot; (3) "Too small moving image mask. This can happen
  especially when no mask for the fixed image is used": use a fixed mask instead of, or in addition to, the moving
  mask, or `(MaximumNumberOfSamplingAttempts 10)`; (4) "Moving image much smaller than fixed image" in physical space:
  `(RequiredRatioOfValidSamples 0.05)`; "The default is 0.25, i.e. 25% of the fixed image samples should have a
  correspondence." - [elastix FAQ](https://github.com/SuperElastix/elastix/wiki/FAQ)
- [OFFICIAL-SOURCE] `CheckNumberOfSamples` (default true): "In general it is wise to set this to true, since it
  detects if the registration is going really bad." `MaximumNumberOfSamplingAttempts` default is 0 ("just fail
  immediately, for backward compatibility"). -
  [elxMetricBase.h](https://github.com/SuperElastix/elastix/blob/main/Core/ComponentBaseClasses/elxMetricBase.h);
  [elxAdaptiveStochasticGradientDescent.h](https://github.com/SuperElastix/elastix/blob/main/Components/Optimizers/AdaptiveStochasticGradientDescent/elxAdaptiveStochasticGradientDescent.h)
- [OFFICIAL-MANUAL 5.3.6] The same error can also mean the step size is "way too big". -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [COMMUNITY] Slicer forum threads on this error converge on the same causes: volumes too far apart, moving-mask use,
  and enabling built-in transform initialization. (Search-result summary only; threads not read in full.) -
  [Slicer forum thread](https://discourse.slicer.org/t/elastix-registration-fails-too-many-samples-map-outside-moving-image-buffer/15798)
- [COMMUNITY, derived by me] Model Zoo (287 parameter files): `ErodeMask` "false" in 193 files, "true" in 45;
  `RandomSparseMask` in 45 files. BIRL, wsireg and elastix's own example parameter files all set
  `(ErodeMask "false")`. - [ElastixModelZoo repository](https://github.com/SuperElastix/ElastixModelZoo)

### Inferences
- "Masks should restrict sampling, not crop" follows from the manual's wording: the mask limits where the metric is
  evaluated, while the image content around the ROI is still available for smoothing and interpolation. Multiplying
  the image by the mask instead creates the "artificial edge that has no real meaning" that the manual warns about.
  For tissue-versus-glass masks the tissue outline is a meaningful edge, so `ErodeMask "false"` (the pipeline's
  current value) matches the manual's advice.
- If `ErodeMask` were left at its default with the pipeline's 10-level schedule, the fixed mask would be eroded by
  513 px and the moving mask by 1025 px at level 0, which removes any mask on a 2000 to 4000 px image and produces
  the "not enough samples" error. The code comment in the pipeline ("could also be true - need to experiment") should
  be read with that in mind: erosion is only viable with a short schedule.
- `RequiredRatioOfValidSamples 0.05` plus `MaximumNumberOfSamplingAttempts 25` (pipeline) suppress the error rather
  than fix the cause. They are appropriate for case (4), a small moving image inside a large fixed canvas, but they
  also let a diverging registration continue with 5% overlap. Better initialization (section 3) addresses cause (1),
  after which the ratio could be raised back toward the 0.25 default as a divergence check.
- Sampler choice with masks: `RandomCoordinate` respects the fixed mask but rejects samples outside it, so it fails
  when tissue covers a small fraction of the canvas; `RandomSparseMask` fixes that but samples on the voxel grid (grid
  effect). Cropping both images to the tissue bounding box before registration (keeping the mask for the irregular
  outline) lets `RandomCoordinate` work and is consistent with the manual, since cropping to a rectangle is the
  manual's own first suggestion.
- Choosing the fixed image: because samples are drawn from the fixed image and mapped into the moving image, the
  image with the smaller field of view (for example a MALDI or IF region) is the safer fixed image when the other
  covers a superset; otherwise most samples land outside the moving image (FAQ cause 4).

### Gaps
- No source quantifies how small a mask fraction makes `Random` / `RandomCoordinate` fail in practice beyond the
  FAQ's "10 times the desired number" rule (which implies failure below roughly 10% mask coverage).
- Interaction of masks with the recursive pyramid at very coarse levels (mask shrunk to a few pixels) is not
  documented.

## 5. Non-rigid stage: grid spacing, regularization, faster transforms and optimizers, folding

### Takeaway
The manual advises a coarse-to-fine grid ending at 8 to 32 voxels (lower only with regularization), a bending energy
penalty when folding or irregular deformation appears, and `RecursiveBSplineTransform` as a numerically identical
faster implementation. Folding is detected with the determinant of the spatial Jacobian (`transformix -jac all` or
`itk.transformix_jacobian`). The pipeline's B-spline stage currently has no penalty term.

### Cited Findings
- [OFFICIAL-MANUAL 5.3.5] "If the final B-spline grid spacing is chosen high, then you cannot match small structures.
  On the other hand, if the grid spacing is chosen very low ... you possibly allow the transformation to have too much
  freedom. This can result in irregular transformations, especially on homogenous parts of your image ... A penalty or
  regularisation term ... can help to avoid these problems." -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-MANUAL 5.3.5] "if you are interested in somewhat larger structures, you could set it to 32 voxels, for
  matching smaller structures you could go down to 16 or 8 voxels, or even up to 4. The last choice will maybe require
  some regularisation term, unless maybe if you have carefully and gradually refined the grid spacing." Source default
  for `FinalGridSpacingInVoxels` is 16.0. -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-MANUAL 5.3.5] `GridSpacingSchedule` gives per-level multipliers of the final spacing; default is powers
  of two, `(GridSpacingSchedule 8.0 8.0 4.0 4.0 2.0 2.0 1.0 1.0)` for 2D with 4 levels; example
  `(GridSpacingSchedule 6.0 6.0 4.0 4.0 2.5 2.5 1.0 1.0)` with `(FinalGridSpacingInVoxels 8.0 8.0)` gives 48, 32, 20,
  8 voxels. "we recommend to start with a coarse B-spline grid ... In later resolutions you can refine the
  transformation in a stepwise fashion". -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-MANUAL 5.3.5] With an affine initial transform, "elastix will scale the control point grid to cover the
  fixed image domain in the space defined by the initial transform." Always include `(HowToCombineTransforms
  "Compose")`. -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-MANUAL 5.3.5] `(Transform "RecursiveBSplineTransform")` (since elastix 4.9) "gives numerically the same
  results as the default implementation. It is however quite a bit faster". `BSplineTransformSplineOrder` 1 to 3:
  "A lower order will reduce the computation time, but may cause less smooth deformations." -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-SOURCE] `PassiveEdgeWidth`: a band of control points at the border kept fixed during optimisation
  (default 0; "A value of 4 will avoid all deformations at the edge of the image"). -
  [elxAdvancedBSplineTransform.h](https://github.com/SuperElastix/elastix/blob/main/Components/Transforms/AdvancedBSplineTransform/elxAdvancedBSplineTransform.h)
- [OFFICIAL-MANUAL 6.1.4] Bending energy: "it penalises sharp deviations of the transformation ... You can use it to
  regularise your nonrigid transformation if you experience problems such as foldings. In our current implementation
  the computation time of this term is relatively large, though." Syntax: `(Metric "AnySimilarityMetric"
  "TransformBendingEnergyPenalty")`, `(Metric0Weight 1.0)`, `(Metric1Weight <weight>)`, with
  `(Registration "MultiMetricMultiResolutionRegistration")`; it "has no further parameters". The manual gives no
  recommended weight. -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-SOURCE] elastix's own default "bspline" map already includes the penalty at `Metric0Weight 1.0`,
  `Metric1Weight 1.0`. - [elxParameterObject.cxx](https://github.com/SuperElastix/elastix/blob/main/Core/Main/elxParameterObject.cxx)
- [COMMUNITY, derived by me] Bending-penalty weights (similarity weight 1) found in Model Zoo files: with
  AdvancedMattesMutualInformation 0.2 (Par0033), 0.3 (Par0026), 2 (Par0060, 2D cine-MRI), 5.0 (Par0034), 50
  (Par0023), 1000 (Par0062); with AdvancedNormalizedCorrelation 0.1 (Par0025, Par0038), 0.3 / 5.0 / 20.0 (Par0020),
  1 and 10 (Par0021). The spread over four orders of magnitude shows the weight is not transferable between data
  sets. - [ElastixModelZoo repository](https://github.com/SuperElastix/ElastixModelZoo)
- [OFFICIAL-MANUAL 6.1.5] `TransformRigidityPenalty` (Staring et al. 2007): example weights `(Metric0Weight 1.0)`,
  `(Metric1Weight 0.1)`, `(OrthonormalityConditionWeight 1.0)`, `(PropernessConditionWeight 100.0)`, and a
  `MovingRigidityImageName` that marks which regions must stay rigid. -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-MANUAL 6.1.6] `DisplacementMagnitudePenalty` inverts a transform: set the forward transform as `-t0`, use
  `(HowToCombineTransforms "Compose")`, register the fixed image to itself with this metric, then set the initial
  transform of the result to "NoInitialTransform". "inverting a transformation becomes conceptually very similar to
  performing an image registration". Evaluated in Metz et al. 2011. -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-MANUAL 4.2] Folding check: "transformix -jac all -out outputDirectory -tp TransformParameters.txt"
  computes the determinant of the spatial Jacobian for every voxel; `-jacmat all` gives the full matrix. -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL, ITKElastix example 10] Interpretation: "Values smaller than 1 indicate local compression, values larger
  than 1 indicate local expansion, and 1 means volume preservation ... If this value deviates substantially from 1,
  you may be worried ... In case it is negative you have "foldings" in your transformation, and you definitely should
  be worri[ed]". API: `itk.transformix_jacobian(image, transform_parameter_object)` or
  `TransformixFilter.SetComputeDeterminantOfSpatialJacobian(True)`. -
  [ITK_Example10_Transformix_Jacobian](https://github.com/InsightSoftwareConsortium/ITKElastix/blob/main/examples/ITK_Example10_Transformix_Jacobian.ipynb)
- [OFFICIAL-SOURCE] Additional stochastic optimizers shipped in the current source tree: `AdaGrad`,
  `AdaptiveStochasticLBFGS`, `AdaptiveStochasticVarianceReducedGradient`,
  `PreconditionedStochasticGradientDescent`, `StandardStochasticGradientDescent`. Their headers carry only the generic
  description ("very suitable to be used in combination with the Random image sampler, or with the RandomCoordinate
  image sampler, with the setting (NewSamplesEveryIteration "true")"). The manual does not mention any of them. -
  [elastix Components/Optimizers](https://github.com/SuperElastix/elastix/tree/main/Components/Optimizers)
- [OFFICIAL-SOURCE] `AdvancedMattesMutualInformation` `UseFastAndLowMemoryVersion` (default "true") avoids a large
  per-parameter histogram-derivative matrix and "is therefore much more memory efficient for large images and fine
  B-spline grids". -
  [elxAdvancedMattesMutualInformationMetric.h](https://github.com/SuperElastix/elastix/blob/main/Components/Metrics/AdvancedMattesMutualInformation/elxAdvancedMattesMutualInformationMetric.h)
- [PUBLISHED] The 2025 hierarchical elastix WSI paper avoids B-splines on purpose: "non-rigid registration techniques
  can be avoided in most cases, which only prolong the computation time and may give incorrect and discontinuous
  transformation results", using tile-wise rigid refinement instead. -
  [Hierarchical elastix WSI registration](https://pmc.ncbi.nlm.nih.gov/articles/PMC12102413/)

### Inferences
- Translating the manual's voxel guidance to the pipeline: `FinalGridSpacingInPhysicalUnits 100` (um) corresponds to
  10 voxels at 10 um/px registration resolution but 100 voxels at 1 um/px. The manual's range is 8 to 32 voxels
  (down to 4 with regularization), so the physical spacing should be checked against the registration pixel size, or
  the spacing specified with `FinalGridSpacingInVoxels`. A 50 um spacing at 10 um/px is 5 voxels, which is in the
  range where the manual expects a regularisation term.
- Adding `TransformBendingEnergyPenalty` to the `nl` presets is the documented remedy for folding, and elastix's own
  default bspline map does it at weight 1.0. Because the Model Zoo weights span 0.1 to 1000, the weight needs to be
  calibrated on representative slide pairs; starting at 1.0 and checking the Jacobian determinant map is a reasonable
  protocol. The penalty value scales with physical units (second derivatives of a displacement in um per um^2), so a
  weight tuned for mm-scale medical images does not transfer to um-scale slides. This scaling remark is my reasoning,
  not a sourced statement.
- A cheap automatic quality gate follows from the sources: after the B-spline stage compute the Jacobian determinant;
  flag any value <= 0 (folding) and report the fraction outside a plausible range (for serial sections something like
  0.5 to 2; the bounds are my suggestion).
- `RecursiveBSplineTransform` is a drop-in speedup with identical results per the manual; the only thing to verify is
  that downstream code that parses `TransformParameters` accepts the different transform name.
- The preconditioned / stochastic L-BFGS optimizers exist but are undocumented in the manual and absent from the
  Model Zoo (ASGD 196 files, StandardGradientDescent 67, none for these), so they are not a recommended change.

### Gaps
- I did not retrieve Qiao et al.'s preconditioned SGD or stochastic L-BFGS papers, so there is no evidence here on
  their benefit; the Qiao 2016 paper cited above is the fast step-size estimation paper only.
- No source gives a bending-energy weight validated on histology.
- No quantitative speedup figure for `RecursiveBSplineTransform` was extracted (the manual says "quite a bit faster"
  and cites Huizinga et al. 2014).

## 6. Multi-metric, multi-image and landmark-guided registration

### Takeaway
`MultiMetricMultiResolutionRegistration` supports several metrics on one image pair, several image pairs under one
metric, or both, and can add `CorrespondingPointsEuclideanDistanceMetric` so that a few user landmarks steer an
intensity registration. All of this is documented and available in ITKElastix (including in-memory point sets), but I
found no published evaluation of any of it on histology.

### Cited Findings
- [OFFICIAL-MANUAL 6.1.1] Three modes under `(Registration "MultiMetricMultiResolutionRegistration")`: multi-metric
  (same image pair, e.g. "simultaneously optimise the MSD and MI"), multi-image (`-f0 -f1 ... -m0 -m1 ...`, "register
  all channels of multi-spectral input data, using a single type of cost function for all channels"), and both. The
  cost is the weighted sum of sub-metrics divided by the sum of weights. Every per-image component must be listed once
  per metric: `(FixedImagePyramid "FixedSmoothingImagePyramid" "FixedSmoothingImagePyramid" ...)`, same for moving
  pyramid, `Interpolator`, `Metric`, `ImageSampler`, plus `(Metric0Weight ...)`, `(Metric1Weight ...)`. -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL, ITKElastix example 7] "Multi-spectral registration can only be done with the object-oriented method in
  ITKElastix" (`AddFixedImage` / `AddMovingImage` on `ElastixRegistrationMethod`), not with the one-line
  `itk.elastix_registration_method` function. -
  [ITK_Example07_MultimetricMultiImageRegistration](https://github.com/InsightSoftwareConsortium/ITKElastix/blob/main/examples/ITK_Example07_MultimetricMultiImageRegistration.ipynb)
- [OFFICIAL-DEV] "elastix does not support multi-channel (color) images" (Niels Dekker, March 2026, answering a
  whole-slide user at 0.25 um/px whose RGB TIFFs produced "chunked" output); the fix is to convert to single-channel
  greyscale. Channels must therefore be passed as separate scalar images. -
  [elastix issue 1407](https://github.com/SuperElastix/elastix/issues/1407)
- [OFFICIAL-MANUAL 6.1.7] `CorrespondingPointsEuclideanDistanceMetric` (since elastix 4.4) is the mean Euclidean
  distance between moving points and transformed fixed points. "The metric can be used to help in a difficult image
  registration task that fails if performed fully automatically. A user can manually click corresponding points (or
  maybe automatically extract)". Syntax `(Metric "AnySimilarityMetric" "CorrespondingPointsEuclideanDistanceMetric")`,
  `(Metric0Weight 1.0)`, `(Metric1Weight <weight>)`. Constraint: "this metric must be specified as the last metric,
  due to some technical constraints." Points are supplied with `-fp fixedPointSet.txt -mp movingPointSet.txt` in the
  transformix point format (first line "index" or "point", second line the count). -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL, ITKElastix] Points can be passed from memory: `itk.elastix_registration_method(...,
  fixed_points=fixed_point_set.GetPoints(), moving_points=moving_point_set.GetPoints())`, or from files with
  `fixed_point_set_file_name` / `moving_point_set_file_name`. The in-memory example registers a pure rotation that
  fails on intensity alone ("the registration has gone wrong!") and succeeds once the point metric is added. -
  [ITK_Example_RegistrationWithCorrespondingPointsInMemory](https://github.com/InsightSoftwareConsortium/ITKElastix/blob/main/examples/ITK_Example_RegistrationWithCorrespondingPointsInMemory.ipynb)
- [COMMUNITY, derived by me] Point-metric weights in the Model Zoo, written per resolution so that landmarks dominate
  early and fade out: Par0014 (micro-CT mice) NCC weight 1.0 with point weights `0.05 0.05 0.05 0.05 0.005 0.000005`;
  Par0066 soft tissue NCC `1.0 ...` with point weights `0.5 0.1 0.0 0.0 0.0`; Par0066 rigid step uses the points only
  (image weight 0.0, point weight 1.0). - [ElastixModelZoo repository](https://github.com/SuperElastix/ElastixModelZoo)
- [OFFICIAL-MANUAL 6.1.2] True multi-channel alpha-mutual information: `(Registration
  "MultiResolutionRegistrationWithFeatures")`, `(Metric "KNNGraphAlphaMutualInformation")`, `(ImageSampler
  "MultiInputRandomCoordinate")`, with `(Alpha 0.99)`, `(KNearestNeighbours 20)`, `(TreeType "KDTree")`,
  `(BucketSize 50)`, `(ErrorBound 10.0)`; described in Staring et al. 2009 (cervical MRI). -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)

### Inferences
- Landmark-guided registration fits the repository's existing manual landmark helpers: use the points alone (or with
  high weight) in the rigid / affine stage to fix rotation and flips, then decay the point weight per resolution in
  the B-spline stage as Par0014 and Par0066 do. Points must be in physical coordinates consistent with the image
  spacing and origin handed to elastix.
- The point metric's value is a distance in physical units (um for slides) while MI is of order 1, so a given weight
  has very different effect at um versus mm scale; weights copied from medical parameter files need rescaling. This is
  my reasoning from the metric definitions.
- Multi-image registration is a way to use several derived channels at once (for example a hematoxylin-like channel
  plus a gradient-magnitude or tissue-mask distance image) without collapsing them to one greyscale image. No source
  found demonstrates a benefit for histology, so it should be treated as an experiment, not a recommendation.
- `KNNGraphAlphaMutualInformation` is costly (k-nearest-neighbour graph per iteration) and has only 3D MRI evidence;
  it is a low-priority option.

### Gaps
- No report of benefit (or harm) of multi-metric, multi-image, point-guided or alpha-MI registration on histology was
  found.
- ITKElastix issue 208 ("itk::ERROR: MultiMetricMultiResolutionRegistration on multi-channel image") exists with zero
  replies; I did not read its details.

## 7. Metric choice for multimodal microscopy, histogram bins and quantization

### Takeaway
The manual's only firm guidance is that `AdvancedMattesMutualInformation` with 32 bins "usually works well, both for
mono- and multi-modal images", and that the right bin count depends on dynamic range. I found no elastix-authored or
peer-reviewed comparison of MI, NMI, NCC and MSD on histology; the available evidence is indirect.

### Cited Findings
- [OFFICIAL-MANUAL 5.3.2] MI recommendation and "32 is usually ok" (quoted in section 1). The metric "supports fast
  computation of the metric value and derivative in case the transform is a B-spline by exploiting its compact
  support." -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-SOURCE] Mattes MI knobs: `NumberOfHistogramBins` default 32, settable per resolution (example
  `32 32 64`); separate `NumberOfFixedHistogramBins` / `NumberOfMovingHistogramBins`; Parzen kernel orders
  `FixedKernelBSplineOrder` default 0 and `MovingKernelBSplineOrder` default 3; `FixedLimitRangeRatio` /
  `MovingLimitRangeRatio` default 0.01. -
  [elxAdvancedMattesMutualInformationMetric.h](https://github.com/SuperElastix/elastix/blob/main/Components/Metrics/AdvancedMattesMutualInformation/elxAdvancedMattesMutualInformationMetric.h)
- [OFFICIAL-MANUAL 5.3.6] Step-size guidance differs by metric (relevant only without automatic estimation): "For
  mutual information, normalised correlation coefficient, and normalised mutual information, you could start around
  a = 1000. For the mean squared difference metric you could try something smaller than 1." -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-SOURCE] `AdvancedNormalizedCorrelation`: the sample mean is always subtracted (the `SubtractMean`
  parameter is now obsolete and ignored), which "typically results in narrower valleys in the cost function". -
  [elxAdvancedNormalizedCorrelationMetric.h](https://github.com/SuperElastix/elastix/blob/main/Components/Metrics/AdvancedNormalizedCorrelation/elxAdvancedNormalizedCorrelationMetric.h)
- [OFFICIAL-SOURCE] `AdvancedMeanSquares` has `UseNormalization` (default false), dividing by (range/10)^2. -
  [elxAdvancedMeanSquaresMetric.h](https://github.com/SuperElastix/elastix/blob/main/Components/Metrics/AdvancedMeanSquares/elxAdvancedMeanSquaresMetric.h)
- [OFFICIAL-SOURCE] Other image metrics present in the source tree: `NormalizedMutualInformation`,
  `NormalizedGradientCorrelation`, `GradientDifference`, `PatternIntensity`, `AdvancedKappaStatistic` (for binary
  masks), and, new in 5.3.0, `Impact`. - [elastix Components/Metrics](https://github.com/SuperElastix/elastix/tree/main/Components/Metrics)
- [OFFICIAL] elastix 5.3.0 (February 2026) "Added a new metric component: IMPACT (Image Metric with Pretrained
  model-Agnostic Comparison for Transmodality registration), by Valentin Boussot". The 5.3.1 notes say it is loaded as
  a plugin and requires "the run-time libraries of LibTorch 2.8.0". -
  [elastix 5.3.0 release](https://github.com/SuperElastix/elastix/releases/tag/5.3.0);
  [elastix 5.3.1 release](https://github.com/SuperElastix/elastix/releases/tag/5.3.1)
- [PUBLISHED] ANHIR similarity criteria of the six top methods, per the paper's method table and team descriptions:
  NGF (MEVIS), NCC (CKVST, UPENN local NCC, TUB, TUNI), "various" for AGH ("For most of the cases, the most effective
  procedure was the MIND-based Demons algorithm"). MI appears only among lower-ranked entries (UA; the ANTs and
  NiftyReg baselines list MI together with NCC; the elastix baseline uses MI per the text), and SSD only among
  baselines (bUnwarpJ, RVSS, DROP). ANHIR pairs are differently stained brightfield sections, mostly converted to
  greyscale. - [ANHIR paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7584382/)
- [COMMUNITY] Histogram-bin choices in histology-oriented elastix configurations: BIRL uses `(NumberOfHistogramBins
  64)`; wsireg uses 16 for rigid and fi_correction and 32 for affine / similarity / nl. Model Zoo: 32 in 141 files,
  64 in 7, 16 in 6. - [BIRL elastix_bspline.txt](https://github.com/Borda/BIRL/blob/HEAD/configs/elastix_bspline.txt);
  [wsireg reg_params.py](https://github.com/NHPatterson/wsireg/blob/HEAD/wsireg/parameter_maps/reg_params.py)
- [OFFICIAL-DEV] For the failing histology case, "You could also try a different similarity metric" (McCormick). -
  [ITKElastix issue 252](https://github.com/InsightSoftwareConsortium/ITKElastix/issues/252)

### Inferences
- With 8-bit input and 32 bins each bin spans 8 grey levels, so 8-bit quantization is not the limiting factor for
  Mattes MI; the pipeline's 8-bit conversion loses nothing that a 32-bin histogram would have used. What matters more
  is how the 8-bit range is filled (contrast stretching, background set to a single value), because background pixels
  otherwise occupy most of the joint histogram.
- Fewer bins (16) make the histogram better populated per sample and the cost function smoother, which suits coarse
  rigid alignment; more bins (64) need more samples per iteration for the same estimate quality. That trade-off is
  standard reasoning and matches wsireg's 16-for-rigid choice, but no fetched source measures it.
- The ANHIR pattern (NCC / NGF among winners, MI among baselines) concerns same-modality brightfield pairs after
  greyscale conversion. It supports trying `AdvancedNormalizedCorrelation` when preprocessing makes both images look
  alike (for example both inverted to tissue-bright, or both reduced to a nuclear channel). It does not show NCC
  beating MI for genuinely multimodal pairs (IF versus H&E, MALDI ion image versus AF), where the intensity
  relationship is not linear; MI remains the manual's default there.
- `AdvancedMeanSquares` requires intensities to be directly comparable; it is only defensible after preprocessing that
  equalises appearance, and has the least support in these sources.
- IMPACT is the only officially shipped metric aimed at cross-modality semantic similarity, but it is a
  deep-feature method with a LibTorch dependency; it belongs to the deep-learning comparison covered elsewhere.

### Gaps
- No controlled comparison of AdvancedMattesMutualInformation versus NormalizedMutualInformation versus
  AdvancedNormalizedCorrelation versus AdvancedMeanSquares inside elastix on histology or multimodal microscopy was
  found.
- No measurement of the effect of 16 / 32 / 64 bins, or of 8-bit versus float input, on registration accuracy was
  found.
- Whether the `Impact` metric is included in the itk-elastix Python wheels was not checked.

## 8. Histology-specific parameter files and their reported performance

### Takeaway
There is no histology or light-microscopy entry in the official Model Zoo (66 entries, all radiology or small-animal
MRI / CT). The published elastix settings for histology are the ANHIR / BIRL baseline files, which performed poorly
without a rotation search, wsireg's maps (never benchmarked in a paper I could find), and two pipeline papers that use
elastix per tile after external pre-alignment.

### Cited Findings
- [OFFICIAL] The Model Zoo is the manual's "collection of successful parameter files" (URL changed in the 5.3.0
  manual from elastix.dev/modelzoo to lkeb.ml/modelzoo). I read every entry description in the repository (Par0001 to
  Par0066): none is histology, whole-slide or fluorescence microscopy. The two hits for the word "histology" (Par0020,
  Par0025) are 3D rodent brain MRI studies that mention histology only as validation. Entries involving 2D images are
  all radiological: 2D carotid MR (Par0018), 2D cine-MRI (Par0060), 2D X-ray DSA sequences (Par0063), 2D slices of
  quantitative MRI (Par0039), 2D joint-histogram images (Par0036) and 2D X-ray to 3D CT (Par0013). - [ElastixModelZoo repository](https://github.com/SuperElastix/ElastixModelZoo);
  [Model Zoo site](https://lkeb.ml/modelzoo/)
- [COMMUNITY / ANHIR baseline] BIRL `elastix_affine.txt` and `elastix_bspline.txt` are identical except for the
  transform: `FixedRecursiveImagePyramid` / `MovingRecursiveImagePyramid`; `(Interpolator "BSplineInterpolator")` with
  `(BSplineInterpolationOrder 2)`; `(Optimizer "AdaptiveStochasticGradientDescent")`; `(Metric
  "AdvancedMattesMutualInformation")`; `(NumberOfHistogramBins 64)`; `(NumberOfResolutions 6)`;
  `(MaximumNumberOfIterations 999)`; `(MaximumStepLength 5.0)`; `(NumberOfSpatialSamples 4096)`;
  `(NewSamplesEveryIteration "true")`; `(ImageSampler "Random")`; `(ErodeMask "false")`;
  `(FinalGridSpacingInVoxels 32)`; `(FinalBSplineInterpolationOrder 3)`. Neither file sets
  `AutomaticTransformInitialization`, `AutomaticScalesEstimation` or a penalty term. -
  [BIRL elastix_affine.txt](https://github.com/Borda/BIRL/blob/HEAD/configs/elastix_affine.txt);
  [BIRL elastix_bspline.txt](https://github.com/Borda/BIRL/blob/HEAD/configs/elastix_bspline.txt)
- [PUBLISHED] ANHIR result for that baseline: "We use a B-spline deformation and MI similarity criteria with the
  adaptive stochastic gradient descent optimizer"; average rTRE 0.0964 (median 0.0074), average-median rTRE 0.0956,
  robustness 0.8477, average rank 10.04 of the ranked field, 3.50 min. Winner MEVIS: average rTRE 0.0044, robustness
  0.9880, 0.17 min. "the general methods (NiftyReg, bUnwarpJ, Elastix, DROP and ANTs), not optimized for microscopy
  images, are always in the second half of the ranking." - [ANHIR paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7584382/)
- Conflict to note: the ANHIR method table lists the elastix criterion as "NCC", while the paper's text and the BIRL
  files say MI. - [ANHIR paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7584382/);
  [BIRL elastix_bspline.txt](https://github.com/Borda/BIRL/blob/HEAD/configs/elastix_bspline.txt)
- [COMMUNITY] wsireg default maps (repository last commit July 2024). Linear (`rigid`, `affine`, `similarity`):
  `AutomaticTransformInitialization true`, `AutomaticScalesEstimation true`, recursive pyramids, `ImageSampler
  Random`, `MaximumNumberOfIterations 200`, `MaximumStepLength 100 75 66 50 25 15 10 10 5 1`,
  `NumberOfHistogramBins 16` (rigid) or 32, `NumberOfResolutions 10`, `NumberOfSpatialSamples 10000`,
  `RequiredRatioOfValidSamples 0.05`, `MaximumNumberOfSamplingAttempts 10`, `ErodeMask false`. `nl`: `BSplineTransform`,
  `FinalGridSpacingInPhysicalUnits 100`, `GridSpacingSchedule 512 392 256 128 64 32 16 4 2 1`, `MaximumStepLength 100
  90 70 50 40 30 20 10 1 1`, `NumberOfSpatialSamples 50000`, 200 iterations, no penalty. Variants: `nl-reduced`
  (5 levels, 150 iterations, schedule 392 ... 32), `nl-mid` (spacing 150, 5 levels), `nl2` (spacing 75, 15000
  samples, step lengths 25 ... 2), `nl3` (single level at pyramid factor 4, spacing 200, 1000 iterations, 125000
  samples), `rigid-expanded` (500 iterations, 30000 samples), `fi_correction` (Euler, 4 levels, `ImagePyramidSchedule
  8 8 4 4 2 2 1 1`, 75 iterations). `_ams` and `_anc` variants swap only the metric. -
  [wsireg reg_params.py](https://github.com/NHPatterson/wsireg/blob/HEAD/wsireg/parameter_maps/reg_params.py)
- [PUBLISHED] Warpy (Chiaruttini et al., Frontiers in Computer Science 2022): elastix affine on images resampled to
  10 um/px, then affine registrations on user-placed 500 x 500 um patches resampled at 1 um/px, keeping only each
  patch centre as a landmark and interpolating with B-splines (BigWarp). Reported on one re-stained slide pair: after
  affine "the vast majority of landmarks are positioned within 5 um of error"; after the patch step "90% of the cells
  now have an error below 3 um"; with manual correction 92%. Automated steps took about 2 min on a 4-core laptop. The
  elastix parameters are in a supplementary appendix that I could not read. -
  [Warpy paper](https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2021.780026/full)
- [PUBLISHED] Hierarchical elastix registration for re-stained slides across five scanners (2025): coarse similarity
  transform on a low-magnification overview (for instance 5x), then fast rigid registrations of small base-layer
  tiles around each annotation; the five scanners had pixel sizes of 0.2514, 0.2272, 0.2744, 0.2454 and 0.1213
  um/px, so "scaling for inter-scanner registration is inevitable". On 100 slides the worst cases had offsets of
  about 33, 20, 9 and 8 um ("most other slides showed comparably lower or even negligible offsets"); compared with
  earlier work's best-case 3.4 and 5 um, "A minority of our results performed worse than these numbers, the majority
  outperformed them." Reported run times per slide were 14 to 55 min depending on tile size (1024 to 4096 px) and
  annotation density. Exact elastix parameter values were not in the passages I extracted. -
  [Hierarchical elastix WSI registration, DOI 10.1007/s13755-025-00353-7](https://pmc.ncbi.nlm.nih.gov/articles/PMC12102413/)
- [OFFICIAL-SOURCE] elastix's own example parameter files carry one histology hint (quoted in section 1): for
  "unusual high-resolution images (eg histology)" increase `MaximumStepLength` "to the size of the "smallest visible
  structure" in the image". -
  [parameters_Rigid.txt](https://github.com/SuperElastix/elastix/blob/main/dox/exampleinput/parameters_Rigid.txt)

### Inferences
- wsireg's maps are best understood as an empirically grown variant of the BIRL-era settings (same `Random` sampler,
  recursive pyramid, `ErodeMask false`) with more levels, more samples, fewer iterations and hand-written step-length
  schedules. There is no benchmark behind the specific numbers, so replacing them with manual-backed values does not
  discard validated tuning.
- The ANHIR baseline shows what MI + ASGD + B-spline achieves on histology without robust initialization: good median
  accuracy on pairs that converge (median-of-median rTRE 0.0054 against 0.0018 to 0.0023 for the winners) but
  catastrophic failures on a subset (average rTRE 0.096). The gap in the averages is an initialization problem; the
  gap in the medians (roughly 2.5 times) is the part that parameter tuning and the non-rigid model would have to
  close.
- Both pipeline papers reach cell-level accuracy (a few um) with elastix by using only low-degree transforms locally
  (affine or rigid per patch / tile) at 1 um/px or finer, not by a global fine B-spline. This is the strongest
  published support for a tile-wise refinement stage.

### Gaps
- I did not find any published elastix parameter file for MALDI-to-microscopy or IF-to-H&E registration, nor a paper
  that benchmarks wsireg's maps. Patterson et al.'s IMS-microscopy registration work was not retrieved in this pass.
- BIRL's files are presumed to be the ANHIR baseline configuration; the paper does not print the parameter values, so
  the link is by repository and authorship only.
- Warpy's supplementary elastix parameters and the hierarchical paper's parameter table were not obtained.

## 9. Practical speed and accuracy: coarse-then-fine, tiles, threads, OpenCL, pixel type

### Takeaway
Registering downsampled images and applying the transform at full resolution is the officially documented route, and
the published WSI pipelines add a second, local stage (patch or tile registrations at about 1 um/px or base
resolution) initialised from the coarse transform. OpenCL only accelerates pyramids and resampling, not the metric;
multithreading of the metric is on by default.

### Cited Findings
- [OFFICIAL-MANUAL 5.5.3] "Use downsampled images during the registration. This probably will not effect the
  registration accuracy too much. After registration you can apply the resulting transformation to the original full
  size moving image, using transformix." FAQ: change `Size` and `Spacing` in the `TransformParameters` file to those
  of the full image, then run transformix. -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf);
  [elastix FAQ](https://github.com/SuperElastix/elastix/wiki/FAQ)
- [OFFICIAL, ITKElastix example 24] Current reference workflow: build multiscale pyramids (`scale_factors = [2, 4]`),
  "Register the images at a coarse resolution for speed (rigid -> affine -> B-spline)", convert the result to an
  `itk.CompositeTransform`, then resample the full-resolution image block-wise in parallel with
  `dask.array.map_blocks`, "reading only the moving-image region the resample needs". -
  [ITK_Example24_NgffZarrMultiscaleRegistration](https://github.com/InsightSoftwareConsortium/ITKElastix/blob/main/examples/ITK_Example24_NgffZarrMultiscaleRegistration.ipynb)
- [OFFICIAL] Chaining runs: an earlier result is given to a later elastix run with `-t0` (CLI) or
  `initial_transform_parameter_file_name=...` (ITKElastix; "Pointing from a transform parameter file to the path of a
  second initial transform parameter file is supported from the 0.7.0 release"). `number_of_threads=4` is set the same
  way. -
  [ITK_Example04_InitialTransformAndMultiThreading](https://github.com/InsightSoftwareConsortium/ITKElastix/blob/main/examples/ITK_Example04_InitialTransformAndMultiThreading.ipynb)
- [PUBLISHED] ANHIR introduction: "The very large image size is often handled simply by working on downscaled images
  but better precision can be obtained by dividing the images into smaller parts (tiles), registering them separately,
  and combining the results". Working scales of top teams: UPENN 4% of original size, TUB about 512 x 512 px, UA 1/40;
  CKVST refined "on a set of selected high resolution patches". - [ANHIR paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7584382/)
- [PUBLISHED] Second-stage designs: Warpy (10 um/px global affine, then 500 x 500 um patches at 1 um/px, patch
  centres as landmarks for a spline; about 2 min total) and the hierarchical method (overview similarity transform,
  then base-layer tile-wise rigid registration with "strongly optimized" settings: fewer optimization steps, sampling
  points and resolution levels because the inputs "are already well positioned"). -
  [Warpy paper](https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2021.780026/full);
  [Hierarchical elastix WSI registration](https://pmc.ncbi.nlm.nih.gov/articles/PMC12102413/)
- [PUBLISHED] Shamonin et al. 2014 (Frontiers in Neuroinformatics, DOI 10.3389/fninf.2013.00050): CPU
  "parallelization and optimization resulted in an acceleration factor of 4-5x on an 8-core machine"; with OpenCL "a
  speedup factor of 2 was realized for computation of the Gaussian pyramids, and 15-60 for the resampling step, for
  larger images". The GPU part covers only pyramids and resampling. -
  [Shamonin 2014 PDF](https://elastix.dev/marius/downloads/2014_j_FNI.pdf)
- [OFFICIAL-MANUAL 5.1] `OpenCLResampler` "requires elastix to be compiled using OpenCL extensions, and of course a
  decent graphics card." -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-SOURCE] `UseMultiThreadingForMetrics` default "true"; "This flag will not affect the output of the
  metric." - [elxMetricBase.h](https://github.com/SuperElastix/elastix/blob/main/Core/ComponentBaseClasses/elxMetricBase.h)
- [OFFICIAL-MANUAL 5.5.3] Pixel type: images are "internally by default represented as a bunch of voxels of floating
  type"; `(FixedInternalImagePixelType "short")` / `(MovingInternalImagePixelType "short")` "save half the amount of
  memory ... at the cost of a loss of precision, but may not be that harmful." A B-spline interpolator "stores a
  coefficient image internally in double type"; "To save even more memory, use the LinearInterpolator." -
  [elastix manual 5.3.0](https://github.com/SuperElastix/elastix/releases/download/5.3.0/elastix-5.3.0-manual.pdf)
- [OFFICIAL-MANUAL 5.3.7] The smoothing pyramid "may consume quite some memory though for large images and many
  resolution levels"; `ComputePyramidImagesPerResolution "true"` on the generic pyramid computes one level at a time
  ("saves memory"). -
  [elxFixedGenericPyramid.h](https://github.com/SuperElastix/elastix/blob/main/Components/FixedImagePyramids/FixedGenericPyramid/elxFixedGenericPyramid.h)
- [OFFICIAL-DEV] Reproducibility: in October 2023 results from `itk.elastix_registration_method` varied between runs
  because the sampler's random generator was not reseeded, whereas the command-line executable "is perfectly
  reproducible" (Staring); Dekker proposed an ITK `ResetNextSeed()` fix. The `RandomSeed` parameter exists with
  default 121212. - [elastix issue 969](https://github.com/SuperElastix/elastix/issues/969);
  [elxElastixBase.h](https://github.com/SuperElastix/elastix/blob/main/Core/Kernel/elxElastixBase.h)

### Inferences
- Cost model: with random sampling the per-iteration cost depends on `NumberOfSpatialSamples`, not on image size, so
  the pixel cap mainly limits memory and pyramid construction time, not optimisation time. Raising the cap (or running
  a second stage at finer resolution) is therefore cheap as long as the pyramid is short and the sample count stays in
  the 2000 to 5000 range.
- A two-stage design consistent with all sources: stage A at coarse resolution (roughly 5 to 20 um/px) with robust
  initialization, rigid -> affine and optionally a coarse B-spline; stage B at 1 to 2 um/px, initialised with stage
  A's transform via `-t0` / initial transform parameter object, using 2 to 3 pyramid levels, default
  `MaximumStepLength`, and either a finer B-spline with bending penalty on the whole image or low-degree
  registrations on tiles whose centre displacements are then fitted with a smooth spline (the Warpy design).
- Tile-wise refinement with independent affine / rigid fits needs outlier rejection (blank or folded tiles converge
  to nonsense). Using each tile's final metric value and its displacement relative to neighbours as filters is the
  natural check; neither paper documents its filter, so this is a design suggestion.
- Float input versus 8-bit: elastix converts to float internally either way, so passing 8-bit data costs nothing in
  speed and only fixes the quantization to 256 levels, which a 32-bin MI histogram does not resolve anyway. For NCC
  or MSD after smoothing, float input preserves slightly more information; no source measures a difference.
- OpenCL is not worth pursuing for the registration itself (metric evaluation stays on the CPU), and the Python
  wheels are not documented here as OpenCL-enabled.

### Gaps
- No timing data for 2D whole-slide-sized inputs in elastix were found; Shamonin's speedups are for 3D brain MRI.
- Whether the Python-side non-determinism reported in issue 969 is fixed in current itk-elastix was not verified.
- Whether itk-elastix wheels include OpenCL support was not checked.

## 10. ITKElastix features and how to detect non-convergence

### Takeaway
ITKElastix exposes in-memory initial transforms (ITK transform objects, parameter objects or files), multiple masks
and image pairs, in-memory point sets, log control, conversion to ITK transforms, and Jacobian / deformation-field /
point transformix helpers. It does not expose the final metric value through the API: it has to be read from the log
or the iteration-info files.

### Cited Findings
- [OFFICIAL-SOURCE] `itk::ElastixRegistrationMethod` public API (C++ header, wrapped in Python): `SetFixedImage` /
  `AddFixedImage`, `SetMovingImage` / `AddMovingImage`, `SetFixedMask` / `AddFixedMask`, `SetMovingMask` /
  `AddMovingMask`, `SetFixedPoints` / `SetMovingPoints` (in-memory point containers), `SetFixedPointSetFileName` /
  `SetMovingPointSetFileName`, `SetInitialTransformParameterFileName`, `SetInitialTransformParameterObject`,
  `SetInitialTransform(const TransformType *)`, `SetExternalInitialTransform(TransformType *)`, `SetOutputDirectory`,
  `SetLogFileName`, `SetLogToConsole`, `SetLogToFile`, `SetLogLevel`, `SetNumberOfThreads`,
  `GetTransformParameterObject`, `GetNumberOfTransforms`, `GetNthTransform`, `GetCombinationTransform`. There is no
  metric-value getter in the list. -
  [itkElastixRegistrationMethod.h](https://github.com/SuperElastix/elastix/blob/main/Core/Main/itkElastixRegistrationMethod.h)
- [OFFICIAL, ITKElastix examples] Keyword forms used with `itk.elastix_registration_method`: `fixed_mask=`,
  `moving_mask=`, `initial_transform_parameter_file_name=`, `initial_transform=`, `external_initial_transform=`,
  `fixed_points=` / `moving_points=`, `fixed_point_set_file_name=` / `moving_point_set_file_name=`,
  `number_of_threads=`, `log_to_console=`, `log_to_file=`, `log_file_name=`, `output_directory=`. Helper functions:
  `itk.transformix_filter`, `itk.transformix_jacobian`, `itk.transformix_deformation_field`,
  `itk.transformix_pointset`. Result conversion: `GetCombinationTransform()` / `ConvertToItkTransform` (examples 22
  to 24) and an NGFF transform export (example 23). Parameter files can also be TOML. -
  [ITKElastix examples](https://github.com/InsightSoftwareConsortium/ITKElastix/tree/main/examples)
- [OFFICIAL] elastix 5.1.0 added ITK transform file output: `ITKTransformOutputFileNameExtension` ("h5" or "tfm"),
  `WriteITKCompositeTransform "true"`, and reading ITK transform files with `(Transform "File")`. -
  [elastix releases](https://github.com/SuperElastix/elastix/releases)
- [OFFICIAL, ITKElastix example 21] To constrain or inspect scales: run a dry run with `AutomaticScalesEstimation
  true` and `MaximumNumberOfIterations 1`, read the estimated `Scales` from the log (their example: `[1666.5, 1, 1]`
  for a 2D Euler transform), then set `Scales` manually with a very large value on any parameter to be frozen. -
  [ITK_Example21_ConstrainedRegistration](https://github.com/InsightSoftwareConsortium/ITKElastix/blob/main/examples/ITK_Example21_ConstrainedRegistration.ipynb)
- [OFFICIAL-SOURCE] What the log contains. Per iteration, ASGD writes the columns "2:Metric", "3a:Time",
  "3b:StepSize", "4:||Gradient||". After each resolution: "Stopping condition: ..." with one of "Maximum number of
  iterations has been reached", "Error in metric", "The minimum step length has been reached", followed by the
  settings actually used (a, A, alpha, fmax, fmin, omega). After registration: "Final metric value  = <value>". -
  [elxAdaptiveStochasticGradientDescent.hxx](https://github.com/SuperElastix/elastix/blob/main/Components/Optimizers/AdaptiveStochasticGradientDescent/elxAdaptiveStochasticGradientDescent.hxx)
- [OFFICIAL-SOURCE] The per-iteration metric is computed on that iteration's random samples. `ShowExactMetricValue
  "true"` adds a column with the metric "computed on all voxels rather than on the set of spatial samples" each
  iteration, and `ExactMetricSampleGridSpacing` subsamples that computation ("might already be accurate enough to
  draw conclusions about the rate of convergence"). -
  [elxMetricBase.h](https://github.com/SuperElastix/elastix/blob/main/Core/ComponentBaseClasses/elxMetricBase.h)
- [OFFICIAL-SOURCE] `WriteIterationInfo` is "false" in the built-in default parameter maps; when enabled, elastix
  writes the per-iteration table to files in the output directory. -
  [elxParameterObject.cxx](https://github.com/SuperElastix/elastix/blob/main/Core/Main/elxParameterObject.cxx)
- [OFFICIAL-DEV] Staring's convergence heuristic: "I often look at the column stepsize and the column ||gradient|| and
  aim for the product to be ~1 in the beginning." -
  [ITKElastix issue 252](https://github.com/InsightSoftwareConsortium/ITKElastix/issues/252)
- [COMMUNITY] ITKElastix issue "How to get a metric for the quality of the registration?" (May 2022) has no developer
  answer; a user notes "it is possible to enable logging and then read the metric value from the log file but this is
  quite inconvenient." - [ITKElastix issue 153](https://github.com/InsightSoftwareConsortium/ITKElastix/issues/153)
- [COMMUNITY] elastix issue "best result rather than last result" (August 2025) asks for an equivalent of ITKv4's
  `ReturnBestParametersAndValue`; no developer reply. elastix returns the parameters of the last iteration. -
  [elastix issue 1346](https://github.com/SuperElastix/elastix/issues/1346)
- [OFFICIAL-SOURCE] Current elastix `main` warns about parameters that were never read: "WARNING: N unused
  parameter(s) found!" followed by one "Unused parameter: <name>" line each (PR 1431, April 2026, "This should ease
  finding mistakes in parameter maps that are edited by the user"). I did not check which release first contains it.
  - [elastix PR 1431](https://github.com/SuperElastix/elastix/pull/1431);
  [elxConfiguration.cxx](https://github.com/SuperElastix/elastix/blob/main/Core/Configuration/elxConfiguration.cxx)

### Inferences
- Practical non-convergence checks that the pipeline can implement with documented outputs: (a) parse "Stopping
  condition" per resolution and treat "Error in metric" as failure; (b) parse "Final metric value" and compare
  against the same metric evaluated at the initial transform (a one-iteration run, or `ShowExactMetricValue` on a
  subsampled grid) to confirm improvement; (c) inspect the last iterations of each resolution: if StepSize x
  ||Gradient|| is still of order 1 at the last iteration the level stopped while still moving, which argues for more
  iterations; (d) for multi-start initialization, use the final (ideally exact) metric to choose between candidates.
- Because ASGD has no convergence-based stop in normal operation and returns the last iterate, a noisy final value on
  10000 random samples is not a reliable quality score by itself; `ShowExactMetricValue` at the final resolution with
  `ExactMetricSampleGridSpacing` of 4 to 8 gives a stable number at modest cost. The grid-spacing values are my
  suggestion.
- `SetInitialTransform` / `initial_transform=` accepting an ITK transform object removes the need to write an initial
  `TransformParameters` file for the tissue-centroid / rotation-search initialization proposed in section 3.
- `SetLogToFile` with a per-registration `output_directory` and `WriteIterationInfo "true"` is the simplest way to
  keep convergence traces per image pair for later inspection.

### Gaps
- I did not examine SimpleElastix / SimpleITK-with-elastix in this pass, so I cannot state which of these features
  are missing there. The comparison "ITKElastix features not in SimpleElastix" is therefore unverified; only the
  ITKElastix side is documented above.
- The iteration-info files are named `IterationInfo.<ElastixLevel>.R<Resolution>.txt` and are only opened when an
  output directory is set (read in `elxElastixTemplate.hxx`, `OpenIterationInfoFile`); I did not run ITKElastix to
  confirm the behaviour end to end.
- The difference between `SetInitialTransform` and `SetExternalInitialTransform` (the latter is used in the MONAI /
  lung example) was not read in detail.

## 11. Authoritative developer answers on histology or large 2D registration

### Takeaway
Direct developer guidance for histology is thin: one ITKElastix thread with concrete tuning advice from Marius Staring
and ITK maintainers, one elastix thread where Staring recommends an initial transform or FullSearch for large
rotations, and one 2026 thread where Niels Dekker confirms that colour images are unsupported. No thread by Stefan
Klein, Konstantinos Ntatsis or Viktor van der Valk on histology was found.

### Cited Findings
- [OFFICIAL-DEV] ITKElastix issue 252, "Histology image registration" (October 2023). Summary of advice in order:
  rigid then affine before any B-spline (McCormick); more than 2 resolutions for high-frequency images (McCormick);
  try another metric (McCormick); adjust parameter scales to make the optimisation "more rotation-prone" (Zukic);
  increase `MaximumStepLength` from the default 1 to "2 or 3" and aim for stepsize x ||gradient|| of about 1 at the
  start (Staring). - [ITKElastix issue 252](https://github.com/InsightSoftwareConsortium/ITKElastix/issues/252)
- [OFFICIAL-DEV] elastix issue 478 (June 2021), failures at large or 180 degree rotation: "Most elastix optimizers do
  rely on proper initialization", use `-t0` or "the full search optimizer to loop over a number of rotations"
  (Staring). - [elastix issue 478](https://github.com/SuperElastix/elastix/issues/478)
- [OFFICIAL-DEV] elastix issue 1407 (February to March 2026), two whole-slide TIFFs at 0.25 um/px registered with
  affine then B-spline gave "chunked" grey output: "elastix does not support multi-channel (color) images ... convert
  your images to single-channel greyscale" (Dekker). - [elastix issue 1407](https://github.com/SuperElastix/elastix/issues/1407)
- [OFFICIAL-DEV] elastix issue 67 (2018), "Use Elastix on large images" (whole-slide user asking whether to register
  low resolution and apply to high resolution): Staring redirected the question to the mailing list without a
  technical answer; the technical answer is the FAQ entry on changing `Size` and `Spacing`. -
  [elastix issue 67](https://github.com/SuperElastix/elastix/issues/67); [elastix FAQ](https://github.com/SuperElastix/elastix/wiki/FAQ)
- [OFFICIAL-DEV] elastix issue 969 (October 2023) on determinism: Python results varied run to run, CLI did not
  (Dekker, Staring). - [elastix issue 969](https://github.com/SuperElastix/elastix/issues/969)
- [OFFICIAL] PR 744 "Test Euler transform registration on larger disc rotation angles" (Dekker, "Based on suggestions
  by Konstantinos"), the origin of the `EulerDiscRotation2D` unit test on a 128 px synthetic disc. -
  [elastix PR 744](https://github.com/SuperElastix/elastix/pull/744)

### Inferences
- The developers' consistent position is that elastix is a local optimiser and that global alignment (rotation,
  flips, gross translation) is the caller's job, to be supplied through an initial transform. That matches the ANHIR
  evidence and makes initialization the highest-value change for the pipeline, ahead of any parameter retuning.
- Staring's "MaximumStepLength 2 or 3" advice was given for an image with unit spacing and a 30 degree error; it is a
  modest increase over the default, far from wsireg's 100. It supports scaling `MaximumStepLength` to a few voxel
  sizes at coarse levels, not hard-coding large physical values.

### Gaps
- The elastix mailing list (Google Groups), GitHub Discussions and the image.sc forum were not searched successfully
  (image.sc's search API returned HTTP 403; Discussions need a different API). Relevant developer answers may exist
  there.
- GitHub issue search for "histology" returned only 3 elastix and 3 ITKElastix hits, all listed above or unrelated
  (performance regression in 4.9, masks notebook PR).
