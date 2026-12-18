# Learned and modern feature-based coarse alignment, cross-modality matching and automatic quality control for 2D histology / WSI registration

Notes compiled 2026-12-18. Scope: methods usable as an initialization / pre-alignment stage in front of an
intensity-based elastix registration. Conventions used below:

- "VALIDATED" = evaluated on histology / microscopy data in the cited source.
- "PLAUSIBLE" = only evaluated on natural / remote sensing / radiology images; no histology evidence found.
- arXiv, bioRxiv, Research Square and GitHub README numbers are NOT peer reviewed unless stated.
- Licence metadata was read from the GitHub API, raw LICENSE files and the Hugging Face API on 2026-12-18.
- Units are written as "um" (micrometre) and "deg" (degree).
- VALIS and STalign article details were retrieved from PubMed; DOIs are given inline.

## Key question 1 - Classical features (SIFT, ORB, BRISK, KAZE / AKAZE, VGG) and RANSAC across stains and across brightfield vs fluorescence

### Takeaway
Classical detectors work for same-modality or mildly cross-stain brightfield pairs once images are reduced to a
stain-agnostic single channel, but they are the weakest option in every head-to-head histology comparison found,
and they fail outright on raw brightfield-vs-nonlinear-fluorescence pairs (0 % SIFT success on brightfield / SHG).
For H&E vs DAPI the working recipe in practice is hematoxylin (colour deconvolution) vs log-scaled or inverted
DAPI at about 4 um/px followed by SIFT + RANSAC, and VALIS itself replaced BRISK + VGG with DISK + LightGlue as
default in v1.2.0 (June 2025).

### Cited Findings

VALIS (Gatenbee et al. 2023, Nat Commun; according to PubMed, DOI 10.1038/s41467-023-40218-9):
- Default detector / descriptor in the paper is BRISK (detector) + VGG (descriptor); "this combination was selected after conducting experiments wherein it was found that the BRISK/VGG pair consistently produced the largest number of good matches between four serially sliced H+E images in each of 27 samples" (Supplementary Fig.). The selection criterion was number of good matches, not TRE. - [VALIS paper](https://doi.org/10.1038/s41467-023-40218-9)
- Brightfield preprocessing: instead of colour deconvolution, VALIS standardises colourfulness by converting RGB to polar CAM16-UCS, setting C = 0.2 and H = 0, converting back; the paper states this gave "relatively low mean error and small dispersion" versus grayscale conversion, global histogram equalisation and CLAHE of grayscale images. - [VALIS paper](https://doi.org/10.1038/s41467-023-40218-9)
- "In the case of IF, the DAPI channel is often the best option to use for registration"; the paper shows registering an H&E slide to the DAPI channel of an IF slide as a use case (qualitative figure only, no TRE given for that pair). - [VALIS paper](https://doi.org/10.1038/s41467-023-40218-9)
- Matching: brute-force matching, then three rounds of match filtering: RANSAC, Tukey box-plot outlier removal, and "neighbor match filtering" (keep only features matched in both neighbouring images). - [VALIS paper](https://doi.org/10.1038/s41467-023-40218-9)
- Image size: default maximum dimension <= 850 px; full slides were typically resized to 850-1000 px and TMA cores / ROIs to about 500 px; "increasing the size of the image used for registration does not always increase accuracy, and gains tend to be small". - [VALIS paper](https://doi.org/10.1038/s41467-023-40218-9)
- Accuracy: ANHIR median-median rTRE 0.00172 (rank 8/44 as of 20 Feb 2023); validation on 613 images / 4099 image pairs (273 IHC, 340 IF; 162 stain/wash cycles, 451 serial slices); CyCIF (11 cycles) maximum estimated error 6 um. The paper states failures still occur "due to large distances between serial sections, severe tissue deformations, poor staining/lighting, major image artifacts". No failure rate is given. - [VALIS paper](https://doi.org/10.1038/s41467-023-40218-9)

VALIS changelog (detector choice over time):
- 1.0.0 (4 Oct 2023): "Added support for SuperPoint and SuperGlue feature detection and matching"; masks are no longer applied to images for rigid registration, they are used to filter matches instead. - [VALIS changelog](https://valis.readthedocs.io/en/latest/changelog.html)
- 1.1.0 (24 Jun 2024): default rigid image size increased from 850 to 1024; new preprocessing classes (preprocessing.OD, preprocessing.JCDist) replace ColorfulStandardizer as default RGB preprocessing; denoising for rigid registration no longer default. - [VALIS changelog](https://valis.readthedocs.io/en/latest/changelog.html)
- 1.2.0 (15 Jun 2025): "Disk and DeDoDe feature detectors outperform BRISK and VGG (previous defaults)"; default set to DISK + LightGlueMatcher "used on grayscale images with a maximum dimension of 512pixels"; USAC_MAGSAC replaces RANSAC; non-rigid default size doubled from 1024 to 2048. Benchmarks used ANHIR ("different combinations of feature detectors, image sizes, and colorspaces"), but the changelog gives no TRE numbers. - [VALIS changelog](https://valis.readthedocs.io/en/latest/changelog.html)
- Same release: DISK and DeDoDe "are not rotation invariant"; "the rotation angle can be estimated using features matched using a rotation invariant feature detector" (e.g. BRISK), and separate detectors can be used for image sorting and for matching. - [VALIS changelog](https://valis.readthedocs.io/en/latest/changelog.html)
- An independent 2026 paper describes VALIS v1.2.0 defaults as "VGG features with its standard matcher, then DISK features matched with LightGlue, a MAGSAC similarity transform, and the optical-flow warper". - [Ma et al. arXiv 2611.28905](https://arxiv.org/abs/2611.28905)
- The VALIS docs still expose BRISK, VGG (BRISK detect + VGG describe), KAZE, DAISY, LATCH, BOOST, ORB+VGG and DeDoDe classes. - [VALIS feature detectors](https://valis.readthedocs.io/en/latest/feature_detectors.html)

Head-to-head evidence, classical vs learned (all VALIDATED on histology):
- RegWSI (ACROBAT 2023 winner): SuperPoint/SuperGlue vs SIFT/RANSAC initial alignment: ANHIR median-average rTRE 0.0050 vs 0.0059; ACROBAT median TRE 409.86 um vs 852.43 um; about 15 s vs about 27 s; SIFT/RANSAC failed on more than 10 % of pairs for ANHIR and HyReCo. - [RegWSI arXiv 2404.13108](https://arxiv.org/abs/2404.13108)
- SHG vs H&E (Learn2Reg 2024 COMULIS, 166 pairs): visual success rate all pairs / validation: SuperPoint+SuperGlue 87.95 / 100.00 %, OmniGlue 48.79 / 60.00 %, iterative multilevel affine with MI 37.95 / 40.00 %, SIFT+RANSAC 34.34 / 30.00 %. - [Wodzinski and Muller arXiv 2409.15931](https://arxiv.org/abs/2409.15931)
- Serial kidney sections (ZeroReg3D, normal mouse, 29 sections, 2048 x 2048 patches): accuracy ratio R_avg SIFT 0.7379, ORB 0.7008, SuperGlue 0.8738, LoFTR 0.8827, XFeat 0.9052, DeeperHistReg 0.9726; db/db mouse (39 sections): SIFT 0.5719, ORB 0.5965, SuperGlue 0.8537, LoFTR 0.9122, XFeat 0.8964, DeeperHistReg 0.9464. Runtime on the mouse set: ORB about 50 s, SIFT about 730 s, LoFTR about 110 s, SuperGlue about 40 s, XFeat matching about 31 s. - [ZeroReg3D arXiv 2506.21923](https://arxiv.org/abs/2506.21923)
- Brightfield vs SHG TMA cores (134 test pairs, 834 x 834 px, rigid, success = relative error < 2 %): SIFT on the original multimodal pair 0 % success; SIFT after any GAN translation (CycleGAN, DRIT++, pix2pix, StarGANv2) 0 %; SIFT on CoMIR representations 59.3 %; alpha-AMD on CoMIR 81.3 %; MI on originals 56.5 %. - [Lu et al. 2022 PLOS ONE](https://doi.org/10.1371/journal.pone.0276196)
- Deng et al. (cited in a 2025 review): SuperGlue and SIFT "yielded similar registration errors for their dataset". - [WSI registration review arXiv 2502.19123](https://arxiv.org/abs/2502.19123)

Preprocessing that makes classical features work:
- DFBR (deep features, COMET dataset), input ablation, AMrTRE / MMrTRE: Blue Ratio 0.0145 / 0.0058; RGB 0.0077 / 0.0043; H stain (deconvolved hematoxylin) 0.0070 / 0.0044; Greyscale 0.0063 / 0.0041. Excluding fatty tissue from the tissue mask improved AMrTRE from 0.0090 to 0.0063. - [DFBR arXiv 2202.09971](https://arxiv.org/abs/2202.09971)
- RegWSI preprocessing: load pyramid level near target resolution, grayscale, normalise to [0-1], CLAHE, Gaussian smoothing; no background segmentation. - [RegWSI arXiv 2404.13108](https://arxiv.org/abs/2404.13108)
- SHG vs H&E: H&E converted to HSV, hue channel only, normalised, globally histogram-equalised, 5 x 5 median filter; SHG equalised and median-filtered. - [Wodzinski and Muller arXiv 2409.15931](https://arxiv.org/abs/2409.15931)
- H&E vs Xenium DAPI (10x guide): SIFT-based linear registration in Fiji requires inverting the DAPI signal first; colour deconvolution to extract hematoxylin is suggested when results are weak; the guide cautions the result "may or may not be suitable for more refined analyses". - [10x Fiji guide](https://www.10xgenomics.com/analysis-guides/he-to-xenium-dapi-image-registration-with-fiji)
- H&E vs Xenium DAPI (histoalign): hematoxylin by colour deconvolution vs log-scaled DAPI, global SIFT + RANSAC at about 4 um/px, both as-is and mirrored H&E tried, any rotation fitted. - [histoalign README](https://github.com/murti-abhishek/histoalign)
- Serial mIF to mIF (same modality): AKAZE keypoints (threshold 1e-4) inside the tissue mask on the log-stretched PanCK channel, Lowe ratio 0.8, MAGSAC, least-squares refit on inliers; affine-only median TRE 3.62 um (mean 4.86, P90 8.99, max 26.43) from raw 20.89 um over 284 landmark pairs. - [Ma et al. arXiv 2611.28905](https://arxiv.org/abs/2611.28905)
- Bioconductor OSTA book: automated registration "does not work well on images with very different orientation, scale, and intensity", giving Xenium and Visium as the example. - [OSTA spatial registration](https://bioconductor.org/books/release/OSTA/pages/crs-registration.html)

### Inferences
- Classical features are adequate as a cheap first attempt when both images can be reduced to a nuclear-density-like channel (hematoxylin vs DAPI, grayscale vs grayscale); they should not be the only option, since failure rates of 10 % or more (RegWSI) and 65 % (SHG / H&E) are reported.
- The VALIS default BRISK + VGG was chosen on H&E-to-H&E match counts, so it was never evidence for cross-modality performance.
- MAGSAC is now used in place of plain RANSAC by VALIS 1.2.0, the MIDA mIF pipeline and the RoMa / RoMa v2 README examples, which makes it the de facto estimator.

### Gaps
- No published table of BRISK vs KAZE vs AKAZE vs ORB vs SIFT TRE on a brightfield-vs-DAPI dataset was found. The VALIS detector comparison is in a supplementary figure that I could not read, and the VALIS 1.2.0 ANHIR benchmark numbers are not in the changelog.
- Elskens et al. (SIPAIM 2023) compare descriptors on ANHIR / MSSC / ISC and, per a search snippet only, find descriptor choice significantly affects results and favour BRIEF over SIFT; the PDF could not be retrieved, so no numbers are reported here. - [Elskens manuscript](https://dipot.ulb.ac.be/dspace/bitstream/2013/363969/3/SIPAIM23_Elskens-Manuscript.pdf)
- The VALIS changelog sentence "using RGB does have somewhat higher accuracy and slightly faster runtimes" appears next to the statement that DISK on grayscale is the new default; the exact trade-off is unclear without the docs figure.

## Key question 2 - Learned sparse, semi-dense and dense matchers: what has been evaluated on histology

### Takeaway
Validated on histology: SuperPoint + SuperGlue (RegWSI / DeeperHistReg, with multi-scale and multi-rotation
search), XFeat (ZeroReg3D, CORE), LoFTR (baseline only), DISK / DeDoDe + LightGlue (VALIS 1.2.0), RoMa and
Efficient LoFTR incl. MatchAnything retraining (ANHIR), RoMa v2 (serial mIF) and a pathology-adapted RoMa
(PathoAlign, Dec 2026). MINIMA, XoFTR, ALIKED, ASpanFormer, DKM and MASt3R have no histology evaluation that I
could find, and OmniGlue was clearly worse than SuperPoint + SuperGlue on SHG / H&E.

### Cited Findings

SuperPoint + SuperGlue (VALIDATED):
- RegWSI initial alignment: pretrained SuperPoint + SuperGlue, not fine-tuned on histology; source and target resampled to several resolutions, source rotated by several angles; the transform with the most SuperGlue matches is selected; affine fitted by least squares. - [RegWSI arXiv 2404.13108](https://arxiv.org/abs/2404.13108)
- RegWSI ablation, number of scales 1 -> 8: ANHIR average-median rTRE 0.0128 -> 0.0057; ACROBAT 470.98 -> 396.38 um; HyReCo 288.47 -> 234.64 um (table; text says 232.64). - [RegWSI arXiv 2404.13108](https://arxiv.org/abs/2404.13108)
- RegWSI results: ANHIR median-average rTRE 0.0683 initial, 0.0050 after affine, 0.0029 after nonrigid; ACROBAT median TRE 14424.35 um initial, 409.86 um after affine, 137.27 um after nonrigid; HyReCo median TRE restained 12.24 um affine / 0.59 um deformable, consecutive 174.90 um affine / 4.96 um deformable. HistoKat Fusion affine on HyReCo was better (1.70 and 20.20 um). Initial alignment takes "no more than 20 seconds". - [RegWSI arXiv 2404.13108](https://arxiv.org/abs/2404.13108)
- The RegWSI paper reports no initial-alignment failures on ANHIR or ACROBAT; on HyReCo, TRE increased only for pairs with multiple tissue sections on the slide. - [RegWSI arXiv 2404.13108](https://arxiv.org/abs/2404.13108)
- DeeperHistReg default config (default_initial.json): initial_registration_function "multi_feature", registration_sizes [150, 200, 250, 300, 350, 400, 450, 500], transform_type "rigid", keypoint_threshold 0.005, match_threshold 0.3, sinkhorn_iterations 50, angle_step 60, run_sift_ransac true, run_superpoint_superglue true, run_superpoint_ransac false, device "cuda:0"; preprocessing initial_resolution 2048, grayscale, CLAHE, flip_intensity true. The nonrigid default uses angle_step 90 and the "fast" config uses sizes [150, 200, 250, 300, 400] with angle_step 180 and SIFT disabled. - [DeeperHistReg default_initial.json](https://github.com/MWod/DeeperHistReg/blob/main/deeperhistreg_params/default_initial.json)
- DeeperHistReg runtime on NVIDIA A6000 + 16-core Xeon: 40k x 40k ACROBAT slide 40 s registration + 20 s warping; 100k x 100k HyReCo slide 2 min registration + 6 min warping. - [DeeperHistReg arXiv 2404.14434](https://arxiv.org/abs/2404.14434)
- DeeperHistReg's initial alignment module contains sift_ransac, sift_superglue, superpoint_ransac, superpoint_superglue, exhaustive_rigid_search, multi_feature and feature_combination; no LoFTR module is present in that directory. - [DeeperHistReg repository](https://github.com/MWod/DeeperHistReg)
- SHG / H&E: SuperPoint + SuperGlue exhaustive search over resolutions 100, 200, 300, 400, 500 px and initial rotations; transforms with scale change above 10 % discarded; most matches wins; about 40 s on an A6000; average validation TRE 2.48 (abstract). Deformable instance optimisation gave no statistically significant improvement for most pairs (Wilcoxon, p > 0.05). - [Wodzinski and Muller arXiv 2409.15931](https://arxiv.org/abs/2409.15931)

OmniGlue (VALIDATED, negative):
- 48.79 % (all) / 60.00 % (validation) success on SHG / H&E vs 87.95 / 100.00 % for SuperPoint + SuperGlue; the authors note this contradicts OmniGlue's generalisation claim. - [Wodzinski and Muller arXiv 2409.15931](https://arxiv.org/abs/2409.15931)

XFeat (VALIDATED):
- ZeroReg3D uses XFeat zero-shot + RANSAC affine + B-spline (local NCC). Normal mouse kidney: XFeat alone AMrTRE 0.0163 / MMrTRE 0.0049; LoFTR 0.0225 / 0.0048; SuperGlue 0.0263 / 0.0066; SIFT 0.0124 / 0.0106; DeeperHistReg 0.0026 / 0.0025; ZeroReg3D 0.0024 / 0.0024. db/db: XFeat 0.0160 / 0.0038; LoFTR 0.0147 / 0.0036; SuperGlue 0.0160 / 0.0051; SIFT 0.0248 / 0.0086; DeeperHistReg 0.0064 / 0.0025; ZeroReg3D 0.0030 / 0.0027. Stains of the mouse data are not stated; the human set cycles H&E, PAS, Jones. Human WSI-level errors about 50 um, mouse under 10 um. - [ZeroReg3D arXiv 2506.21923](https://arxiv.org/abs/2506.21923)
- CORE coarse stage: XFeat with up to 16,000 keypoints, RANSAC precision threshold 3-5 px, 1,000-2,000 iterations, 99.9 % confidence, competing against a mask-based "TriMorph" alignment; the better of the two is chosen by NGF. Coarse-only results: ANHIR AArTRE 0.0040 / AMrTRE 0.00278 / MMrTRE 0.0015 in 12 s; ACROBAT AMTRE-P90 139.00 um in 14.37 s (DeeperHistReg 140.33 um in 70 s, HistokatFusion 141.64 um); HyReCo AMTRE consecutive 65.26 um and restained 6.81 um in 18 s (HistokatFusion 20.12 / 2.00 um; DeeperHistReg 174.9 / 12.24 um). Hardware: NVIDIA Tesla V100 32 GB. - [CORE arXiv 2511.03826](https://arxiv.org/abs/2511.03826)
- CORE on brightfield vs fluorescence (REACTIVAS renal, 11 paired samples, H&E / PAS / mIF with DAPI), AMTRE: mIF DFBR 5.3920 um, DeeperHistReg 3.6709 um, CORE coarse 2.0495 um, CORE fine 0.8460 um; PAS DFBR 2.89248, DeeperHistReg 2.7072, CORE coarse 1.0272, CORE fine 0.36 um. - [CORE arXiv 2511.03826](https://arxiv.org/abs/2511.03826)

DISK / DeDoDe + LightGlue (VALIDATED via VALIS, no published numbers):
- VALIS 1.2.0 states DISK and DeDoDe outperform BRISK + VGG on ANHIR and makes DISK + LightGlue at <= 512 px grayscale the default. - [VALIS changelog](https://valis.readthedocs.io/en/latest/changelog.html)
- With those defaults VALIS v1.2.0 reached median TRE 1.81 um (mean 3.03, P90 5.49, max 35.62) on serial mIF TMA cores, vs 1.79 um (mean 2.59, P90 4.27, max 22.91) for AKAZE affine + RoMa v2. - [Ma et al. arXiv 2611.28905](https://arxiv.org/abs/2611.28905)

RoMa, Efficient LoFTR and MatchAnything (VALIDATED on ANHIR):
- MatchAnything evaluates on ANHIR (251 test pairs) by estimating an affine from matches and then optimising a B-spline under the matches. Table (average rTRE avg / median; median rTRE avg / median): Elastix 0.0964 / 0.0074 / 0.0956 / 0.0054; DeepHistReg 0.0061 / 0.0033 / 0.0047 / 0.0019; AGH (2nd) 0.0053 / 0.0032 / 0.0036 / 0.0019; MEVIS (1st) 0.0044 / 0.0027 / 0.0029 / 0.0018; ELoFTR 0.0094 / 0.0043 / 0.0055 / 0.0028; RoMa 0.0063 / 0.0032 / 0.0041 / 0.0026; MatchAnything-ELoFTR 0.0059 / 0.0031 / 0.0036 / 0.0022; MatchAnything-RoMa 0.0042 / 0.0026 / 0.0029 / 0.0017. Baseline numbers for Elastix, AGH, MEVIS and DeepHistReg are copied from the original papers / challenge, not re-run. - [MatchAnything arXiv 2501.07556](https://arxiv.org/abs/2501.07556)
- Image pairs are resized so the longest edge is 840 px (appendix B); runtime about 40 ms (ELoFTR) and about 303 ms (RoMa) for 640 x 480 on an RTX 3090. - [MatchAnything arXiv 2501.07556](https://arxiv.org/abs/2501.07556)
- So off-the-shelf RoMa (0.0063 average-average rTRE) is already at DeepHistReg level (0.0061) on ANHIR with no histology training, and cross-modal pretraining brings it to challenge-winner level (0.0042 vs MEVIS 0.0044). - [MatchAnything arXiv 2501.07556](https://arxiv.org/abs/2501.07556)

RoMa v2 (VALIDATED on serial mIF):
- 24 breast / lung TMA cores, 15-20 serial mIF sections each. RoMa v2 needs RGB, so DAPI and PanCK are each CLAHE-enhanced, tinted and summed; displacement grid 1280 x 1280 with per-point confidence; no smoothness regulariser - background and confidence < 0.75 set to zero displacement, displacements capped at 80 px (40 um). Median TRE 1.79 um, "below nuclear size". - [Ma et al. arXiv 2611.28905](https://arxiv.org/abs/2611.28905)

PathoAlign (VALIDATED, preprint 9 Dec 2026, no code yet):
- Built on RoMa (official outdoor checkpoint): frozen DINOv2 ViT-L/14 + global matching decoder + VGG19-BN refiners; trained on synthetic pairs from ADPv2 and UniToPatho (16,846 unique images) with stain / colour / blur / noise / "white defect" augmentation and smooth nonrigid warps; soft quality-aware certainty target; inference fuses 280, 560, 784 and 1120 px candidates using forward-backward cycle error + certainty, then refines at 1568 x 1568. - [PathoAlign arXiv 2612.14605](https://arxiv.org/abs/2612.14605)
- Mean TRE in native pixels: ANHIR (222 pairs) DeeperHistReg 61.309, VALIS 1308.785, LDDMM 738.147, PathoAlign 33.508; HyReCo (27 pairs) 273.645 / 86.208 / 1740.187 / 78.890; in-house retina (11 pairs) 426.477 / 73.879 / 154.980 / 51.578. Ablation: pretrained RoMa 39.581 px vs pathology-adapted 36.251 px mean TRE on ANHIR. Seconds per pair: PathoAlign 4.45 / 2.61 / 11.13; DeeperHistReg 44.84 / 34.14 / 46.12; VALIS 294.38 / 190.06 / 312.25 (authors say not a controlled speed comparison). Stated limitation: "fast inference relies on GPU acceleration". - [PathoAlign arXiv 2612.14605](https://arxiv.org/abs/2612.14605)

LoFTR (VALIDATED as baseline only):
- See ZeroReg3D numbers above; LoFTR about 110 s vs XFeat about 31 s on the mouse set. - [ZeroReg3D arXiv 2506.21923](https://arxiv.org/abs/2506.21923)

MINIMA (PLAUSIBLE, not histology):
- Fine-tunes LightGlue, LoFTR and RoMa (also ELoFTR and XoFTR in the appendix) on MD-syn (synthetic infrared, depth, normal, event, paint, sketch generated from MegaDepth). Zero-shot "medical" benchmark covers retina and MRI-PET / CT-SPECT, not histology. AUC @3 / @5 / @10 px: LightGlue 35.47 / 42.37 / 49.48; MINIMA_LG 37.95 / 44.08 / 52.50; LoFTR 38.42 / 43.89 / 50.13; XoFTR 39.67 / 45.60 / 52.32; ELoFTR 34.57 / 41.66 / 49.08; MINIMA_LoFTR 39.67 / 45.33 / 52.77; DKM 39.43 / 45.00 / 51.78; RoMa 39.62 / 45.13 / 53.75; MINIMA_RoMa 39.17 / 45.92 / 57.55. The paper says for medical scenes "almost all the methods have close accuracy". Runtime (RGB-IR, ms): MINIMA_LG 58.6, MINIMA_LoFTR 71.6, MINIMA_RoMa 633.3. - [MINIMA arXiv 2412.19412](https://arxiv.org/abs/2412.19412)

Histology-specific learned alignment other than keypoint matchers:
- DFBR (TIA Centre): multi-scale features from ImageNet-pretrained VGG-16, tissue-mask pre-alignment, block-wise refinement; COMET AMrTRE 0.1797 initial -> 0.0109 pre-alignment -> 0.0073 tissue transform -> 0.0063 block-wise -> 0.0031 non-rigid; 14 s mean per pair; ANHIR all-pairs average-median rTRE 0.0029 (same as MEVIS 0.0029) when DFBR replaces the first two MEVIS steps. - [DFBR arXiv 2202.09971](https://arxiv.org/abs/2202.09971)
- SAR2Net (arXiv listing says CVPR 2026): reformulates H&E-IHC cross-stain alignment as region-level feature retrieval with landmark-anchored descriptors for biopsies where global pre-alignment fails; no numbers on the abstract page. - [SAR2Net arXiv 2610.26217](https://arxiv.org/abs/2610.26217)

### Inferences
- The strongest evidence for a GPU path is a dense RoMa-family matcher (RoMa, MatchAnything-RoMa, RoMa v2, PathoAlign); the strongest evidence for a CPU-friendly path is XFeat (ZeroReg3D and CORE both chose it for speed and it matched or beat SuperGlue / LoFTR on serial sections).
- DeeperHistReg beats every single-shot matcher in ZeroReg3D's tables mainly because it wraps a matcher in a multi-scale, multi-rotation search and then does nonrigid refinement; the search wrapper matters at least as much as the matcher.
- PathoAlign's VALIS number on ANHIR (mean TRE 1308.785 px) is far out of line with VALIS's own leaderboard result and probably reflects failed pairs or a non-default setup; treat PathoAlign's baseline comparison with caution.
- MatchAnything states a 55.3 % relative improvement for ELoFTR, but the average-average rTRE values in its table (0.0094 -> 0.0059) correspond to about 37 %; the 33.2 % for RoMa (0.0063 -> 0.0042) is consistent. The metric behind 55.3 % could not be verified.

### Gaps
- No histology evaluation found for ALIKED, ASpanFormer, DKM, MASt3R, XoFTR or MINIMA.
- No paper benchmarks LightGlue variants, RoMa and LoFTR side by side on ANHIR / ACROBAT / HyReCo with identical protocol; MatchAnything's LightGlue numbers are for retina only.
- No learned-matcher result on a true H&E-vs-DAPI or H&E-vs-autofluorescence landmark benchmark was found; the closest are CORE's REACTIVAS mIF numbers (XFeat coarse 2.0495 um) and the SHG / H&E success rates.
- The task brief mentions LoFTR inside DeeperHistReg / RegWSI; the RegWSI paper and the repository's initial-alignment module do not contain LoFTR.
- A search summary claimed that a histology-to-MRI paper (arXiv 2611.36553) reports MatchAnything and MINIMA "did not converge"; the abstract page does not mention this, so it is unverified.

## Key question 3 - Licences and packaging

### Takeaway
A permissive, commercial-friendly stack exists: LightGlue weights (Apache-2.0) with DISK (Apache-2.0), ALIKED
(BSD-3) or SIFT; XFeat (Apache-2.0); DeDoDe (MIT); LoFTR (Apache-2.0); RoMa (MIT, DINOv2 Apache-2.0); MINIMA and
XoFTR (Apache-2.0). Avoid by default: SuperPoint / SuperGlue Magic Leap weights (non-commercial research only),
MASt3R (CC BY-NC-SA 4.0), DeeperHistReg code (CC-BY-SA-4.0), STalign (GPL-3.0), and note that Efficient LoFTR
and MatchAnything now carry a custom "Project Registration License" and RoMa v2 depends on DINOv3's custom
licence.

### Cited Findings

Matchers and features (GitHub API licence field / LICENSE text, read 2026-12-18):
- LightGlue: "The pre-trained weights of LightGlue and the code provided in this repository are released under the Apache-2.0 license. DISK follows this license as well but SuperPoint follows a different, restrictive license (this includes its pre-trained weights and its inference file). ALIKED was published under a BSD-3-Clause license." - [LightGlue README](https://github.com/cvg/LightGlue#license)
- SuperGlue and SuperPoint (Magic Leap): "ACADEMIC OR NON-PROFIT ORGANIZATION NONCOMMERCIAL RESEARCH USE ONLY", licence is personal, non-transferable, without the right to sublicense. - [SuperGlue LICENSE](https://github.com/magicleap/SuperGluePretrainedNetwork/blob/master/LICENSE); [SuperPoint LICENSE](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE)
- rpautrat/SuperPoint re-implementation repository is MIT. - [rpautrat/SuperPoint](https://github.com/rpautrat/SuperPoint)
- DISK: Apache-2.0. - [cvlab-epfl/disk](https://github.com/cvlab-epfl/disk)
- ALIKED: BSD-3-Clause. - [Shiaoming/ALIKED](https://github.com/Shiaoming/ALIKED)
- DeDoDe: "All code/models except DINOv2 (descriptor-G), are MIT license. DINOv2 is Apache-2 license". - [DeDoDe README](https://github.com/Parskatt/DeDoDe)
- XFeat: Apache-2.0; XFeat + LighterGlue (a smaller LightGlue, about 3x faster) is provided; README notes an ONNX / TensorRT export script would be "nice to have" (not provided officially). - [XFeat README](https://github.com/verlab/accelerated_features)
- OmniGlue repository: Apache-2.0. - [google-research/omniglue](https://github.com/google-research/omniglue)
- LoFTR: Apache-2.0. - [zju3dv/LoFTR](https://github.com/zju3dv/LoFTR)
- Efficient LoFTR and MatchAnything: both repositories now ship a "Project Registration License (PRL) v1.0", copyright 2026 ZJU3DV. Academic research, education, evaluation or personal use is free without registration; use "by a company, organization, or other entity as part of any internal or external product, service, system, application, development project, or other organizational project" is free "provided that the Project Use is registered before such use begins", regardless of whether it is commercial. - [EfficientLoFTR LICENSE](https://github.com/zju3dv/EfficientLoFTR/blob/main/LICENSE); [MatchAnything LICENSE](https://github.com/zju3dv/MatchAnything/blob/main/LICENSE)
- DKM: MIT applies to models trained on MegaDepth only; "Models trained on our synthetic dataset uses datasets which are licensed under non-commercial licenses. Hence we cannot provide them under the MIT license." - [DKM LICENSE](https://github.com/Parskatt/DKM/blob/main/LICENSE)
- RoMa: "All our code except DINOv2 is MIT license. DINOv2 has an Apache 2 license"; pip package "romatch"; Tiny RoMa is built on XFeat. - [RoMa README](https://github.com/Parskatt/RoMa)
- RoMa v2: "All our code except DINOv3 is MIT license. DINOv3 has a custom license"; pip package "romav2". - [RoMaV2 README](https://github.com/Parskatt/RoMaV2)
- DINOv3 License (last updated 19 Aug 2025): grants a "non-exclusive, worldwide, non-transferable and royalty-free limited license" to use, reproduce, distribute and modify, with trade-control and military / weapons end-use restrictions; the Hugging Face checkpoints are tagged "license: other" and manually gated. - [DINOv3 LICENSE](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md); [DINOv3 on Hugging Face](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m)
- MASt3R: CC BY-NC-SA 4.0. - [MASt3R LICENSE](https://github.com/naver/mast3r/blob/main/LICENSE)
- MINIMA: Apache-2.0 repository. - [LSXI7/MINIMA](https://github.com/LSXI7/MINIMA)
- XoFTR: Apache-2.0. - [OnderT/XoFTR](https://github.com/OnderT/XoFTR)
- SE2-LoFTR: Apache-2.0; rotation-steerers: MIT. - [se2-loftr](https://github.com/georg-bn/se2-loftr); [rotation-steerers](https://github.com/georg-bn/rotation-steerers)
- CoMIR: MIT. - [CoMIR LICENSE](https://github.com/MIDA-group/CoMIR/blob/master/LICENSE)

Histology registration tools:
- VALIS: MIT (repository last pushed 2025-06-25). - [MathOnco/valis](https://github.com/MathOnco/valis)
- DeeperHistReg: "The framework is licensed under CC-BY-SA", and when SuperPoint / SuperGlue are used their "NONCOMMERCIAL, RESEARCH USE ONLY" licences apply; pip-installable; default configs target "cuda:0". - [DeeperHistReg README](https://github.com/MWod/DeeperHistReg)
- STalign: GPL-3.0. - [JEFworks-Lab/STalign](https://github.com/JEFworks-Lab/STalign)
- histoalign: MIT, no GPU required. - [histoalign](https://github.com/murti-abhishek/histoalign)
- TissueTie: BSD 3-Clause; optional itk-elastix extra. - [TissueTie](https://github.com/pankajrajdeo/TissueTie)
- Cellpose and StarDist code: BSD-3-Clause. - [cellpose](https://github.com/MouseLand/cellpose); [stardist](https://github.com/stardist/stardist)

Foundation models (Hugging Face licence tags):
- DINOv2: Apache-2.0, not gated. - [facebook/dinov2-base](https://huggingface.co/facebook/dinov2-base)
- UNI, UNI2-h, CONCH: CC-BY-NC-ND-4.0, gated. - [UNI](https://huggingface.co/MahmoodLab/UNI); [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h); [CONCH](https://huggingface.co/MahmoodLab/CONCH)
- Virchow: Apache-2.0 (gated); Virchow2: CC-BY-NC-ND-4.0. - [Virchow](https://huggingface.co/paige-ai/Virchow); [Virchow2](https://huggingface.co/paige-ai/Virchow2)
- H-optimus-0: Apache-2.0 (gated); H-optimus-1: CC-BY-NC-ND-4.0 (manually gated). - [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0); [H-optimus-1](https://huggingface.co/bioptimus/H-optimus-1)
- Prov-GigaPath: Apache-2.0 (gated). Hibou-L: Apache-2.0 (gated). - [Prov-GigaPath](https://huggingface.co/prov-gigapath/prov-gigapath); [Hibou-L](https://huggingface.co/histai/hibou-L)

Packaging:
- kornia (Apache-2.0) exposes ALIKED, DISK, XFeat, DeDoDe, SIFT / HardNet presets, LoFTR, LightGlue, LightGlueMatcher and OnnxLightGlue, plus classical matchers (NN, mutual, ratio, FGINN, AdaLAM). - [kornia.feature docs](https://kornia.readthedocs.io/en/latest/feature.html); [kornia repository](https://github.com/kornia/kornia)
- VALIS wraps kornia's DISK and DeDoDe implementations. - [VALIS changelog](https://valis.readthedocs.io/en/latest/changelog.html)
- vismatch (the former alexstoken/image-matching-models repository now redirects to gmberton/vismatch): "pip install vismatch", BSD-3-Clause wrapper, "unified API for ... 50+ ... image matching models", weights auto-downloaded; includes roma, tiny-roma, master, minima-roma / minima-loftr / minima-superpoint-lightglue, loftr, eloftr, se2loftr, xoftr, aspanformer, xfeat, xfeat-star, steerers and xfeat-steerers variants, [sift, superpoint, disk, aliked, dedode, xfeat]-lightglue, omniglue, superglue, sift-nn, orb-nn, matchanything; docs warn "Check the LICENSE of each model/original code base before use in your application. Some are heavily restricted." - [vismatch](https://github.com/gmberton/vismatch)
- LightGlue-ONNX (Apache-2.0): exports LightGlue to ONNX with TensorRT and OpenVINO support. - [LightGlue-ONNX](https://github.com/fabio-sim/LightGlue-ONNX)
- image-matching-webui: Apache-2.0 GUI for comparing matchers. - [image-matching-webui](https://github.com/Vincentqyw/image-matching-webui)

Computational cost (vismatch benchmark, 512 x 512 images, NVIDIA RTX A4000 GPU; CPU model not stated; seconds per image pair, GPU / CPU):
- xFeat 0.027 / 0.048; xFeat-Steerers 0.037 / 0.124; SIFT-NN 0.124 / 0.117; ORB-NN 0.088 / 0.092.
- LightGlue with SIFT / SuperPoint / DISK / ALIKED: GPU 0.417 / 0.093 / 0.184 / 0.128; CPU 2.828 / 8.852 / 8.100 / 8.128.
- SuperGlue 0.0894 / 2.178; LoFTR 0.722 / 2.36; Efficient LoFTR 0.1026 / 2.117; SE2-LoFTR 0.133 / 2.378; ASpanFormer 0.384 / 11.73; XoFTR CPU 8.954.
- RoMa 0.453 GPU, 18.950 CPU; Tiny-RoMa 0.0456 GPU; MASt3R 0.699 / 22.27; Steerers 0.150 / 26.425; DeDoDe 0.311 (+MNN) / 0.218 (+LG) GPU, CPU not supported; OmniGlue CPU 6.351, GPU not supported in the wrapper.
- MINIMA CPU: superpoint-lightglue 11.32, LoFTR 7.355, RoMa large 96.6, RoMa tiny 0.561.
- All from [vismatch model details](https://github.com/gmberton/vismatch/blob/main/docs/source/model_details.md)
- XFeat README: "Real-time sparse inference on CPU for VGA images (tested on laptop with an i5 CPU and vanilla pytorch)"; "XFeat has minimal dependencies, only relying on torch". - [XFeat README](https://github.com/verlab/accelerated_features)

### Inferences
- For a permissively licensed pip library, the lowest-friction optional dependency is kornia (already what VALIS uses) for DISK / ALIKED / XFeat / DeDoDe + LightGlue and LoFTR; XFeat can also be vendored directly since it only needs torch.
- CPU-only laptops: XFeat (about 0.05 s per 512 px pair) and SIFT / ORB are the only options in the sub-second range; LightGlue with learned features costs about 8 s per pair on CPU and RoMa about 19 s, which is still usable for a one-off coarse alignment but becomes minutes when multiplied by a rotation / flip sweep (8 orientations x 19 s is about 2.5 min for RoMa).
- OmniGlue's repository is Apache-2.0 but the method depends on SuperPoint keypoints, so the Magic Leap weight restriction likely carries over; I did not verify which SuperPoint weights it ships.
- The MIT licence of rpautrat/SuperPoint covers that repository's code; whether its retrained weights are free of the Magic Leap restriction was not verified.
- SuperPoint + SuperGlue is the best-validated histology matcher but the worst licence fit; DISK or ALIKED + LightGlue is the closest permissive substitute, with VALIS 1.2.0 as supporting evidence.

### Gaps
- Per-model licences inside vismatch are delegated to upstream repositories; no consolidated commercial-use table exists.
- The MINIMA weights are fine-tunes of LightGlue / LoFTR / RoMa; the repository is Apache-2.0 but I did not check for separate weight terms or for the SuperPoint dependency of minima-superpoint-lightglue.
- No official ONNX export was found for XFeat, RoMa or DeDoDe; only LightGlue has a maintained ONNX path (LightGlue-ONNX, kornia OnnxLightGlue).
- CPU timings on Apple Silicon (MPS) are explicitly "not tested" by vismatch.

## Key question 4 - Rotation and flip invariance

### Takeaway
Every histology pipeline that uses a learned matcher handles rotation by brute force: rotate the moving image
over a set of angles (and resolutions), run the matcher each time and keep the orientation with the most matches
or best mask overlap. Published ablations support angle steps of 30 to 90 deg; rotation-equivariant networks
(SE2-LoFTR, steerers) exist and are cheap but have no histology validation. Flips are almost never discussed in
papers; only histoalign documents trying a mirrored image.

### Cited Findings
- RegWSI: "no assumption about the initial orientation of the registered images can be made"; SuperPoint and SuperGlue "are not rotation and scale invariant", hence the exhaustive search over resolutions and rotations. - [RegWSI arXiv 2404.13108](https://arxiv.org/abs/2404.13108); [Wodzinski and Muller arXiv 2409.15931](https://arxiv.org/abs/2409.15931)
- RegWSI angle-step ablation (ANHIR average-median rTRE / ACROBAT average-median um / HyReCo average-median um): 30 deg 0.0057 / 396.38 / 234.64; 60 deg 0.0079 / 409.86 / 223.58; 90 deg 0.0079 / 401.58 / 223.58; 120 deg > 0.1 / 490.42 / 52.45; 150 deg 0.0084 / 401.587 / 138.85; 180 deg 0.0110 / 417.30 / 223.58. The 60 and 120 deg settings produced outliers. - [RegWSI arXiv 2404.13108](https://arxiv.org/abs/2404.13108)
- DeeperHistReg shipped defaults: angle_step 60 (initial-only config), 90 (initial + nonrigid config), 180 (fast config), combined with 8 (or 5) registration sizes between 150 and 500 px. - [DeeperHistReg configs](https://github.com/MWod/DeeperHistReg/tree/main/deeperhistreg_params)
- VALIS 1.2.0: DISK and DeDoDe "are not rotation invariant"; recommended workaround is to estimate the rotation angle from matches of a rotation-invariant detector such as BRISK and then match with the preferred learned detector. - [VALIS changelog](https://valis.readthedocs.io/en/latest/changelog.html)
- ZeroReg3D applies "rotation preprocessing to the moving image to maximize the number of valid keypoint matching pairs"; keypoint pairs rose from 12,965 to 16,882 (mouse) and from 289,529 to 323,029 (human); the added cost is named as a limitation. Angles are not specified. - [ZeroReg3D arXiv 2506.21923](https://arxiv.org/abs/2506.21923)
- CORE TriMorph: centre-of-mass alignment + scale estimation + 10 deg rotation search scored by tissue-mask Dice, identity returned if Dice < 0.7. - [CORE arXiv 2511.03826](https://arxiv.org/abs/2511.03826)
- Nuclei point-set registration (Jeyasangar et al.): "Automatic Rotation Alignment" = centre-of-mass + phase-correlation translation, then a 0-360 deg rotation sweep scored by MSE, then ICP. - [Jeyasangar et al. arXiv 2404.17041](https://arxiv.org/abs/2404.17041)
- Review of WSI registration: Budelmann et al. use "automatic rotation alignment through the centre of mass"; Awan et al. use "the centre of mass and a series of rotation angles"; Wodzinski et al. (2021) use "an exhaustive rotation angle search". - [WSI registration review arXiv 2502.19123](https://arxiv.org/abs/2502.19123)
- histoalign: SIFT + RANSAC global matching where "both the H&E as-is and a mirrored version are tried, and any rotation angle can be fitted". - [histoalign README](https://github.com/murti-abhishek/histoalign)
- LoFTR under rotation (PLAUSIBLE, natural images): HPatches corner-error AUC @3 / @5 / @10 px: upright LoFTR 65.3 / 74.8 / 84.4; rotated by 20 deg 52.5 / 65.3 / 78.0; rotated by 45 deg 15.1 / 22.9 / 32.0. SE2-LoFTR-8* at 45 deg: 38.8 / 55.2 / 73.3; upright 65.8 / 76.0 / 85.5. MegaDepth pose AUC @5 / @10 / @20 deg: LoFTR 52.8 / 69.2 / 81.3, SE2-LoFTR-4 52.6 / 69.2 / 81.4. Backbone parameters 5.9M (LoFTR) vs 1.1M (SE2-LoFTR-4*) / 540k (SE2-LoFTR-8*). - [SE2-LoFTR, CVPRW 2022](https://image-matching-workshop.github.io/pdf/2022/12.pdf)
- SE2-LoFTR authors: "the whole pipeline is not equivariant" (only the backbone is), and naive quarter-rotation training augmentation failed for them. - [SE2-LoFTR, CVPRW 2022](https://image-matching-workshop.github.io/pdf/2022/12.pdf)
- Steerers (CVPR 2024): learned descriptors are usually not rotation robust; training augmentation hurts upright performance; test-time augmentation works but "incurs a significant increase in runtime"; a steerer is "a linear transform in description space that encodes rotations of the input image". - [Steerers arXiv 2312.02152](https://arxiv.org/abs/2312.02152)
- Cost of rotation-robust variants in vismatch (512 px, GPU / CPU s): xFeat-Steerers 0.037 / 0.124 vs xFeat 0.027 / 0.048; SE2-LoFTR 0.133 / 2.378 vs LoFTR 0.722 / 2.36. - [vismatch model details](https://github.com/gmberton/vismatch/blob/main/docs/source/model_details.md)
- CoMIR enforces C4 (multiples of 90 deg) equivariance through its contrastive loss and reports that this yields equivariance "for all angles, not only" multiples of 90 deg. - [CoMIR arXiv 2006.06325](https://arxiv.org/abs/2006.06325)
- Pathology foundation model embeddings are not rotation invariant in general: across 12 models, mutual k-NN (k = 10) between unrotated and rotated patches ranged from 0.85 (PathDino, best) to 0.53 (Virchow, worst); models trained with rotation augmentation were significantly more invariant (p < 0.0001); alignment was weakest at 45, 135, 225 and 315 deg. - [Elphick et al. arXiv 2412.11938](https://arxiv.org/abs/2412.11938)

### Inferences
- A test-time sweep of 4 rotations x 2 flips (8 orientations) is consistent with the RegWSI ablation (90 deg step is within noise of 60 deg; 30 deg is best) provided the matcher tolerates about +/- 45 deg; LoFTR-type matchers do not (AUC@3px drops from 65 to 15 at 45 deg), so for LoFTR / LightGlue-type matchers a 30-45 deg step or a rotation-invariant pre-estimate (BRISK / SIFT, mask principal axes, or mask Dice sweep) is safer.
- A cheap two-step design matches VALIS's recommendation: (1) estimate rotation / flip coarsely with a rotation-invariant classical detector or a tissue-mask sweep (CORE's 10 deg Dice search), (2) run the learned matcher once on the pre-rotated image.
- xFeat-Steerers and SE2-LoFTR are available through vismatch at near-zero extra GPU cost and could replace the sweep, but this is untested on histology.
- Reflections cannot be absorbed by rotation sweeps or by rotation-equivariant networks; they need an explicit mirrored attempt.

### Gaps
- No histology benchmark of rotation-equivariant matchers (SE2-LoFTR, steerers, affine steerers) was found.
- No quantitative rotation-robustness measurement for RoMa / RoMa v2 / PathoAlign on histology; PathoAlign mentions "image-only orientation handling" without describing it.
- No paper quantifies how often WSI pairs are mirrored or evaluates flip handling.
- RegWSI's angle ablation is non-monotonic (120 deg best on HyReCo, worst on ANHIR), so the optimal step is dataset-dependent and weakly determined.

## Key question 5 - Foundation-model features (DINOv2 / DINOv3, UNI, CONCH, Virchow, H-optimus, Prov-GigaPath) for registration

### Takeaway
As of December 2026, foundation features enter histology registration almost exclusively through RoMa-family
matchers whose coarse stage uses frozen DINOv2 (RoMa, MatchAnything-RoMa, PathoAlign) or DINOv3 (RoMa v2). I found
no paper that uses dense patch features from pathology foundation models (UNI, CONCH, Virchow, H-optimus,
Prov-GigaPath) for WSI registration, and no evidence that such features work across brightfield vs fluorescence.

### Cited Findings
- PathoAlign: RoMa architecture with frozen DINOv2 ViT-L/14 coarse features, adapted to pathology with synthetic pairs; "It is not a pathology foundation model"; ANHIR mean TRE 39.581 px for pretrained RoMa vs 36.251 px with pathology adaptation vs 33.508 px for the full method. - [PathoAlign arXiv 2612.14605](https://arxiv.org/abs/2612.14605)
- RoMa uses DINOv2 (Apache-2.0); RoMa v2 uses DINOv3 (custom licence). - [RoMa README](https://github.com/Parskatt/RoMa); [RoMaV2 README](https://github.com/Parskatt/RoMaV2)
- RoMa v2 registers serial mIF sections (fused DAPI + PanCK pseudo-RGB) to median TRE 1.79 um. - [Ma et al. arXiv 2611.28905](https://arxiv.org/abs/2611.28905)
- DINO-Reg (MICCAI 2024) is training-free deformable registration with DINOv2 features, but for 3D radiology (CT / MR), not histology; its follow-up notes that DINOv2 features "excel at capturing global semantic relationships, while MIND features are better suited for fine-grained local alignment". - [DINO-Reg MICCAI 2024](https://papers.miccai.org/miccai-2024/231-Paper2230.html); [Dino-Reg distilled, PMC12496134](https://pmc.ncbi.nlm.nih.gov/articles/PMC12496134/)
- CORE does not use foundation features for matching; it uses Florence-2 + SAM with cascaded prompts only to produce tissue masks (failing for about 2-3 % of WSIs, with a U-Net fallback), and XFeat for matching. - [CORE arXiv 2511.03826](https://arxiv.org/abs/2511.03826)
- DFBR is the older "deep feature" precedent: ImageNet VGG-16 multi-scale features, COMET block-wise rigid AMrTRE 0.0063, robustness 0.9965, 14 s per pair. - [DFBR arXiv 2202.09971](https://arxiv.org/abs/2202.09971)
- Pathology foundation model embeddings vary strongly under rotation (mutual k-NN 0.53 for Virchow to 0.85 for PathDino). - [Elphick et al. arXiv 2412.11938](https://arxiv.org/abs/2412.11938)
- Licences: UNI, UNI2-h, CONCH, Virchow2 and H-optimus-1 are CC-BY-NC-ND-4.0; Virchow, H-optimus-0, Prov-GigaPath and Hibou-L are Apache-2.0 but gated; DINOv2 is Apache-2.0 and ungated. - [UNI](https://huggingface.co/MahmoodLab/UNI); [CONCH](https://huggingface.co/MahmoodLab/CONCH); [Virchow](https://huggingface.co/paige-ai/Virchow); [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0); [Prov-GigaPath](https://huggingface.co/prov-gigapath/prov-gigapath); [DINOv2](https://huggingface.co/facebook/dinov2-base)
- The 2025 methodological review of WSI registration describes no foundation-model-based registration method (in the portion that could be read). - [WSI registration review arXiv 2502.19123](https://arxiv.org/abs/2502.19123)

### Inferences
- Pathology foundation models are trained on H&E / IHC brightfield tiles at 20-40x with 14-16 px patch tokens; at coarse-alignment resolution (4-20 um/px) a token would cover hundreds of micrometres of tissue far outside the training magnification, and fluorescence is out of distribution. Combined with gating, NC-ND licences for the best-known models, and lack of rotation invariance, they are a poor fit for a default coarse-alignment stage. This is reasoning, not a measured result.
- General-purpose DINOv2 inside RoMa is the only foundation-feature route with histology evidence, and it requires a GPU for practical speed (RoMa about 19 s per 512 px pair on CPU).

### Gaps
- No paper titled or matching "Rotation-agnostic registration with foundation features" was found; "CORE" exists but is not foundation-feature based; "DINO-Reg" is radiology.
- No evaluation of UNI / CONCH / Virchow / H-optimus / Prov-GigaPath dense features for cross-stain correspondence or registration was found, and none for brightfield vs DAPI / autofluorescence.
- PathoAlign has no released code or weights as of 2026-12-18, and was not compared with RoMa v2, MatchAnything, MINIMA or LightGlue-based matchers.

## Key question 6 - Learned cross-modal representations, image-to-image translation, virtual staining, nuclei-based registration and learned deformable networks

### Takeaway
For modalities with weakly related contrast, GAN image translation does not make registration easier (0-28 %
success on brightfield / SHG) while a contrastive shared representation (CoMIR) does (81 %), and plain MI stays
competitive when the initial displacement is small (56.5 % overall, near-perfect for small displacements) - which
is the regime elastix operates in after a good coarse alignment. Nuclei-based point-set registration (segment
nuclei in both modalities, then ICP / CPD) is the best-supported cross-modality strategy for H&E vs DAPI / mIF
when cells are shared (same section or restained), with sub-micrometre to few-micrometre errors reported, but
it is slow at whole-slide scale and depends on the detector.

### Cited Findings

CoMIR and image translation:
- CoMIR (NeurIPS 2020): one network per modality trained with InfoNCE on aligned pairs, with a C4 equivariance term; trained on only 40 brightfield / SHG image pairs of 834 x 834 px (25 validation, 134 test); test transforms were rotations up to +/- 30 deg and translations up to +/- 100 px; failure = corner error > 100 px. GAN translations (pix2pix, CycleGAN, DRIT) "led to poor performance using both intensity-based as well as feature-based registration"; SIFT on CoMIRs significantly outperformed CurveAlign (p = 5e-11). Training 1345 s on GPU; inference 5 s per image on CPU; registration adds 2 s (SIFT) to 25 s (alpha-AMD multi-start) per image. Six human annotators showed displacement errors up to about 50 px in manual registration. - [CoMIR arXiv 2006.06325](https://arxiv.org/abs/2006.06325)
- Lu et al. 2022, histological dataset (brightfield vs SHG, rigid, success = relative error < 2 %), success rate alpha-AMD / SIFT: CycleGAN A 0 / 0, CycleGAN B 13.8 / 0, DRIT++ A 1.7 / 0, DRIT++ B 4.7 / 0, pix2pix A 28.4 / 0, pix2pix B 0.4 / 0, StarGANv2 A 2.6 / 0, StarGANv2 B 19.6 / 0, CoMIR 81.3 / 59.3, no translation 0 / 0. Direct multimodal references on the same data: MI 56.5, MIND (alpha-AMD) 29.1, MIND (MSD) 9.5, NGF 2.6, CurveAlign 3.7. - [Lu et al. 2022 PLOS ONE](https://doi.org/10.1371/journal.pone.0276196)
- Same study, cytological data (quantitative phase vs fluorescence, 600 x 600 px), alpha-AMD / SIFT: CoMIR 68.0+/-14.0 / 72.5+/-7.1; CycleGAN A 71.1+/-5.8 / 24.4+/-6.2; pix2pix A 57.9+/-7.4 / 8.6+/-1.2; no translation 21.9+/-10.5 / 20.8+/-2.0; MI 100.0+/-0.0. - [Lu et al. 2022 PLOS ONE](https://doi.org/10.1371/journal.pone.0276196)
- Conclusions: no I2I method "exhibits stable performance, nor consistently outperforms the others"; I2I works when modalities are clearly correlated; MI "decreases fast as the initial displacement increases" on structure-rich data because of its "small region of attraction"; lower FID correlates with higher registration success; VoxelMorph was excluded for consistently poor performance. - [Lu et al. 2022 PLOS ONE](https://doi.org/10.1371/journal.pone.0276196)

Virtual staining in registration workflows:
- H&E-referenced mIF study: aligned H&E / mIF pairs (obtained by cell point-set registration) are used to train a virtual H&E generator; cell composition differs from real H&E by 3.1 % (inflammatory) and under 1 % (neoplastic). Registration precedes translation here, not the reverse. - [Jiang et al. preprint, PMC11760245](https://pmc.ncbi.nlm.nih.gov/articles/PMC11760245/)
- Autofluorescence virtual staining (lung cancer, virtual H&E and mIF incl. DAPI): regions with an alignment score greater than 6 um at 10x were treated as misaligned and excluded from model development. - [Autofluorescence virtual staining, PMC11707747](https://pmc.ncbi.nlm.nih.gov/articles/PMC11707747/)

Nuclei-based registration:
- Jeyasangar et al. (HyReCo subset B, 54 restained H&E / PHH3 pairs, 100 tile pairs of 1024 x 1024): Hover-Net (TIAToolbox) nuclei -> rotation sweep + ICP -> GMM / CPD-style nonrigid -> TPS -> SimpleITK B-spline. Average / median rTRE: point set + B-spline 1.283e-2 / 5.91e-3; point set only 1.627e-2 / 10.4e-3; DFBR 2.20e-2 / 17.6e-3. Runtime: nuclei detection about 8 s + point-set registration about 6 s + B-spline about 16 s (DFBR about 36 s) on RTX 2080Ti. Accuracy plateaus beyond about 100 detected nuclei per tile; Hover-Net trained on H&E misses some nuclei in PHH3. - [Jeyasangar et al. arXiv 2404.17041](https://arxiv.org/abs/2404.17041)
- CORE fine stage: classical nuclei detection (adaptive threshold, H-maxima / minima, marker-controlled watershed), rigid point-set refinement with spatial + shape-attribute distance (shape weight 0.3, Powell, sampling from 500 up to about 200,000 nuclei, accuracy stabilising near 150,000), then CPD initialised with about 5,000 mutual nearest neighbours. Gains over coarse: HyReCo restained AMTRE 6.81 -> 2.26 um (rigid) and 0.41 um nonrigid; REACTIVAS mIF 2.0495 -> 0.8460 um; ANHIR AMrTRE 0.00278 -> 0.0021. Cost: 1,500-2,340 s per pair for the fine stage (2,850 s nonrigid) vs 12-18 s coarse; CPD "unattainable in under an hour per pair when MNN exceeds 5,000". Fine stage was not run on ACROBAT (10x) or ANHIR slides below 20x. - [CORE arXiv 2511.03826](https://arxiv.org/abs/2511.03826)
- H&E vs mIF on TMA cores (restained and serial): StarDist (mIF) / watershed (H&E) detections, CPD for global alignment with scale fixed to 1 by working in um, graph matching (RRWM + Hungarian / Sinkhorn, edges < 15 um, node affinity from perimeter and solidity) and LPM outlier removal, affine fit. Error vs manual landmarks (units not explicit, coordinates in um): restained dD 32.47+/-27.25 with StarDist in both modalities vs 15.87+/-14.65 with the hybrid segmentation; rotation error 1.26+/-0.98 deg; serial section dD 34.47+/-25.71, rotation 2.15+/-0.97 deg. Rigid only; whole slides need a "super-cell" extension evaluated only preliminarily. - [Jiang et al. preprint, PMC11760245](https://pmc.ncbi.nlm.nih.gov/articles/PMC11760245/)
- Review: Liu et al. use a CNN to detect nuclei as keypoints with texture / corner fallback; Jeyasangar et al. use Hover-Net locations. - [WSI registration review arXiv 2502.19123](https://arxiv.org/abs/2502.19123)

Learned deformable registration vs classical optimisation:
- ANHIR: "most methods employed classic approaches"; the single CNN-based method (Zhao et al., VTN) was the fastest but "did not rank among the top performers regarding registration error, placing 6th out of the 10 participating teams". - [WSI registration review arXiv 2502.19123](https://arxiv.org/abs/2502.19123); [DFBR arXiv 2202.09971](https://arxiv.org/abs/2202.09971)
- DeepHistReg (unsupervised learned warping) on ANHIR: average-average rTRE 0.0061 vs MEVIS (classical, 1st) 0.0044 and AGH (classical, 2nd) 0.0053. - [MatchAnything arXiv 2501.07556](https://arxiv.org/abs/2501.07556)
- RegWSI and DeeperHistReg use instance optimisation (no trained deformable network) for the nonrigid step; DeeperHistReg defaults: local NCC (window 7), diffusion regularisation, 8 levels, registration size 4096. - [DeeperHistReg default_initial_nonrigid.json](https://github.com/MWod/DeeperHistReg/blob/main/deeperhistreg_params/default_initial_nonrigid.json)
- SHG / H&E: instance-optimisation deformable step with local MI gave no statistically significant improvement over the feature-based affine for most pairs, and MI "does not handle the missing data caused by differing stain content". - [Wodzinski and Muller arXiv 2409.15931](https://arxiv.org/abs/2409.15931)

### Inferences
- With a good coarse alignment, mutual-information elastix registration remains a sound cross-modality fine stage: Lu et al. show MI is excellent at small displacements and collapses only at large ones, which is exactly the gap a learned / feature-based initialisation fills.
- Unpaired GAN translation (CycleGAN-style H&E <-> DAPI) is not supported by the evidence as a registration aid; a much simpler "physics-based translation" (hematoxylin deconvolution -> inverted / log DAPI-like nuclear channel) is what every working Xenium / mIF pipeline uses (see key question 7).
- CoMIR needs aligned training pairs of the specific modality pair (40 pairs sufficed), so it suits a fixed instrument pairing, not a general-purpose library default.
- Nuclei point-set registration is best treated as an optional refinement or QC signal at 20-40x on same-section data; at whole-slide scale its cost (tens of minutes) is 100x that of feature matching.

### Gaps
- No study was found that measures whether virtual staining (H&E -> DAPI / IF or reverse) improves registration accuracy for H&E vs fluorescence; the mSIGHT work was surfaced only via a search summary and not verified.
- No published head-to-head of CPD vs ICP vs graph matching for nuclei centroids on H&E vs DAPI.
- Rankings of learned vs classical deformable methods on ACROBAT are left to the other researchers; the review's per-team labels were not verified here.
- CoMIR has not been evaluated on H&E vs DAPI / autofluorescence or on whole slides.

## Key question 7 - Xenium DAPI (spatial transcriptomics nuclear stain) to H&E

### Takeaway
All credible Xenium DAPI -> post-Xenium H&E methods reduce both images to a nuclear signal (hematoxylin
deconvolution or dark-nuclei threshold vs DAPI) and then use SIFT + RANSAC, mask-overlap search or matched nuclei
as anchors; reported residuals are sub-micrometre to about 1 um when measured by matched nuclei (GitHub README
level evidence) and a handful of pixels in the one preprint benchmark. General-purpose WSI tools are reported to
struggle: VALIS failed or distorted on some Xenium / CosMx datasets in the PHARAOH preprint.

### Cited Findings
- 10x Xenium Explorer (v1.2+): manual keypoint alignment; "at least 6-8 keypoints", and "25-30 keypoints may be required for a satisfactory alignment"; alignment is checked visually against DAPI-derived nucleus outlines. - [Xenium Explorer image alignment](https://www.10xgenomics.com/support/software/xenium-explorer/tutorials/xe-image-alignment)
- 10x Fiji guide: SIFT-based linear registration of H&E to the inverted DAPI image, optional hematoxylin colour deconvolution, optional bUnwarpJ elastic step; "does not correct for any differences in optics in the two microscope systems". - [10x Fiji guide](https://www.10xgenomics.com/analysis-guides/he-to-xenium-dapi-image-registration-with-fiji)
- Xenium-Align (Cells 2025): Cellpose for H&E nuclei (StarDist fallback when the Cellpose segment ratio is below 50 %), H&E rotation chosen by minimising MSE against DAPI, patch PSNR matching at five shifted positions, Delaunay graph-matching and convex-hull overlap (threshold 0.9 average or 0.92 minimum) for outlier removal; output is a keypoint CSV for Xenium Explorer. 12 fresh-frozen kidney + 3 FFPE samples: all keypoints correct in 10 of 12 FF samples at threshold 0.9 (one false pair each in two samples), 100 % correct on the 3 FFPE samples. No um / px error is reported. Runtime is very long: about 1.4 h (skin), 2.9 h (kidney), 28.4 h (kidney cancer); one FF sample over 30 h; with the 0.92 threshold "more than 45 h" in most cases (144-core CPU, TITAN RTX). Manual alignment used 112-234 keypoints and "several hours". - [Xenium-Align, Cells 14(13):1000](https://www.mdpi.com/2073-4409/14/13/1000)
- Xenium-Align robustness: with 36 keypoints a single false pair did not prevent good alignment; randomly corrupting 30 % of keypoints "can obviously influence" alignment in most cases, 20 % degraded four samples, 10 % degraded one sample. - [Xenium-Align, Cells 14(13):1000](https://www.mdpi.com/2073-4409/14/13/1000)
- histoalign (MIT, CPU only, README-level evidence): hematoxylin deconvolution vs log-scaled DAPI; global SIFT + RANSAC at about 4 um/px incl. mirrored attempt; per-region affine refinement with Mattes MI at about 1.7 um/px in SimpleITK, accepted only if both MI and correlation improve; final affine refit through accepted regions with outlier blocks dropped. On 33 public Xenium sections (15 tissues): median of section medians 0.26 um vs 0.63 um for the shipped 10x alignment; median of section P90s 0.49 um vs 1.10 um; lower than 10x on 33 of 33 sections. On 14 sections shared with PHARAOH: 0.25 um (histoalign) vs 0.36 um (PHARAOH) vs 0.55 um (10x). Caveat stated by the author: the yardstick is histoalign's own nucleus check, margin about 0.1 um. - [histoalign README](https://github.com/murti-abhishek/histoalign)
- PHARAOH (Research Square preprint, June 2026, not peer reviewed): user-guided global initialisation at an intermediate pyramid level (longest side 1,000-2,000 px), then automated tile refinement: Otsu nuclei in DAPI, dark-nuclei threshold in H&E, coarse-to-fine isotropic scale + translation search maximising mask Dice, nuclei paired by Dice as anchors, final affine / homography / TPS. Covers Xenium, CosMx, Orion, CODEX, CyCIF; "avoids foundation models" and needs no GPU. Versus VALIS on Xenium: transcript-to-nucleus distance median reduced by about 4.2-4.6 px; on Orion with synthetic distortion, median restoration error 3.29 px vs 115.64 px for VALIS; VALIS "failed or produced severely distorted results on some datasets, and ran out of memory on the CosMx data"; VALIS took about 5-10 min per Xenium dataset on a MacBook Pro. Limitation: relies on user-guided initialisation and degrades where nuclei are sparse or poorly stained. - [PHARAOH preprint, PMC13308372](https://pmc.ncbi.nlm.nih.gov/articles/PMC13308372/)
- STalign (according to PubMed, Clifton et al. 2023, Nat Commun, DOI 10.1038/s41467-023-43915-7): LDDMM alignment of rasterised cell-density images to histology; reported to improve over landmark-based affine alignment; GPL-3.0. - [STalign paper](https://doi.org/10.1038/s41467-023-43915-7); [STalign repository](https://github.com/JEFworks-Lab/STalign)
- GALA (Briefings in Bioinformatics 2026): landmark-free genetic-algorithm affine + LDDMM; Xenium-to-H&E landmark MAE: human lung cancer STalign 20.341 vs GALA 10.210; human breast cancer STalign 15.363 vs GALA 13.433 (STalign was given four landmarks for pre-alignment, six landmarks used for evaluation); runtime breast Xenium-H&E 74.16 s (GALA) vs 512.06 s (STalign). Units of MAE were not visible in the extract. - [GALA, Brief Bioinform 27(2):bbag181](https://academic.oup.com/bib/article/27/2/bbag181/8659158)
- TissueTie (BSD-3, paper "in preparation"): generates candidate placements (supplied files, matched image features, footprint vs tissue outline, optional itk-elastix nonrigid) and grades them with held-out nuclei windows; reports no accuracy numbers yet; states it was benchmarked against nine tools on twelve unseen Xenium sections. - [TissueTie](https://github.com/pankajrajdeo/TissueTie)

### Inferences
- A practical automatic recipe consistent with all of the above: hematoxylin channel (colour deconvolution) vs log / CLAHE DAPI, both downsampled to about 4 um/px, SIFT or learned matcher + MAGSAC with as-is and mirrored attempts, then tile-wise MI or nuclei-anchor refinement at 1-2 um/px, then QC by nucleus-centroid nearest-neighbour offsets.
- Because post-Xenium H&E is the same section, residual error after affine should be near nuclear-localisation precision (sub-micrometre in histoalign's measurements); errors of tens of micrometres (STalign / GALA MAE values if in um) indicate that density-raster LDDMM methods are coarser than image-based nuclear matching.
- LoFTR / learned matchers have no published Xenium DAPI vs H&E evaluation; SIFT on a nuclear channel is the only keypoint method with (README-level) quantitative support.

### Gaps
- No peer-reviewed benchmark with manual landmark TRE in um for Xenium DAPI -> H&E was found; the best numbers are a GitHub README (histoalign) and a non-peer-reviewed preprint (PHARAOH, pixel units).
- STalign's own Xenium-to-H&E error values were not retrieved (the STalign 2.0.0 pull request mentions them but the excerpt was truncated).
- No published comparison of SIFT vs LoFTR / LightGlue / RoMa on Xenium DAPI vs H&E.
- PHARAOH's software licence was not visible in the article text.

## Key question 8 - Practical recipe evidence: resolution, inlier thresholds, fallbacks

### Takeaway
Published pipelines run coarse matching on very small images: 150-500 px (RegWSI / DeeperHistReg), 512 px
(VALIS 1.2.0 DISK), 850-1024 px (VALIS classical), 840 px (MatchAnything), about 4 um/px (histoalign), with
multi-resolution searching giving a 2x error reduction. I found no validated numeric inlier-count or
inlier-ratio threshold for histology; pipelines instead pick the candidate with the most matches and gate
acceptance on mask overlap, similarity improvement, or scale plausibility, falling back to an alternative
initialiser or to identity.

### Cited Findings

Resolution:
- RegWSI / DeeperHistReg: registration sizes 150 to 500 px in steps of 50 (8 scales); using 8 scales instead of 1 halves ANHIR average-median rTRE (0.0128 -> 0.0057). - [RegWSI arXiv 2404.13108](https://arxiv.org/abs/2404.13108); [DeeperHistReg default_initial.json](https://github.com/MWod/DeeperHistReg/blob/main/deeperhistreg_params/default_initial.json)
- SHG / H&E: 100, 200, 300, 400, 500 px. - [Wodzinski and Muller arXiv 2409.15931](https://arxiv.org/abs/2409.15931)
- VALIS: 850 px default in the paper, 1024 px in v1.1.0, DISK + LightGlue at <= 512 px in v1.2.0; non-rigid at 2048 px; TMA cores / ROIs about 500 px; larger images give small gains. - [VALIS paper](https://doi.org/10.1038/s41467-023-40218-9); [VALIS changelog](https://valis.readthedocs.io/en/latest/changelog.html)
- MatchAnything: longest edge 840 px. - [MatchAnything arXiv 2501.07556](https://arxiv.org/abs/2501.07556)
- PathoAlign: fuses 280, 560, 784 and 1120 px (reference 560), refines at 1568 px; notes that "the best resolution varies between image pairs" and that fusion gains are modest. - [PathoAlign arXiv 2612.14605](https://arxiv.org/abs/2612.14605)
- DFBR: magnifications 0.15625x (pre-alignment), 0.3125x (DFBR, phase-correlation offset fix) and 0.625x (non-rigid) on COMET; ANHIR images rescaled to 5 %. - [DFBR arXiv 2202.09971](https://arxiv.org/abs/2202.09971)
- CORE: thumbnails at 0.625x and 1.25x for coarse registration. - [CORE arXiv 2511.03826](https://arxiv.org/abs/2511.03826)
- histoalign: about 4 um/px global, about 1.7 um/px regional refinement. - [histoalign README](https://github.com/murti-abhishek/histoalign)
- PHARAOH: longest side 1,000-2,000 px for global initialisation. - [PHARAOH preprint, PMC13308372](https://pmc.ncbi.nlm.nih.gov/articles/PMC13308372/)
- RoMa v2 mIF refinement: 1280 x 1280 displacement grid on TMA cores. - [Ma et al. arXiv 2611.28905](https://arxiv.org/abs/2611.28905)

Selection, thresholds and fallbacks:
- Most matches wins: RegWSI selects the scale / angle with the most SuperGlue matches (no RANSAC inlier criterion); COMULIS additionally discards transforms whose scale change exceeds 10 %. - [RegWSI arXiv 2404.13108](https://arxiv.org/abs/2404.13108); [Wodzinski and Muller arXiv 2409.15931](https://arxiv.org/abs/2409.15931)
- DeeperHistReg "multi_feature" runs SIFT + RANSAC and SuperPoint + SuperGlue together (keypoint_threshold 0.005, match_threshold 0.3). - [DeeperHistReg default_initial.json](https://github.com/MWod/DeeperHistReg/blob/main/deeperhistreg_params/default_initial.json)
- VALIS uses the number of good matches as the similarity between image pairs (for ordering serial sections) and filters matches three times (RANSAC / MAGSAC, Tukey, neighbour filtering); masks filter matches rather than images. - [VALIS paper](https://doi.org/10.1038/s41467-023-40218-9); [VALIS changelog](https://valis.readthedocs.io/en/latest/changelog.html)
- CORE: two independent initialisers (mask-based TriMorph and XFeat + RANSAC), choose by NGF; TriMorph returns identity when mask Dice < 0.7; RANSAC precision threshold 3-5 px, 99.9 % confidence, up to 16,000 keypoints. - [CORE arXiv 2511.03826](https://arxiv.org/abs/2511.03826)
- MIDA mIF pipeline: each stage kept only if masked NCC improves; "If the affine stage lowers NCC, it is replaced by the identity"; dense field zeroed where RoMa v2 confidence < 0.75 and capped at 40 um. - [Ma et al. arXiv 2611.28905](https://arxiv.org/abs/2611.28905)
- histoalign: regional refinement kept only if both MI and correlation improve; outlier blocks dropped before the final refit. - [histoalign README](https://github.com/murti-abhishek/histoalign)
- TissueTie: a candidate "replaces the starting placement only if it measurably beats it" on held-out windows. - [TissueTie](https://github.com/pankajrajdeo/TissueTie)
- RoMa / RoMa v2 README example uses cv2.USAC_MAGSAC with ransacReprojThreshold 0.2, confidence 0.999999, maxIters 10000 (natural-image fundamental-matrix example, not histology). - [RoMa README](https://github.com/Parskatt/RoMa)
- Minimum evidence counts reported: nuclei point-set accuracy plateaus beyond about 100 nuclei per 1024 px tile; Xenium Explorer needs at least 3 keypoints and recommends 6-8 to 25-30; Xenium-Align tolerated 1 false pair in 36 but not 10-30 % false pairs. - [Jeyasangar et al. arXiv 2404.17041](https://arxiv.org/abs/2404.17041); [Xenium Explorer image alignment](https://www.10xgenomics.com/support/software/xenium-explorer/tutorials/xe-image-alignment); [Xenium-Align](https://www.mdpi.com/2073-4409/14/13/1000)
- Known failure triggers: multiple tissue sections per slide (RegWSI on HyReCo), fatty tissue producing mismatches (DFBR), unstained gaps between sections and tissue drift / fragmentation (ZeroReg3D), weak or fragmented DAPI (PHARAOH), cropped patches rather than whole slides (COMULIS), tissue masks failing for 2-3 % of WSIs (CORE). - [RegWSI](https://arxiv.org/abs/2404.13108); [DFBR](https://arxiv.org/abs/2202.09971); [ZeroReg3D](https://arxiv.org/abs/2506.21923); [PHARAOH](https://pmc.ncbi.nlm.nih.gov/articles/PMC13308372/); [COMULIS](https://arxiv.org/abs/2409.15931); [CORE](https://arxiv.org/abs/2511.03826)

### Inferences
- A coarse-matching working size of roughly 500-1000 px on the long side (which for a 20-30 mm slide is about 20-60 um/px, and for a 5-10 mm Xenium region about 5-20 um/px) is where published pipelines operate; the 4-20 um/px range in the brief is consistent with histoalign (4 um/px) and CORE (0.625-1.25x, about 8-16 um/px assuming 10 um/px at 1x), while RegWSI / VALIS go coarser. Running 2-3 sizes and keeping the best is cheap and supported by RegWSI's 2x gain.
- Since no histology-specific inlier threshold is published, acceptance should rely on relative and geometric criteria that the literature does use: (a) winner-vs-runner-up match count across orientations, (b) scale within about 10 % of the pixel-size-implied scale, (c) tissue-mask Dice / IoU after transform (0.64-0.80 bands, see key question 9), (d) similarity metric must improve over the previous stage, otherwise revert.
- A sensible fallback chain supported by the evidence: learned matcher sweep -> classical SIFT / BRISK on nuclear channel -> mask-based moment / Dice rotation search (CORE TriMorph, Budelmann centre-of-mass) -> identity + flag for manual landmarks (the repository already has manual landmark fitting helpers per recent commits).

### Gaps
- No paper reports ROC-style analysis of inlier count or inlier ratio as a predictor of registration failure on histology.
- Resolution is reported in pixels in most papers, not um/px, so the physical resolution depends on slide size; only histoalign and CORE give physical / magnification values.
- No published evaluation of how matching size interacts with learned matcher type on brightfield vs fluorescence.

## Key question 9 - Automatic quality control without ground-truth landmarks

### Takeaway
No single landmark-free metric is validated as reliable on its own. The best-supported combination is (1) tissue
mask overlap plus deformation-field regularity (validated against two experts, weighted F1 0.77-0.83), (2)
"similarity must improve" gates per stage (NCC / MI), and (3) for cell-resolution same-section data, matched
nucleus-centroid offsets with held-out windows (sub-micrometre sensitivity, tiers at 3 um and 28 um).
Matched-feature distance (VALIS) is useful as a relative indicator but systematically overestimates true error.

### Cited Findings

Matched-feature distance (VALIS):
- VALIS estimates error as the median distance (um) between matched features in neighbouring images, weighted by match counts, with feature positions scaled to full resolution. Compared with ACROBAT landmark error and with Kartasalo fiducials, "VALIS tends to overestimate the error"; the authors suggest the discrepancy arises because features come from much smaller images, and conclude the estimates "may serve better to provide a sense of successful registration and/or assessing how changing parameters affects the registration quality". - [VALIS paper](https://doi.org/10.1038/s41467-023-40218-9)
- VALIS 1.2.0: DISK on grayscale was chosen partly because it "increase[s] the correlation between VALIS' estimated error and the true error" (no coefficient given). - [VALIS changelog](https://valis.readthedocs.io/en/latest/changelog.html)

Tissue-mask overlap + deformation regularity (URQA, Dubey et al. 2026, Johnson and Johnson, arXiv):
- Mask metrics: IoU, mean absolute error between masks, and "histogram correlation" (max of Pearson correlation, histogram overlap, cosine similarity). Score 3: IoU >= 0.80, MAE <= 0.07, HC >= 0.80; score 2: IoU >= 0.70, MAE <= 0.10, HC >= 0.70; score 1: IoU >= 0.64, MAE <= 0.11, HC >= 0.64. - [URQA arXiv 2602.04046](https://arxiv.org/abs/2602.04046)
- Deformation metrics: displacement magnitude and direction dispersion; Jacobian determinant passes if at least 2 of 3 hold: mean near 1, standard deviation below 0.25, negative-Jacobian (folding) proportion below 1.5 %; smoothness residual. Unified score = 0 (fail) if either mask or deformation score is 0, else the max. - [URQA arXiv 2602.04046](https://arxiv.org/abs/2602.04046)
- Validation: 300 H&E-IHC pairs registered with VALIS (about 40 % passed automated QA); thresholds set on 25 slides; 33 slides rated by a pathologist and a histotechnologist: weighted AP / AR / F1 0.87 / 0.82 / 0.83 (expert 1) and 0.81 / 0.76 / 0.77 (expert 2). Deformation metrics alone "struggle due to limited spatial context"; failures can come from imperfect masks. - [URQA arXiv 2602.04046](https://arxiv.org/abs/2602.04046)
- Cost: masks at <= 512 px, mask QA 1.86 s per pair at 512 px (6.76 s at 5K, 430 s at 15K); unified QA 10.75 s per slide vs 213.64 s for expert review. - [URQA arXiv 2602.04046](https://arxiv.org/abs/2602.04046)
- CORE uses mask Dice >= 0.7 as an accept threshold for its mask-based alignment and checks displacement fields "with the Jacobian determinant". - [CORE arXiv 2511.03826](https://arxiv.org/abs/2511.03826)
- RegWSI reports under 0.1 % of pixels with negative Jacobian after nonrigid registration (as a sanity statistic, not a QC gate). - [RegWSI arXiv 2404.13108](https://arxiv.org/abs/2404.13108)

Intensity similarity after registration (NCC / MI / NMI / NGF):
- Used as stage gates rather than absolute scores: masked NCC must improve or the stage is replaced by identity (MIDA mIF); both MI and correlation must improve per region (histoalign); NGF picks between two candidate initialisations (CORE). - [Ma et al. arXiv 2611.28905](https://arxiv.org/abs/2611.28905); [histoalign README](https://github.com/murti-abhishek/histoalign); [CORE arXiv 2511.03826](https://arxiv.org/abs/2511.03826)
- The review lists SSIM, RMSE, PSNR, MI, NMI, NGF, NCC, MSE, and Dice / Hausdorff on segmentations, as landmark-free evaluation metrics, and "computing the distance of feature keypoints extracted from automatic methods". - [WSI registration review arXiv 2502.19123](https://arxiv.org/abs/2502.19123)
- Pixel-wise metrics are criticised as QC signals: MSE and SSIM "can get stuck in local minima and give inconsistent scores" (SiamRegQC authors). - [SiamRegQC, MIDL 2024, PMLR 250](https://proceedings.mlr.press/v250/kulkarni24b.html)
- MI "does not handle the missing data caused by differing stain content" (SHG vs H&E). - [Wodzinski and Muller arXiv 2409.15931](https://arxiv.org/abs/2409.15931)

Learned registration-quality estimators:
- SiamRegQC (MIDL 2024): Siamese network trained self-supervised to separate registered from synthetically misaligned pairs; latent distance used as metric; evaluated on rigid registration of 2D histological serial sections; claimed more sensitive to small misalignments and closer to visual inspection than pixel-wise MSE maps; as a loss it reached maximum average SSIM 0.825 on a multimodal nonrigid task. - [SiamRegQC, MIDL 2024, PMLR 250](https://proceedings.mlr.press/v250/kulkarni24b.html)
- Matcher-internal confidence: RoMa v2 per-point confidence (threshold 0.75) is used to suppress unreliable displacements; PathoAlign trains a soft certainty target q = validity x exp(-error / tau) and uses certainty in its fusion gate. - [Ma et al. arXiv 2611.28905](https://arxiv.org/abs/2611.28905); [PathoAlign arXiv 2612.14605](https://arxiv.org/abs/2612.14605)

Inverse / cycle consistency:
- PathoAlign scores multi-resolution candidates by forward-backward cycle error plus a certainty penalty (beta = 0.03; accept residuals d <= 0.01). - [PathoAlign arXiv 2612.14605](https://arxiv.org/abs/2612.14605)
- Map3D proposes "cycle-consistent registration failure identification" for stacks of serial WSIs (search-snippet level; details not read). - [Map3D arXiv 2006.06038](https://arxiv.org/abs/2006.06038)

Nucleus-centroid nearest-neighbour distance:
- histoalign: Xenium nucleus centroids matched to hematoxylin-detected nuclei by mutual nearest neighbours within 3 um; median offset per 200 um square gives an error map; resolves differences of 0.25 vs 0.36 vs 0.55 um between tools; can score any external transform (incl. leave-one-out error for manual Xenium Explorer keypoints). - [histoalign README](https://github.com/murti-abhishek/histoalign)
- TissueTie: slide cut into 160 um windows on a checkerboard (half fit, quarter select, quarter report; disjoint); error reported only from held-out windows; tiers "nucleus_verified" (<= 3 um), "tissue_verified" (<= 28 um), "pending" otherwise; a tier requires 90 % of measured windows within the limit plus sufficient coverage and no large unread region; "tissuetie check" grades a transform from any tool. - [TissueTie](https://github.com/pankajrajdeo/TissueTie)
- PHARAOH evaluates alignment by nucleus coverage and transcript-to-nucleus distance instead of landmarks. - [PHARAOH preprint, PMC13308372](https://pmc.ncbi.nlm.nih.gov/articles/PMC13308372/)
- Xenium Explorer's own check is visual: DAPI-derived nucleus outlines over H&E nuclei. - [Xenium Explorer image alignment](https://www.10xgenomics.com/support/software/xenium-explorer/tutorials/xe-image-alignment)

Other operational thresholds:
- Virtual-staining data curation excluded regions with alignment score > 6 um at 10x as misaligned. - [Autofluorescence virtual staining, PMC11707747](https://pmc.ncbi.nlm.nih.gov/articles/PMC11707747/)
- Manual-landmark noise floor: six annotators on brightfield / SHG showed displacement errors up to about 50 px; expert landmarks on mIF "are not expected to reach zero error". - [CoMIR arXiv 2006.06325](https://arxiv.org/abs/2006.06325); [Ma et al. arXiv 2611.28905](https://arxiv.org/abs/2611.28905)
- UWarp (scanner-to-scanner same-slide registration): global affine + local corrections, median TRE "less than 4 pixels" (under 1 um at 40x); a search summary states it filters poorly registered landmarks and monitors NMI, but those QC details were not confirmed from the abstract. - [UWarp arXiv 2503.20653](https://arxiv.org/abs/2503.20653)

### Inferences
- Reliability ranking supported by the evidence (most to least reliable as an automatic pass / fail signal): held-out nucleus-centroid offsets (cell-resolution, same section only) > tissue-mask IoU / Dice combined with Jacobian / folding checks (catches gross failures and implausible warps, expert-validated, 2-10 s) > relative similarity improvement gates (cheap, catches regressions, not an absolute score) > matched-feature distance (biased high, good for relative comparison) > raw pixel-wise similarity values across modalities (not comparable between pairs).
- Mask overlap is insensitive to within-tissue misalignment (a 180 deg rotation of a roughly symmetric section can pass), so it must be paired with a feature / similarity signal; URQA's 40 % pass rate also shows it is conservative.
- The URQA thresholds (IoU >= 0.64 / 0.70 / 0.80, folding < 1.5 %, Jacobian std < 0.25) and the nucleus tiers (3 um, 28 um) are the only concrete published cut-offs found and are a reasonable starting default, with the caveat that URQA thresholds were tuned on 25 in-house H&E-IHC slides registered by VALIS.
- For elastix-based refinement, logging the folding fraction and Jacobian statistics of the B-spline field and reverting to the affine result when they fail mirrors what RegWSI, CORE and URQA do.

### Gaps
- No study quantifies sensitivity / specificity of local NCC or MI maps for detecting misregistration between brightfield and fluorescence.
- No learned registration-error regressor validated on multi-stain or cross-modality WSI was found; SiamRegQC is same-modality serial sections and its quantitative comparison data were not on the abstract page.
- No evaluation of inverse-consistency error as a QC metric for histology beyond its use inside PathoAlign and Map3D.
- TissueTie's benchmark paper is "in preparation"; histoalign's numbers are self-reported with its own metric; URQA is an arXiv preprint with 33 expert-rated slides.
