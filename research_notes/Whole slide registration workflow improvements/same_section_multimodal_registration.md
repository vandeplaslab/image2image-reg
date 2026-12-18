# Same-section multimodal WSI registration (AF, DAPI/CODEX, post-IMS AF, brightfield PAS/H&E)

Notes on reading these findings:

- Tags: `[QUANT]` = number reported in a paper; `[METHOD]` = what a paper/tool did (no accuracy claim); `[CODE]` = read
  directly from tool source code; `[DOC]` = tool documentation / vendor guide; `[REC]` = general recommendation;
  `[SNIPPET]` = seen only in a search-result summary, full text NOT read (treat as lead, verify before citing).
- "um" = micrometre. State of knowledge searched on 2026-12-18.
- Several articles were retrieved through PubMed / PubMed Central (Patterson 2018 a/b, Lu 2022, Lotz 2023, Gatenbee 2023,
  Muhlich 2022, Neumann 2021, Lin 2023, Yang 2023, Macdonald 2026, Wang 2025); DOIs are linked at each use.
- Access failures: full text of Patterson 2018 "Advanced registration..." (not open access), the protocols.io HuBMAP
  registration protocol body, the Xenium-Align paper and the VALIS supplementary figures could not be read.

## 1. How do published IMS-microscopy pipelines register AF, post-IMS AF (ablation marks) and stained microscopy?

### Takeaway
The Vanderbilt / Delft lineage uses post-IMS AF only as a fiducial image (ablation marks to IMS pixel grid, affine, landmark
driven) and registers every other same-section modality to an AF image with elastix + mutual information using LINEAR
transforms; non-linear B-spline is reserved for serial-section AF-to-AF. Published accuracy numbers exist for
serial-section AF-to-AF (median 6-10 um) but I found no published um-level accuracy for same-section AF-to-PAS / AF-to-CODEX.

### Cited Findings
- `[METHOD]` Patterson et al. 2018 (Anal Chem 90:12395) describe a "substantially automated procedure" for same-section
  IMS-to-microscopy registration that "explicitly links the MALDI laser ablation pattern imaged by microscopy to its
  corresponding IMS pixel"; serial sections are linked through "a combination of nonlinear AF-to-AF and IMS-to-AF image
  registrations"; all registrations are independent of IMS signal content. (Abstract only.) -
  [Patterson 2018a, DOI](https://doi.org/10.1021/acs.analchem.8b02884)
- `[METHOD]` Patterson et al. 2018 (Anal Chem 90:12404), full text: registration with ITK + elastix via SimpleITK /
  SimpleElastix; "linear transformations (rigid & affine), and non-linear (b-spline) transformation models using a
  multi-resolution scheme (10 progressive resolutions) optimized by stochastic gradient descent with mutual information as
  the metric"; nearest-neighbour interpolation for the final resampling. -
  [Patterson 2018b, DOI](https://doi.org/10.1021/acs.analchem.8b02885)
- `[METHOD]` Same paper, transform choice per pair: step (1) is "Linear multi-modal registration of the annotated staining
  image to its underlying AF image (Intra-section registration)"; step (2) is linear then non-linear registration of
  mono-modal AF images from serial sections. I.e. same-section H&E-to-AF = linear only; B-spline only between sections. -
  [Patterson 2018b, DOI](https://doi.org/10.1021/acs.analchem.8b02885)
- `[METHOD]` Imaging details: AF on Nikon Eclipse 90i at 10x, 0.92 um/pixel, DAPI / FITC / TRITC filter cubes, ~150 ms
  exposure; brightfield on Leica SCN-400 at 1 um/pixel. - [Patterson 2018b, DOI](https://doi.org/10.1021/acs.analchem.8b02885)
- `[QUANT]` Serial-section AF-to-AF accuracy (~30 landmark pairs, 3 observers, 5 tissue pairs): median distance linear only
  13.7-73.4 um (mean of medians 36.5 um), linear + non-linear 6.4-9.5 um (mean of medians 8.0 um); mean distance 40.7 ->
  10.7 um ("almost four-fold improvement"). Abstract summarises as "~3-10 um". NOTE: this is serial-section, mono-modal. -
  [Patterson 2018b, DOI](https://doi.org/10.1021/acs.analchem.8b02885)
- `[QUANT]` Same paper: DICE 0.53 for 188 infected-hepatocyte ROIs across 9 serial section pairs; a flatbed scan resolves
  only ~25-35 um, "already above the accuracy of the AF microscopy registration". -
  [Patterson 2018b, DOI](https://doi.org/10.1021/acs.analchem.8b02885)
- `[METHOD]` HuBMAP kidney protocol (Neumann et al. 2021, STAR Protocols): post-IMS AF acquired with GFP filter set
  (ex 450-490, em 500-550) plus brightfield; pre-IMS AF with DAPI, GFP, DsRed; the post-AF image is aligned to the IMS pixel
  map by manually selecting "corresponding laser ablation marks and IMS pixels" and fitting an AFFINE transform (FIJI
  Landmark Correspondences, regToolboxMSRC pixel map); then wsireg aligns "CODEX multiplexed IF, preIMS AF, PAS or any other
  associated microscopy image" to the post-AF image so that "all images will be sampled in the same coordinates as the IMS
  pixel map". No transform model is named for the wsireg step and no accuracy is reported. -
  [Neumann 2021, DOI](https://doi.org/10.1016/j.xpro.2021.100747)
- `[DOC]` napari-imsmicrolink: "NOT a general purpose registration framework"; it aligns "MALDI IMS pixels to their
  corresponding laser ablation marks as captured by microscopy AFTER the IMS experiment", giving "direct evidence of
  registration performance"; the documented workflow ends with "use wsireg to align other microscopy modalities to
  IMS-registered post-IMS microscopy". -
  [napari-imsmicrolink README](https://github.com/NHPatterson/napari-imsmicrolink)
- `[SNIPPET]` A protocols.io HuBMAP protocol (Apr 2023) describes IMS MicroLink for ablation marks -> IMS pixel map, then
  WsiReg for the other modalities. Body could not be read. -
  [protocols.io](https://www.protocols.io/view/image-registration-of-maldi-ims-to-microscopy-cse8wbhw.html)
- `[SNIPPET]` A 2024 arXiv paper on virtual staining of IMS tissue used napari-imsmicrolink manually, selecting "8-12
  fiducial markers" in both modalities to estimate the affine transform. - [arXiv 2411.13120](https://arxiv.org/pdf/2411.13120)
- `[CODE]` wsireg default preprocessing (`ImagePreproParams`): `image_type=FL`, `max_int_proj=True`, `as_uint8=True`,
  `contrast_enhance=False`, `invert_intensity=False`, `crop_to_mask_bbox=False`, `downsampling=1`, `use_mask=True`,
  plus `custom_processing` hooks (dict of callables applied in order). -
  [wsireg preprocessing.py](https://raw.githubusercontent.com/NHPatterson/wsireg/master/wsireg/parameter_maps/preprocessing.py)
- `[CODE]` wsireg `contrast_enhance` is `cv2.convertScaleAbs(image, alpha=7, beta=1)` - a fixed x7 linear gain with
  saturation, not an adaptive method; BF RGB images are converted to greyscale and inverted with `sitk.InvertIntensity`;
  for BF, `max_int_proj` and `contrast_enhance` are forced off. -
  [wsireg im_utils.py](https://raw.githubusercontent.com/NHPatterson/wsireg/master/wsireg/utils/im_utils.py);
  [wsireg reg_image.py](https://raw.githubusercontent.com/NHPatterson/wsireg/master/wsireg/reg_images/reg_image.py)
- `[METHOD]` MIAAIM (Hess et al., PLOS Comput Biol 2026; preprint 2021): HDIprep compresses each multichannel image
  (MSI, IMC, CyCIF) to a low-dimensional UMAP embedding image; H&E / toluidine blue get median filter -> Otsu foreground
  mask -> opening, closing, filling; HDIreg runs elastix affine then B-spline with KNN alpha-MI ("15 nearest
  neighbors") on the multichannel embeddings, and histogram MI after grayscale conversion for low-channel slides; manual
  landmarks are included as "a penalty in the optimization, rather than a strict constraint". -
  [Hess 2026, DOI](https://doi.org/10.1371/journal.pcbi.1014274)
- `[QUANT]` MIAAIM B-spline control: "final control point spacing of 300 pixels" for MSI-to-H&E, chosen to "balance correct
  alignment with unrealistic warping"; over-warping judged visually and by spatial Jacobian determinants "that deviated
  substantially from 1". Versus manual landmark registration on 30 prostate TMA cores (relative MI between IMC and MSI):
  16/30 within ~6%, 10 with 70-95% gain, 4 with ~16-70% gain. No TRE in um reported in the text read. -
  [Hess 2026, DOI](https://doi.org/10.1371/journal.pcbi.1014274)
- `[METHOD]` Newer same-section workflows that change the registration problem: FluoMALDI co-crystallises fluorophores with
  matrix (up to 79-fold brighter fluorescence), so fluorescence is imaged with matrix on, which "simplifies registration by
  avoiding physical changes between fluorescence and MALDI imaging". - [Yang 2023, DOI](https://doi.org/10.1002/advs.202304343)
- `[METHOD]` Vanderbilt 2026 preprint (not peer reviewed) proposes a same-section FFPE order: AF microscopy -> multiplexed
  IF -> picrosirius red -> N-glycan IMS -> H&E -> ECM-peptide IMS, i.e. AF is still acquired first as the common anchor. -
  [Macdonald 2026, DOI](https://doi.org/10.64898/2026.08.21.746293)

### Inferences
- The published practice treats post-IMS AF as a landmark/fiducial problem (ablation grid to pixel grid), not an
  intensity-similarity problem. Intensity-based registration of post-IMS AF to pre-IMS AF or PAS is done by wsireg in
  these protocols, but no paper read here characterises how ablation craters / matrix residue affect MI.
- Same-section multimodal pairs are handled with linear models in the originating papers; non-linear is justified in
  those papers by serial sectioning, not by same-section staining.
- wsireg's "contrast enhancement" is a hard x7 gain + clip. Any improvement over it (percentile clipping, CLAHE, log)
  is a change relative to a very crude baseline rather than relative to a tuned method.

### Gaps
- No um-level accuracy found for same-section AF-to-PAS, AF-to-CODEX DAPI or pre-IMS AF to post-IMS AF.
- The accuracy of ablation-mark to IMS-pixel registration in Patterson 2018a (and the wsireg default elastix parameter
  values: bins, samples, grid spacing) were not read - paper is paywalled and wsireg parameter maps were not fetched.
- No peer-reviewed description of how to suppress ablation marks / matrix residue before intensity-based registration.

## 2. What preprocessing bridges fluorescence and brightfield, and what is the evidence for each?

### Takeaway
Evidence is strongest for (a) making brightfield dark-background (greyscale + inversion), (b) a stain-agnostic
colour standardisation or hematoxylin extraction rather than plain luminance, and (c) Laplacian / LoG "whitening" before
correlation-type metrics. CLAHE and global histogram equalisation were benchmarked as WORSE than colour standardisation
in VALIS. Direct quantitative comparisons for AF-vs-brightfield specifically were not found.

### Cited Findings
- `[METHOD]` VALIS default brightfield preprocessing: convert RGB to polar CAM16-UCS, set chroma C = 0.2 and hue H = 0,
  convert back to RGB, then to greyscale and invert "such that the background is dark, and the tissue bright". It is
  explicitly stain agnostic "instead of extracting stains through color deconvolution (which requires providing or
  estimating a stain matrix, a challenge in itself)". - [Gatenbee 2023, DOI](https://doi.org/10.1038/s41467-023-40218-9)
- `[QUANT, qualitative statement of a benchmark]` VALIS: this preprocessing "yields more accurate and robust registration
  results than other frequently used methods, such as grayscale conversion, global histogram equalization of grayscale
  images, and contrast limited adaptive histogram equalization (CLAHE) of grayscale images" (numbers are in a
  supplementary figure not read). - [Gatenbee 2023, DOI](https://doi.org/10.1038/s41467-023-40218-9)
- `[METHOD]` VALIS: "In the case of IF, the DAPI channel is often the best option to use for registration"; the paper
  shows an H&E slide registered to the DAPI channel of an IF slide. - [Gatenbee 2023, DOI](https://doi.org/10.1038/s41467-023-40218-9)
- `[METHOD]` Lotz et al. 2023: with the NGF metric "color information is of limited value", so all images were "converted
  from color to gray scale and inverted to obtain a black background". - [Lotz 2023, DOI](https://doi.org/10.1117/1.JMI.10.6.067501)
- `[DOC]` 10x Genomics H&E-to-Xenium-DAPI guide: invert DAPI because hematoxylin (dark nuclei) and DAPI (bright nuclei)
  "are negatively correlated"; register with SIFT linear stack alignment; "Should this approach give subpar registration
  results, consider adding a color deconvolution step" (extract hematoxylin); bUnwarpJ for elastic refinement. The guide
  warns that simple rigid registration "does not correct for any differences in optics in the two microscope systems, nor
  account for stitching artifacts". -
  [10x Genomics guide](https://www.10xgenomics.com/analysis-guides/he-to-xenium-dapi-image-registration-with-fiji)
- `[CODE]` palom offers brightfield output/processing modes hematoxylin, aec, dab, grayscale, color (README), i.e. stain
  separation to a hematoxylin channel is its default bridge for brightfield. - [palom README](https://github.com/labsyspharm/palom)
- `[CODE]` palom "whitens" both images before phase correlation: optional Gaussian blur (sigma) followed by
  `cv2.Laplacian(..., ksize=1)`, i.e. a Laplacian-of-Gaussian representation. -
  [palom img_util.py](https://raw.githubusercontent.com/labsyspharm/palom/main/palom/img_util.py)
- `[CODE]` palom coarse matching builds an ensemble of image pairs with `auto_invert_intensity=True` ("try to infer imaging
  modalities from the images and perform intensity inversion when needed") and optional `auto_mask` ("apply entropy mask
  during histogram matching"); can also `test_flip` / `test_intensity_invert`. -
  [palom register.py](https://raw.githubusercontent.com/labsyspharm/palom/main/palom/register.py)
- `[METHOD]` ASHLAR pre-filters tiles with a "discrete Laplacian operator (or Laplacian of Gaussian operator - LoG - for
  noisy images)" to "eliminate auto-correlation" before phase correlation. - [Muhlich 2022, DOI](https://doi.org/10.1093/bioinformatics/btac544)
- `[METHOD]` MIAAIM histology preprocessing: median filter (salt-and-pepper), Otsu threshold foreground mask, then
  morphological opening, closing and filling. - [Hess 2026, DOI](https://doi.org/10.1371/journal.pcbi.1014274)
- `[METHOD]` Lu et al. 2022 converted brightfield RGB to greyscale by luminance (L = 0.299R + 0.587G + 0.114B) before MI
  and rescaled other modalities to [0, 255]; with that minimal preprocessing MI reached only 56.5% success on SHG-BF. -
  [Lu 2022, DOI](https://doi.org/10.1371/journal.pone.0276196)
- `[METHOD]` DeeperHistReg preprocessing: "initial resampling, padding, and converting to grayscale (required by the
  majority of the objective functions used for image registration)" plus "initial intensity correction". -
  [Wodzinski 2024, arXiv 2404.14434](https://arxiv.org/abs/2404.14434)
- `[SNIPPET]` A 2026 Laboratory Investigation abstract (IHC-to-H&E) reports that NMF stain separation to hematoxylin
  followed by rigid registration gave fewer failures and more precise alignment than grayscale-based methods. -
  [Drexel record](https://researchdiscovery.drexel.edu/esploro/outputs/abstract/1343-Novel-Hematoxylin-based-Coregistration-for-Multi-stain/991022182070804721)

### Inferences
- Greyscale + inversion (the current pipeline) is the published minimum; the two documented upgrades are (1) a
  stain-aware channel (hematoxylin / CAM16 chroma-standardised) and (2) a band-pass / LoG representation that removes
  slowly varying intensity (background level, bright regions, non-uniform illumination) before matching.
- CLAHE should not be assumed beneficial: the one benchmark that reports on it (VALIS, feature-based, serial IHC) ranks
  it below colour standardisation. Its effect on Mattes MI in elastix is untested in the sources read.
- For PAS specifically (magenta carbohydrate stain + optional hematoxylin counterstain), a fixed H&E stain matrix is not
  appropriate; a stain-agnostic route (CAM16 chroma, luminance / optical density, or data-driven NMF) fits better. This
  is my inference; no PAS-specific registration preprocessing study was found.

### Gaps
- No evidence found (for or against) for: optical-density conversion vs luminance, rolling-ball / top-hat background
  subtraction, log transforms, percentile intensity clipping, gradient-magnitude images as elastix inputs on WSI data.
  These remain engineering recommendations without a cited benchmark.
- VALIS supplementary benchmark numbers (per-method error) not read.
- No published comparison of AF channels (DAPI / FITC / TRITC cube) as the registration channel versus brightfield.

## 3. How should a sparse punctate nuclear channel (DAPI) be registered to dense texture (AF, PAS)?

### Takeaway
The literature offers three routes - match nuclei to nuclei (DAPI vs hematoxylin, or DAPI vs inverted DAPI-like
representation), use nuclei as points (segmentation + point-set matching), or avoid the sparse channel by registering on
a learned / compressed multichannel representation. I found NO published evaluation of "blur DAPI into a density map"
for registration against AF.

### Cited Findings
- `[DOC]` Nuclei-to-nuclei: 10x guide inverts DAPI and aligns to H&E with SIFT, with hematoxylin deconvolution as the
  fallback when inverted-DAPI vs whole H&E fails. -
  [10x Genomics guide](https://www.10xgenomics.com/analysis-guides/he-to-xenium-dapi-image-registration-with-fiji)
- `[METHOD]` Orion same-section H&E + 16-20 plex IF: "the H&E images were registered to the IF images using ASHLAR" and
  PALOM v2022.3 (no accuracy stated in the part of Methods read). - [Lin 2023, DOI](https://doi.org/10.1038/s43018-023-00576-1)
- `[CODE]` palom's fluorescence example uses channel 0 (Hoechst) as reference; for a second fluorescence image it
  suggests a non-DNA channel that "usually has better contrast" (README). - [palom README](https://github.com/labsyspharm/palom)
- `[METHOD, preprint]` Point-based: Wang et al. (Mayo, Research Square 2025, not peer reviewed) align H&E to MxIF using
  cell centroids from StarDist / watershed as point sets: Coherent Point Drift -> graph matching -> locality-preserving
  filtering -> affine fit, with scale fixed at 1 after um conversion (rotation + translation only). -
  [Wang 2025, DOI](https://doi.org/10.21203/rs.3.rs-5619126/v1)
- `[QUANT, preprint, units unclear]` Same preprint, 20 ovarian TMA cores: mean landmark distance 32.47 +/- 27.25
  (restained, StarDist) vs 34.47 +/- 25.71 (serial); translation error 6.94 +/- 4.73 vs 20.77 +/- 17.46; rotation error
  1.26 vs 2.15; a hybrid segmentation (StarDist on MxIF + watershed on H&E) lowered distance to 15.87 +/- 14.65. Units of
  the distance metric are not stated in the text. - [Wang 2025, DOI](https://doi.org/10.21203/rs.3.rs-5619126/v1)
- `[SNIPPET]` Xenium-Align "identifies matched keypoints by recognizing shared cell nuclei between the DAPI-stained and
  H&E images". Full text not readable. - [PMC12248767](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12248767/)
- `[SNIPPET, preprint]` CellPlex (CODEX + H&E benchmark) estimates per-core translation by cross-correlating segmented
  H&E nuclei with the nuclear stain channel within +/-40 pixels, then an affine alignment of the hematoxylin channel to
  the nuclear stain plus a smoothed local refinement field. - [arXiv 2611.02506](https://arxiv.org/pdf/2611.02506)
- `[METHOD]` Representation route: MIAAIM registers UMAP-compressed multichannel images (all CyCIF / IMC / MSI channels
  contribute) with KNN alpha-MI instead of selecting one channel. - [Hess 2026, DOI](https://doi.org/10.1371/journal.pcbi.1014274)
- `[QUANT]` Representation route: CoMIR (learned dense common representation) + alpha-AMD reached 81.3% success on
  SHG-to-brightfield histology where MI on the raw pair reached 56.5% and GAN image translation mostly failed. -
  [Lu 2022, DOI](https://doi.org/10.1371/journal.pone.0276196)

### Inferences
- DAPI and AF share little pixel-level structure (nuclei are typically dark/absent in AF), so the dependence MI must
  exploit is weak and mostly at tissue-outline / lumen scale. Published same-section tools avoid this pairing and instead
  pair DAPI with a nuclear brightfield representation (hematoxylin). For AF-to-CODEX, the more defensible options are
  therefore: (a) use a non-nuclear, structure-rich channel or max-projection of several markers (membrane / ECM /
  any AF-like blank-cycle channel) as the CODEX registration image; (b) register on a multichannel compressed
  representation (MIAAIM style); (c) low-pass both images so only tissue-scale structure remains for the linear stages.
  These are inferences from how the cited tools sidestep the problem, not benchmarked results.
- Segmentation-based point matching is a credible fallback for DAPI vs hematoxylin but its only quantitative report
  found is a preprint with unclear units.

### Gaps
- No source found evaluating Gaussian-blurred nuclear density maps for registration to AF or PAS.
- No source found on using CODEX/PhenoCycler blank-cycle (autofluorescence) channels as registration targets.

## 4. Which similarity metrics / structural representations perform best for multimodal microscopy?

### Takeaway
On the only head-to-head microscopy benchmark found (Lu et al. 2022; rigid recovery, SHG vs brightfield TMA), a learned
common representation (CoMIR) and globally-optimised MI (CMIF) clearly beat locally-optimised MI, which in turn clearly
beats NGF, MIND and GAN image translation. MI's weakness there is capture range, not the metric itself.

### Cited Findings
- `[QUANT]` Lu et al. 2022, histological dataset (SHG vs BF, 134 TMA pairs, 834x834 px, success = corner error < 2% of
  image width): CoMIR + alpha-AMD 81.3%, CoMIR + SIFT 59.3%, MI (SimpleElastix) 56.5%, best GAN translation + alpha-AMD
  28.4% (pix2pix), all GAN translations + SIFT 0%, CurveAlign 3.7%. -
  [Lu 2022, DOI](https://doi.org/10.1371/journal.pone.0276196)
- `[QUANT, column mapping of the extracted table was inferred - verify]` Same benchmark, reference methods on
  histological data: MIND (alpha-AMD) 29.1%, MIND (MSD) 9.5%, NGF 2.6%. On cytological data (fluorescence vs quantitative
  phase): MI 98.1 +/- 0.8%, MIND ~31-34%, NGF 30.7 +/- 5.2%, CoMIR 68-72.5%. -
  [Lu 2022, DOI](https://doi.org/10.1371/journal.pone.0276196)
- `[METHOD]` MI configuration in Lu et al.: SimpleElastix, adaptive stochastic gradient descent, max 1024 iterations, 32
  histogram bins, 4 pyramid levels (6 for histology), multi-start over rotations 0 and +/-0.4 rad keeping the best final
  metric. - [Lu 2022, DOI](https://doi.org/10.1371/journal.pone.0276196)
- `[QUANT]` Conclusion of Lu et al.: image-to-image translation helps "when the modalities to register are clearly
  correlated" but handles modalities that "express distinctly different properties of the sample" poorly; translations on
  histology showed "non-realistic intensities and structures". - [Lu 2022, DOI](https://doi.org/10.1371/journal.pone.0276196)
- `[QUANT]` CMIF (Ofverstedt, Lindblad, Sladoje; Pattern Recognit Lett 2022): MI evaluated for all discrete shifts via
  FFT cross-correlation plus a rotation grid search. Success rates (same protocol as Lu et al.): proposed 99.8 +/- 0.4%
  (aerial), 99.4 +/- 0.4% (cytological), 91.2% (histological SHG-BF) versus local MI 68.9 +/- 3.8%, 89.9 +/- 3.0%, 47.8%
  and CoMIR 81.3% on histology. - [Ofverstedt 2022, arXiv 2106.14699](https://arxiv.org/abs/2106.14699)
- `[NOTE - conflicting numbers]` The local-MI baseline differs between the two papers from the same group: 56.5%
  (Lu 2022, PLOS ONE) vs 47.8% (CMIF paper) on the histological set; likely different paper versions / MI settings.
  Both place local MI well below CMIF and CoMIR. - [Lu 2022](https://doi.org/10.1371/journal.pone.0276196);
  [Ofverstedt 2022](https://arxiv.org/abs/2106.14699)
- `[METHOD]` CMIF details: images are quantised with (mini-batch) k-means into k labels (figure uses 16); "The
  success-rate increases substantially up to k = 16, and 150 angles"; masks for both images are supported and a parameter
  gamma in [0, 1] sets the required overlap fraction (and the zero-padding); global search works "without smoothing of the
  images". GPU speed-ups of 100x to >10,000x over a direct method. Open source: MIDA-group/globalign (PyTorch). -
  [Ofverstedt 2022, arXiv 2106.14699](https://arxiv.org/abs/2106.14699); [globalign](https://github.com/MIDA-group/globalign)
- `[QUANT, table extraction - units presumed seconds]` CMIF run-times on the 834x834 histological set: 50 / 100 / 200
  angles at k = 16: 11.8 / 18.9 / 32.9; at k = 8: 4.0 / 6.1 / 10.3; at k = 32: 42.2 / 67.9 / 119. -
  [Ofverstedt 2022, arXiv 2106.14699](https://arxiv.org/pdf/2106.14699)
- `[QUANT]` CoMIR (Pielawski et al., NeurIPS 2020): two networks trained with an InfoNCE contrastive loss (with a
  rotational-equivariance modification) on ALIGNED pairs produce dense common representations; baseline was Mattes MI with
  a (1+1) evolutionary optimiser; "the success of registration by MI is highly dependent on the size of the transformation"
  with "linear dependence between the mean registration error and the mean displacement"; GAN-translated pairs failed with
  both alpha-AMD and SIFT (SIFT found correspondences for only three pairs, all above the 100 px threshold). -
  [Pielawski 2020, arXiv 2006.06325](https://arxiv.org/abs/2006.06325)
- `[METHOD]` NGF in histology: Lotz et al. used the NGF distance "in all three pipeline steps as it has been shown to be
  robust to different stains and is suitable for multimodal image registration of histological images" (brightfield to
  brightfield, restained and consecutive; edge parameter 0.1 for rigid/affine, 1.0 for deformable). Achieved 0.9-2.2 um
  median error on restained pairs. - [Lotz 2023, DOI](https://doi.org/10.1117/1.JMI.10.6.067501)
- `[METHOD]` NGF properties: compares normalised gradient directions; the sign is ignored "to enforce robustness to
  contrast inversion between different modalities"; limitation: normalised gradients "are only meaningful around edges",
  in homogeneous regions directions follow noise. - [arXiv 2111.15509](https://arxiv.org/pdf/2111.15509)
- `[METHOD]` Cross-Sim-NGF: FFT-based global rigid search using NGF instead of MI (demonstrated on 3D brain volumes, ~40 s
  for 3.4 megavoxels). - [Ofverstedt 2021, arXiv 2110.10156](https://arxiv.org/abs/2110.10156v1)
- `[METHOD]` MIND (Heinrich et al. 2012, Med Image Anal 16:1423): self-similarity descriptor from non-local-means patch
  distances, proposed for linear and deformable multimodal registration; validated on CT / MRI, not microscopy. -
  [Heinrich 2012](https://www.neuroscience.ox.ac.uk/publications/354738)
- `[SNIPPET]` MIND has been used in histology pipelines (AGH ANHIR entry: MIND-based nonrigid step; a 2026 StainBridge
  preprint: ConvexAdam with MIND-SSC vs local NCC), all for serial sections / brightfield stains. -
  [Wodzinski 2021](https://doi.org/10.1088/1361-6560/abcad7); [StainBridge](https://arxiv.org/pdf/2609.17090)
- `[METHOD]` Structural representations: Wachinger and Navab 2012 ("Entropy and Laplacian images") convert each modality to
  patch-entropy or Laplacian-eigenmap images so that L1 / L2 distances apply; reported "better accuracy than mutual
  information, combined with a significant speed-up for most tasks" on medical images. -
  [Wachinger 2012](https://people.csail.mit.edu/wachinger/articles/MedIA-Structural-2012.pdf)
- `[DOC]` elastix offers NormalizedMutualInformation (NMI = (H(F) + H(M)) / H(F, M)), AdvancedNormalizedCorrelation and a
  multi-feature KNNGraphAlphaMutualInformation metric besides AdvancedMattesMutualInformation, which remains the manual's
  recommended default. - [elastix 5.2.0 manual](https://github.com/SuperElastix/elastix/releases/download/5.2.0/elastix-5.2.0-manual.pdf)

### Inferences
- NGF and MIND scoring far below MI on SHG-BF and fluorescence-phase pairs indicates that edge / self-similarity
  descriptors only work when both modalities show the SAME edges. They did well for brightfield-to-brightfield restained
  slides (Lotz) but would be risky for DAPI-vs-AF, where edges do not coincide. After a representation change that makes
  edges coincide (hematoxylin vs DAPI; LoG of both), NGF / NCC-type metrics become reasonable candidates.
- The CMIF result suggests the highest-value change for an MI-based pipeline is a global (exhaustive rotation +
  translation) initialisation at low resolution, followed by local elastix refinement; the metric can stay MI.
- Learned representations (CoMIR) need aligned training pairs per modality pair, a practical barrier for a generic tool.

### Gaps
- No benchmark found of Mattes MI vs NMI vs NGF vs MIND on AF, DAPI, post-IMS AF or PAS whole-slide data.
- No microscopy application found for entropy images, PCANet-based structural representations or Laplacian eigenmaps;
  PCANet-SR was not searched successfully (no source to cite).
- Lu et al. NGF / MIND histology percentages need verification against the original Table 2.

## 5. Pitfalls of mutual information on WSI data and mitigations

### Takeaway
Documented MI failure modes are small capture range, dependence on overlap / large uniform regions, sampling-grid
artefacts, and sensitivity to bin count and sample count. Documented mitigations are global initialisation, masks (with
mask erosion), off-grid random sampling renewed every iteration, ~32 bins, and coarse quantisation.

### Cited Findings
- `[QUANT]` Capture range: local MI optimisation "works well only for small displacements" (CMIF paper); MI registration
  error grows linearly with initial displacement (CoMIR paper). - [Ofverstedt 2022](https://arxiv.org/abs/2106.14699);
  [Pielawski 2020](https://arxiv.org/abs/2006.06325)
- `[REC]` Multi-start over initial rotations (0, +/-0.4 rad), keeping the best final metric value, was used to make
  elastix MI competitive. - [Lu 2022, DOI](https://doi.org/10.1371/journal.pone.0276196)
- `[REC]` Overlap / background: MI depends on the size of images and their overlap, which motivated normalised MI
  (Studholme et al. 1999, as cited in the CMIF paper); CMIF enforces a minimum overlap fraction gamma to avoid
  degenerate low-overlap maxima. - [Ofverstedt 2022](https://arxiv.org/abs/2106.14699)
- `[SNIPPET]` Large constant-intensity regions bias entropy-based measures; MI "reduces this heavily dependence on large
  regions, but cannot completely rule it out" (patent text citing the registration literature). -
  [US 8014625](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8014625)
- `[REC]` Grid effect and overlap problem: Thevenaz et al. attribute the grid effect (bias toward grid-aligned transforms)
  and discontinuities to the sampling process rather than only to interpolation, and fix both with quasi-random
  sampling. - [Thevenaz 2008](https://infoscience.epfl.ch/record/130354)
- `[DOC]` elastix manual: the RandomCoordinate sampler (off-grid samples) "avoids what is known as the grid-effect";
  "Set the NumberOfSpatialSamples to 3000. Don't go lower than 2000"; `NewSamplesEveryIteration "true"` is important so
  the approximation error has zero mean. - [elastix 5.2.0 manual](https://github.com/SuperElastix/elastix/releases/download/5.2.0/elastix-5.2.0-manual.pdf)
- `[DOC]` elastix manual, bins: a good number of histogram bins "depends on the dynamic range of your input images, but in
  our experience 32 is usually ok". - [elastix 5.2.0 manual](https://github.com/SuperElastix/elastix/releases/download/5.2.0/elastix-5.2.0-manual.pdf)
- `[QUANT]` Coarse quantisation works: CMIF success "increases substantially up to k = 16" k-means levels; k-means is used
  because it gives "more efficient utilization of the discrete bins" than uniform binning. -
  [Ofverstedt 2022](https://arxiv.org/abs/2106.14699)
- `[DOC]` elastix manual, masks: a fixed-image mask is sufficient to focus registration "since samples are drawn from the
  fixed image"; use a moving mask only when the moving image "contains nonsense grey values near the ROI"; when a mask is
  used to exclude an artificial edge, set `(ErodeMask "true")`, otherwise "information from the artificial edge will flow
  into you ROI due to the smoothing step"; set it false if the ROI edge is meaningful. -
  [elastix 5.2.0 manual](https://github.com/SuperElastix/elastix/releases/download/5.2.0/elastix-5.2.0-manual.pdf)
- `[DOC]` elastix manual, localised MI: `UseRandomSampleRegion` with `SampleRegionSize` (~1/3 of image size suggested)
  draws each iteration's samples from a random sub-region, giving "a kind of localised similarity measure" that
  "sometimes gives better registration results". - [elastix 5.2.0 manual](https://github.com/SuperElastix/elastix/releases/download/5.2.0/elastix-5.2.0-manual.pdf)
- `[DOC]` elastix manual, precision: internal images are float by default; switching to short halves memory "at the cost
  of a loss of precision, but may not be that harmful". - [elastix 5.2.0 manual](https://github.com/SuperElastix/elastix/releases/download/5.2.0/elastix-5.2.0-manual.pdf)
- `[CODE]` wsireg binarises masks and passes them to elastix; `use_mask=True` by default. -
  [wsireg reg_image.py](https://raw.githubusercontent.com/NHPatterson/wsireg/master/wsireg/reg_images/reg_image.py)

### Inferences
- With ~2000-3000 random samples per iteration over a whole slide where most pixels are background, most samples carry
  no information unless a fixed-image tissue mask restricts sampling; for sparse DAPI even samples inside tissue are
  mostly "background", so the joint histogram is dominated by one bin. Masking plus a denser representation (blur / LoG /
  non-nuclear channel) addresses this more directly than raising sample counts. (Inference; not benchmarked in sources.)
- Brightfield mosaics with empty padding are exactly the "nonsense grey values near the ROI" case for which the elastix
  manual recommends a moving mask plus `ErodeMask`. If padding is black in the RGB scan, inversion turns it into the
  brightest region of the image, which would also corrupt centre-of-mass style initialisation.
- 8-bit quantisation is unlikely to be the limiting factor given that 16-32 levels suffice for MI in the cited work; the
  loss happens earlier, when a fixed gain / max projection saturates or compresses the informative range before
  conversion to 8-bit.

### Gaps
- No WSI-specific study found quantifying MI sensitivity to bin count, sample count or mask use; the above combines
  general MI literature, the elastix manual and benchmarks on small patches.
- Pluim et al. on interpolation artefacts was not retrieved; only the Thevenaz work and a secondary chapter surfaced.

## 6. Appropriate transform model for same-section registration; achievable residual; when is B-spline harmful?

### Takeaway
For the same section re-imaged / restained, affine alone already reaches ~1-2 um median error on brightfield pairs;
deformable adds a small (statistically significant) gain. Published same-section tools therefore use linear models,
optionally with constrained local refinement (block-wise shifts or very coarse B-spline), and cellular-level accuracy
(about 1-6 um) is the reported range. Direct evidence that B-spline HARMS same-section results is thin.

### Cited Findings
- `[QUANT]` Lotz et al. 2023 (HyReCo, 86 slide pairs, 5404 landmarks; NGF, affine then curvature-regularised deformable):
  restained pairs median error 2.2 um and 0.9 um (two subsets) vs 6.5 um for consecutive sections of the same blocks
  (24.1 um on ANHIR). - [Lotz 2023, DOI](https://doi.org/10.1117/1.JMI.10.6.067501)
- `[QUANT]` Same paper: "even affine registration leads to a low registration error (1.7 um restained against 20.2 um
  consecutive), which is due to the smaller mechanical deformation in the processing"; deformable beats affine in both
  cases (p < 0.001) "though the effect is smaller in restained sections"; "small nonlinear effects are also visible
  between the two restained images"; "No foldings were detected" in restained pairs. -
  [Lotz 2023, DOI](https://doi.org/10.1117/1.JMI.10.6.067501)
- `[QUANT]` Same paper: deformable outperforms affine "except for image resolutions coarser than 16 um/px"; restained
  sections allow "nucleus-level alignment" while consecutive sections "only allow the transfer of region-level
  annotations". Deformable grid: 257 x 257 control points, regulariser weight 0.1, up to 1 um/px. -
  [Lotz 2023, DOI](https://doi.org/10.1117/1.JMI.10.6.067501)
- `[QUANT]` VALIS on CyCIF (11 stain/wash cycles, same section, rigid + non-rigid, no micro-registration): "very low
  registration error, the maximum being estimated at 6 um"; authors conclude "stain/wash cycling has little impact on
  registration accuracy". - [Gatenbee 2023, DOI](https://doi.org/10.1038/s41467-023-40218-9)
- `[QUANT]` ASHLAR (same section across cycles, translation-only per tile): median local registration error 0.119 um
  (~0.2 px at 0.65 um/px) vs 1.94 um (~3 px) for MIST on colon tissue; the authors note this is a self-consistency
  metric, not accuracy against ground truth. - [Muhlich 2022, DOI](https://doi.org/10.1093/bioinformatics/btac544)
- `[METHOD]` ASHLAR rationale for no warping: with rigid samples and modern stages "almost all of the discrepancy between
  recorded stage positions and true positions can be modeled by translation alone"; it "currently performs only
  rectilinear correction" and assumes equal magnification; each cycle is registered to the FIRST cycle "because each
  successive alignment step incurs additional error". - [Muhlich 2022, DOI](https://doi.org/10.1093/bioinformatics/btac544)
- `[METHOD]` Patterson 2018b uses linear-only registration for same-section stain-to-AF and reserves B-spline for serial
  sections, where it is "often necessary to account for cutting artefacts and complex tissue heterogeneity". -
  [Patterson 2018b, DOI](https://doi.org/10.1021/acs.analchem.8b02885)
- `[METHOD]` Neumann 2021 uses an affine transform for post-IMS AF to IMS pixel map. -
  [Neumann 2021, DOI](https://doi.org/10.1016/j.xpro.2021.100747)
- `[CODE]` palom's model for same-section different-scanner pairs: global affine from ORB keypoints
  (`cv2.estimateAffine2D`, RANSAC, reprojection threshold 5 px, 5000 iterations) on thumbnails, then per-block
  translation from phase correlation; block shifts are filtered with a triangle threshold and outliers replaced using a
  linear-regression fit over high-confidence blocks (`constrain_block_shifts`), i.e. piecewise-affine with a smoothness
  constraint rather than free-form deformation. -
  [palom align.py](https://raw.githubusercontent.com/labsyspharm/palom/main/palom/align.py);
  [palom register.py](https://raw.githubusercontent.com/labsyspharm/palom/main/palom/register.py)
- `[DOC]` palom README: `constrain_shifts()` is needed because block shifts are wrong "usually" in low-contrast
  background regions. - [palom README](https://github.com/labsyspharm/palom)
- `[DOC]` Why purely rigid can be insufficient between instruments: rigid registration "does not correct for any
  differences in optics in the two microscope systems, nor account for stitching artifacts". -
  [10x Genomics guide](https://www.10xgenomics.com/analysis-guides/he-to-xenium-dapi-image-registration-with-fiji)
- `[QUANT]` Guarding against over-warping: MIAAIM chose a 300 px final B-spline control spacing for MSI-to-H&E to avoid
  "unrealistic warping", checked by Jacobian determinants deviating from 1. - [Hess 2026, DOI](https://doi.org/10.1371/journal.pcbi.1014274)
- `[DOC]` elastix manual: start B-spline with a coarse grid and refine stepwise; grid spacing sets "what the locality is
  of the transformation you can model". - [elastix 5.2.0 manual](https://github.com/SuperElastix/elastix/releases/download/5.2.0/elastix-5.2.0-manual.pdf)

### Inferences
- Default for same-section pairs should be rigid/similarity -> affine, with non-linear as an opt-in refinement. Scale and
  shear terms are justified by different scanners / objectives (pixel-size calibration) rather than by tissue change.
- Where residual local error exists it is likely instrument-related (stitching seams, lens distortion) or due to
  coverslipping / matrix removal / washing; a constrained local model (block-wise translation, or B-spline with spacing of
  hundreds of um plus Jacobian / bending-energy checks) matches what published tools do.
- B-spline is most likely harmful when the similarity signal is weak or non-corresponding (DAPI vs AF, ablation marks,
  matrix residue, padding edges): the optimiser can then increase MI by warping non-corresponding texture. This is a
  reasoned inference; the closest evidence is MIAAIM's over-warping control and the weak MI/NGF performance on
  dissimilar modalities in Lu et al.
- Achievable target: ~1-2 um median for brightfield-to-brightfield restained (Lotz), sub-um self-consistency for
  cycle-to-cycle DAPI on one instrument (ASHLAR), and <= 6 um worst case for CyCIF rounds (VALIS).

### Gaps
- No paper found that quantifies degradation from B-spline on same-section multimodal (fluorescence vs brightfield)
  pairs; "B-spline is harmful" is not directly evidenced.
- No landmark-based accuracy for same-section H&E-to-IF from Orion / palom was found in the text read.

## 7. Tissue masking, cropping to foreground and handling different fields of view

### Takeaway
All mature WSI tools compute a tissue mask and restrict feature detection / sampling to it, and crop to the mask
bounding box before the higher-resolution stage; elastix guidance adds mask erosion for artificial edges. Different
fields of view are handled by padding plus an explicit minimum-overlap constraint (CMIF) or by bounding-box cropping
with the translation kept in the transform chain (wsireg).

### Cited Findings
- `[METHOD]` VALIS tissue mask: convert to CAM16-UCS; for brightfield the background colour is the mean LAB of pixels
  with luminosity above the 99th percentile; compute per-pixel Euclidean colour distance to background; Otsu threshold;
  fill contours. The mask is applied "during feature detection and non-rigid registration to focus registration on the
  tissue" and "avoid attempting to align background noise". - [Gatenbee 2023, DOI](https://doi.org/10.1038/s41467-023-40218-9)
- `[METHOD]` VALIS cropping: rigidly warped masks are combined; "The bounding box of this mask is then used to extract
  higher resolution versions of the tissue from each slide", which are re-processed for non-rigid registration. -
  [Gatenbee 2023, DOI](https://doi.org/10.1038/s41467-023-40218-9)
- `[METHOD]` VALIS stresses the rigid stage: "There is an emphasis on acquiring good rigid registration, which in turn
  facilitates accurate non-rigid registration", via preprocessing, normalisation, masking and three rounds of match
  filtering (RANSAC, Tukey, neighbour match filtering); features are BRISK detector + VGG descriptor by default. -
  [Gatenbee 2023, DOI](https://doi.org/10.1038/s41467-023-40218-9)
- `[CODE]` wsireg: `crop_to_mask_bbox` computes the mask bounding box, translates image and mask to it and stores an
  `original_size_transform` to map back; masks may come from arrays, images or GeoJSON shapes. -
  [wsireg reg_image.py](https://raw.githubusercontent.com/NHPatterson/wsireg/master/wsireg/reg_images/reg_image.py)
- `[METHOD]` MIAAIM: Otsu foreground mask after median filtering, morphological clean-up; regions are padded before
  cropping. - [Hess 2026, DOI](https://doi.org/10.1371/journal.pcbi.1014274)
- `[METHOD]` Lotz pre-alignment: centre of mass of both (inverted, dark-background) greyscale images using grey values as
  weights, then exhaustive search over equidistant rotation angles with a rigid NGF registration at each, best angle
  seeds the affine stage. - [Lotz 2023, DOI](https://doi.org/10.1117/1.JMI.10.6.067501)
- `[METHOD]` CMIF: reference image and mask are zero-padded according to (1 - gamma), transformations with less than the
  required overlap fraction are rejected; weight masks for both images are supported; template matching of a small image
  inside a larger one is handled directly. Circular masks were used in the benchmark "to avoid bias from presence or
  absence of the signal contents in the corners". - [Ofverstedt 2022](https://arxiv.org/abs/2106.14699)
- `[DOC]` elastix: fixed mask restricts sampling; moving mask for nonsense values near the ROI; `ErodeMask "true"` for
  artificial edges; error "Could not find enough image samples within reasonable time. Probably the mask is too small". -
  [elastix 5.2.0 manual](https://github.com/SuperElastix/elastix/releases/download/5.2.0/elastix-5.2.0-manual.pdf)
- `[DOC]` palom: block shifts in low-contrast background are unreliable and must be constrained; coarse matching has an
  optional entropy-based `auto_mask` for WSIs. - [palom README](https://github.com/labsyspharm/palom);
  [palom register.py](https://raw.githubusercontent.com/labsyspharm/palom/main/palom/register.py)
- `[SNIPPET]` CODA protocol: registration quality "depends on first calculating the tissue space" (masking removes
  shadows and lines that are not tissue). -
  [CODA protocol part 2](https://www.protocols.io/view/coda-part-2-calculate-registration-on-low-resoluti-dcdk2s4w.pdf)

### Inferences
- A robust front end for mixed canvas sizes is: tissue mask per image (modality specific), crop both to mask bounding
  boxes, initialise by mask / intensity centre of mass plus exhaustive rotation (and flip) search at low resolution,
  then elastix with fixed (and where padding exists, moving) masks and `ErodeMask`.
- For non-rectangular brightfield mosaics the padding must be excluded by a moving-image mask or filled with the
  estimated background colour BEFORE inversion, otherwise the padding border becomes a strong artificial edge (the case
  the elastix manual warns about).
- When one image covers only part of the other (different FOV), mask-centroid initialisation is biased; a global
  search with a minimum-overlap constraint (CMIF style) or feature matching (VALIS / palom style) is the published
  answer.

### Gaps
- No quantitative study found on registration accuracy with vs without tissue masks for same-section multimodal WSI.
- No published tissue-mask method specific to AF or post-IMS AF images was found.

## 8. Multi-channel / multi-metric registration for multiplexed data

### Takeaway
Three patterns exist: pick one reference channel (DNA) and apply its transform to all channels (ASHLAR, VALIS, palom);
compress all channels into a low-dimensional image and use a multi-feature metric (MIAAIM, KNN alpha-MI); or use
elastix multi-image / multi-metric registration with a weighted sum of per-channel metrics. Only the first is
validated at scale.

### Cited Findings
- `[METHOD]` ASHLAR: "We performed stitching and registration only on the reference image channel (typically Hoechst
  33342-stained nuclei)"; corrections are applied to all other channels of the cycle. -
  [Muhlich 2022, DOI](https://doi.org/10.1093/bioinformatics/btac544)
- `[DOC]` elastix supports multi-metric (weighted sum of metrics on the same image pair), multi-image (several fixed /
  moving image pairs, e.g. channels, sharing one transform) and both, via
  `(Registration "MultiMetricMultiResolutionRegistration")` with per-metric pyramids, interpolators, samplers and
  weights; example in the manual combines MI on intensity images with a kappa statistic on segmentations: "The two may
  help each other in getting a better registration compared to only using a single channel". -
  [elastix 5.2.0 manual](https://github.com/SuperElastix/elastix/releases/download/5.2.0/elastix-5.2.0-manual.pdf)
- `[DOC]` elastix `KNNGraphAlphaMutualInformation` with `MultiResolutionRegistrationWithFeatures` estimates alpha-MI over
  multi-feature (multi-channel) inputs with k-nearest-neighbour graphs instead of high-dimensional joint histograms
  (example uses Alpha 0.99). - [elastix 5.2.0 manual](https://github.com/SuperElastix/elastix/releases/download/5.2.0/elastix-5.2.0-manual.pdf)
- `[METHOD]` MIAAIM uses exactly that metric on UMAP embeddings (embedding dimension chosen where cross-entropy reaches
  its asymptote; 15 nearest neighbours; CyCIF subsampled on 10x10 grids for embedding). -
  [Hess 2026, DOI](https://doi.org/10.1371/journal.pcbi.1014274)
- `[QUANT]` MIAAIM vs manual-landmark registration on 30 prostate cores (relative MI): 16 similar (within ~6%), 14
  better (16-95% gain). - [Hess 2026, DOI](https://doi.org/10.1371/journal.pcbi.1014274)
- `[METHOD]` CMIF accepts multichannel inputs because both images are reduced to k categorical labels by k-means over
  their channel vectors. - [Ofverstedt 2022](https://arxiv.org/abs/2106.14699)

### Inferences
- A cheap variant of the representation approach for an elastix pipeline is to reduce a multiplexed image to 1-3
  information-rich planes (PCA / UMAP / k-means label image or a curated max projection of structural markers) and
  either register that single plane or use elastix multi-image registration with one metric per plane.
- A multi-metric combination that matches the stated pain points would be MI on intensity images plus a mask-overlap
  (kappa) term on tissue masks, which the elastix manual explicitly describes for image + segmentation pairs.

### Gaps
- No benchmark found comparing single-channel (DAPI) vs multi-channel / multi-metric elastix registration on CODEX or
  CyCIF data against AF or brightfield.

## 9. Tools for multiplexed / same-section multimodal registration: what each does differently

### Takeaway
Tools split into intensity-based elastix wrappers (wsireg, MIAAIM), feature-based + non-rigid (VALIS, DeeperHistReg),
and correlation-based piecewise methods built for same-section data (ASHLAR, palom). The same-section-specific tools
all use band-pass (Laplacian) filtering plus phase correlation with outlier rejection, not MI and not free-form warps.

### Cited Findings
- `[CODE]` wsireg: elastix (ITKElastix) graph of modalities with composed transforms and a single interpolation;
  preprocessing limited to channel selection, max projection, fixed-gain contrast, uint8, inversion, flips / rotation,
  downsampling, masks, mask-bbox crop and user hooks. - [wsireg docs](https://wsireg.readthedocs.io/en/latest/README.html);
  [wsireg preprocessing.py](https://raw.githubusercontent.com/NHPatterson/wsireg/master/wsireg/parameter_maps/preprocessing.py)
- `[METHOD]` VALIS: stain-agnostic CAM16 preprocessing, tissue masks, BRISK + VGG features, brute-force matching with
  RANSAC / Tukey / neighbour filtering, groupwise rigid ordering by feature similarity, non-rigid (DeepFlow or
  SimpleElastix options) on mask-bbox crops at higher resolution, optional "micro-registration"; reads via Bio-Formats /
  OpenSlide; DAPI recommended for IF. - [Gatenbee 2023, DOI](https://doi.org/10.1038/s41467-023-40218-9)
- `[METHOD]` ASHLAR: simultaneous stitching + cross-cycle registration from raw tiles; Laplacian / LoG filtering, phase
  correlation at 0.1 px precision, permutation-test threshold (99th percentile of NCC from 1000 random non-adjacent tile
  pairs) to reject bad stitching edges, minimum spanning tree, translation limit; later cycles registered to cycle 1;
  requires unstitched tiles; incorporated in MCMICRO. - [Muhlich 2022, DOI](https://doi.org/10.1093/bioinformatics/btac544)
- `[CODE]` palom ("piecewise alignment for layers of mosaics"): built for the same FFPE section imaged with different
  stains / scanners; ORB-feature affine on thumbnails (README default call uses 4000 keypoints) + block-wise phase
  correlation on Laplacian-whitened blocks + shift constraint; hematoxylin / AEC / DAB / grayscale processors for
  brightfield; writes pyramidal OME-TIFF and QC plots. Used with ASHLAR for Orion same-section H&E + IF. -
  [palom README](https://github.com/labsyspharm/palom); [Lin 2023, DOI](https://doi.org/10.1038/s43018-023-00576-1)
- `[METHOD]` MIAAIM: Nextflow / Docker workflow; UMAP compression (HDIprep), elastix with KNN alpha-MI and landmark
  penalty (HDIreg), affine then B-spline with Jacobian-checked grid spacing. - [Hess 2026, DOI](https://doi.org/10.1371/journal.pcbi.1014274)
- `[DOC]` napari-imsmicrolink: landmark / ablation-mark based IMS pixel map to post-IMS microscopy registration only;
  hands over to wsireg for other modalities. - [napari-imsmicrolink README](https://github.com/NHPatterson/napari-imsmicrolink)
- `[METHOD]` DeeperHistReg (and RegWSI, 1st place ACROBAT 2023): preprocessing (resample, pad to same shape, greyscale,
  intensity correction), learned-feature initial alignment (rigid / affine / projective), then non-rigid with B-splines or
  dense displacement fields by instance optimisation; handles up to 200k x 200k via PyVips; designed for consecutive or
  restained brightfield stains. - [Wodzinski 2024, arXiv 2404.14434](https://arxiv.org/abs/2404.14434);
  [RegWSI, arXiv 2404.13108](https://arxiv.org/abs/2404.13108)
- `[SNIPPET]` CODA (Kiemen et al. 2022, Nat Methods 19:1490): nonlinear registration of serial H&E computed on
  low-resolution images after tissue-space masking, then applied to nuclear coordinates. -
  [CODA methodology](https://labs.pathology.jhu.edu/kiemen/coda-3d)
- `[DOC]` CMIF / globalign: GPU FFT-based exhaustive rigid MI search with masks and overlap constraint (PyTorch). -
  [globalign](https://github.com/MIDA-group/globalign)

### Inferences
- The closest published analogue to the stated use case (same section, different scanners / stains, different FOV) is
  palom's recipe: modality-aware channel extraction -> auto inversion -> thumbnail feature affine -> Laplacian-whitened
  block-wise phase correlation with outlier rejection. It can be reproduced in an elastix pipeline as: better
  representation, global / feature initialisation, affine, then a heavily constrained local stage.
- VALIS is the only tool with a published benchmark of preprocessing alternatives, and it argues against plain greyscale
  and CLAHE.

### Gaps
- SPACEc (cite: doi:10.1038/s41467-025-65658-3 per its README), Steinbock and MCMICRO: no registration-specific
  documentation was retrieved beyond MCMICRO's use of ASHLAR; I found no evidence that SPACEc or Steinbock implement
  cross-modality WSI registration, but this was not verified.
- palom default block size and accuracy benchmarks are not documented in the README / files read.
- No head-to-head comparison of wsireg vs VALIS vs palom on same-section multimodal data was found.
