# image2image-reg code review (whole repo, HEAD e1ba99c)

Scope: everything under `src/image2image_reg` and `tests/`, reviewed against the empty tree.
Method: /code-review, Standards axis only (no spec exists). Five parallel reviewers, findings de-duplicated.
Sources: project CLAUDE.md, global CLAUDE.md rules, pyproject ruff config, Fowler smell baseline.
Paths are relative to `src/image2image_reg/` unless stated.
Tags: [V] = reproduced or re-read and confirmed. Untagged = reported by one reviewer with high confidence, not independently re-run.

Test run (main checkout venv, py3.14): 139 passed, 1 failed, 1 skipped.
- FAIL `tests/test_magic.py::test_estimate_translation_rejects_ambiguous_images[random images]` - expects `_ERROR_NO_DETAIL`, code raises `_ERROR_LOW_CONFIDENCE` (test edited in e1ba99c).
- SKIP `test_provenance_methods.py` - `imspy_core` not installed.

---

## Decisions (grilling session, 2026-12-08/09)

| # | Topic | Decision |
|---|---|---|
| Q1/Q9 | Valis | Disable, do not remove. Unregister `valis` + `simple-valis` CLI commands; `ValisReg.__init__` raises unless `I2REG_ENABLE_VALIS=1`. Valis-only findings are FROZEN (not fixed). |
| Q10 | image2image valis dialog | Out of scope here; follow-up F1. |
| Q11 | Shared code | Fix anything elastix reaches; skip what only valis reaches. |
| Q2/Q12 | `preprocessing/` framework | Keep (future migration target). Fix B20 now; leave `mixin.py` spacing and D20 duplication for the migration. Do not deprecate. |
| Q3 | wsireg legacy | Drop wsireg write/convert (`save_to_wsireg`, `as_wsireg`, `elastix/wsireg.py`, `.yaml` config path). Keep reading wsireg JSON transforms (`TransformSequence`, `collate_wsireg_transforms`). |
| Q4/Q14 | Dead code | Public functions/classes: deprecate with koyo `@deprecated("...")`. Whole dead modules: module-level warning on import. Private helpers, constants, aliases, commented-out code, unreachable branches: delete outright. |
| Q13/Q18 | koyo `deprecated` | Fix in koyo first: support bare `@deprecated` and `@deprecated("use X")`, plain `warnings.warn(..., DeprecationWarning, stacklevel=2)`, no global filter mutation, tests in koyo. Follow-up F2. |
| Q15 | Removal | Deprecated items removed in the next minor release. |
| Q5/Q16 | Pixel size 1.0 | 1.0 means "not specified" (1 px = 1 um). Current code behaviour is correct; the comments at workflows/elastix.py:1716, 1783 (and valis) are wrong. Centralise into one helper `pixel_size_is_specified(ps)`. |
| Q17 | Coordinate jitter | Remove the `np.random.uniform(-0.3, 0.3)` jitter (or seed it) as part of B13 so tests can assert exact coordinates. |
| Q6 | Compatibility | Only image2image (and ionglow via it) must keep working; project JSON (`.wsireg` / `.i2reg`) must keep loading. Other public API may change. |
| Q7 | `test_magic` failure | Code is right; update test to expect `_ERROR_LOW_CONFIDENCE` for random images. |
| Q20 | Transitive imports | Declare tqdm, natsort, scipy, matplotlib, tifffile, zarr, pyyaml, click, shapely, dask (no pins). Approved. |
| Q21 | Undeclarable imports | `imspy_core`: lazy import in functions + try/except. `image2image`: keep guarded, never declare. `numba`: import inside deprecated `blend_colors`. |
| Q22 | Pins / unused deps | Drop `tabulate`. Keep `polars[pandas]`. Keep `itk`, `itk-elastix`, `networkx` exact pins with a one-line reason comment each. |
| Q23 | Valis in dedup batches | Move shared logic into `Workflow` / `_common.py` / shared helpers and switch only elastix code over. ValisReg and `cli/valis.py` keep their own copies untouched; remaining elastix-vs-valis duplication is FROZEN. |

## Progress (2026-12-09)

| Batch | Status | Commits |
|---|---|---|
| 1 Delete outright | Done | 920d6c1 |
| 2 Bugs + tests | Done (+ follow-ups 2b) | 1ad9dbd, 5abbcc5, b98ccfc, 0c7d445, 959d4a3 |
| 3 Disable valis | Done | 7b4b954 |
| 4 Deprecations | BLOCKED on koyo release - patch ready: scratchpad `koyo/koyo-deprecated-message.patch` (adds `@deprecated("msg")`; koyo v0.4.0 already restores warning filters) | - |
| 5 Workflow + CLI dedup | Done, except WriteOptions dataclass (skipped: batch 2 tests pin worker signatures) | 515d757, c2d12f8 |
| 6 Transform + preset dedup | Done, except D21 `_sitk_to_numpy` (semantics differ) | 5d5dbde, e58d8a4 |
| 7 Dependencies | Done (koyo bump waits for batch 4) | 20d38a0 |

Tests: 140 -> 365 (364 passed, 1 skipped - imspy_core not installed). The test_magic failure is fixed.

Open decisions / known remaining issues
- O1 `TransformSequence.transform_iterator` order: within one registration, maps are applied in ascending order, but elastix/transformix composes them the other way round. Synthetic check vs transformix: max diff 0.98 px (rigid+affine), 1.73 px (rigid+nl); reversed order gives 0.0. Fixing changes output of existing projects. Fixed (2026-12-09): maps of one registration share an index (in-session too) and are composed like transformix; `insert` keeps the inserted groups; `.elastix.json` export is written in composition order. Existing multi-stage projects export slightly differently (now matching elastix). Old `.elastix.json` exports keep their old result. Test: `tests/test_transform_order.py`.
- O2 Behaviour changes made in batch 2 (intended, flagged): `compute_affine_bound` no longer pads non-square, non-rotated affine canvases to a square; merged images keep their dtype unless as_uint8 is set; `-M auto` with a non dark/light preset resolves to "I2RegPreprocessor"; `preprocess` CLI exits 1 on any failed project.
- O3 Fixed (95d7383): `load_from_i2reg` fills in legacy keys like `from_path`. Was: `load_from_i2reg` re-reads the config and still requires `pairwise` (old configs without it fail).
- O4 Fixed (b79068d): renames are applied to cache/transformation files and the registered config on the next `save()`. Was: Elastix rename re-keys in-memory state but not transformation file names on disk / inner keys (`initial-<old>`), so renaming a registered modality cannot reload its transforms.
- O5 Fixed (731b94e). Was: `Registration.from_name` rejects hyphenated presets (`nl-reduced`) that `Registration[...]` accepts.
- O6 Fixed (b2e542f): original-size transform only applied with the modality's own crop; stored transform no longer erased. Was: Not-registered export: crop from an edge-only `target_preprocessing` override gets the original-size transform without a crop transform; missing cache sets `original_size_transforms[key] = None`.
- O7 Fixed (49e6ee7): `is_registered` requires paths; gates use new `registration_pending`. Was: `is_registered` stays True for projects with no registration paths (write/export gate on it); `register()` now raises instead.

## Plan (PR-sized batches, in order)

1. Delete-outright pass (no koyo needed): commented-out code (elastix/transform_utils.py ~150 lines, transform_sequence.py:820-873, workflows/elastix.py `_generate_overlap_debug_image_for_modality` body), unreachable branches (`prep_func` branch of `_transform_write_image`, discarded `_find_not_registered_modalities()` call, `if not group_by` checks), private dead helpers (`__preprocess_image`, `_inverse_composite_transform`), unused constants/aliases (`SITK_TO_NP_DTYPE`, `NUMERIC_ELX_PARAMETERS`, `ELX_LINEAR_TRANSFORMS`, `OLD_TO_NEW_MAP`, `enums.ArrayLike`, `_typing.AttachedImageDict`), `cli/elastix.is_valis`, unused params (`delay`, `imported_transforms`, `is_rgb`, `cli(extra_args)`; check image2image before dropping `preprocess_preview(valis=)`).
2. Bugs + regression tests: B1-B18, B20, and the elastix-reachable medium/low items in section 2; B8 maps to `-q`=ERROR, default=INFO, `-v`=DEBUG, `-vv`/`--debug`=TRACE; `test_magic` fix. Skip FROZEN items.
3. Disable valis (Q9).
4. koyo `deprecated` fix + release, bump `koyo>=0.4.1`, then deprecate public dead code (section 4) and wsireg writers; module-level warnings for `elastix/wsireg.py`, `utils/affine.py`, `valis/matcher.py`. Do not deprecate `preprocessing/`.
5. Workflow + CLI dedup: D1-D5, D7-D10; write-options object (Data Clumps smell); `pixel_size_is_specified` helper (Q16).
6. Transform + preset dedup: D11 (elastix side), D13-D19.
7. Dependencies (Q20-Q22).

FROZEN (valis-only, not fixed while valis is disabled): B7, B19, B21, D6, D12; valis side of D1, D2, D3, D8, D9, D11 (Q23); workflows/valis.py items in section 2 (`from_path`, `get_channel_kws`, `write()`/micro-registration); valis/detect.py, valis/preprocessing.py, valis/transform.py, valis/slide_io.py items; cli/valis.py items (error handling, `VIPS_CONCURRENCY`), `simple_valis.py` help text; `opencv-python` vs contrib.

Follow-ups outside this repo
- F1 image2image: hide/guard the valis dialog (`dialog_valis.py`) while valis is disabled.
- F2 koyo: `deprecated` decorator fix (Q18), release 0.4.1.

---

## 1. Bugs - high

| # | Where | Problem | Failure |
|---|---|---|---|
| B1 [V] | workflows/elastix.py:2238-2271 | `_determine_attachment` returns `(attach_to_name, True)`; caller passes `attachment_modality=True` into `_prepare_transform` | any merge group containing an attachment image crashes (`True.name`) |
| B2 | workflows/elastix.py:2054-2084 | original-size transform appended twice for cropped non-registered modality with `to_original_size=True` | cropped reference / non-registered image exported shifted by crop offset |
| B3 [V] | workflows/elastix.py:2257-2265 | `channel_ids` / `as_uint_all` only appended when `modality.export` is set, so lists misalign with `sub_images`; `all([])` is True | wrong channel ids per merged image; merges silently written uint8 by default |
| B4 | workflows/elastix.py:1448-1454 | `_transform_write_merge_images` returns a list but `write()` does `paths.append(...)` | nested list in returned paths |
| B5 | workflows/elastix.py:121-123, 952-959 | `is_registered` is `all([])` -> True with no registration paths | `register()` says "already registered"; the "no registration paths" error is unreachable |
| B6 | workflows/elastix.py:1738, 1805 | `file.read_bytes()` on a `str` (attachment files stored as str, _base.py:672) when `transform_seq is None`; copied file also not added to `paths` | shapes/points attached to an unregistered reference crash with AttributeError |
| B7 [V] | cli/valis.py:469-482, 630-643 | outer-parallel worker tuples omit `n_parallel`; every later arg shifts by one | `i2reg valis export -p a -p b -j 2 -O` opens viewer, never overwrites |
| B8 [V] | cli/__init__.py:100 | `min(0.2, verbosity) * 10` | `-v/-vvv/--debug` all = INFO; `--quiet` -> level 0 = TRACE (most verbose) |
| B9 [V] | models/preprocessing.py:116-126 | maps aliases to `ImageType("DARK")`/`("LIGHT")` but enum values are "FL"/"BF" | `Preprocessing(image_type="dark")` raises ValidationError |
| B10 | cli/_common.py:330-336 + workflows/_base.py:364 | resolved method overwritten with raw `"auto"` by `auto_add_modality(..., method=method)` | default `i2reg valis add-image -M auto` stores unusable method ("Preprocessor auto not found") |
| B11 | elastix/registration_utils.py:95-104 + elastix/registration.py:45-56 | custom parameter files: str path -> `.value` on dict; "-" replaced with "_" before `Path.exists()`; `Path` objects silently dropped | custom params unusable / elastix runs with zero parameter maps |
| B12 | elastix/transform.py:690-709 | with `clip="remove"`, emptied rings hit `continue` and keep source-space coords; Point branch does `x[0]` on empty array | out-of-image rings written untransformed; IndexError for points |
| B13 [V] | utils/transform_utils.py:115-116, 122 | `xx - 1`, `yy - 1` when reading back coordinate image; writer stores at `[y, x]` with no +1. Also adds random +-0.3 px jitter | -1 px shift on all "as image" point/shape transforms; output non-deterministic between runs |
| B14 | utils/transform_utils.py:178-188 | MultiPolygon branch never increments `n` | consecutive MultiPolygon + next feature merged into one with wrong properties |
| B15 | utils/transform_utils.py:165-175, 262-271 | each polygon ring gets its own index; holes become separate groups | polygon with a hole -> IndexError in `_convert_df_to_geojson` |
| B16 | utils/transform_utils.py:288-298 | make_valid loop calls `Polygon(shape)` on every geometry type | one Point in the collection disables geometry fixing for all features |
| B17 | utils/transform_utils.py:120 | fallback `failed_mask` has `len(values)` (0) entries | wrong-length mask used at elastix/transform.py:131 |
| B18 [V] | utils/utilities.py:90-95 | `_exclude` path sets `channel_indices` but returns `(False, kwargs)` | `exclude_brightfield` settings never applied (models/preprocessing.py:442) |
| B19 | utils/preprocessing.py:880-883 | `preprocess_preview_valis` returns bare array for some methods, `(array, resolution)` for others | image2image dialog_valis.py receives a tuple |
| B20 | preprocessing/utilities.py:220-224 | `estimate_k` uses unimported `cluster`; NameError swallowed by `except Exception` | `stain_flattener(n_colors<=0)` fails later with IndexError |
| B21 | valis/transform.py:317 | error message uses `ref_slide.src_f` (None when no reference) | AttributeError instead of intended error |

## 2. Bugs - medium / low

Workflows / wrapper
- workflows/elastix.py:462, 515-524 - `_find_edge_by_edge` returns bare `None`, caller unpacks two values -> TypeError instead of warning; :431 can KeyError first.
- workflows/elastix.py:590, 667, 676 - `add_registration_path(transform="rigid")` iterates characters -> `Registration.from_name("r")` raises; validation at 676 inverted.
- workflows/valis.py:82-107, 181 - `from_path(raise_on_error: bool)` passes True/False as `on_error`; `True != "raise"` so missing paths only warn and are never resolved. Missing config -> `cls(**None)` TypeError. `config_path.exists()` checked twice.
- workflows/_base.py:271-296, 462-501 - ValisReg does not override rename/remove: `_reference` keeps old name -> `reference` raises. Rename/remove never update `merge_modalities`; elastix rename does not re-key `transformations`, `original_size_transforms`, `preprocessed_cache`; `_remove_modality` does not rebuild `transform_path_map`.
- workflows/_base.py:440-441 - `add_modality(transform_mask=True)` default overrides user `Preprocessing(transform_mask=False)`.
- workflows/elastix.py:1433-1444, 2191-2194 - `fmt` not passed to `_export_attachment_images`; `"ome-tiff-by-tile"` accepted by `WriterMode` but rejected after work is queued; "sitk"/"ome-zarr" fail.
- workflows/elastix.py:1500 - not-registered loop gated on `reg_modality_list` instead of `not_reg_modality_list`.
- workflows/elastix.py:1930-1945 - any KeyError (e.g. missing preprocessed cache) silently exports a registered modality as not-registered.
- workflows/valis.py:1005 - `modality.preprocessing.to_valis()` when preprocessing is None (e.g. after `from_wsireg`) -> AttributeError.
- workflows/valis.py:473-475, 493-549 - micro-registration failure swallowed and flag flipped; `write()` ignores `fmt`, `write_not_registered`, `write_merged`, `remove_merged`, `to_original_size`, `n_parallel`.
- workflows/merge.py:64 - returns last input path, not the merged output; `fmt`, `overwrite` ignored.
- wrapper.py:384-387 - `load_cache` overwrites the edge-override preprocessing with modality-level preprocessing -> mask/hash computed from wrong settings.

Elastix transforms
- elastix/transform_sequence.py:491-517, 595-602 - cached inverse/reverse composites never invalidated by `append`/`insert`/`add_transforms` (repro: stale result after append).
- elastix/transform_sequence.py:209-249 - `set_output_spacing`/`set_output_size` rebuild resampler without `inverse`, silently reverting `set_inverse(True)`.
- elastix/transform_sequence.py:242-247, 334-335 + workflows/elastix.py:2001 - `Transform` stores caller dict uncopied; `set_output_spacing` mutates it but not `output_spacing` attribute -> serialized `original_size_transforms` config mutated.
- elastix/transform_utils.py:51-87 - `compute_affine_bound` unpacks (w,h) but passes to function expecting (h,w) -> non-square rotated images cropped (affects i2r affine / `preprocessing.affine`).
- elastix/transform_sequence.py:573-593 - within-group reversal undone by `sorted(composite_index)`; disagrees with `collate_wsireg_transforms` on the same JSON.
- elastix/transform_sequence.py:109-182 - `transform_points(inverse=True)` uses reversed forward transforms, not the true inverse (no callers; latent public API bug).
- elastix/transform_sequence.py:251-303 - `as_array` raises on CompositeTransform; px+yx applies spacing in wrong order (no callers).
- elastix/transform_sequence.py:440, 554-557 - `TransformSequence([t])` with no index -> TypeError; setter appends instead of replacing.
- elastix/transform.py:201-215 - hard-coded `set_output_spacing((0.163, 0.163))` mutates caller's sequence (debug leftover; latent, as_image path).
- elastix/transform_utils.py:375-397 - `int()` truncation and crop bbox treated as physical units while `BoundingBox.to_mask` treats it as pixels -> wrong crop when pixel_size != 1.
- elastix/transform.py:460-465 - unknown suffix writes nothing but returns path (valis version raises).
- elastix/transform.py:498 - return value of `_get_clip_func` discarded.
- elastix/transform_utils.py:807-812, 960 - `generate_affine_flip_transform` UnboundLocalError for flip not in h/v; generators call `SetSpacing` on caller's image.
- elastix/transform_utils.py:871 - `prepare_wsireg_transform_data(None)` UnboundLocalError.
- elastix/convert.py:46-53, 83-85, 143 - similarity emits EulerTransform with 4 params; domain set in pixels; BSpline branch passes wrong type.
- elastix/visuals.py:279-305 - "through" arrows drawn after the loop, only for last path.
- elastix/figures.py:87 - `suppress(Exception)` hides parse failures (caller suppresses again).

Valis / preprocessing / utils
- valis/detect.py (import time) - builds `cv2.BRISK_create()` / `cv2.xfeatures2d.*` at import -> AttributeError on plain opencv-python (declared dep is not contrib).
- valis/detect.py:113-142 - only `kp_detector` given -> `self.kp_descriptor` stays None -> crash; `mask` ignored; shared cv2 default objects.
- valis/preprocessing.py:84-90 - fallback index from `fg_regions` used on `feature_regions` -> wrong region / IndexError.
- valis/transform.py:592, 657-680 - non-list geojson written untransformed; MultiPoint/LineString pass through untransformed (elastix copy has MultiPoint).
- valis/transform.py:60, 97, 115 - full-res int32 index image (~10 GB for 50k x 50k); `crop` ignored when ref slide exists; `silent` unused.
- valis/transform.py:490 - tqdm wraps `paths` but loop iterates `paths` -> bar never advances.
- valis/slide_io.py:20 - mutates global `CONFIG.split_rgb`.
- utils/preprocessing.py:744-753 - `preprocess()` mutates caller's `Preprocessing` (GUI state changes on preview).
- utils/preprocessing.py:756-764 - repeats 435-443 then calls `preprocess_intensity`, so the work runs twice.
- preprocessing/mixin.py:34, 61 - RGB/multichannel spacing branches look swapped; numpy input drops pixel_size.
- utils/utilities.py:41-43 - `make_new_name` substring replace ("HE2" with ref "HE" -> "2_to_HE").

CLI / models
- cli/elastix.py:697/705, 978/987 - `-O` used by both `--no_original_size` and `--overwrite`; parser picks overwrite.
- cli/elastix.py:127-136 - `--name/-n` declared twice in `new_cmd` (click warns).
- cli/elastix.py:572-596 - `attach-shape -s` pixel size accepted, printed, never passed.
- cli: error handling inconsistent - `_export` catches only ValueError (elastix:1222); outer-parallel branches have none; valis `register_runner` try/except commented out (489-509) so `errors` never filled; valis export of unregistered project exits 0; `update_runner` hides validation failure with `suppress(ValueError)`.
- cli/elastix.py:487 checks `paths` instead of `names`; :1517 `and` vs `or`, glob typo `*.ome.iff`.
- cli/elastix.py:678 - `preprocess_runner` gives every outer worker full `n_parallel` -> n^2 processes.
- cli/_common.py `get_preprocessing` - AttributeError when `pre` is None and `method` set.
- cli: stale/wrong help text - "-W/--overwrite" x8 (now -O), -P/-S swapped in add-path, "-M/--method" shown for elastix, `write_attached` labelled "Write not-registered", "Don't clear" labels x10, `clear --all` skips final/overlap, simple_valis help inverted on `--no_*` flags, `final_cmd` has `gzip` param with no option.
- models/preprocessing.py:331-353 + models/modality.py:69-77 - `as_wsireg` loses `crop_bbox` (renamed then popped); `model_dump()` first means `Preprocessing.to_dict(as_wsireg)` never runs -> `save_to_wsireg` writes non-wsireg keys and raw enum.
- models/preprocessing.py:208-211 - field serializer annotated `-> list` but returns dict -> PydanticSerializationUnexpectedValue on every dump (hidden by pytest `filterwarnings=ignore`); makes 318-327 dead.
- models/preprocessing.py:363-377 - `select_channel(s)` TypeError when `channel_names` is None (called from image2image `_dialog_wsi.py`).
- models/bbox.py:41-49, 70-80, 112 - single polygon as point list becomes N one-point polygons; `Polygon.to_mask` ignores dtype/value; docstring says yx, code uses xy; key typo `"X:"`.
- models: `pixel_size` accepts 0/negative; `output_pixel_size` invalid -> None silently; `Export` no length check channel_names/colors vs channel_ids; `.dict()` (pydantic v1); `rotate_counter_clockwise` not normalized below -360.
- constants.py:11-38 - `SITK_TO_NP_DTYPE` wrong for ComplexFloat64 and VectorUInt* (also unused).

## 3. Duplication

Workflow layer (ElastixReg vs ValisReg - base class holds `NotImplementedError` instead of shared code)
- D1 `from_path`, `load_from_i2reg`/`load_from_i2valis`, `save`, common part of `_get_config` - near-copies, already diverged (bugs above). Extension should be `cls.EXTENSION`; `save` ignores base `write_config`/`read_config`.
- D2 `print_summary` (elastix 185-253 / valis 188-229), `validate` path-check + result blocks; elastix `validate` repeats `validate_paths`.
- D3 `_export_attachment_shapes` vs `_export_attachment_points` - near-copies inside elastix (1695-1827, catch different exceptions) and inside valis (580-636, wrong log label).
- D4 _base.py `auto_add_attachment_*` validation x3, `add_attachment_geojson`/`add_attachment_points`, `_add_geojson_set`/`_add_points_set` (copy-pasted docstrings), loaders 841-859.
- D5 elastix.py internals - initial-transform -> TransformSequence (493-497 / 819-823); identity TransformSequence x3 (2093-2138); original-size append x2; target/through/source blocks; 3 `export_transforms` loops; `is_registered` / `check_registration` / `_check_if_all_registered`; "glob, delete, rmdir" in `clear()` x10.
- D6 workflows/valis.py `valis_registration` (848-991) duplicates `ValisReg.register`.

CLI
- D7 outer-parallel vs serial dispatch block x5 (cli/elastix.py:675, 832, 1101; cli/valis.py:464, 624) - root cause of B7. Extract one helper taking a worker + kwargs.
- D8 elastix vs valis CLI: register/export runners same shape; `write_attached` normalisation verbatim; clear commands near-copies; `ElastixReg.from_path if not valis else ValisReg.from_path` x9.
- D9 options that belong in `_common.py`: `--merge`, `--cache`, `--auto`, `-m/--modality`, `-P/--preprocessing`, `-S/--suffix`, `-R/--recursive`, `--source_dir` (different short flags `-s`/`-i`); `image_`, `write_`, `output_dir_current_` re-declared; `attach_points_` == `attach_shapes_` (points help says GeoJSON); merge.py uses image2image-io `overwrite_` (`-W`) and `fmt_` instead of local (`-O`). `VIPS_CONCURRENCY` set x3; `open_in_viewer` imported from cli.elastix.
- D10 `__main__.py:16-18` duplicates freeze_support/spawn setup in `cli.main`.

Transforms
- D11 elastix/transform.py vs valis/transform.py - parallel APIs (`transform_points*`, `_transform_points_df`, `_transform_geojson_features*`, suffix writer block) already drifted (MultiPoint, unknown-suffix behaviour). Inside elastix/transform.py, group loop at 409-443 vs 586-616.
- D12 valis/transform.py - ref-slide setup x2, get_slide+exists x5, `transform_registered_image`/`transform_attached_image` share ~30 lines; `get_valis_registrar` vs `_alt`.
- D13 resampler setup x3 (transform_sequence.py:189-207, transform_utils.py:23-40, 887-897); `make_composite_itk` vs `_build_composite_transform`; wsireg chain re-implements `Transform(tform)(image)`.
- D14 elastix/transform_utils.py - `generate_rigid_translation_transform_alt4` verbatim copy of non-alt; shared preamble x7; `transform_image_to_sitk` vs `transform_image_itkelx_to_sitk`.
- D15 wrapper.py:157 `_resample_mask_to_image` verbatim copy of elastix/registration_utils.py:144.
- D16 elastix/figures.py:86-98 vs elastix/registration.py:13-41 - two elastix param-file parsers.

Presets / models
- D17 elastix/registration_map.py - 17 presets repeat 25 identical keys (~700 lines removable with base + overrides); derived presets use shallow `.copy()` (shared lists).
- D18 elastix/transformation_map.py - BASE_RIGID/TRANSLATION/AFFINE near-copies, inconsistent Spacing.
- D19 models/preprocessing.py - `he` == `brightfield` verbatim; 7 factories repeat the same body; alias logic duplicated with cli `get_preprocessing`; Export's 3 validators near-identical.

Preprocessing
- D20 two preprocessing stacks: `preprocessing/` (step/workflow/mixin/utilities, ~900 lines, test-only) vs live `utils/preprocessing.py`. Overlapping ops: grayscale x3, MIP x3, contrast enhance, invert x3, optical density x2, "/255 if integer" x6 with inconsistent conditions.
- D21 `preprocess_preview_valis` near-copy of `preprocess_preview` (diverged: no `is_rgb`); `_sitk_to_numpy`/`_numpy_to_sitk` vs preprocessing/convert.py; elastix/transform.py `resize_image` degraded copy of utils/preprocessing.py:132.

## 4. Dead code (grep-checked across src, tests, image2image, ionglow)

- elastix/wsireg.py (whole module); elastix/convert.py `convert_to_dict`, `*_itk2d_to_dict`, `get_elastix_transforms`; registration_utils `pmap_dict_to_sitk`, `pmap_dict_to_json`, `parameter_to_itk_pobj`; registration_map `OLD_TO_NEW_MAP`; visuals `draw_registration_nodes`.
- elastix/transform_utils.py - `resample`, `resample_to_fixed`, `compute_affine_bound_for_image`, `calculate_center_of_rotation`, `affine_to_itk_affine2`, `prepare_tform_dict`, `transform_2d_image_itkelx`, `transform_image_to_sitk`, `transform_image_itkelx_to_sitk`, `generate_rigid_translation_transform_alt2/3/4`, `affine_to_euler2d`, `translation_to_euler2d`, `affine_to_sitk_affine`, ~150 lines commented code.
- elastix/transform.py - `transform_vertices_df`, `transform_images_debug_for_pyramid` (also broken); transform_sequence `reverse_inverse_final_transform`, `_inverse_composite_transform`, `delay` arg, commented 820-873.
- workflows/elastix.py - `save_to_wsireg`, `__preprocess_image`, `_generate_overlap_debug_image_for_modality` (commented out), empty `load_from_wsireg` + `.yaml` branch, `prep_func` branch, discarded `_find_not_registered_modalities()` call.
- valis/matcher.py (all 1009 lines) and valis/slide_io.py `Image2ImageSlideReader` - both listed in CLAUDE.md as key abstractions.
- preprocessing/step.py, workflow.py, mixin.py, utilities.py - test-only.
- utils/affine.py - stale copy of image2image's (half-pixel off centre, opposite flip naming).
- utils/preprocessing.py - `sitk_vect_to_gs`, `clip_intensity`, `norm_and_adjust`, `median_filter`, `remove_background_rolling_ball`, `denoise_general`, `nlmeans_filter`, `compute_mask_to_bbox`; unused params `imported_transforms`, `valis`, `is_rgb`.
- preprocessing/convert.py `numpy_view_to_sitk_image` (also broken); preprocessing/utilities.py `create_edges_mask`.
- utils/visuals.py `color_multichannel`, `blend_colors` (broken, only numba user), `create_overlap_img`, `crop_overlap_img`.
- valis/utilities.py `get_image_files`, `order_distance_matrix`, `get_max_image_dimensions` (w/h swapped), `get_image_name`, `get_valis_registrar`.
- cli/elastix.py `is_valis`; `Modality.auto_set_preprocessing`; constants `SITK_TO_NP_DTYPE`, `NUMERIC_ELX_PARAMETERS`, `ELX_LINEAR_TRANSFORMS`; `enums.ArrayLike`; `_typing.AttachedImageDict`; `cli()` `extra_args`.
- Keep (used externally by image2image): `tiles.resample_region`, `visuals.draw_workflow`, `preprocess_preview_valis`.

## 5. Dependencies / packaging (standards: pyproject + ecosystem registry)

- Undeclared runtime imports: `imspy_core` (provenance_methods.py top-level, registered as entry point), `image2image` (cli/elastix.py:1514), `valis`/`fastcluster` (extra commented out, typo `[F`, conflicts with `numpy>=2`), numba, shapely, natsort, dask, tqdm, matplotlib, scipy, tifffile, zarr, pyyaml, click (transitive only).
- Declared but unused: `tabulate`, `polars[pandas]` extra.
- Exact pins `itk==5.4.0`, `itk-elastix==0.19.2`, `networkx==3.4.0` (networkx only for plotting) - resolver conflicts downstream.
- `opencv-python` declared but code needs contrib (`xfeatures2d`).
- valis/ package partly unimportable without valis-wsi (preprocessing, slide_io, matcher top-level imports) while the CLI exposes valis commands.
- utils/_test.py ships in the wheel, resolves `tests/_test_data` relative to src (breaks non-editable install); `CleanupMixin` broken (`tempfile.tempdir` None, hard-coded "autoims").
- `platformdirs` dev-only, so segfault handler path never active in production.

## 6. Smells (judgement calls)

- Data Clumps / Shotgun Surgery - ~18 write options travel decorator -> cmd -> runner -> print_parameters -> tuple -> worker -> `obj.write`, in both CLIs (B7 is the symptom). Bundle into one options object.
- Resolved (Q16): `is_px = source_pixel_size != 1.0` (elastix/transform.py:391, 496; valis/transform.py:480, 573) is correct - 1.0 means "pixel size not specified". Fix the contradicting comments and centralise the check in one helper.
- Primitive Obsession - untyped attachment dicts `{"files","pixel_size","attach_to"}` and registration-node dicts (root of str vs Path bug B6).
- Refused Bequest - subclass signatures diverge from base (`raise_on_error` vs `on_error`, `save()` no kwargs); base `preview` silently no-op while others raise.
- Repeated Switches - `valis: bool` threaded through shared runners; layout if-chain in elastix/visuals.py:162-181.
- Mysterious Name - `registration_map` vs `transformation_map` (docstring wrong); `_alt*` generators; `from_wsireg`/`to_valis`/`to_i2reg`/`from_valis`; preset `mip` returns `dapi()`; `outout_dir`; `_is_being_registered` double negative; `find_index_of_registration_path` docstring says "Remove".
- Middle Man - `transform_plane`, `json_to_pmap_dict`, `transform_points_df`.
- Speculative Generality - `MULTIPLIER = 1`; `_filter_transform_coordinate_image` only logs; `simple-valis` command group duplicates `valis`.
- Surprising mutation - `Registration.__deepcopy__` returns str; step registry keeps singleton instances with state.
- Standards - missing/wrong return annotations (`has_attachments` returns list as bool, `transform_valis`, `update_registration_path`, `auto_add_merge_modalities`, `draw_workflow`, `resize_image`); `print()` calls in preprocessing/utilities.py:303 and matcher.py; emoji in error strings.

## 7. Tests

- Untested: `ValisReg` and all of `valis/`; attachment shape/point export and geojson transforms (why B6, B12-B17 survive); workflows/merge.py, workflows/transform.py; production `utils/preprocessing.preprocess_intensity` (tests mostly cover the dead `preprocessing/` stack).
- Weak: most `test_register_*` only assert `is_registered` + a tiff exists, no accuracy check.
- Fragile: `test_cli_merge*` use `os.system("i2reg ...")` (PATH-dependent, opaque failures); `test_transform_sequence.py:29, 43` loop over `get_test_files()` which returns `[]` silently -> zero assertions if data missing.
- pytest `filterwarnings = ["ignore"]` hides real warnings (e.g. pydantic serializer bug).

---

## Spec

Skipped - no spec exists for this repo.

Summary: Standards ~21 high + ~60 medium/low bugs, 21 duplication clusters, large dead-code surface (worst: B1/B3 merge export, B7 CLI arg shift, B13 -1 px coordinate shift). Spec: not run.

---

## Second /code-review pass (after transform-order fixes)

- Fixed: export channel names reduced to channel ids (f2f624b); GeoJSON clipped-exterior polygons dropped per feature (da8d528); not-registered export skips a failing modality (c6b331f); Registration enum stored by name so saved configs reload (b893d5a); export re-raises under DEV_MODE (d7136bb).
- Not reproducible: mpire `imap` after `with` (pool restarts); rename A->B->C leaving stale names.
- No change: `-M auto` (presets define no method; I2RegPreprocessor default is O2/B10 fix).
- numba declared as a direct dependency, `numba>=0.60` (0075114).
- Left as is (user decision): `register -x` (`--no_original_size`) vs `-X` (`--max_registration_pixels`).
