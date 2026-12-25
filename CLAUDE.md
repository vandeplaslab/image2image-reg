# image2image-reg
Registers whole-slide images with elastix or Valis, from preprocessing through transform export.

## Role in ecosystem
Registration engine for the image2image app.
Internal deps: image2image-io, koyo (imported, undeclared: image2image)
Depended on by: image2image (imported, undeclared: image2image-io, ionglow)

## Key abstractions
- `workflows/elastix.ElastixReg`, `workflows/valis.ValisReg` (base `workflows/_base.Workflow`)
- Valis is backed by the `image2image-valis` package (`valis` extra): `ValisReg` raises and the valis CLI commands are
  hidden when it is not installed; `valis/utilities.py` maps the image2image-reg options onto its `Settings`
- `workflows/serial` - headless registration of serial sections to a reference (`register_serial_sections`)
- `models/` — `Modality`, `Preprocessing`, `Export`, `BoundingBox` / `Polygon`
- `elastix/registration.Registration` — parameter-model enum; `elastix/transform_sequence` (`Transform`, `TransformSequence`)
- `preprocessing/` — `Preprocessor` steps and `workflow.Workflow`
- `valis/` — option mapping (`utilities.py`) and transforms of images, points and shapes (`transform.py`)
- `cli/` — elastix, valis, merge commands

## Do not re-explain
When working in this repo, assume familiarity with: image2image, image2image-io, koyo
