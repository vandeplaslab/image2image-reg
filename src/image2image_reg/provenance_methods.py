"""Methods-section descriptions of image2image-reg steps (see `imspy_core.provenance.methods`)."""

from __future__ import annotations

import typing as ty

if ty.TYPE_CHECKING:
    from imspy_core.provenance.methods import Describer, MethodContext

# imspy-core is optional: it loads this module through its entry point, so runtime imports are done lazily.

TRANSFORMS = {
    "EulerTransform": "rigid (Euler) transform",
    "SimilarityTransform": "similarity transform",
    "AffineTransform": "affine transform",
    "BSplineTransform": "B-spline transform",
}
METRICS = {
    "AdvancedMattesMutualInformation": "Mattes mutual information",
    "AdvancedMeanSquares": "mean squares",
    "AdvancedNormalizedCorrelation": "normalized correlation",
}


def _software(ctx: MethodContext) -> str:
    software = ctx.software()
    if not software or software == "i2reg":
        version = ctx.version("image2image-reg")
        software = f"image2image-reg {version}" if version else "image2image-reg"
    elastix = ctx.version("itk-elastix")
    return f"{software} (itk-elastix {elastix})" if elastix else software


def _parameter_map(name: str) -> str:
    """Describe a default elastix parameter map by its transform, metric, resolutions and iterations."""
    from image2image_reg.elastix.registration_map import DEFAULT_REGISTRATION_PARAMETERS_MAP

    pmap = DEFAULT_REGISTRATION_PARAMETERS_MAP.get(name)
    if pmap is None:
        return f"'{name}'"
    transform = pmap["Transform"][0]
    parts = [TRANSFORMS.get(transform, transform), METRICS.get(pmap["Metric"][0], pmap["Metric"][0]) + " metric"]
    if "FinalGridSpacingInPhysicalUnits" in pmap:
        parts.append(f"final grid spacing {pmap['FinalGridSpacingInPhysicalUnits'][0]} physical units")
    parts.append(f"{pmap['NumberOfResolutions'][0]} resolution levels")
    parts.append(f"at most {pmap['MaximumNumberOfIterations'][0]} iterations")
    return f"'{name}' ({', '.join(parts)})"


def describe_add_path(ctx: MethodContext) -> str | None:
    """Describe `i2reg elastix add-path`: source, target, intermediate image and chained parameter maps."""
    from imspy_core.provenance.methods import join_words

    source, target = ctx.param("source"), ctx.param("target")
    registrations = ctx.values("registration")
    if not source or not target or not registrations:
        return None
    through = ctx.param("through")
    via = f" through the intermediate image '{through}'" if through else ""
    maps = [_parameter_map(name) for name in registrations]
    label = "parameter map" if len(maps) == 1 else "parameter maps"
    text = f"The '{source}' image was registered to the '{target}' image{via} with the elastix {label}"
    text += f" {join_words(maps)}"
    if len(maps) > 1:
        text += ", applied in sequence"
    presets = []
    for role, name in (("source", source), ("target", target)):
        preset = (ctx.param(f"{role}_preprocessing") or "none").lower()
        if preset != "none":
            presets.append(f"the '{preset}' pre-processing preset for '{name}'")
    if presets:
        text += f", with {join_words(presets)}"
    return f"{text}, using {_software(ctx)}."


def _registration_pixel_size(ctx: MethodContext) -> float | None:
    """Return the `--registration_pixel_size` of a step, or None when it registered at native resolution."""
    from image2image_reg.constants import DEFAULT_REGISTRATION_PIXEL_SIZE

    value = ctx.param("registration_pixel_size")
    if value is None or value.strip().lower() in ("none", "null"):
        return None
    try:
        return float(value)
    except ValueError:  # the flag was given without a value
        return DEFAULT_REGISTRATION_PIXEL_SIZE


def describe_register(ctx: MethodContext) -> str:
    """Describe `i2reg elastix register`: running the registration paths of a project."""
    from imspy_core.provenance.methods import join_words, short_name

    projects = [short_name(value) for value in ctx.values("project_dir")]
    scope = f" '{join_words(projects)}'" if projects else ""
    text = f"Images of the registration project{scope} were co-registered with elastix along the registration paths"
    text += " and parameter maps defined in the project"
    options = []
    if ctx.flag("histogram_match"):
        options.append("image histograms were matched before registration")
    limit = (ctx.param("max_registration_pixels") or "0").strip()
    if limit.lower() not in ("0", "off", "none", "uncapped"):
        options.append(f"each registration input was limited to {limit} pixels")
    pixel_size = _registration_pixel_size(ctx)
    if pixel_size is not None:
        options.append(f"each registration input was read at a pixel size of at most {pixel_size:g} um")
    if options:
        text += f"; {join_words(options)}"
    return f"{text}, using {_software(ctx)}."


SUBCOMMANDS: dict[str, Describer] = {"add-path": describe_add_path, "register": describe_register}


def describe_elastix(ctx: MethodContext) -> str | None:
    """Describe `i2reg elastix <subcommand>` steps; aliases such as `run` resolve to their command."""
    name = getattr(ctx.command, "name", None)
    describer = SUBCOMMANDS.get(name or "")
    return describer(ctx) if describer else None


METHODS: dict[str, Describer] = {"i2reg elastix": describe_elastix}
