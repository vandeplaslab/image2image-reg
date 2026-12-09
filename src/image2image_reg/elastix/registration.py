"""Registration model."""

from __future__ import annotations

from enum import Enum, EnumMeta
from pathlib import Path

from koyo.typing import PathLike

from image2image_reg.elastix.registration_map import DEFAULT_REGISTRATION_PARAMETERS_MAP


def _elx_lineparser(
    line: str,
    strict: bool = False,
) -> tuple[str, list[str]] | tuple[None, None]:
    """Parse a single line of an elastix parameter file.

    Parameters
    ----------
    line : str
        Line of the file, e.g. `(Transform "EulerTransform")`.
    strict : bool, optional
        If True, a non-empty, non-comment line that is not a `(key value ...)` entry raises a `ValueError` instead
        of being skipped, by default False.

    Returns
    -------
    tuple
        Parameter name and its values, or (None, None) for lines without a parameter.
    """
    line = line.strip()
    if not line or line.startswith(("//", "#")):
        return None, None
    if strict and not line.startswith("("):
        raise ValueError(f"Malformed Elastix parameter line: {line}")
    if line.startswith("("):
        if not line.endswith(")"):
            raise ValueError(f"Malformed Elastix parameter line: {line}")
        params = line[1:-1].replace('"', "").split()
        if len(params) < 2:
            raise ValueError(f"Malformed Elastix parameter line: {line}")
        return params[0], params[1:]
    return None, None


def _read_elastix_parameter_file(
    elx_param_fp: PathLike,
) -> dict[str, list[str]]:
    with open(
        elx_param_fp,
    ) as f:
        lines = f.readlines()
    parameters = {}
    for line in lines:
        k, v = _elx_lineparser(line)
        if k is not None:
            parameters.update({k: v})
    return parameters


class _RegModelMeta(EnumMeta):
    def __getitem__(self, name):
        # only normalise the member name - file paths must be checked as given
        member_name = name.replace("-", "_") if isinstance(name, str) else name
        try:
            return super().__getitem__(member_name)
        except (TypeError, KeyError):
            if isinstance(name, (str, Path)) and Path(name).exists():
                return _read_elastix_parameter_file(name)
            raise ValueError(
                f"unrecognized registration parameter ({name}), please provide file path to elastix transform"
                f" parameters or specify one of {[i.name for i in self]}",
            )


class Registration(dict, Enum, metaclass=_RegModelMeta):
    """
    Default registration parameters. Can also pass a filepath of elastix transforms and these
    will be used.
    """

    rigid: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["rigid"]
    affine: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["affine"]
    similarity: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["similarity"]
    nl: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["nl"]
    fi_correction: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["fi_correction"]
    nl_reduced: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["nl_reduced"]
    nl_mid: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["nl_mid"]
    nl2: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["nl2"]
    nl3: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["nl3"]
    # expanded parameters
    rigid_expanded: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["rigid_expanded"]
    similarity_expanded: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["similarity_expanded"]
    affine_expanded: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["affine_expanded"]
    nl_expanded: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["nl_expanded"]
    # extreme parameters
    rigid_extreme: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["rigid_extreme"]
    similarity_extreme: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["similarity_extreme"]
    affine_extreme: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["affine_extreme"]
    nl_extreme: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["nl_extreme"]
    # advanced mean squares
    rigid_ams: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["rigid_ams"]
    similarity_ams: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["similarity_ams"]
    affine_ams: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["affine_ams"]
    nl_ams: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["nl_ams"]
    # normalized correlation
    rigid_anc: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["rigid_anc"]
    similarity_anc: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["similarity_anc"]
    affine_anc: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["affine_anc"]
    nl_anc: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["nl_anc"]
    # test parameters
    rigid_test: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["rigid_test"]
    affine_test: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["affine_test"]
    similarity_test: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["similarity_test"]
    nl_test: dict[str, list[str]] = DEFAULT_REGISTRATION_PARAMETERS_MAP["nl_test"]

    def __str__(self):
        return self.name

    def __deepcopy__(self, _):
        return self.name

    @classmethod
    def from_name(cls, name: str | Registration) -> Registration:
        """Create a Registration from a name."""
        if isinstance(name, Registration):
            return name
        # look up members only (not other class attributes) and accept hyphenated names like `Registration[...]`
        member = cls.__members__.get(name.replace("-", "_")) if isinstance(name, str) else None
        if member is None:
            raise ValueError(
                f"unrecognized registration parameter ({name}), please specify one of {[i.name for i in cls]}",
            )
        return member
