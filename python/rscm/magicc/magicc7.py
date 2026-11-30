"""MAGICC7 as an [Adapter][rscm.spec.Adapter].

`spec` translates a MAGICC7 configuration once,
so one compiled template serves every scenario.
`inputs` translates one scenario's emissions,
and `parameters` names what a member's patch can change.

>>> structure = {"time_axis": time_axis, "parameters": {"core_climatesensitivity": 3.0}}
>>> structure["natural_emissions"] = magicc7.natural_emissions(structure, emissions)
>>> spec = magicc7.spec(structure)
>>> prescribed = magicc7.inputs(spec, emissions)
>>> collection = spec.bind(prescribed, time_axis).collection()
>>> template = spec.compile(time_axis, PrescribedLayout.of(collection))
>>> patch = magicc7.parameters(spec).patch(template, {"core_climatesensitivity": 4.0})
>>> model = template.instantiate(template.prepare(collection), patch)
"""

from __future__ import annotations

from collections import ChainMap
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any

import numpy as np

from rscm.core import Parameter, ParameterKind, ParameterSpace
from rscm.magicc import concentration_driven, emissions_driven, full, model
from rscm.names import Convention
from rscm.spec import ModelSpec

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike

    from rscm.spec import Prescribed

__all__ = [
    "ECS_TARGETS",
    "STRUCTURE_KEYS",
    "MAGICC7Spec",
    "inputs",
    "natural_emissions",
    "parameters",
    "spec",
]

STRUCTURE_KEYS = (
    "time_axis",
    "parameters",
    "input_files",
    "initial_concentrations",
    "convention",
    "concentration_driven",
    "bugs",
    "natural_emissions",
)
"""Keys a structure can hold: the arguments of `from_magicc7` but the emissions,
and the natural emissions."""

ECS_TARGETS = (
    ("ClimateUDEB", "/parameters/ecs"),
    ("ForcingAggregation", "/parameters/climate/ecs"),
)
"""The fields ``core_climatesensitivity`` sets."""


@dataclass(frozen=True)
class MAGICC7Spec(ModelSpec):
    """A MAGICC spec with the MAGICC7 configuration it was translated from."""

    translation: full.Translation = field(kw_only=True)
    """The resolved MAGICC7 parameters, input files and time axis."""


def natural_emissions(
    structure: Mapping[str, Any], emissions: Mapping[str, ArrayLike]
) -> dict[str, float]:
    """Return the natural CH4 and N2O emissions `from_magicc7` gives for ``emissions``.

    They close the budget over MAGICC7's budget years,
    so scenarios that share those years' emissions share them, and their spec.
    Store them as ``structure["natural_emissions"]``.
    """
    time_axis = _required(structure, "time_axis")
    p = ChainMap(dict(structure.get("parameters") or {}), full.default_parameters())
    files = structure.get("input_files")
    return full.natural_emissions(
        np.asarray(time_axis.values(), dtype=np.float64),
        emissions,
        p,
        dict(files) if files is not None else full.load_inputs(p),
        structure.get("convention", Convention.RSCM),
    )


def spec(structure: Mapping[str, Any]) -> MAGICC7Spec:
    """Return the spec of the MAGICC model a MAGICC7 configuration describes.

    ``structure`` holds the keyword arguments of `from_magicc7` but ``emissions``,
    with ``time_axis`` required,
    and ``natural_emissions`` from `natural_emissions`.
    ``concentration_driven`` chooses [rscm.magicc.concentration_driven][].

    Raises `ValueError` for a missing or unknown key,
    and `InputValidationError` as `from_magicc7` does for the configuration.
    """
    unknown = sorted(set(structure) - set(STRUCTURE_KEYS))
    if unknown:
        msg = f"structure has unknown keys: {', '.join(unknown)}"
        raise ValueError(msg)
    _required(structure, "time_axis")
    natural = _required(structure, "natural_emissions")
    kwargs = {k: v for k, v in structure.items() if k != "natural_emissions"}
    config, translation = full.translate_configuration(
        **kwargs, natural_emissions=natural
    )
    driven = (
        concentration_driven
        if structure.get("concentration_driven", False)
        else emissions_driven
    )
    base = driven.spec(config, full.input_layout(translation))
    return MAGICC7Spec(
        **{f.name: getattr(base, f.name) for f in fields(ModelSpec)},
        translation=translation,
    )


def inputs(spec: ModelSpec, scenario: Mapping[str, ArrayLike]) -> dict[str, Prescribed]:
    """Return the prescribed series of a scenario's emissions on the spec's time axis.

    ``scenario`` holds the emissions as `from_magicc7` takes them,
    in the spec's convention.
    Raises `InputValidationError` as `from_magicc7` and `setup_model` do.
    """
    translation = _translation(spec)
    raw = full.translate_inputs(translation, scenario)
    return model.prescribe(spec, raw, translation.time_axis)


def parameters(spec: ModelSpec) -> ParameterSpace:
    """Return the parameters a member of ``spec`` can set, by MAGICC7 name.

    ``core_climatesensitivity`` is a Value parameter.
    Each ``<group>_switchfromconc2emis_year`` is a Structure parameter,
    as it chooses the prescribed concentrations, so it needs its own spec.
    Defaults are the spec's values.
    """
    p = _translation(spec).parameters
    space = ParameterSpace(
        [
            Parameter(
                "core_climatesensitivity",
                ParameterKind.Value,
                float(p["core_climatesensitivity"]),
                targets=ECS_TARGETS,
            )
        ]
    )
    for group in full.CONCENTRATION_UNITS:
        name = f"{group}_switchfromconc2emis_year"
        space = space.with_parameter(
            Parameter(name, ParameterKind.Structure, float(p[name]))
        )
    return space


def _required(structure: Mapping[str, Any], key: str) -> Any:
    if key not in structure:
        hint = ", see magicc7.natural_emissions" if key == "natural_emissions" else ""
        msg = f"structure has no {key!r}{hint}"
        raise ValueError(msg)
    return structure[key]


def _translation(spec: ModelSpec) -> full.Translation:
    if not isinstance(spec, MAGICC7Spec):
        msg = f"expected a spec from magicc7.spec, not {type(spec).__name__}"
        raise TypeError(msg)
    return spec.translation
