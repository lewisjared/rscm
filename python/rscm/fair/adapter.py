"""FaIR as an [Adapter][rscm.spec.Adapter].

`spec` builds one configuration's model, so one compiled template serves
every member of a fair-calibrate posterior.
`parameters` names the calibration columns a member's patch can change,
and `patches` makes one patch per row of fair-calibrate's posterior CSV.

>>> structure = {"config": config, "time_axis": time_axis}
>>> spec = adapter.spec(structure)
>>> data = rscm.spec.collection(adapter.inputs(spec, inputs))
>>> template = spec.compile(time_axis, PrescribedLayout.of(data))
>>> scenario = template.prepare(data)
>>> table = pd.read_csv("calibrated_constrained_parameters.csv", index_col=0)
>>> patches = adapter.patches(spec, template, table)
>>> members = [template.instantiate(scenario, patch) for patch in patches]
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any

import numpy as np

from rscm.core import Parameter, ParameterKind, ParameterSpace, Patch
from rscm.fair.config import (
    CLIMATE_CONFIGS,
    GAMMA_AUTOCORRELATION,
    SPECIES_CONFIGS,
    FairConfig,
    _nonzero,
    _value,
)
from rscm.fair.loaders import _COLUMN, IGNORED_CALIBRATION
from rscm.fair.run import model_spec, prescribe
from rscm.fair.validation import check_inputs, validate
from rscm.spec import ModelSpec
from rscm.validation import Validator

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    import pandas as pd
    from numpy.typing import ArrayLike

    from rscm.core import Template, TimeAxis
    from rscm.spec import Prescribed

__all__ = [
    "CALIBRATED_SPECIES_CONFIGS",
    "DRIVER_COEFFICIENTS",
    "STRUCTURE_KEYS",
    "ConfiguredSpec",
    "inputs",
    "parameters",
    "patches",
    "spec",
]

STRUCTURE_KEYS = ("config", "time_axis", "scale_prescribed_forcing")
"""Keys a structure can hold, with ``config`` and ``time_axis`` required."""

CALIBRATED_SPECIES_CONFIGS = (
    "iirf_0",
    "iirf_airborne",
    "iirf_uptake",
    "iirf_temperature",
    "erfari_radiative_efficiency",
    "aci_shape",
    "ozone_radiative_efficiency",
    "forcing_scale",
    "baseline_concentration",
)
"""Species configs fair-calibrate calibrates, each a column ``<name>[<species>]``."""

DRIVER_COEFFICIENTS = ("erfari_radiative_efficiency", "aci_shape")
"""Coefficients whose zero or missing value leaves a species out of a forcing."""

# Far from any FaIR value, so a field holding one was copied from its column.
_TAG = 1.0e12


@dataclass(frozen=True)
class ConfiguredSpec(ModelSpec):
    """A FaIR spec with the configuration it was built from."""

    config: FairConfig = field(kw_only=True)
    time_axis: TimeAxis = field(kw_only=True)
    scale_prescribed_forcing: bool = field(kw_only=True, default=False)


def spec(structure: Mapping[str, Any]) -> ConfiguredSpec:
    """Return the spec of a FaIR configuration, without inputs.

    ``structure`` holds the ``config``, the ``time_axis``
    and ``scale_prescribed_forcing``, false by default.
    ``time_axis`` has a step starting at each FaIR timebound,
    `TimeAxis.from_values(timebounds)`.
    FaIR ignores `forcing_scale` for prescribed forcing.
    ``scale_prescribed_forcing`` applies it to the unscaled inputs
    in ForcingAggregation, as fair-calibrate does outside FaIR.

    Raises `ValueError` for a missing or unknown key,
    and `InputValidationError` for an invalid configuration,
    see `rscm.fair.validation`.
    """
    unknown = sorted(set(structure) - set(STRUCTURE_KEYS))
    if unknown:
        msg = f"structure has unknown keys: {', '.join(unknown)}"
        raise ValueError(msg)
    for key in ("config", "time_axis"):
        if key not in structure:
            msg = f"structure has no {key!r}"
            raise ValueError(msg)
    config = copy.deepcopy(structure["config"])
    # Lists, so each layer's value can be tagged and found by pointer.
    config["climate"] = {
        k: np.asarray(v, dtype=np.float64).tolist() if np.ndim(v) else v
        for k, v in config["climate"].items()
    }
    time_axis = structure["time_axis"]
    scale = bool(structure.get("scale_prescribed_forcing", False))
    validate(config, None, time_axis, scale_prescribed_forcing=scale)
    base = model_spec(config, scale_prescribed_forcing=scale)
    return ConfiguredSpec(
        **{f.name: getattr(base, f.name) for f in fields(ModelSpec)},
        config=config,
        time_axis=time_axis,
        scale_prescribed_forcing=scale,
    )


def inputs(
    spec: ModelSpec, scenario: Mapping[str, tuple[ArrayLike, str]]
) -> dict[str, Prescribed]:
    """Return a scenario's prescribed series on the spec's time axis.

    ``scenario`` maps each prescribed variable to its values and unit.
    Emissions are FaIR timepoint values, one per step.
    Prescribed concentrations and forcing are FaIR timebound values.
    Raises `InputValidationError` for invalid inputs, see `rscm.fair.validation`.
    Emissions so negative that a CO2, CH4 or N2O concentration reaches zero
    give NaN forcing, as in FaIR, and only show in the run.
    """
    fair = _fair(spec)
    v = Validator()
    check_inputs(fair.config, scenario, fair.time_axis, v)
    v.raise_if_any()
    return prescribe(scenario, fair.time_axis)


def parameters(spec: ModelSpec) -> ParameterSpace:
    """Return the calibration columns a member of ``spec`` can set, by CSV name.

    Each is a Value parameter whose targets are every field
    and initial value the spec copies from it, so it can have none.
    Defaults are the spec's values.
    Raises `ValueError` if the spec derives a field from a column
    rather than copying it, which no patch could reproduce.
    """
    fair = _fair(spec)
    columns = dict(_columns(fair.config))
    tagged = copy.deepcopy(fair.config)
    tags: dict[float, str] = {}
    for k, (column, (get, put)) in enumerate(columns.items()):
        name = _name(column)
        if name in DRIVER_COEFFICIENTS and not _nonzero(get(tagged)):
            continue
        tag = _TAG + k
        put(tagged, tag)
        tags[tag] = column
    other = model_spec(tagged, scale_prescribed_forcing=fair.scale_prescribed_forcing)

    targets: dict[str, list[tuple[str, str]]] = {c: [] for c in columns}
    for label, component in fair.components.items():
        base = dict(_pointers(dict(component.parameters), "/parameters"))
        found = dict(_pointers(dict(other.components[label].parameters), "/parameters"))
        if base.keys() != found.keys():
            msg = f"a calibration column changes the fields of {label}"
            raise ValueError(msg)
        for pointer, value in found.items():
            if not _same(base[pointer], value):
                targets[_tagged(tags, value, f"{label}{pointer}")].append(
                    (label, pointer)
                )
    initial: dict[str, list[str]] = {c: [] for c in columns}
    for variable, value in other.initial_values.items():
        if not _same(fair.initial_values[variable], value):
            initial[_tagged(tags, value, variable)].append(variable)

    return ParameterSpace(
        [
            Parameter(
                column,
                ParameterKind.Value,
                _value(get(fair.config)),
                targets=targets[column],
                initial_values=initial[column],
            )
            for column, (get, _) in columns.items()
        ]
    )


def patches(spec: ModelSpec, template: Template, table: pd.DataFrame) -> list[Patch]:
    """Return one patch per row of fair-calibrate's posterior CSV, read with pandas.

    The stochastic and diagnostic columns, columns with no targets
    and columns of species the configuration lacks are dropped.
    Raises `ValueError` for any other column that is not a parameter,
    and naming the member and column if a coefficient in `DRIVER_COEFFICIENTS`
    is zero or missing where the spec's is not, or the other way round,
    because that changes a component's inputs.
    """
    fair = _fair(spec)
    space = parameters(spec)
    species = {s["name"] for s in fair.config["species"]}
    known = {*CLIMATE_CONFIGS, *SPECIES_CONFIGS, *fair.config["species_configs"]}
    values: dict[str, ArrayLike] = {}
    for column in map(str, table.columns):
        match = _COLUMN.fullmatch(column)
        name = match["name"] if match else column
        if name in IGNORED_CALIBRATION:
            continue
        parameter = space.get(column)
        if parameter is None:
            if match and name in SPECIES_CONFIGS and match["index"] not in species:
                continue
            hint = ", see CALIBRATED_SPECIES_CONFIGS" if name in known else ""
            msg = f"{column} is not a parameter of the spec{hint}"
            raise ValueError(msg)
        column_values = table[column].to_numpy(dtype=np.float64)
        if name in DRIVER_COEFFICIENTS:
            _check_drivers(table.index, column, column_values, parameter.default)
        if parameter.targets or parameter.initial_values:
            values[column] = column_values
    if not values:
        return [Patch() for _ in table.index]
    return space.patches(template, values)


def _check_drivers(
    members: pd.Index, column: str, values: np.ndarray, default: float
) -> None:
    expected = _nonzero(default)
    for member, value in zip(members, values, strict=True):
        if _nonzero(value) != expected:
            state = "nonzero" if expected else "zero or missing"
            msg = (
                f"member {member}: {column} is {float(value)!r} "
                f"but the spec's is {state}, so the member needs its own spec"
            )
            raise ValueError(msg)


def _fair(spec: ModelSpec) -> ConfiguredSpec:
    if not isinstance(spec, ConfiguredSpec):
        msg = f"expected a spec from rscm.fair.adapter.spec, not {type(spec).__name__}"
        raise TypeError(msg)
    return spec


def _name(column: str) -> str:
    return column.split("[", 1)[0]


Accessor = tuple[Any, Any]


def _columns(config: FairConfig) -> Iterator[tuple[str, Accessor]]:
    """Each calibration column the configuration has, with its getter and setter."""

    def climate(key: str, index: int | None = None) -> Accessor:
        def get(c: FairConfig) -> Any:
            value = c["climate"].get(key, GAMMA_AUTOCORRELATION)
            return value if index is None else value[index]

        def put(c: FairConfig, value: float) -> None:
            if index is None:
                c["climate"][key] = value
            else:
                c["climate"][key][index] = value

        return get, put

    def species_configs(key: str) -> Accessor:
        def put(c: FairConfig, value: float) -> None:
            c["species_configs"][key] = value

        return (lambda c: c["species_configs"][key]), put

    def species(i: int, key: str) -> Accessor:
        def put(c: FairConfig, value: float) -> None:
            c["species"][i][key] = value

        return (lambda c: c["species"][i][key]), put

    for key in CLIMATE_CONFIGS:
        value = config["climate"].get(key, GAMMA_AUTOCORRELATION)
        if np.ndim(value):
            for i in range(len(value)):
                yield f"{key}[{i}]", climate(key, i)
        else:
            yield key, climate(key)
    for key in config["species_configs"]:
        yield key, species_configs(key)
    for i, s in enumerate(config["species"]):
        for key in CALIBRATED_SPECIES_CONFIGS:
            if key in s:
                yield f"{key}[{s['name']}]", species(i, key)


def _pointers(value: Any, prefix: str) -> Iterator[tuple[str, Any]]:
    """Each leaf of a parameter tree, by RFC 6901 pointer."""
    if isinstance(value, dict):
        for key, item in value.items():
            escaped = str(key).replace("~", "~0").replace("/", "~1")
            yield from _pointers(item, f"{prefix}/{escaped}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from _pointers(item, f"{prefix}/{i}")
    else:
        yield prefix, value


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    return bool(a == b)


def _tagged(tags: Mapping[float, str], value: Any, where: str) -> str:
    column = tags.get(value) if isinstance(value, float) else None
    if column is None:
        msg = f"{where} is calculated from a calibration column rather than copied"
        raise ValueError(msg)
    return column
