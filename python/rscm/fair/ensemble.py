"""Run ensembles of FaIR configurations and scenarios, with results in FaIR's layout."""

from __future__ import annotations

import functools
import pickle
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from rscm import names
from rscm.fair import adapter, naming
from rscm.fair.config import _nonzero, _value, emission_drivers, is_ghg, species_outputs
from rscm.fair.run import _on_timebounds, model_spec
from rscm.fair.validation import (
    check_config,
    check_inputs,
    check_prescribed_scales,
    check_timebounds,
)
from rscm.runners import run_ensemble as _run_members
from rscm.validation import IssueKind, Validator

if TYPE_CHECKING:
    from collections.abc import Hashable

    import xarray as xr
    from numpy.typing import ArrayLike, NDArray

    from rscm.core import TimeAxis
    from rscm.fair.config import FairConfig, Species
    from rscm.runners import EnsembleResult
    from rscm.spec import ModelSpec

    Inputs = Mapping[str, tuple[ArrayLike, str]]

# FaIR attributes on timebounds with a species dimension.
SPECIES_ATTRIBUTES = (
    "concentration",
    "forcing",
    "airborne_emissions",
    "cumulative_emissions",
)
# FaIR attributes on timebounds without a species or layer dimension.
SCALAR_ATTRIBUTES = {
    "forcing_sum": names.ERF,
    "ocean_heat_content_change": names.OCEAN_HEAT_CONTENT,
    "toa_imbalance": names.NET_ENERGY_IMBALANCE,
}


def _values(
    result: EnsembleResult,
    scenario: int,
    inputs: Inputs,
    n_bounds: int,
    variable: str,
) -> NDArray[np.float64]:
    """Return a variable by timebound and member, from the inputs if unread."""
    if variable in result.outputs:
        return result.values[scenario, :, result.outputs.index(variable)].T
    if variable in inputs:
        return _on_timebounds(variable, inputs[variable][0], n_bounds)[:, np.newaxis]
    msg = f"The model has no {variable!r}"
    raise KeyError(msg)


def _structure_key(config: FairConfig) -> bytes:
    """Return the configuration with every calibration column blanked out.

    A coefficient in `adapter.DRIVER_COEFFICIENTS` keeps whether it is nonzero,
    because that chooses a component's inputs.
    """
    blank = {
        **config,
        "climate": {
            k: np.asarray(v, dtype=np.float64).tolist() if np.ndim(v) else v
            for k, v in config["climate"].items()
        },
        "species_configs": dict(config["species_configs"]),
        "species": [dict(s) for s in config["species"]],
    }
    for column, (get, put) in adapter._columns(config):
        driver = column.split("[", 1)[0] in adapter.DRIVER_COEFFICIENTS
        put(blank, float(_nonzero(get(config))) if driver else 0.0)
    return pickle.dumps(blank)


def _row(config: FairConfig) -> dict[str, float]:
    """Return the configuration's value of each calibration column."""
    return {
        column: _value(get(config)) for column, (get, _) in adapter._columns(config)
    }


def _stored(spec: ModelSpec) -> set[str]:
    """Every variable a model of the spec stores."""
    return {
        definition.name
        for component in spec.components.values()
        for definition in component.build().definitions()
    }


@dataclass(frozen=True)
class _Group:
    """Configurations that share a structure, by position, with their layout."""

    positions: list[int]
    config: FairConfig
    species_series: list[tuple[str, int, str]]
    """Each species attribute as (attribute, species index, variable)."""
    emission_series: list[tuple[int, list[str]]]
    """Each species index with the variables summing to its emissions."""


def _fill(
    data: dict[str, NDArray[np.float64]],
    group: _Group,
    result: EnsembleResult,
    scenarios: Mapping[str, Inputs],
    timestep: float,
) -> None:
    """Copy a group's results into FaIR's arrays."""
    js = group.positions
    n_bounds, *_, n_layers = data["temperature"].shape
    position = {scenario: i for i, scenario in enumerate(scenarios)}
    # The gas cycle accumulates greenhouse gas emissions.
    accumulated = [
        k for k, _ in group.emission_series if not is_ghg(group.config["species"][k])
    ]
    for local, scenario in enumerate(result.scenarios):
        i = position[scenario]
        values = functools.partial(
            _values, result, local, scenarios[scenario], n_bounds
        )
        for layer in range(n_layers):
            data["temperature"][:, i, js, layer] = values(
                naming.layer_temperature(layer)
            )
        for attribute, variable in SCALAR_ATTRIBUTES.items():
            data[attribute][:, i, js] = values(variable)
        for attribute, k, variable in group.species_series:
            data[attribute][:, i, js, k] = values(variable)
        for k, variables in group.emission_series:
            parts = np.broadcast_arrays(*(values(v)[:-1] for v in variables))
            data["emissions"][:, i, js, k] = np.sum(parts, axis=0)
        for k in accumulated:
            # FaIR starts from its initial cumulative emissions, which from_fair
            # requires to be 0.
            cumulative = np.zeros((n_bounds, len(js)))
            emissions = data["emissions"][:, i, js, k]
            cumulative[1:] = np.cumsum(emissions, axis=0) * timestep
            data["cumulative_emissions"][:, i, js, k] = cumulative


def _emissions(config: FairConfig, s: Species) -> list[str] | None:
    """Variables summing to a species' emissions."""
    if s["input_mode"] == "concentration" and is_ghg(s):
        return [naming.inverse_emissions(s["name"])]
    return emission_drivers(config, s) or None


def _check_shared_layout(
    v: Validator, configs: Mapping[Hashable, FairConfig], valid: list[Hashable]
) -> bool:
    """Record configurations whose species or layers differ from the first one."""
    if not valid:
        return True
    before = len(v.issues)
    first, *others = valid
    species = [s["name"] for s in configs[first]["species"]]
    n_layers = np.size(configs[first]["climate"].get("ocean_heat_capacity"))
    for name in others:
        other = [s["name"] for s in configs[name]["species"]]
        missing = [s for s in species if s not in other]
        extra = [s for s in other if s not in species]
        if missing or extra:
            differences = [
                f"{verb} {', '.join(found)}"
                for verb, found in (("lacks", missing), ("adds", extra))
                if found
            ]
            v.add(
                IssueKind.SHAPE,
                f"{name}: species",
                f"{' and '.join(differences)} compared with {first!r}, "
                "but every configuration needs the same species",
            )
        elif other != species:
            v.add(
                IssueKind.SHAPE,
                f"{name}: species",
                f"has the species of {first!r} in another order, "
                "but every configuration needs them in the same order",
            )
        layers = np.size(configs[name]["climate"].get("ocean_heat_capacity"))
        v.check(
            layers == n_layers,
            IssueKind.SHAPE,
            f"{name}: climate.ocean_heat_capacity",
            f"has {layers} layers but {first!r} has {n_layers}",
        )
    return len(v.issues) == before


def _validate(
    configs: Mapping[Hashable, FairConfig],
    scenarios: Mapping[str, Inputs],
    time_axis: TimeAxis,
    *,
    scale_prescribed_forcing: bool,
) -> None:
    """Check every configuration and scenario, so a bad one fails before any run."""
    for argument, value, item in (
        ("configs", configs, "configuration"),
        ("scenarios", scenarios, "inputs"),
    ):
        if not isinstance(value, Mapping):
            msg = (
                f"{argument} must be a mapping from each name to its {item}, "
                f"got {type(value).__name__}"
            )
            raise TypeError(msg)
    v = Validator()
    if not configs:
        v.add(IssueKind.MISSING, "configs", "the ensemble needs a configuration")
    if not scenarios:
        v.add(IssueKind.MISSING, "scenarios", "the ensemble needs a scenario")
    timed = check_timebounds(v, time_axis.values())
    # Inputs are checked for every configuration with well-formed species.
    valid = [name for name in configs if check_config(configs[name], v, at=f"{name}: ")]
    shared = _check_shared_layout(v, configs, valid)
    if scale_prescribed_forcing:
        for name in valid:
            check_prescribed_scales(configs[name], v, at=f"{name}: ")
    for scenario, inputs in scenarios.items():
        for name in valid if timed and shared else []:
            check_inputs(configs[name], inputs, time_axis, v, at=f"{scenario}: ")
    # Configurations with the same species share each input issue.
    v.issues[:] = list(dict.fromkeys(v.issues))
    v.raise_if_any()


def run_ensemble(
    configs: Mapping[Hashable, FairConfig],
    scenarios: Mapping[str, Inputs],
    time_axis: TimeAxis,
    *,
    scale_prescribed_forcing: bool = False,
    n_threads: int | None = None,
) -> xr.Dataset:
    """Run every configuration on every scenario and collect the results like FaIR.

    The configurations must share their species, in the same order, and layers.
    `scenarios` maps each scenario to its inputs, see `rscm.fair.adapter.inputs`.
    Configurations that differ only in fair-calibrate's columns share one model,
    compiled once and run through `rscm.run_ensemble`
    on ``n_threads`` threads, or one per core.
    Every configuration and scenario is validated before the first run.
    The dataset has FaIR's `temperature`, `emissions`, `concentration`, `forcing`,
    `forcing_sum`, `airborne_emissions`, `cumulative_emissions`,
    `ocean_heat_content_change` and `toa_imbalance`,
    with NaN where a species has no value, as in FaIR.
    Its attrs are those of `rscm.EnsembleResult.attrs`.
    It needs xarray, which the `fair` extra installs.
    """
    try:
        import xarray as xr  # noqa: PLC0415
    except ImportError as error:
        msg = "run_ensemble needs xarray: pip install 'rscm[fair]'"
        raise ImportError(msg) from error

    _validate(
        configs,
        scenarios,
        time_axis,
        scale_prescribed_forcing=scale_prescribed_forcing,
    )
    config_names = list(configs)
    first = configs[config_names[0]]
    species = [s["name"] for s in first["species"]]
    n_layers = len(first["climate"]["ocean_heat_capacity"])

    bounds = np.asarray(time_axis.values(), dtype=np.float64)
    coords: dict[str, Any] = {
        "timebounds": bounds,
        "timepoints": (bounds[:-1] + bounds[1:]) / 2,
        "scenario": list(scenarios),
        "config": config_names,
        "specie": species,
        "layer": np.arange(n_layers),
    }
    by_species = ("scenario", "config", "specie")
    dims = {
        "temperature": ("timebounds", "scenario", "config", "layer"),
        "emissions": ("timepoints", *by_species),
        **{a: ("timebounds", *by_species) for a in SPECIES_ATTRIBUTES},
        **{a: ("timebounds", "scenario", "config") for a in SCALAR_ATTRIBUTES},
    }
    sizes = {name: len(values) for name, values in coords.items()}
    data = {
        name: np.full([sizes[d] for d in names], np.nan) for name, names in dims.items()
    }

    # FaIR has zero airborne emissions of the species without a gas cycle.
    data["airborne_emissions"][..., [not is_ghg(s) for s in first["species"]]] = 0.0
    timestep = bounds[1] - bounds[0]
    index = {s: k for k, s in enumerate(species)}
    groups: dict[Hashable, list[int]] = {}
    for j, name in enumerate(config_names):
        groups.setdefault(_structure_key(configs[name]), []).append(j)
    # A compiled model takes scenarios with the same variables and units.
    layouts: dict[Hashable, list[str]] = {}
    for scenario, inputs in scenarios.items():
        layout = tuple(sorted((v, unit) for v, (_, unit) in inputs.items()))
        layouts.setdefault(layout, []).append(scenario)

    runs = []
    for js in groups.values():
        config = configs[config_names[js[0]]]
        group = _Group(
            js,
            config,
            [
                (attribute, index[s], variable)
                for attribute, variables in species_outputs(config).items()
                for s, variable in variables.items()
            ],
            [
                (index[s["name"]], found)
                for s in config["species"]
                if (found := _emissions(config, s)) is not None
            ],
        )
        wanted = [
            *(naming.layer_temperature(layer) for layer in range(n_layers)),
            *SCALAR_ATTRIBUTES.values(),
            *(variable for _, _, variable in group.species_series),
            *(v for _, variables in group.emission_series for v in variables),
        ]
        stored = _stored(
            model_spec(config, scale_prescribed_forcing=scale_prescribed_forcing)
        )
        table = pd.DataFrame(
            [_row(configs[config_names[j]]) for j in js],
            index=pd.Index([config_names[j] for j in js], tupleize_cols=False),
        )
        structure = {
            "config": config,
            "time_axis": time_axis,
            "scale_prescribed_forcing": scale_prescribed_forcing,
        }
        for subset in layouts.values():
            result = _run_members(
                adapter,
                structure,
                {scenario: scenarios[scenario] for scenario in subset},
                table,
                [v for v in dict.fromkeys(wanted) if v in stored],
                time_axis,
                n_threads=n_threads,
            )
            runs.append((group, result))

    failed = [error for _, result in runs for error in result.errors]
    if failed:
        scenario, member, message = failed[0]
        msg = (
            f"{len(failed)} of {len(scenarios) * len(config_names)} members "
            f"failed to run. Scenario {scenario!r}, configuration {member!r}: {message}"
        )
        raise RuntimeError(msg)

    for group, result in runs:
        _fill(data, group, result, scenarios, timestep)

    return xr.Dataset(
        {name: (dims[name], array) for name, array in data.items()},
        coords=coords,
        attrs=runs[0][1].attrs,
    )
