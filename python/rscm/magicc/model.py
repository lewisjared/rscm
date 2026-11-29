"""
Build MAGICC models from a configuration and prescribed inputs.

A configuration is a plain dict:

- ``components``: the Rust parameters of each component, keyed by component name
  such as ``"TerrestrialCarbon"``.
- ``initial_values``: the value at the first time bound of each state variable,
  apart from ClimateUDEB's, which start from an unperturbed climate.
  CH4Oxidation's burdens default to all CH4 natural at the initial CH4 concentration.
- ``initial_forcing`` (optional): the forcing of ForcingAggregation agents
  at the first time bound, before their scale, keyed by agent variable,
  with four values for a regional agent and one otherwise.
  The four-box F-gas agent otherwise starts from its forcing over the first step,
  as in MAGICC7, and other agents from their prescribed forcing, or zero.
  Initialise hooks aggregate these into the first total and efficacy-adjusted ERF
  and ClimateUDEB's first heat uptake, so a member's own parameters set them.

The inputs map each prescribed variable to its values and unit,
with one value per time bound.
Four-box values have four columns and hemispheric values two.

`setup` turns a configuration and inputs into a [ModelSetup][rscm.spec.ModelSetup].
[rscm.magicc.emissions_driven][] and [rscm.magicc.concentration_driven][]
set up the two models from the same configuration.
[from_magicc7][rscm.magicc.full.from_magicc7] translates a MAGICC7 configuration
into it.
"""

from __future__ import annotations

import difflib
from typing import TYPE_CHECKING, Any

import numpy as np

from rscm._lib.magicc import (
    CH4ChemistryBuilder,
    CH4OxidationBuilder,
    ClimateUDEBBuilder,
    CO2BudgetBuilder,
    ForcingAggregationBuilder,
    GHGForcingBuilder,
    HalocarbonChemistryBuilder,
    N2OChemistryBuilder,
    NitrateCloudForcingBuilder,
    OceanCarbonBuilder,
    OzoneForcingBuilder,
    PermafrostBuilder,
    SeaLevelRiseBuilder,
    TerrestrialCarbonBuilder,
)
from rscm.core import (
    GridType,
    ModelBuilder,
    TimeAxis,
    TimeseriesCollection,
    VariableRole,
    VariableSchema,
)
from rscm.interop import _grid_of, from_inputs
from rscm.magicc import prescribed as pr
from rscm.names import (
    ATMOSPHERIC_CONCENTRATIONS_CO2,
    EQUILIBRIUM_CLIMATE_SENSITIVITY,
    NORMALISED_ERF_AEROSOLS_DIRECT_EFFECT_NO3,
    OCEAN_HEAT_CONTENT,
    SEA_LEVEL_RISE_THERMAL_EXPANSION,
    SEA_SURFACE_TEMPERATURE,
    SURFACE_AIR_TEMPERATURE_CHANGE,
)
from rscm.spec import ComponentSpec, Lag, ModelSetup, ModelSpec
from rscm.validation import InputValidationError, Issue, IssueKind, Validator

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

    from numpy.typing import ArrayLike, NDArray

    from rscm._lib.core import RustComponent
    from rscm.core import Model
    from rscm.spec import Prescribed

    Inputs = Mapping[str, tuple[ArrayLike, str]]

__all__ = [
    "BUILDERS",
    "LAGS",
    "ModelConfig",
    "build_from_components",
    "check_axis",
    "check_on_axis",
    "component_specs",
    "prescribe",
    "schema",
    "setup",
    "spec",
    "with_lags",
]

ModelConfig = dict[str, Any]

BUILDERS: dict[str, Any] = {
    "Permafrost": PermafrostBuilder,
    "CH4Chemistry": CH4ChemistryBuilder,
    "CH4Oxidation": CH4OxidationBuilder,
    "N2OChemistry": N2OChemistryBuilder,
    "HalocarbonChemistry": HalocarbonChemistryBuilder,
    "TerrestrialCarbon": TerrestrialCarbonBuilder,
    "OceanCarbon": OceanCarbonBuilder,
    "CO2Budget": CO2BudgetBuilder,
    "GHGForcing": GHGForcingBuilder,
    "OzoneForcing": OzoneForcingBuilder,
    "NitrateCloudForcing": NitrateCloudForcingBuilder,
    "ForcingAggregation": ForcingAggregationBuilder,
    "ClimateUDEB": ClimateUDEBBuilder,
    "SeaLevelRise": SeaLevelRiseBuilder,
}
"""Builder of each component a configuration can hold, in the order they are added."""

LAGS = (
    Lag(SURFACE_AIR_TEMPERATURE_CHANGE),
    Lag(ATMOSPHERIC_CONCENTRATIONS_CO2, into=["TerrestrialCarbon", "OceanCarbon"]),
    Lag(EQUILIBRIUM_CLIMATE_SENSITIVITY, into=["ForcingAggregation"]),
)
"""MAGICC7's feedback lags on last year's temperature, CO2 and climate sensitivity."""


def with_lags(builder: ModelBuilder) -> ModelBuilder:
    """Add MAGICC7's feedback `LAGS` to a builder of the MAGICC components."""
    for lag in LAGS:
        lag.add_to(builder)
    return builder


_GRID_RESOLUTION = (GridType.Scalar, GridType.Hemispheric, GridType.FourBox)


def _schema(
    components: Sequence[RustComponent], prescribed: TimeseriesCollection
) -> VariableSchema:
    return schema(
        components,
        {
            name: (prescribed[name].unit, _grid_of(prescribed[name]))
            for name in prescribed
        },
    )


def schema(
    components: Iterable[RustComponent],
    prescribed: Mapping[str, tuple[str, GridType]],
) -> VariableSchema:
    """Return the schema of components reading variables with these units and grids.

    Each variable takes the finest grid any component or ``prescribed`` gives it.
    """
    variables = dict(prescribed)
    for component in components:
        for d in component.definitions():
            _, grid = variables.get(d.name, (d.unit, d.grid))
            variables[d.name] = (d.unit, max(grid, d.grid, key=_GRID_RESOLUTION.index))
    schema = VariableSchema()
    for name, (unit, grid) in variables.items():
        schema.add_variable(name, unit, grid)
    return schema


def _prescribe(
    components: Sequence[RustComponent], prescribed: Inputs, time_axis: TimeAxis
) -> tuple[TimeseriesCollection, VariableSchema | None, dict[GridType, list[float]]]:
    """Return the prescribed series, and the schema and weights of four-box grids."""
    four_box = any(
        d.grid == GridType.FourBox for c in components for d in c.definitions()
    )
    grid_weights = {GridType.FourBox: list(pr.area_fractions())} if four_box else {}
    collection = from_inputs(prescribed, time_axis, grid_weights=grid_weights)
    schema = _schema(components, collection) if four_box else None
    return collection, schema, grid_weights


def build_from_components(  # noqa: PLR0913
    time_axis: TimeAxis,
    components: Sequence[RustComponent],
    *,
    prescribed: Mapping[str, tuple[NDArray[np.float64], str]] = {},
    initial_values: Mapping[str, float] = {},
    initial_grid_values: Mapping[str, Sequence[float]] = {},
    lags: Callable[[ModelBuilder], object] | None = None,
) -> Model:
    """Build an unrun model of components with prescribed inputs.

    ``prescribed`` maps each name to its values and unit.
    The values' shape sets the grid: one value per time bound for a scalar,
    four columns for four-box and two for hemispheric.
    Scalar readers of a four-box variable see its area-weighted mean.
    ``lags`` adds feedback lags to the builder, such as `with_lags`.
    """
    builder = ModelBuilder().with_time_axis(time_axis)
    series, schema, grid_weights = _prescribe(components, prescribed, time_axis)
    if schema is not None:
        builder.with_schema(schema)
    for grid, weights in grid_weights.items():
        builder.with_grid_weights(grid, weights)
    for component in components:
        builder.with_component(component)
    if lags is not None:
        lags(builder)
    for name in series:
        builder.with_prescribed_variable(name, series[name])
    builder.with_initial_values(dict(initial_values))
    builder.with_initial_grid_values(
        {k: list(v) for k, v in initial_grid_values.items()}
    )
    return builder.build()


def check_axis(time_axis: TimeAxis) -> None:
    """Raise `InputValidationError` unless ``time_axis`` has two or more annual steps.

    The bounds must be whole years, as MAGICC7 steps from January to January.
    """
    bounds = np.asarray(time_axis.bounds())
    if (
        len(time_axis) < 2  # noqa: PLR2004
        or np.any(np.diff(bounds) != 1.0)
        or np.any(bounds != np.round(bounds))
    ):
        raise InputValidationError(
            [
                Issue(
                    IssueKind.SHAPE,
                    "time_axis",
                    "must have at least two steps of one year, on whole years",
                )
            ]
        )


def check_on_axis(
    v: Validator, name: str, values: Any, time: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    """Return ``values`` as an array, or None after reporting a non-numeric value.

    A pandas object's index must equal ``time``, so values are not read out of order.
    """
    index = getattr(values, "index", None)
    if index is not None and not callable(index):
        expected = f"the time axis values {time[0]:g} to {time[-1]:g}"
        if len(index) == 0:
            v.add(IssueKind.SHAPE, name, f"is empty, not {expected}")
            return None
        try:
            on_axis = len(index) == len(time) and np.array_equal(
                np.asarray(index, float), time
            )
        except (TypeError, ValueError):
            on_axis = False
        if not on_axis:
            v.add(
                IssueKind.SHAPE,
                name,
                f"index runs {index[0]} to {index[-1]}, not {expected}",
            )
            return None
    try:
        return np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        v.add(IssueKind.TYPE, name, "values must be numbers")
        return None


def _on_axis(
    v: Validator, inputs: Inputs, time: NDArray[np.float64]
) -> dict[str, tuple[NDArray[np.float64], str]]:
    n = len(time)
    out = {}
    for name, (values, unit) in inputs.items():
        array = check_on_axis(v, name, values, time)
        if array is None:
            continue
        if not v.check(
            array.ndim in (1, 2)
            and array.shape[0] == n
            and (array.ndim == 1 or array.shape[1] in (2, 4)),
            IssueKind.SHAPE,
            name,
            f"has shape {array.shape}, expected {n} time bounds"
            " and 2 or 4 columns for a regional variable",
        ):
            continue
        if v.finite(name, array):
            out[name] = (array, unit)
    return out


def _check_read(
    v: Validator, inputs: Collection[str], components: Collection[RustComponent]
) -> None:
    read = {d.name for c in components for d in c.definitions()}
    for name in sorted(set(inputs) - read):
        close = difflib.get_close_matches(name, read, n=1)
        hint = f", did you mean {close[0]!r}?" if close else ""
        v.add(IssueKind.UNKNOWN_KEY, name, f"no component reads this input{hint}")


def component_specs(
    config: ModelConfig, *, required: Collection[str], optional: Collection[str] = ()
) -> dict[str, ComponentSpec]:
    """Return the ``required`` and any ``optional`` components a configuration holds.

    They are in the order of `BUILDERS`.
    Raises `ValueError` if a required component is missing or another is unknown.
    """
    given = config["components"]
    missing = sorted(set(required) - set(given))
    if missing:
        msg = f"configuration has no parameters for components: {', '.join(missing)}"
        raise ValueError(msg)
    unknown = sorted(set(given) - {*required, *optional})
    if unknown:
        msg = f"components not in this model: {', '.join(unknown)}"
        raise ValueError(msg)
    return {
        name: ComponentSpec(builder, given[name])
        for name, builder in BUILDERS.items()
        if name in given
    }


def _with_nitrate_pattern_source(config: ModelConfig) -> ModelConfig:
    """``config`` with the nitrate agent keeping its pattern when nothing writes one.

    `NitrateCloudForcing` writes it only with ``nitrate.efficacy_pattern_year``.
    """
    components = config["components"]
    nitrate = components.get("NitrateCloudForcing") or {}
    aggregation = components.get("ForcingAggregation")
    if nitrate.get("nitrate", {}).get("efficacy_pattern_year") is not None or not (
        aggregation and "agents" in aggregation
    ):
        return config
    agents = [
        {k: v for k, v in a.items() if k != "pattern_variable"}
        if a.get("pattern_variable") == NORMALISED_ERF_AEROSOLS_DIRECT_EFFECT_NO3
        else a
        for a in aggregation["agents"]
    ]
    return {
        **config,
        "components": {
            **components,
            "ForcingAggregation": {**aggregation, "agents": agents},
        },
    }


def _agent_initial_values(
    agents: Sequence[Mapping[str, Any]],
    given: Mapping[str, ArrayLike],
    declared: Collection[str],
) -> tuple[dict[str, float], dict[str, list[float]]]:
    """Return ``initial_forcing`` as scalar and four-box values of agent variables.

    A sum-of agent's forcing goes to its first variable, and its others are zero.
    It also goes to the agent's own variable, if a component in ``declared`` has it.
    """
    scalars: dict[str, float] = {}
    grids: dict[str, list[float]] = {}
    for agent in agents:
        variable = agent["variable"]
        if variable not in given:
            continue
        sum_of = agent.get("sum_of") or []
        first = np.atleast_1d(np.asarray(given[variable], dtype=np.float64)).tolist()
        values = {name: [0.0] * len(first) for name in sum_of}
        if sum_of:
            values[sum_of[0]] = first
        if not sum_of or variable in declared:
            values[variable] = first
        for name, value in values.items():
            if agent.get("regional", False):
                grids[name] = value
            else:
                scalars[name] = value[0]
    return scalars, grids


def _climate_initial_values(climate: ComponentSpec) -> dict[str, float]:
    """Return ClimateUDEB's zero initial temperatures and heat content.

    Its hook sets the first heat uptake from the first total ERF.
    """
    names = [
        SURFACE_AIR_TEMPERATURE_CHANGE,
        SEA_SURFACE_TEMPERATURE,
        OCEAN_HEAT_CONTENT,
    ]
    if climate.parameters.get("thermal_expansion") is not None:
        names.append(SEA_LEVEL_RISE_THERMAL_EXPANSION)
    return dict.fromkeys(names, 0.0)


def _check_config(config: ModelConfig) -> None:
    v = Validator()
    for key in ("components", "initial_values"):
        v.check(key in config, IssueKind.MISSING, key, "not in the configuration")
    v.raise_if_any()


def spec(
    config: ModelConfig,
    prescribed: Mapping[str, tuple[str, GridType]],
    *,
    required: Collection[str],
    optional: Collection[str] = (),
    name: str = "MAGICC",
) -> ModelSpec:
    """Return the spec of the ``required`` and any ``optional`` components.

    ``prescribed`` gives the unit and grid of each prescribed variable,
    which sets the schema without any data.
    """
    _check_config(config)
    config = _with_nitrate_pattern_source(config)
    specs = component_specs(config, required=required, optional=optional)
    components = {key: spec.build() for key, spec in specs.items()}
    v = Validator()
    _check_read(v, prescribed, components.values())
    v.raise_if_any()
    return _spec(config, specs, components, prescribed, name)


def prescribe(
    spec: ModelSpec, inputs: Inputs, time_axis: TimeAxis
) -> dict[str, Prescribed]:
    """Return ``inputs`` as the series a model of ``spec`` reads on ``time_axis``.

    Raises `InputValidationError` for inputs off the axis or no component reads.
    """
    check_axis(time_axis)
    v = Validator()
    time = np.asarray(time_axis.values(), dtype=np.float64)
    prescribed = _on_axis(v, inputs, time)
    components = [component.build() for component in spec.components.values()]
    _check_read(v, inputs, components)
    v.raise_if_any()
    series = from_inputs(prescribed, time_axis, grid_weights=dict(spec.grid_weights))
    return {name: series[name] for name in series}


def _spec(
    config: ModelConfig,
    specs: Mapping[str, ComponentSpec],
    components: Mapping[str, RustComponent],
    prescribed: Mapping[str, tuple[str, GridType]],
    name: str,
) -> ModelSpec:
    v = Validator()
    given = config.get("initial_forcing", {})
    agents = specs["ForcingAggregation"].parameters["agents"]
    for agent in agents:
        v.check(
            agent["variable"] not in given or "pattern_variable" not in agent,
            IssueKind.UNSUPPORTED,
            f"initial_forcing.{agent['variable']}",
            "cannot be given, because the agent takes its pattern from the run",
        )
    v.raise_if_any()
    declared = {d.name for c in components.values() for d in c.definitions()}
    forcing, grid_forcing = _agent_initial_values(agents, given, declared)
    sea_level = {}
    if "SeaLevelRise" in components:
        sea_level = {
            d.name: 0.0
            for d in components["SeaLevelRise"].definitions()
            if d.role == VariableRole.Output
        }
    four_box = any(
        d.grid == GridType.FourBox for c in components.values() for d in c.definitions()
    )
    return ModelSpec(
        components=specs,
        lags=LAGS,
        initial_values={
            **config["initial_values"],
            **sea_level,
            **_climate_initial_values(specs["ClimateUDEB"]),
            **forcing,
        },
        initial_grid_values=grid_forcing,
        grid_weights={GridType.FourBox: list(pr.area_fractions())} if four_box else {},
        schema=schema(components.values(), prescribed) if four_box else None,
        name=name,
    )


def setup(  # noqa: PLR0913
    config: ModelConfig,
    inputs: Inputs,
    time_axis: TimeAxis,
    *,
    required: Collection[str],
    optional: Collection[str] = (),
    name: str = "MAGICC",
) -> ModelSetup:
    """Return the setup of the ``required`` and any ``optional`` components.

    ``time_axis`` has annual steps.
    """
    check_axis(time_axis)
    _check_config(config)
    v = Validator()
    time = np.asarray(time_axis.values(), dtype=np.float64)
    prescribed = _on_axis(v, inputs, time)
    config = _with_nitrate_pattern_source(config)
    specs = component_specs(config, required=required, optional=optional)
    components = {key: spec.build() for key, spec in specs.items()}
    _check_read(v, inputs, components.values())
    v.raise_if_any()
    series, _, _ = _prescribe(list(components.values()), prescribed, time_axis)
    layout = {name: (series[name].unit, _grid_of(series[name])) for name in series}
    spec = _spec(config, specs, components, layout, name)
    return spec.bind({name: series[name] for name in series}, time_axis)
