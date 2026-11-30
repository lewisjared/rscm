"""The FaIR adapter against setting up each calibrated member on its own."""

from __future__ import annotations

import copy
import re
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from rscm.core import ParameterKind, PrescribedLayout
from rscm.fair import adapter, naming, run_ensemble, setup_model
from rscm.fair.config import species_outputs
from rscm.fair.ensemble import SCALAR_ATTRIBUTES
from rscm.fair.loaders import IGNORED_CALIBRATION
from rscm.spec import Adapter, _changed, _flatten
from rscm.validation import InputValidationError

from .test_fair import (
    CALIBRATION,
    CALIBRATION_MEMBERS,
    _assert_same_timeseries,
    _unscaled,
    calibration,
    load,
)

if TYPE_CHECKING:
    from rscm.core import Model, Scenario, Template
    from rscm.fair.config import FairConfig

ADAPTER: Adapter = adapter
SPEC_MEMBER = CALIBRATION_MEMBERS[0]
TABLE = pd.read_csv(CALIBRATION / "calibrated_constrained_parameters.csv", index_col=0)
COLUMNS = [
    str(c) for c in TABLE.columns if str(c).split("[")[0] not in IGNORED_CALIBRATION
]


def structure(*, scale: bool, config: FairConfig | None = None) -> dict[str, Any]:
    run = load(f"calibrated_{SPEC_MEMBER}")
    return {
        "config": run.config if config is None else config,
        "time_axis": run.time_axis,
        "scale_prescribed_forcing": scale,
    }


def inputs() -> dict[str, Any]:
    """The `test_ensemble` inputs, with the prescribed forcing scale undone."""
    return _unscaled(load(f"calibrated_{SPEC_MEMBER}"))


@cache
def compiled(*, scale: bool) -> tuple[adapter.ConfiguredSpec, Template, Scenario]:
    spec = ADAPTER.spec(structure(scale=scale))
    collection = spec.bind(ADAPTER.inputs(spec, inputs()), spec.time_axis).collection()
    template = spec.compile(spec.time_axis, PrescribedLayout.of(collection))
    return spec, template, template.prepare(collection)


def members(*, scale: bool, table: pd.DataFrame = TABLE) -> list[Model]:
    """Each member of ``table`` instantiated from one template, run."""
    spec, template, scenario = compiled(scale=scale)
    models = []
    for patch in adapter.patches(spec, template, table):
        model = template.instantiate(scenario, patch)
        model.run()
        models.append(model)
    return models


def test_spec_matches_setup_model() -> None:
    run = load(f"calibrated_{SPEC_MEMBER}")
    spec = ADAPTER.spec(structure(scale=True))
    expected = setup_model(
        run.config, inputs(), run.time_axis, scale_prescribed_forcing=True
    )
    assert list(spec.components) == list(expected.spec.components)
    for label, component in spec.components.items():
        pa = _flatten(dict(component.parameters), "")
        pb = _flatten(dict(expected.spec.components[label].parameters), "")
        assert not [k for k in pa.keys() | pb.keys() if _changed(pa.get(k), pb.get(k))]
    assert spec.lags == expected.spec.lags
    assert spec.initial_values == expected.spec.initial_values
    prescribed = ADAPTER.inputs(spec, inputs())
    assert list(prescribed) == list(expected.prescribed)
    for name, series in prescribed.items():
        assert np.array_equal(series.values(), expected.prescribed[name].values())


def test_spec_validates() -> None:
    config = copy.deepcopy(load(f"calibrated_{SPEC_MEMBER}").config)
    config["climate"]["ocean_heat_capacity"][0] = -1.0
    with pytest.raises(InputValidationError, match="ocean_heat_capacity"):
        ADAPTER.spec(structure(scale=False, config=config))
    with pytest.raises(ValueError, match="unknown keys: seed"):
        ADAPTER.spec({**structure(scale=False), "seed": 1})
    spec = ADAPTER.spec(structure(scale=False))
    with pytest.raises(InputValidationError, match="Solar"):
        ADAPTER.inputs(
            spec,
            {k: v for k, v in inputs().items() if not k.endswith("|Solar")},
        )


def test_parameters_name_the_calibration_columns() -> None:
    run = load(f"calibrated_{SPEC_MEMBER}")
    space = ADAPTER.parameters(ADAPTER.spec(structure(scale=True)))
    assert set(COLUMNS) <= set(space.names())
    assert all(p.kind == ParameterKind.Value for p in space)
    co2 = space.get("baseline_concentration[CO2]")
    assert co2 is not None
    assert co2.default == TABLE.loc[SPEC_MEMBER, "baseline_concentration[CO2]"]
    assert {label for label, _ in co2.targets} == {"GasCycle", "GHGForcing"}
    assert co2.initial_values == [naming.concentration("CO2")]
    heat = space.get("ocean_heat_capacity[2]")
    assert heat is not None
    assert heat.default == run.config["climate"]["ocean_heat_capacity"][2]
    assert heat.targets == [("EnergyBalance", "/parameters/ocean_heat_capacity/2")]


@pytest.mark.parametrize("scale", [False, True])
def test_parameters_forcing_scale_of_prescribed_forcing(scale: bool) -> None:
    space = ADAPTER.parameters(ADAPTER.spec(structure(scale=scale)))
    solar = space.get("forcing_scale[Solar]")
    assert solar is not None
    assert [label for label, _ in solar.targets] == (
        ["ForcingAggregation"] if scale else []
    )


def _perturbed(value: float) -> float:
    return value * 1.25 if np.isfinite(value) and value != 0 else 0.5


def _assert_patch_matches_rebuild(names: list[str]) -> None:
    """Patching each parameter runs bitwise like rebuilding from a changed config."""
    spec, template, scenario = compiled(scale=True)
    space = ADAPTER.parameters(spec)
    accessors = dict(adapter._columns(spec.config))
    for name in names:
        parameter = space.get(name)
        assert parameter is not None, name
        if not (parameter.targets or parameter.initial_values):
            continue
        value = _perturbed(parameter.default)
        model = template.instantiate(scenario, space.patch(template, {name: value}))
        model.run()
        config = copy.deepcopy(spec.config)
        accessors[name][1](config, value)
        expected = setup_model(
            config, inputs(), spec.time_axis, scale_prescribed_forcing=True
        ).run()
        _assert_same_timeseries(model, expected)


def test_parameters_patch_matches_rebuild() -> None:
    _assert_patch_matches_rebuild(COLUMNS)


@pytest.mark.slow
def test_every_parameter_patch_matches_rebuild() -> None:
    spec = compiled(scale=True)[0]
    rest = [n for n in ADAPTER.parameters(spec).names() if n not in COLUMNS]
    _assert_patch_matches_rebuild(rest)


@pytest.mark.parametrize("scale", [False, True])
def test_members_match_setup_model(scale: bool) -> None:
    configs = calibration()
    time_axis = load(f"calibrated_{SPEC_MEMBER}").time_axis
    for member, model in zip(TABLE.index, members(scale=scale), strict=True):
        expected = setup_model(
            configs[member], inputs(), time_axis, scale_prescribed_forcing=scale
        ).run()
        _assert_same_timeseries(model, expected)


@pytest.mark.parametrize("scale", [False, True])
def test_members_match_run_ensemble(scale: bool) -> None:
    pytest.importorskip("xarray")
    configs = calibration()
    time_axis = load(f"calibrated_{SPEC_MEMBER}").time_axis
    result = run_ensemble(
        configs, {"historical": inputs()}, time_axis, scale_prescribed_forcing=scale
    )
    for member, model in zip(TABLE.index, members(scale=scale), strict=True):
        expected = result.sel(scenario="historical", config=member)
        outputs = model.timeseries()

        def values(variable: str) -> Any:
            series = outputs.get_timeseries_by_name(variable)
            assert series is not None, variable
            return series.values()

        layers = expected.layer.size
        for layer in range(layers):
            assert np.array_equal(
                expected.temperature.sel(layer=layer),
                values(naming.layer_temperature(layer)),
            )
        for attribute, variable in SCALAR_ATTRIBUTES.items():
            assert np.array_equal(expected[attribute], values(variable)), attribute
        for attribute, variables in species_outputs(configs[member]).items():
            for name, variable in variables.items():
                if outputs.get_timeseries_by_name(variable) is None:
                    continue
                assert np.array_equal(
                    expected[attribute].sel(specie=name),
                    values(variable),
                    equal_nan=True,
                ), (attribute, name)


@pytest.mark.parametrize(
    "column", ["erfari_radiative_efficiency[BC]", "aci_shape[Sulfur]"]
)
def test_zero_coefficient_needs_its_own_spec(column: str) -> None:
    spec, template, _ = compiled(scale=True)
    table = TABLE.copy()
    member = TABLE.index[1]
    table.loc[member, column] = 0.0
    with pytest.raises(ValueError, match=rf"member {member}: {re.escape(column)}"):
        adapter.patches(spec, template, table)


def test_nonzero_coefficient_where_the_spec_has_zero() -> None:
    config = copy.deepcopy(load(f"calibrated_{SPEC_MEMBER}").config)
    bc = next(s for s in config["species"] if s["name"] == "BC")
    bc["erfari_radiative_efficiency"] = 0.0
    spec = ADAPTER.spec(structure(scale=True, config=config))
    space = ADAPTER.parameters(spec)
    parameter = space.get("erfari_radiative_efficiency[BC]")
    assert parameter is not None
    assert parameter.targets == []
    collection = spec.bind(ADAPTER.inputs(spec, inputs()), spec.time_axis).collection()
    template = spec.compile(spec.time_axis, PrescribedLayout.of(collection))
    with pytest.raises(ValueError, match=r"erfari_radiative_efficiency\[BC\]"):
        adapter.patches(spec, template, TABLE)


def test_patches_reject_unknown_columns() -> None:
    spec, template, _ = compiled(scale=True)
    with pytest.raises(ValueError, match="molecular_weight"):
        adapter.patches(spec, template, TABLE.assign(**{"molecular_weight[CO2]": 44.0}))
    with pytest.raises(ValueError, match="climate_sensitivity is not a parameter"):
        adapter.patches(spec, template, TABLE.assign(climate_sensitivity=3.0))
    kept = adapter.patches(spec, template, TABLE.assign(**{"forcing_scale[Ar]": 2.0}))
    assert len(kept) == len(TABLE)


def test_patches_keep_every_member_when_no_column_has_targets() -> None:
    spec, template, _ = compiled(scale=False)
    table = TABLE[["forcing_scale[Solar]", "seed"]]
    found = adapter.patches(spec, template, table)
    assert len(found) == len(TABLE)
    assert all(p.is_empty() for p in found)
    assert adapter.patches(spec, template, table.iloc[:0]) == []


def test_parameters_of_array_climate() -> None:
    config = copy.deepcopy(load(f"calibrated_{SPEC_MEMBER}").config)
    for key in ("ocean_heat_capacity", "ocean_heat_transfer"):
        config["climate"][key] = np.asarray(config["climate"][key])
    space = ADAPTER.parameters(ADAPTER.spec(structure(scale=True, config=config)))
    heat = space.get("ocean_heat_transfer[1]")
    assert heat is not None
    assert heat.targets == [("EnergyBalance", "/parameters/ocean_heat_transfer/1")]
