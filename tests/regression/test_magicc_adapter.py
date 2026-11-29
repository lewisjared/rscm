"""The MAGICC7 adapter against translating each run with `from_magicc7`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import rscm
from rscm.core import ParameterKind, PrescribedLayout
from rscm.magicc import concentration_driven, emissions_driven, full, magicc7
from rscm.names import Convention
from rscm.spec import Adapter, _changed, _flatten
from rscm.validation import InputValidationError

from . import full_run
from .test_template import assert_same_timeseries, schema

if TYPE_CHECKING:
    from rscm.core import Model
    from rscm.spec import ModelSetup, ModelSpec

ADAPTER: Adapter = magicc7


def structure(run: full_run.FullRun, **extra: Any) -> dict[str, Any]:
    kwargs = {
        "time_axis": run.time_axis,
        "parameters": run.parameters,
        "convention": Convention.MAGICC7,
        **extra,
    }
    natural = magicc7.natural_emissions(kwargs, full_run.magicc7_emissions(run))
    return {**kwargs, "natural_emissions": natural}


def translated(run: full_run.FullRun, **kwargs: Any) -> ModelSetup:
    """The setup `from_magicc7` gives the run."""
    driven = kwargs.get("concentration_driven", False)
    setup_model = (
        concentration_driven.setup_model if driven else emissions_driven.setup_model
    )
    config, inputs = full.from_magicc7(
        run.time_axis,
        full_run.magicc7_emissions(run),
        convention=Convention.MAGICC7,
        **{"parameters": run.parameters, **kwargs},
    )
    return setup_model(config, inputs, run.time_axis)


def adapted(
    run: full_run.FullRun, values: dict[str, float] | None = None, **extra: Any
) -> Model:
    """The run through the adapter, compiled once and instantiated with ``values``."""
    spec = ADAPTER.spec(structure(run, **extra))
    prescribed = ADAPTER.inputs(spec, full_run.magicc7_emissions(run))
    collection = spec.bind(prescribed, run.time_axis).collection()
    template = spec.compile(run.time_axis, PrescribedLayout.of(collection))
    patch = ADAPTER.parameters(spec).patch(template, values or {})
    model = template.instantiate(template.prepare(collection), patch)
    model.run()
    return model


def assert_same_spec(a: ModelSpec, b: ModelSpec) -> None:
    assert a.name == b.name
    assert list(a.components) == list(b.components)
    for label, component in a.components.items():
        other = b.components[label]
        assert component.builder is other.builder, label
        pa = _flatten(dict(component.parameters), "")
        pb = _flatten(dict(other.parameters), "")
        changed = [k for k in pa.keys() | pb.keys() if _changed(pa.get(k), pb.get(k))]
        assert not changed, (label, changed)
    assert a.lags == b.lags
    assert a.initial_values == b.initial_values
    assert a.initial_grid_values == b.initial_grid_values
    assert a.grid_weights == b.grid_weights
    assert a.schema is not None
    assert b.schema is not None
    assert schema(a) == schema(b)


LOADS = {
    "emissions": (full_run.load, {}),
    "concentrations": (full_run.load_concentrations, {"concentration_driven": True}),
}


@pytest.mark.parametrize("kind", LOADS)
def test_spec_and_inputs_match_from_magicc7(kind):
    load, kwargs = LOADS[kind]
    run = load()
    expected = translated(run, **kwargs)
    assert_same_timeseries(adapted(run, **kwargs), expected.run())


@pytest.mark.parametrize(
    "load",
    [
        pytest.param(full_run.load_default, id="default"),
        pytest.param(lambda: full_run.load_ar6(126), id="ar6"),
        pytest.param(full_run.load_nitrogen, id="nitrogen"),
        pytest.param(full_run.load_sealevel, id="sealevel"),
        pytest.param(full_run.load_permafrost, id="permafrost"),
    ],
)
def test_spec_matches_the_setup_from_data(load):
    """The spec built without data has the schema `setup` builds from the inputs."""
    run = load()
    assert_same_spec(magicc7.spec(structure(run)), translated(run).spec)


def test_spec_and_inputs_match_concentration_driven_setup():
    run = full_run.load_concentrations()
    spec = magicc7.spec(structure(run, concentration_driven=True))
    expected = translated(run, concentration_driven=True)
    assert_same_spec(spec, expected.spec)
    prescribed = magicc7.inputs(spec, full_run.magicc7_emissions(run))
    assert list(prescribed) == list(expected.prescribed)


def test_climate_sensitivity_patch_matches_translation():
    run = full_run.load()
    model = adapted(run, {"core_climatesensitivity": 4.5})
    expected = translated(
        run, parameters={**run.parameters, "core_climatesensitivity": 4.5}
    )
    assert_same_timeseries(model, expected.run())


def test_parameters():
    run = full_run.load()
    spec = magicc7.spec(structure(run))
    space = magicc7.parameters(spec)
    ecs = space.get("core_climatesensitivity")
    assert ecs is not None
    assert ecs.kind == ParameterKind.Value
    assert ecs.default == run.parameters["core_climatesensitivity"]
    assert ecs.targets == list(magicc7.ECS_TARGETS)
    for group in ("co2", "ch4", "n2o", "fgas", "mhalo"):
        name = f"{group}_switchfromconc2emis_year"
        parameter = space.get(name)
        assert parameter is not None
        assert parameter.kind == ParameterKind.Structure
        assert parameter.default == float(run.parameters[name])
        assert parameter.targets == []
    assert set(space.names()) <= set(full.default_parameters())


def test_parameters_reject_a_structure_parameter_in_a_patch():
    run = full_run.load()
    spec = magicc7.spec(structure(run))
    prescribed = magicc7.inputs(spec, full_run.magicc7_emissions(run))
    collection = spec.bind(prescribed, run.time_axis).collection()
    template = spec.compile(run.time_axis, PrescribedLayout.of(collection))
    with pytest.raises(ValueError, match="co2_switchfromconc2emis_year"):
        magicc7.parameters(spec).patch(
            template, {"co2_switchfromconc2emis_year": 2000.0}
        )


def test_scenarios_differing_after_their_budget_years_share_a_spec():
    run = full_run.load()
    emissions = full_run.magicc7_emissions(run)
    later = run.years > 2010
    other = {name: np.where(later, 1.5 * v, v) for name, v in emissions.items()}
    kwargs = {
        "time_axis": run.time_axis,
        "parameters": run.parameters,
        "convention": Convention.MAGICC7,
    }
    natural = magicc7.natural_emissions(kwargs, emissions)
    assert magicc7.natural_emissions(kwargs, other) == natural
    first = magicc7.spec({**kwargs, "natural_emissions": natural})
    second = magicc7.spec(
        {**kwargs, "natural_emissions": magicc7.natural_emissions(kwargs, other)}
    )
    assert_same_spec(first, second)
    assert first.translation.parameters == second.translation.parameters
    a = magicc7.inputs(first, emissions)
    b = magicc7.inputs(second, other)
    assert list(a) == list(b)


def test_inputs_ignore_later_edits_to_the_input_files():
    run = full_run.load()
    files = full.load_inputs({**full.default_parameters(), **run.parameters})
    spec = magicc7.spec(structure(run, input_files=files))
    emissions = full_run.magicc7_emissions(run)
    before = magicc7.inputs(spec, emissions)
    for history in files.values():
        np.asarray(history.values)[...] = 0.0
    after = magicc7.inputs(spec, emissions)
    for name, series in before.items():
        values = np.asarray(after[name].values())
        assert np.array_equal(series.values(), values, equal_nan=True), name


def test_spec_needs_natural_emissions():
    run = full_run.load()
    with pytest.raises(ValueError, match="'natural_emissions'"):
        magicc7.spec({"time_axis": run.time_axis})


def test_spec_rejects_unknown_keys():
    run = full_run.load()
    with pytest.raises(ValueError, match="emissions"):
        magicc7.spec({**structure(run), "emissions": {}})


def test_inputs_check_the_emissions():
    run = full_run.load()
    spec = magicc7.spec(structure(run))
    emissions = full_run.magicc7_emissions(run)
    del emissions["CO2|Fossil"]
    with pytest.raises(InputValidationError, match=r"CO2\|Fossil"):
        magicc7.inputs(spec, emissions)


def test_adapter_is_reachable_from_rscm():
    assert rscm.Adapter is Adapter
    assert "Adapter" in dir(rscm)
