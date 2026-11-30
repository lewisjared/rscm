"""The MAGICC7 adapter against translating each run with `from_magicc7`."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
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
    from collections.abc import Iterable, Mapping

    from rscm.core import Model, ParameterSpace, Scenario, Template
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
    keys = {name.partition("[")[0] for name in space.names()}
    switches = {f"{g}_switchfromconc2emis_year" for g in full.CONCENTRATION_UNITS}
    assert keys <= {*magicc7.AR6_KEYS, *switches}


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


def test_spec_takes_structure_values_by_name():
    run = full_run.load()
    base = structure(run)
    values = {"pf_apply": 1, "oceancc_model": "HILDA"}
    by_name = magicc7.spec({**base, **values})
    merged = magicc7.spec({**base, "parameters": {**run.parameters, **values}})
    assert_same_spec(by_name, merged)
    with pytest.raises(AssertionError):
        assert_same_spec(by_name, magicc7.spec(base))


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


def compiled(
    run: full_run.FullRun, **extra: Any
) -> tuple[magicc7.MAGICC7Spec, Template, Scenario]:
    spec = magicc7.spec(structure(run, **extra))
    prescribed = magicc7.inputs(spec, full_run.magicc7_emissions(run))
    collection = spec.bind(prescribed, run.time_axis).collection()
    template = spec.compile(run.time_axis, PrescribedLayout.of(collection))
    return spec, template, template.prepare(collection)


def with_values(
    parameters: Mapping[str, Any], values: Mapping[str, float]
) -> dict[str, Any]:
    """MAGICC7 parameters with each ``<key>`` or ``<key>[<index>]`` value set."""
    out = dict(parameters)
    for name, value in values.items():
        key, _, index = name.partition("[")
        if index:
            out[key] = [*out[key]]
            out[key][int(index.rstrip("]"))] = value
        else:
            out[key] = value
    return out


def nudged(space: ParameterSpace, names: Iterable[str]) -> dict[str, float]:
    """Each parameter's default moved a little, to the next integer from an integer."""
    out = {}
    for name in names:
        parameter = space.get(name)
        assert parameter is not None, name
        default = parameter.default
        out[name] = int(default) + 1 if default.is_integer() else default * 1.02
    return out


def pointers(value: Any, prefix: str = "") -> dict[str, Any]:
    """Every leaf of a component's parameters by its RFC 6901 pointer."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            out |= pointers(item, f"{prefix}/{key}")
        return out
    if isinstance(value, list | tuple):
        out = {}
        for index, item in enumerate(value):
            out |= pointers(item, f"{prefix}/{index}")
        return out
    return {prefix: value}


def changed_fields(a: ModelSpec, b: ModelSpec) -> list[tuple[str, str, Any]]:
    """Each component field that differs from ``a`` in ``b``, with its new value."""
    out = []
    for label, component in b.components.items():
        pa = pointers(dict(a.components[label].parameters), "/parameters")
        pb = pointers(dict(component.parameters), "/parameters")
        out += [
            (label, k, pb.get(k))
            for k in sorted(pa.keys() | pb.keys())
            if _changed(pa.get(k), pb.get(k))
        ]
    return out


def test_ar6_space_declares_every_fixture_key():
    run = full_run.load_ar6(0)
    space = magicc7.parameters(magicc7.spec(structure(run)))
    config = full_run.ar6_config(0)
    assert list(config) == list(magicc7.AR6_KEYS)
    for key, value in config.items():
        if key == "oceancc_model":
            assert key not in space
            continue
        if isinstance(value, list):
            elements = {f"{key}[{i}]": v for i, v in enumerate(value)}
        else:
            elements = {key: value}
        structural = key in magicc7.AR6_STRUCTURE_KEYS
        for name, element in elements.items():
            parameter = space.get(name)
            assert parameter is not None, name
            assert parameter.default == float(element), name
            assert parameter.kind == (
                ParameterKind.Structure if structural else ParameterKind.Value
            ), name
            if structural:
                assert not parameter.targets, name


def sealevel_from_parameters() -> full_run.FullRun:
    """The sea level run, with thermal expansion from its parameters, not a file."""
    run = full_run.load_sealevel()
    return replace(run, parameters={**run.parameters, "file_slr_thexp_params": ""})


SPACE_LOADS = {
    "ar6": lambda: full_run.load_ar6(0),
    "harmonised": full_run.load_default,
    "sealevel": sealevel_from_parameters,
}


@pytest.mark.parametrize("load", SPACE_LOADS)
def test_ar6_space_targets_every_field_a_key_sets(load):
    """Translating each nudged value changes exactly the fields its targets name."""
    run = SPACE_LOADS[load]()
    base = structure(run)
    spec = magicc7.spec(base)
    space = magicc7.parameters(spec)
    for parameter in space:
        if parameter.kind != ParameterKind.Value:
            continue
        name = parameter.name
        values = nudged(space, [name])
        other = magicc7.spec(
            {**base, "parameters": with_values(run.parameters, values)}
        )
        changed = changed_fields(spec, other)
        assert sorted((label, k) for label, k, _ in changed) == sorted(
            parameter.targets
        ), name
        assert all(value == values[name] for *_, value in changed), name
        initial = [
            variable
            for variable, value in other.initial_values.items()
            if _changed(spec.initial_values[variable], value)
        ]
        assert initial == parameter.initial_values, name


GROUPS = (
    "TerrestrialCarbon",
    "OceanCarbon",
    "ClimateUDEB",
    "GHGForcing",
    "HalocarbonChemistry",
    "OzoneForcing",
    "Permafrost",
    "NitrateCloudForcing",
    "ForcingAggregation",
)


@pytest.mark.parametrize("load", SPACE_LOADS)
@pytest.mark.parametrize("group", GROUPS)
def test_ar6_patches_match_translation(load, group):
    """Patching every parameter that sets a component matches translating the values."""
    run = SPACE_LOADS[load]()
    spec, template, scenario = compiled(run)
    space = magicc7.parameters(spec)
    names = [
        p.name
        for p in space
        if p.kind == ParameterKind.Value and any(t[0] == group for t in p.targets)
    ]
    if not names:
        pytest.skip(f"no parameter sets {group}")
    values = nudged(space, names)
    resolved = with_values(spec.translation.parameters, values)
    table = {
        key: [resolved[key]]
        for key in magicc7.AR6_KEYS
        if resolved.get(key) is not None
    }
    (patch,) = magicc7.patches(spec, template, table)
    model = template.instantiate(scenario, patch)
    model.run()
    expected = translated(run, parameters=with_values(run.parameters, values))
    assert_same_timeseries(model, expected.run())


@pytest.fixture(scope="module")
def ar6_compiled() -> tuple[magicc7.MAGICC7Spec, Template, Scenario]:
    return compiled(full_run.load_ar6(0))


def test_ar6_patches_reject_a_differing_structure_value(ar6_compiled):
    spec, template, _ = ar6_compiled
    table = full_run.ar6_table((0, 126))
    table["pf_apply"][1] = 0
    with pytest.raises(ValueError, match="member 1: pf_apply is 0"):
        magicc7.patches(spec, template, table)


def test_ar6_patches_reject_a_differing_ocean_carbon_model(ar6_compiled):
    spec, template, _ = ar6_compiled
    table = full_run.ar6_table((0, 126))
    table["oceancc_model"][0] = "2D-BERN"
    with pytest.raises(ValueError, match="member 0: oceancc_model"):
        magicc7.patches(spec, template, table)


def test_ar6_patches_check_values_as_from_magicc7(ar6_compiled):
    spec, template, _ = ar6_compiled
    table = full_run.ar6_table((0, 126, 444))
    table["core_climatesensitivity"][2] = -1.0
    with pytest.raises(
        InputValidationError, match=r"member 2 core_climatesensitivity: -1\.0 must be"
    ):
        magicc7.patches(spec, template, table)


def test_ar6_patches_reject_an_unknown_key(ar6_compiled):
    spec, template, _ = ar6_compiled
    table = {**full_run.ar6_table((0,)), "ch4_tausoil": [150.0]}
    with pytest.raises(ValueError, match="'ch4_tausoil' is not a parameter"):
        magicc7.patches(spec, template, table)


def test_ar6_patches_reject_a_list_of_the_wrong_length(ar6_compiled):
    spec, template, _ = ar6_compiled
    table = full_run.ar6_table((0,))
    table["rf_regions_no3"] = [[1.0, 1.0]]
    with pytest.raises(ValueError, match="'rf_regions_no3' needs 4 values"):
        magicc7.patches(spec, template, table)


def test_ar6_patches_take_a_dataframe(ar6_compiled):
    spec, template, scenario = ar6_compiled
    table = full_run.ar6_table((0, 126))
    from_frame = magicc7.patches(spec, template, pd.DataFrame(table))
    from_mapping = magicc7.patches(spec, template, table)
    assert len(from_frame) == len(from_mapping) == 2
    for a, b in zip(from_frame, from_mapping, strict=True):
        first = template.instantiate(scenario, a)
        second = template.instantiate(scenario, b)
        first.run()
        second.run()
        assert_same_timeseries(first, second)


def test_ar6_patches_of_an_empty_table(ar6_compiled):
    spec, template, _ = ar6_compiled
    assert (
        magicc7.patches(spec, template, {key: [] for key in full_run.ar6_config(0)})
        == []
    )


def test_ar6_patches_without_targets_are_empty(ar6_compiled):
    spec, template, _ = ar6_compiled
    table = {key: full_run.ar6_table((0, 126))[key] for key in ("pf_apply", "endyear")}
    patches = magicc7.patches(spec, template, table)
    assert [patch.is_empty() for patch in patches] == [True, True]


def test_ar6_patches_check_types_before_converting(ar6_compiled):
    spec, template, _ = ar6_compiled
    table = full_run.ar6_table((0, 126))
    table["core_climatesensitivity"][1] = "three"
    with pytest.raises(InputValidationError, match="member 1 core_climatesensitivity"):
        magicc7.patches(spec, template, table)


def test_ar6_space_splits_an_array_pattern():
    run = full_run.load_ar6(0)
    pattern = run.parameters["rf_regions_no3"]
    parameters = {**run.parameters, "rf_regions_no3": np.array(pattern)}
    space = magicc7.parameters(
        magicc7.spec(structure(replace(run, parameters=parameters)))
    )
    for i, value in enumerate(pattern):
        parameter = space.get(f"rf_regions_no3[{i}]")
        assert parameter is not None
        assert parameter.default == value
