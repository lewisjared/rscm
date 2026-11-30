"""Describing, inspecting and building a model from a spec."""

import dataclasses

import numpy as np
import pytest

from rscm.core import (
    GridType,
    InterpolationStrategy,
    PrescribedLayout,
    Timeseries,
    VariableSchema,
)
from rscm.example_components import LinearConcentration
from rscm.spec import ComponentSpec, Lag, ModelSpec, _flatten, collection
from rscm.two_layer import TwoLayerBuilder

TWO_LAYER = {
    "lambda0": 1.0,
    "a": 0.0,
    "deep_ocean_efficacy": 1.0,
    "ocean_heat_transfer": 0.5,
    "heat_capacity_deep": 100.0,
    "heat_capacity_surface": 8.0,
}
ERF = "Effective Radiative Forcing"


@pytest.fixture
def spec():
    return ModelSpec(
        components={"TwoLayer": ComponentSpec(TwoLayerBuilder, TWO_LAYER)},
        initial_values={
            "Surface Air Temperature Change": 0.0,
            "Ocean Temperature|Layer 2": 0.0,
        },
        name="Two layer",
    )


@pytest.fixture
def forcing(time_axis):
    return Timeseries(
        np.ones(len(time_axis)), time_axis, "W/m^2", InterpolationStrategy.Linear
    )


def test_builder_lists_prescribed_inputs(spec, time_axis):
    (needed,) = spec.builder(time_axis).prescribed_inputs()
    assert (needed.definition.name, needed.consumers, needed.supplied) == (
        ERF,
        ["TwoLayer"],
        False,
    )
    with pytest.raises(ValueError, match=ERF):
        spec.builder(time_axis).build()


def test_collection_compiles_and_runs(spec, forcing, time_axis):
    data = collection({ERF: forcing})
    assert list(data) == [ERF]
    template = spec.compile(time_axis, PrescribedLayout.of(data))
    model = template.instantiate(template.prepare(data))
    model.run()
    assert model.finished()


def test_describe(spec):
    assert spec.describe() == "\n".join(
        [
            "Two layer",
            "  components (1, in the order added)",
            "    TwoLayer  6 parameters",
            "  lags (0)",
            "  initial values: 2 scalar, 0 gridded",
        ]
    )


def test_python_component_takes_keyword_parameters():
    component = ComponentSpec(LinearConcentration, {"decay_rate": 0.1}).build()
    assert component.decay_rate == 0.1


def test_grid_weights_are_keyed_by_grid():
    spec = ModelSpec(components={}, grid_weights={GridType.FourBox: [0.25] * 4})
    assert spec.grid_weights[GridType.FourBox] == [0.25] * 4


def test_diff(spec):
    b = ModelSpec(
        components={
            "TwoLayer": ComponentSpec(TwoLayerBuilder, {**TWO_LAYER, "lambda0": 1.2})
        },
        lags=(Lag("Surface Air Temperature Change"),),
        name="Two layer, stronger feedback",
    )

    assert spec.diff(b) == "\n".join(
        [
            "Two layer -> Two layer, stronger feedback",
            "  ~ TwoLayer.lambda0: 1.0 -> 1.2",
            "  ~ initial values: 2 removed",
            "  + lag Surface Air Temperature Change -> every consumer",
        ]
    )
    assert spec.diff(spec).endswith("identical")


def test_diff_reports_replaced_builders_and_grid_values(spec):
    b = ModelSpec(
        components={"TwoLayer": ComponentSpec(LinearConcentration, TWO_LAYER)},
        initial_values=spec.initial_values,
        initial_grid_values={"Forcing": [1.0, 2.0, 3.0, 4.0]},
        name="Two layer",
    )

    assert spec.diff(b).splitlines()[1:] == [
        "  ~ TwoLayer: TwoLayerBuilder -> LinearConcentration",
        "  ~ initial grid values: 1 added",
    ]


def test_spec_keeps_a_copy_of_its_parameters():
    parameters = {"agents": [{"variable": "A", "efficacy": 1.0}]}
    component = ComponentSpec(TwoLayerBuilder, parameters)
    parameters["agents"][0]["efficacy"] = 2.0
    assert component.parameters["agents"][0]["efficacy"] == 1.0


def test_spec_copies_nested_lists_and_other_objects():
    values = [[1.0, 2.0], [3.0, 4.0]]
    pattern = np.array([0.1, 0.2])
    component = ComponentSpec(
        TwoLayerBuilder, {"forcing": {"values": values}, "pattern": pattern}
    )
    values[0][0] = 9.0
    pattern[0] = 9.0
    assert component.parameters["forcing"]["values"] == [[1.0, 2.0], [3.0, 4.0]]
    assert component.parameters["pattern"][0] == 0.1


def test_spec_shares_read_only_arrays():
    shared = np.array([0.1, 0.2])
    shared.flags.writeable = False
    view = np.array([0.1, 0.2])[:]
    view.flags.writeable = False
    component = ComponentSpec(TwoLayerBuilder, {"shared": shared, "view": view})
    assert component.parameters["shared"] is shared
    assert component.parameters["view"] is not view

    objects = np.array([[1.0]], dtype=object)
    objects.flags.writeable = False
    component = ComponentSpec(TwoLayerBuilder, {"objects": objects})
    assert component.parameters["objects"] is not objects


def test_diff_compares_arrays(spec):
    def setup(values):
        parameters = {**TWO_LAYER, "values": np.array(values)}
        return dataclasses.replace(
            spec, components={"TwoLayer": ComponentSpec(TwoLayerBuilder, parameters)}
        )

    a = setup([1.0] * 5)
    assert a.diff(setup([1.0] * 5)).endswith("identical")
    assert a.diff(setup([2.0] * 5)).splitlines()[1:] == [
        "  ~ TwoLayer.values: <5 values> -> <5 values>"
    ]
    assert setup(0.1).diff(setup(0.2)).splitlines()[1:] == [
        "  ~ TwoLayer.values: array(0.1) -> array(0.2)"
    ]
    assert setup(["a"]).diff(setup(["a"])).endswith("identical")


def test_diff_shows_ragged_lists(spec):
    def setup(values):
        parameters = {**TWO_LAYER, "values": values}
        return dataclasses.replace(
            spec, components={"TwoLayer": ComponentSpec(TwoLayerBuilder, parameters)}
        )

    assert setup([[1], [2, 3]]).diff(setup([[1], [2, 4]])).splitlines()[1:] == [
        "  ~ TwoLayer.values: [[1], [2, 3]] -> [[1], [2, 4]]"
    ]


def test_flatten_keeps_identities_that_share_a_last_segment():
    agents = [
        {"variable": "Emissions|CO2", "scale": 1.0},
        {"variable": "Concentrations|CO2", "scale": 2.0},
        {"variable": "Concentrations|CO2", "scale": 3.0},
    ]
    flat = _flatten({"agents": agents}, "")
    assert {k: v for k, v in flat.items() if k.endswith(".scale")} == {
        "agents[Emissions|CO2].scale": 1.0,
        "agents[Concentrations|CO2#1].scale": 2.0,
        "agents[Concentrations|CO2#2].scale": 3.0,
    }


def test_diff_reports_grid_weights_and_schema(spec):
    schema = VariableSchema()
    schema.add_variable("Forcing", "W/m^2")
    other = dataclasses.replace(
        spec, grid_weights={GridType.FourBox: [0.25] * 4}, schema=schema
    )

    assert spec.diff(other).splitlines()[1:] == [
        "  ~ FourBox weights: None -> [0.25, 0.25, 0.25, 0.25]",
        "  ~ schema variables: 1 added",
    ]


def test_spec_keeps_a_copy_of_its_components_and_lags():
    components = {"TwoLayer": ComponentSpec(TwoLayerBuilder, TWO_LAYER)}
    lags = [Lag("Surface Air Temperature Change")]
    spec = ModelSpec(components=components, lags=lags)
    components.clear()
    lags.clear()
    assert list(spec.components) == ["TwoLayer"]
    assert len(spec.lags) == 1
