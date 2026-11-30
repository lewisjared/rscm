"""Running one member of an adapter with `rscm.run_one`."""

import numpy as np
import pytest

import rscm
from rscm.core import (
    InterpolationStrategy,
    Parameter,
    ParameterKind,
    ParameterSpace,
    TimeAxis,
    Timeseries,
)
from rscm.spec import ComponentSpec, ModelSpec
from rscm.two_layer import TwoLayerBuilder

AXIS = TimeAxis.from_values(np.arange(1850.0, 1950.0, 5.0))
FORCING = "Effective Radiative Forcing"
TEMPERATURE = "Surface Air Temperature Change"
TWO_LAYER = dict(
    lambda0=1.0,
    a=0.0,
    deep_ocean_efficacy=1.0,
    ocean_heat_transfer=0.7,
    heat_capacity_deep=100.0,
    heat_capacity_surface=8.0,
)
SCENARIO = Timeseries(
    np.linspace(0.0, 3.0, len(AXIS)), AXIS, "W/m^2", InterpolationStrategy.Next
)


class TwoLayer:
    """A two-layer model whose structure sets its parameters, with ``a`` structural."""

    @staticmethod
    def spec(structure):
        climate = ComponentSpec(TwoLayerBuilder, TWO_LAYER | structure)
        return ModelSpec(
            components={"Climate": climate},
            initial_values={TEMPERATURE: 0.0, "Ocean Temperature|Layer 2": 0.0},
        )

    @staticmethod
    def inputs(spec, scenario):
        return {FORCING: scenario}

    @classmethod
    def patches(cls, spec, template, table):
        return cls.parameters(spec).patches(template, table)

    @staticmethod
    def parameters(spec):
        parameters = spec.components["Climate"].parameters
        return ParameterSpace(
            [
                Parameter("a", ParameterKind.Structure, parameters["a"]),
                Parameter(
                    "lambda0",
                    ParameterKind.Value,
                    parameters["lambda0"],
                    targets=[("Climate", "/parameters/lambda0")],
                ),
                Parameter("forcing_scale", ParameterKind.Scenario, 1.0),
            ]
        )


def temperature(model):
    return model.timeseries().get_timeseries_by_name(TEMPERATURE).values()


def test_parameters_match_a_structure_setting_them():
    values = {"a": 0.05, "lambda0": 1.5}
    patched = rscm.run_one(TwoLayer, {}, SCENARIO, AXIS, parameters=values)
    expected = rscm.run_one(TwoLayer, values, SCENARIO, AXIS)
    assert temperature(patched).tobytes() == temperature(expected).tobytes()
    assert not np.array_equal(
        temperature(patched), temperature(rscm.run_one(TwoLayer, {}, SCENARIO, AXIS))
    )


@pytest.mark.parametrize(
    ("name", "match"),
    [
        ("forcing_scale", "'forcing_scale' is a Scenario parameter"),
        ("gamma", "Unknown parameter 'gamma'"),
    ],
)
def test_rejects_a_scenario_or_unknown_parameter(name, match):
    with pytest.raises(ValueError, match=match):
        rscm.run_one(TwoLayer, {}, SCENARIO, AXIS, parameters={name: 2.0})
