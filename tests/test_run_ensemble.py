"""Running every scenario and patch of a template into a dense output array."""

import numpy as np
import pytest

from rscm._lib.two_layer import TwoLayerBuilder
from rscm.component import Component, Input, Output
from rscm.core import (
    InterpolationStrategy,
    ModelBuilder,
    Patch,
    ThreadPool,
    TimeAxis,
    Timeseries,
    TimeseriesCollection,
    run_ensemble,
)

AXIS = TimeAxis.from_values(np.arange(1850.0, 2000.0, 5))
FORCING = "Effective Radiative Forcing"
TEMPERATURE = "Surface Air Temperature Change"
DEEP = "Ocean Temperature|Layer 2"


def forcing(scale: float) -> TimeseriesCollection:
    collection = TimeseriesCollection()
    values = scale * np.linspace(0.0, 3.0, len(AXIS))
    series = Timeseries(values, AXIS, "W/m^2", InterpolationStrategy.Next)
    collection.add_timeseries(FORCING, series)
    return collection


def two_layer(lambda0: float):
    return TwoLayerBuilder.from_parameters(
        {
            "lambda0": lambda0,
            "a": 0.0,
            "deep_ocean_efficacy": 1.0,
            "ocean_heat_transfer": 0.7,
            "heat_capacity_deep": 100.0,
            "heat_capacity_surface": 8.0,
        }
    ).build()


class Amplified(Component):
    forcing = Input(FORCING, unit="W/m^2")
    out = Output("Amplified Forcing", unit="W/m^2")

    def __init__(self, factor: float, interrupt_copy: bool = False):
        self.factor = factor
        self.interrupt_copy = interrupt_copy

    def __deepcopy__(self, memo):
        if self.interrupt_copy:
            raise KeyboardInterrupt
        return Amplified(self.factor)

    def solve(self, t_current, t_next, inputs):
        if self.factor < 0:
            raise ValueError("negative factor")  # noqa: TRY003
        return self.Outputs(out=self.factor * inputs.forcing.get())


def compile_with(component):
    builder = ModelBuilder().with_time_axis(AXIS).with_component_as("C", component)
    builder.with_prescribed_collection(forcing(1.0))
    builder.with_initial_values({TEMPERATURE: 0.0, DEEP: 0.0})
    return builder.compile()


@pytest.fixture
def rust_case():
    template = compile_with(two_layer(1.0))
    patches = [
        Patch(components={"C": two_layer(lambda0)}, initial_values={DEEP: lambda0})
        for lambda0 in [0.7, 1.1, 1.6]
    ]
    return template, patches, [TEMPERATURE, DEEP]


@pytest.fixture
def python_case():
    builder = ModelBuilder().with_time_axis(AXIS).with_component_as("C", Amplified(1.0))
    builder.with_prescribed_collection(forcing(1.0))
    template = builder.compile()
    patches = [Patch(components={"C": Amplified(f)}) for f in [0.5, 2.0, 3.5]]
    return template, patches, ["Amplified Forcing"]


def instantiated(template, scenarios, patches, outputs):
    values = np.full((len(scenarios), len(patches), len(outputs), len(AXIS)), np.nan)
    for s, scenario in enumerate(scenarios):
        for m, patch in enumerate(patches):
            model = template.instantiate(scenario, patch)
            model.run()
            for v, name in enumerate(outputs):
                series = model.timeseries().get_timeseries_by_name(name)
                values[s, m, v] = series.values()
    return values


@pytest.mark.parametrize("case", ["rust_case", "python_case"])
def test_values_match_the_instantiate_loop(request, case):
    template, patches, outputs = request.getfixturevalue(case)
    scenarios = [template.prepare(forcing(scale)) for scale in [1.0, 2.5]]

    output = run_ensemble(template, scenarios, patches, outputs, n_threads=2)

    expected = instantiated(template, scenarios, patches, outputs)
    assert output.values.shape == expected.shape
    assert output.values.tobytes() == expected.tobytes()
    assert output.outputs == outputs
    assert np.array_equal(output.time, AXIS.values())
    assert output.errors == []


@pytest.mark.parametrize("case", ["rust_case", "python_case"])
def test_thread_count_does_not_change_values(request, case):
    template, patches, outputs = request.getfixturevalue(case)
    scenarios = [template.prepare(forcing(scale)) for scale in [1.0, 2.5]]

    one = run_ensemble(template, scenarios, patches, outputs, n_threads=1)
    four = run_ensemble(template, scenarios, patches, outputs, pool=ThreadPool(4))
    assert one.values.tobytes() == four.values.tobytes()


def test_units_are_the_stored_ones(rust_case):
    template, patches, outputs = rust_case
    output = run_ensemble(template, [template.prepare(forcing(1.0))], patches, outputs)
    assert output.units == ["K", "K"]


def test_an_unknown_output_raises_naming_it(rust_case):
    template, patches, _ = rust_case
    scenarios = [template.prepare(forcing(1.0))]
    with pytest.raises(ValueError, match=f"'Surface Air Temperature'.*'{TEMPERATURE}'"):
        run_ensemble(template, scenarios, patches, ["Surface Air Temperature"])


def test_a_failed_member_is_reported_and_the_others_run(python_case):
    template, _, outputs = python_case
    scenario = template.prepare(forcing(1.0))
    patches = [Patch(components={"C": Amplified(f)}) for f in [0.5, -1.0, 2.0]]

    output = run_ensemble(template, [scenario], patches, outputs)

    assert [(s, m) for s, m, _ in output.errors] == [(0, 1)]
    assert "negative factor" in output.errors[0][2]
    assert np.isnan(output.values[0, 1]).all()
    expected = instantiated(template, [scenario], [patches[0], patches[2]], outputs)
    assert output.values[:, [0, 2]].tobytes() == expected.tobytes()


def test_an_interrupt_from_any_member_is_raised_ahead_of_other_errors(python_case):
    template, _, outputs = python_case
    scenario = template.prepare(forcing(1.0))
    patches = [
        Patch(components={"C": Amplified(-1.0)}),
        Patch(components={"C": Amplified(1.0, interrupt_copy=True)}),
    ]
    with pytest.raises(KeyboardInterrupt):
        run_ensemble(template, [scenario], patches, outputs)
