"""Calibrating over a compiled template with `Runner`."""

import _thread
import threading
import time

import numpy as np
import pytest

from rscm.calibrate import (
    EnsembleSampler,
    FunctionRunner,
    GaussianLikelihood,
    Optimiser,
    ParameterSet,
    PointEstimator,
    Runner,
    Target,
    Uniform,
    WalkerInit,
)
from rscm.component import Component, Input, Output
from rscm.core import (
    InterpolationStrategy,
    ModelBuilder,
    Parameter,
    ParameterKind,
    ParameterSpace,
    Patch,
    TimeAxis,
    Timeseries,
    TimeseriesCollection,
)
from rscm.spec import ComponentSpec, ModelSpec
from rscm.two_layer import TwoLayerBuilder

AXIS = TimeAxis.from_values(np.arange(1850.0, 1950.0, 5.0))
FORCING = "Effective Radiative Forcing"
TEMPERATURE = "Surface Air Temperature Change"
DEEP = "Ocean Temperature|Layer 2"
TWO_LAYER = dict(
    lambda0=1.0,
    a=0.0,
    deep_ocean_efficacy=1.0,
    ocean_heat_transfer=0.7,
    heat_capacity_deep=100.0,
    heat_capacity_surface=8.0,
)
NAMES = ["lambda0", "a"]


def two_layer(**parameters):
    return TwoLayerBuilder.from_parameters({**TWO_LAYER, **parameters}).build()


def forcing() -> TimeseriesCollection:
    collection = TimeseriesCollection()
    values = np.linspace(0.0, 3.0, len(AXIS))
    series = Timeseries(values, AXIS, "W/m^2", InterpolationStrategy.Next)
    collection.add_timeseries(FORCING, series)
    return collection


@pytest.fixture(scope="module")
def template():
    builder = ModelBuilder().with_time_axis(AXIS)
    builder.with_component_as("Climate", two_layer())
    builder.with_prescribed_collection(forcing())
    builder.with_initial_values({TEMPERATURE: 0.0, DEEP: 0.0})
    return builder.compile()


@pytest.fixture(scope="module")
def scenario(template):
    return template.prepare(forcing())


def make_space():
    return ParameterSpace(
        [
            Parameter(
                name,
                ParameterKind.Value,
                TWO_LAYER[name],
                targets=[("Climate", f"/parameters/{name}")],
            )
            for name in NAMES
        ]
        + [
            Parameter(
                "layers",
                ParameterKind.Structure,
                2.0,
                targets=[("Climate", "/parameters/a")],
            )
        ]
    )


@pytest.fixture(scope="module")
def space():
    return make_space()


class TwoLayer:
    """The template's model as an adapter."""

    @staticmethod
    def spec(structure):
        return ModelSpec(
            components={"Climate": ComponentSpec(TwoLayerBuilder, TWO_LAYER)},
            initial_values={TEMPERATURE: 0.0, DEEP: 0.0},
        )

    @staticmethod
    def inputs(spec, scenario):
        return {FORCING: scenario.get_timeseries_by_name(FORCING)}

    @staticmethod
    def parameters(spec):
        return make_space()


def function_runner(template, scenario):
    def run(parameters):
        patch = Patch(components={"Climate": two_layer(**parameters)})
        model = template.instantiate(scenario, patch)
        model.run()
        series = model.timeseries().get_timeseries_by_name(TEMPERATURE)
        return {
            TEMPERATURE: {
                float(t): float(v)
                for t, v in zip(AXIS.values(), series.values())
                if not np.isnan(v)
            }
        }

    return FunctionRunner(run, NAMES, [TEMPERATURE])


def calibration():
    parameters = ParameterSet()
    parameters.add("lambda0", Uniform(0.5, 2.0))
    parameters.add("a", Uniform(0.0, 0.1))
    target = Target()
    for year, warming in [(1900.0, 0.6), (1925.0, 1.0), (1945.0, 1.4)]:
        target.add_observation(TEMPERATURE, year, warming, 0.1)
    return parameters, GaussianLikelihood(), target


def sample(runner):
    parameters, likelihood, target = calibration()
    sampler = EnsembleSampler(parameters, runner, likelihood, target)
    chain = sampler.run(20, WalkerInit.from_prior(), n_walkers=8, seed=0)
    return chain.flat_samples(), chain.flat_log_probs()


def runner(template, scenario, space, n_threads=None):
    return Runner(
        template,
        scenario,
        space,
        parameters=NAMES,
        outputs=[TEMPERATURE],
        n_threads=n_threads,
    )


def assert_same_chain(actual, expected):
    for a, e in zip(actual, expected):
        assert a.tobytes() == e.tobytes()


def test_chain_matches_the_function_runner(template, scenario, space):
    expected = sample(function_runner(template, scenario))
    assert np.isfinite(expected[1]).all()
    assert_same_chain(sample(runner(template, scenario, space, n_threads=2)), expected)


def test_an_adapter_gives_the_template_chain(template, scenario, space):
    expected = sample(runner(template, scenario, space))
    adapted = Runner(
        TwoLayer, {}, forcing(), AXIS, parameters=NAMES, outputs=[TEMPERATURE]
    )
    assert_same_chain(sample(adapted), expected)


def test_takes_the_template_form_by_keyword(template, scenario, space):
    built = Runner(
        template=template,
        scenario=scenario,
        space=space,
        parameters=NAMES,
        outputs=[TEMPERATURE],
    )
    assert built.parameter_names == NAMES


def test_thread_count_does_not_change_the_chain(template, scenario, space):
    one = sample(runner(template, scenario, space, n_threads=1))
    four = sample(runner(template, scenario, space, n_threads=4))
    assert_same_chain(four, one)


def test_point_estimate_matches_the_function_runner(template, scenario, space):
    def optimise(runner):
        parameters, likelihood, target = calibration()
        estimator = PointEstimator(parameters, runner, likelihood, target)
        result = estimator.optimise(Optimiser.random_search(), n_samples=50, seed=0)
        return result.best_parameters, result.best_log_likelihood

    assert optimise(runner(template, scenario, space)) == optimise(
        function_runner(template, scenario)
    )


def test_a_structure_parameter_raises_naming_it(template, scenario, space):
    with pytest.raises(ValueError, match="'layers' is a Structure parameter"):
        Runner(
            template,
            scenario,
            space,
            parameters=["lambda0", "layers"],
            outputs=[TEMPERATURE],
        )


def test_an_unknown_parameter_raises_naming_it(template, scenario, space):
    with pytest.raises(ValueError, match="Unknown parameter 'lambda'"):
        Runner(template, scenario, space, parameters=["lambda"], outputs=[TEMPERATURE])


def test_an_unknown_output_raises_naming_it(template, scenario, space):
    with pytest.raises(ValueError, match="'Surface Temperature'"):
        Runner(
            template,
            scenario,
            space,
            parameters=NAMES,
            outputs=["Surface Temperature"],
        )


def test_attributes(template, scenario, space):
    built = runner(template, scenario, space, n_threads=3)
    assert built.parameter_names == NAMES
    assert built.output_variables == [TEMPERATURE]
    assert built.n_threads == 3
    assert repr(built).startswith('Runner(parameter_names=["lambda0", "a"]')


class Interrupting(Component):
    forcing = Input(FORCING, unit="W/m^2")
    out = Output("Interrupted Forcing", unit="W/m^2")

    def solve(self, t_current, t_next, inputs):
        raise KeyboardInterrupt


@pytest.mark.parametrize("estimator", ["sampler", "point"])
def test_an_interrupt_in_a_member_is_raised(estimator, space):
    builder = ModelBuilder().with_time_axis(AXIS)
    builder.with_component_as("Climate", two_layer())
    builder.with_component_as("Interrupting", Interrupting())
    builder.with_prescribed_collection(forcing())
    builder.with_initial_values({TEMPERATURE: 0.0, DEEP: 0.0})
    template = builder.compile()
    built = runner(template, template.prepare(forcing()), space, n_threads=2)
    parameters, likelihood, target = calibration()
    with pytest.raises(KeyboardInterrupt):
        if estimator == "sampler":
            sampler = EnsembleSampler(parameters, built, likelihood, target)
            sampler.run(2, WalkerInit.from_prior(), n_walkers=4, seed=0)
        else:
            point = PointEstimator(parameters, built, likelihood, target)
            point.optimise(Optimiser.random_search(), n_samples=4, seed=0)


@pytest.mark.parametrize("estimator", ["sampler", "point"])
def test_a_pending_signal_stops_the_calibration(estimator, template, scenario, space):
    built = runner(template, scenario, space, n_threads=2)
    parameters, likelihood, target = calibration()
    timer = threading.Timer(0.2, _thread.interrupt_main)
    timer.start()
    start = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        if estimator == "sampler":
            sampler = EnsembleSampler(parameters, built, likelihood, target)
            sampler.run(1_000_000, WalkerInit.from_prior(), n_walkers=4, seed=0)
        else:
            point = PointEstimator(parameters, built, likelihood, target)
            point.optimise(Optimiser.random_search(), n_samples=2_000_000, seed=0)
    timer.join()
    assert time.monotonic() - start < 30
