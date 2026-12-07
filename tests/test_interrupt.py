"""Ctrl-C stops runs that release the GIL."""

import signal
import threading
import time
from contextlib import contextmanager

import numpy as np
import pytest
from test_runners import ADAPTER, OUTPUTS, TABLE

import rscm
from rscm._lib.two_layer import TwoLayerBuilder
from rscm.core import (
    Cancellation,
    InterpolationStrategy,
    ModelBuilder,
    Patch,
    TimeAxis,
    Timeseries,
    TimeseriesCollection,
    run_ensemble,
    run_models,
)

# Long enough that no run finishes before the signal, even in a release build.
N_STEPS = 500_000
AXIS = TimeAxis.from_values(np.arange(0.0, N_STEPS))
TEMPERATURE = "Surface Air Temperature Change"
DEEP = "Ocean Temperature|Layer 2"
# Windows has no signal.pthread_kill to send SIGINT to the main thread.
needs_pthread_kill = pytest.mark.skipif(
    not hasattr(signal, "pthread_kill"), reason="needs signal.pthread_kill"
)


def two_layer(lambda0: float = 1.0):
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


def forcing() -> TimeseriesCollection:
    collection = TimeseriesCollection()
    erf = Timeseries(np.ones(N_STEPS), AXIS, "W/m^2", InterpolationStrategy.Next)
    collection.add_timeseries("Effective Radiative Forcing", erf)
    return collection


def builder() -> ModelBuilder:
    return (
        ModelBuilder()
        .with_time_axis(AXIS)
        .with_component_as("C", two_layer())
        .with_prescribed_collection(forcing())
        .with_initial_values({TEMPERATURE: 0.0, DEEP: 0.0})
    )


@contextmanager
def sigint_on_start():
    """Yield a function that sends SIGINT 50 ms after its first call.

    KeyboardInterrupt is raised only within the block.
    """
    armed = True
    # Sent to the main thread, as Ctrl-C usually is, so it wakes a blocking wait.
    main = threading.main_thread().ident
    timer = threading.Timer(0.05, signal.pthread_kill, (main, signal.SIGINT))
    started = []

    def handler(signum, frame):
        if armed:
            raise KeyboardInterrupt

    def start():
        if not started:
            started.append(time.perf_counter())
            timer.start()

    previous = signal.signal(signal.SIGINT, handler)
    try:
        yield start, started
    finally:
        armed = False
        timer.cancel()
        if started:
            timer.join()
        signal.signal(signal.SIGINT, previous)


def interrupted(run, *, start_in=None) -> float:
    """Run `run` with a SIGINT on the way, returning how long it took to raise.

    The signal is timed from the start of `run`,
    or from the first call to the function `start_in` names, if given.
    """
    with sigint_on_start() as (start, started):
        if start_in is None:
            start()
        else:
            module, name = start_in
            inner = getattr(module, name)

            def wrapped(*args, **kwargs):
                start()
                return inner(*args, **kwargs)

            setattr(module, name, wrapped)
        try:
            with pytest.raises(KeyboardInterrupt):
                run()
        finally:
            if start_in is not None:
                setattr(module, name, inner)
    return time.perf_counter() - started[0]


# A whole run takes several seconds, even in a release build.
PROMPT = 1.0


@needs_pthread_kill
def test_model_run_stops():
    model = builder().build()

    assert interrupted(model.run) < PROMPT
    assert not model.finished()


@needs_pthread_kill
def test_run_models_stops():
    models = [builder().build() for _ in range(3)]

    assert interrupted(lambda: run_models(models, n_threads=2)) < PROMPT
    assert not any(model.finished() for model in models)


@needs_pthread_kill
def test_run_ensemble_stops():
    template = builder().compile()
    scenario = template.prepare(forcing())
    patches = [Patch(components={"C": two_layer(x)}) for x in [0.7, 1.1, 1.6, 2.0]]

    elapsed = interrupted(
        lambda: run_ensemble(template, [scenario], patches, [TEMPERATURE], n_threads=2)
    )

    assert elapsed < PROMPT


@needs_pthread_kill
def test_the_adapter_runner_stops_every_group():
    scenarios = {"low": (AXIS, 0.5), "high": (AXIS, 2.0)}

    # Compiling the groups takes a while, so time the signal from the first run.
    elapsed = interrupted(
        lambda: rscm.run_ensemble(ADAPTER, {}, scenarios, TABLE, OUTPUTS, AXIS),
        start_in=(rscm.runners, "_run_ensemble"),
    )

    assert elapsed < PROMPT


def test_a_cancellation_stops_a_run_on_another_thread():
    template = builder().compile()
    scenario = template.prepare(forcing())
    cancel = Cancellation()
    errors = []

    def run():
        try:
            run_ensemble(template, [scenario], [Patch()], [TEMPERATURE], cancel=cancel)
        except RuntimeError as error:
            errors.append(error)

    thread = threading.Thread(target=run)
    start = time.perf_counter()
    thread.start()
    time.sleep(0.05)
    cancel.cancel()
    thread.join()

    assert time.perf_counter() - start < PROMPT
    assert cancel.cancelled
    assert "cancelled" in str(errors[0])
