"""Tests for how Python components run inside a Rust model."""

import copy
import json
import math
import pickle
import re

import numpy as np
import pytest

from rscm.component import Component, Input, Output, State
from rscm.core import (
    FourBoxTimeseries,
    GridType,
    InterpolationStrategy,
    Model,
    ModelBuilder,
    Patch,
    PythonComponent,
    Record,
    TimeAxis,
    Timeseries,
    TimeseriesCollection,
    VariableDefinition,
    VariableRole,
    VariableSchema,
    run_ensemble,
    run_models,
)

YEARS = np.arange(2000.0, 2005.0)
AXIS = TimeAxis.from_values(YEARS)


class Accumulator(Component):
    emissions = Input("Emissions|CO2", unit="GtC/yr")
    stock = State("Carbon Stock", unit="GtC")

    def __init__(self, rate: float):
        self.rate = rate

    def solve(self, t_current, t_next, inputs):
        stock = inputs.stock.get() + self.rate * inputs.emissions.get()
        return self.Outputs(stock=stock)


class Counter(Component):
    """Adds its call count to the emissions, keeping the count as an attribute."""

    emissions = Input("Emissions|CO2", unit="GtC/yr")
    out = Output("Out", unit="GtC/yr")

    def __init__(self):
        self.calls = 0

    def solve(self, t_current, t_next, inputs):
        self.calls += 1
        return self.Outputs(out=inputs.emissions.get() + self.calls)


class Failing(Component):
    emissions = Input("Emissions|CO2", unit="GtC/yr")
    out = Output("Out", unit="GtC/yr")

    def solve(self, t_current, t_next, inputs):
        raise ValueError("bad physics")  # noqa: TRY003


class ReturnsDict(Component):
    emissions = Input("Emissions|CO2", unit="GtC/yr")
    out = Output("Out", unit="GtC/yr")

    def solve(self, t_current, t_next, inputs):
        return {"Out": 1.0}


class Producer(Component):
    out = Output("Forcing", unit="W/m^2")

    def solve(self, t_current, t_next, inputs):
        return self.Outputs(out=t_current - 2000.0)


class Recorder(Component):
    forcing = Input("Forcing", unit="W/m^2")
    seen = Output("Seen", unit="W/m^2")

    def __init__(self):
        self.ends = []

    def solve(self, t_current, t_next, inputs):
        self.ends.append(inputs.forcing.interval()[1])
        return self.Outputs(seen=0.0)


class MegatonneReader(Component):
    emissions = Input("Emissions|CO2", unit="MtC/yr")
    out = Output("Out", unit="MtC/yr")

    def solve(self, t_current, t_next, inputs):
        return self.Outputs(out=inputs.emissions.get())


class WindowKeeper(Accumulator):
    """Accumulates as `Accumulator` does, keeping each step's input windows."""

    def __init__(self, rate: float):
        super().__init__(rate)
        self.kept = []

    def solve(self, t_current, t_next, inputs):
        self.kept.append(inputs)
        return super().solve(t_current, t_next, inputs)


class RegionalKeeper(Component):
    forcing = Input("Regional Forcing", unit="mW/m^2", grid="four_box")
    out = Output("Out", unit="W/m^2")

    def __init__(self):
        self.kept = []

    def solve(self, t_current, t_next, inputs):
        self.kept.append(inputs.forcing)
        return self.Outputs(out=0.0)


class GlobalReader(Component):
    forcing = Input("Regional Forcing", unit="W/m^2")
    out = Output("Global Forcing", unit="W/m^2")

    def solve(self, t_current, t_next, inputs):
        return self.Outputs(out=inputs.forcing.get())


class NextForcingProducer(Component):
    out = Output("Forcing", unit="W/m^2")

    def solve(self, t_current, t_next, inputs):
        return self.Outputs(out=t_next - 2000.0)


class TypedForcingReader(Component):
    forcing = Input("Forcing", unit="mW/m^2")
    seen = Output("Seen", unit="mW/m^2")

    def __init__(self):
        self.seen_values = []

    def solve(self, t_current, t_next, inputs):
        self.seen_values.append(inputs.forcing.get())
        return self.Outputs(seen=0.0)


class DictForcingReader:
    def __init__(self, grid=GridType.Scalar):
        self.grid = grid
        self.seen_values = []

    def definitions(self):
        return [
            VariableDefinition("Forcing", "mW/m^2", VariableRole.Input, self.grid),
            VariableDefinition("Seen", "mW/m^2", VariableRole.Output),
        ]

    def solve(self, t_current, t_next, inputs):
        self.seen_values.append(inputs["Forcing"])
        return {"Seen": 0.0}


class DictUndeclaredWriter:
    def definitions(self):
        return [VariableDefinition("Out", "W/m^2", VariableRole.Output)]

    def solve(self, t_current, t_next, inputs):
        return {"Out": 1.0, "Forcing": 2.0}


class NonFinite(Component):
    """Skips a NaN offset and caps at an infinite limit, both attributes."""

    emissions = Input("Emissions|CO2", unit="GtC/yr")
    out = Output("Out", unit="GtC/yr")

    def __init__(self):
        self.offset = math.nan
        self.limit = math.inf

    def solve(self, t_current, t_next, inputs):
        value = inputs.emissions.get()
        if not math.isnan(self.offset):
            value += self.offset
        return self.Outputs(out=min(value, self.limit))


class Slotted(Accumulator):
    __slots__ = ("cache",)


class Unserialisable(Accumulator):
    def __init__(self, rate: float):
        super().__init__(rate)
        self.table = np.ones(3)


def emissions() -> Timeseries:
    return Timeseries(
        np.arange(1.0, 6.0), AXIS, "GtC/yr", InterpolationStrategy.Previous
    )


def build(component: Component):
    builder = (
        ModelBuilder()
        .with_time_axis(AXIS)
        .with_component(component)
        .with_prescribed_variable("Emissions|CO2", emissions())
    )
    if isinstance(component, Accumulator):
        builder.with_initial_values({"Carbon Stock": 0.0})
    return builder.build()


def test_solve_error_raises_runtime_error_with_traceback():
    model = build(Failing())

    with pytest.raises(RuntimeError, match=r"Failing failed during") as excinfo:
        model.run()

    message = str(excinfo.value)
    assert "ValueError: bad physics" in message
    assert 'raise ValueError("bad physics")' in message


class Interrupting(Component):
    emissions = Input("Emissions|CO2", unit="GtC/yr")
    out = Output("Out", unit="GtC/yr")

    def __init__(self, exception: BaseException):
        self.exception = exception

    def solve(self, t_current, t_next, inputs):
        raise self.exception


@pytest.mark.parametrize("exception", [KeyboardInterrupt(), SystemExit(3)])
def test_solve_reraises_interrupts_unchanged(exception):
    with pytest.raises(type(exception)) as excinfo:
        build(Interrupting(exception)).run()
    assert excinfo.value is exception

    with pytest.raises(type(exception)):
        build(Interrupting(exception)).step()

    with pytest.raises(type(exception)):
        run_models([build(Accumulator(1.0)), build(Interrupting(exception))])


def test_component_class_instead_of_instance_names_the_fix():
    with pytest.raises(
        TypeError,
        match=r"Accumulator is a class, pass an instance such as Accumulator\(\.\.\.\)",
    ):
        ModelBuilder().with_component(Accumulator)
    with pytest.raises(TypeError, match="pass an instance"):
        PythonComponent(Accumulator)


@pytest.mark.parametrize("unit", ["not a unit $$", "Gt CO2/yer"])
def test_unknown_declared_unit_is_an_error(unit):
    class BadUnit(Component):
        out = Output("Out", unit=unit)

        def solve(self, t_current, t_next, inputs):
            return self.Outputs(out=1.0)

    with pytest.raises(
        ValueError, match=f"BadUnit declares 'Out' with unit '{re.escape(unit)}'"
    ):
        ModelBuilder().with_component(BadUnit())


def test_solve_returning_plain_dict_names_the_fix():
    model = build(ReturnsDict())

    with pytest.raises(RuntimeError, match=r"must return self\.Outputs"):
        model.run()


def test_build_raises_when_definitions_fail():
    class Broken(Accumulator):
        def definitions(self):
            raise KeyError("missing")

    with pytest.raises(KeyError, match="missing"):
        PythonComponent(Broken(1.0))


def test_interval_end_reads_upstream_output_from_this_step():
    recorder = Recorder()
    model = (
        ModelBuilder()
        .with_time_axis(AXIS)
        .with_component(Producer())
        .with_component(recorder)
        .build()
    )
    model.run()

    assert recorder.ends == [0.0, 1.0, 2.0, 3.0]


def test_inputs_are_converted_to_declared_units():
    schema = VariableSchema()
    schema.add_variable("Emissions|CO2", "GtC/yr")
    schema.add_variable("Out", "MtC/yr")
    model = (
        ModelBuilder()
        .with_time_axis(AXIS)
        .with_schema(schema)
        .with_component(MegatonneReader())
        .with_prescribed_variable("Emissions|CO2", emissions())
        .build()
    )
    model.run()

    out = model.timeseries().get_timeseries_by_name("Out").values()
    np.testing.assert_allclose(out, [1000.0, 2000.0, 3000.0, 4000.0, np.nan])


def test_scalar_input_aggregates_four_box_variable():
    schema = VariableSchema()
    schema.add_variable("Regional Forcing", "W/m^2", GridType.FourBox)
    schema.add_variable("Global Forcing", "W/m^2")
    regional = np.tile([1.0, 2.0, 3.0, 4.0], (len(YEARS), 1))
    model = (
        ModelBuilder()
        .with_time_axis(AXIS)
        .with_schema(schema)
        .with_grid_weights(GridType.FourBox, [0.4, 0.1, 0.4, 0.1])
        .with_component(GlobalReader())
        .with_prescribed_variable(
            "Regional Forcing",
            FourBoxTimeseries(regional, AXIS, "W/m^2", InterpolationStrategy.Previous),
        )
        .build()
    )
    model.run()

    out = model.timeseries().get_timeseries_by_name("Global Forcing").values()
    np.testing.assert_allclose(out[1:], 2.2)


def test_windows_kept_past_their_step_read_that_step():
    keeper = WindowKeeper(rate=2.0)
    model = build(keeper)
    model.run()

    stock = model.timeseries().get_timeseries_by_name("Carbon Stock").values()
    assert len(keeper.kept) == len(YEARS) - 1
    for step, inputs in enumerate(keeper.kept):
        np.testing.assert_array_equal(
            inputs.emissions.to_array(), np.arange(1.0, 6.0)[: step + 2]
        )
        # The stock at the end of the step was unwritten when the step ran.
        np.testing.assert_array_equal(
            inputs.stock.to_array()[: step + 1], stock[: step + 1]
        )
        assert np.isnan(inputs.stock.to_array()[step + 1])
        assert inputs.stock.get() == stock[step]
        assert inputs.stock.get_time() == YEARS[step]


def test_four_box_window_reads_converted_regions():
    schema = VariableSchema()
    schema.add_variable("Regional Forcing", "W/m^2", GridType.FourBox)
    schema.add_variable("Out", "W/m^2")
    regional = np.arange(len(YEARS) * 4.0).reshape(len(YEARS), 4)
    keeper = RegionalKeeper()
    model = (
        ModelBuilder()
        .with_time_axis(AXIS)
        .with_schema(schema)
        .with_component(keeper)
        .with_prescribed_variable(
            "Regional Forcing",
            FourBoxTimeseries(regional, AXIS, "W/m^2", InterpolationStrategy.Linear),
        )
        .build()
    )
    model.run()

    converted = regional * 1000.0
    for step, window in enumerate(keeper.kept):
        assert len(window) == step + 2
        assert window.get().to_list() == converted[step + 1].tolist()
        assert window.history(1).to_list() == converted[step].tolist()
        assert (
            window.interpolate(YEARS[step] + 0.5).to_list()
            == ((converted[step] + converted[step + 1]) / 2).tolist()
        )
        for region in range(4):
            np.testing.assert_array_equal(
                window.region(region).to_array(), converted[: step + 2, region]
            )


@pytest.mark.parametrize(
    "round_trip",
    [
        lambda m: Model.restore(Record.from_json(m.checkpoint().to_json())),
        copy.deepcopy,
        lambda m: pickle.loads(pickle.dumps(m)),  # noqa: S301
    ],
)
def test_mid_run_checkpoint_restores_python_component(round_trip):
    reference = build(Accumulator(rate=2.0))
    reference.run()

    model = build(Accumulator(rate=2.0))
    model.step()
    model.step()
    restored = round_trip(model)
    assert restored.current_time() == model.current_time()
    restored.run()

    np.testing.assert_allclose(
        restored.timeseries().get_timeseries_by_name("Carbon Stock").values(),
        reference.timeseries().get_timeseries_by_name("Carbon Stock").values(),
    )


@pytest.mark.parametrize(
    "round_trip",
    [
        lambda m: Model.restore(Record.from_json(m.checkpoint().to_json())),
        copy.deepcopy,
        lambda m: pickle.loads(pickle.dumps(m)),  # noqa: S301
    ],
)
def test_non_finite_attributes_round_trip(round_trip):
    reference = build(NonFinite())
    reference.run()

    model = build(NonFinite())
    model.step()
    restored = round_trip(model)
    restored.run()

    np.testing.assert_array_equal(
        restored.timeseries()["Out"].values(), reference.timeseries()["Out"].values()
    )


def test_record_snapshots_mutable_python_components():
    reference = build(Counter())
    reference.run()
    expected = reference.timeseries()["Out"].values()

    model = build(Counter())
    model.step()
    record = model.checkpoint()
    model.run()
    first, second = Model.restore(record), Model.restore(record)
    first.run()
    second.run()

    np.testing.assert_array_equal(first.timeseries()["Out"].values(), expected)
    np.testing.assert_array_equal(second.timeseries()["Out"].values(), expected)


def counter_template():
    template = (
        ModelBuilder()
        .with_time_axis(AXIS)
        .with_component(Counter())
        .with_prescribed_variable("Emissions|CO2", emissions())
        .compile()
    )
    data = TimeseriesCollection()
    data.add_timeseries("Emissions|CO2", emissions())
    return template, template.prepare(data)


def counter_reference():
    reference = build(Counter())
    reference.run()
    return reference.timeseries()["Out"].values()


def test_members_have_their_own_python_components():
    template, scenario = counter_template()
    first, second = template.instantiate(scenario), template.instantiate(scenario)
    first.run()
    second.run()

    np.testing.assert_array_equal(
        second.timeseries()["Out"].values(), counter_reference()
    )


def test_members_have_their_own_patched_python_components():
    template, scenario = counter_template()
    patch = Patch(components={"Counter": Counter()})
    first, second = (
        template.instantiate(scenario, patch),
        template.instantiate(scenario, patch),
    )
    first.run()
    second.run()

    np.testing.assert_array_equal(
        second.timeseries()["Out"].values(), counter_reference()
    )


def test_sharing_history_continues_python_components_as_they_are():
    template, scenario = counter_template()
    data = TimeseriesCollection()
    # The last value differs, so the scenarios share their first steps.
    values = np.array([1.0, 2.0, 3.0, 4.0, 9.0])
    data.add_timeseries(
        "Emissions|CO2",
        Timeseries(values, AXIS, "GtC/yr", InterpolationStrategy.Previous),
    )
    scenarios = [scenario, template.prepare(data)]

    def run(share_history):
        output = run_ensemble(
            template, scenarios, [Patch()], ["Out"], share_history=share_history
        )
        assert output.errors == []
        assert np.isfinite(output.values).any(axis=-1).all()
        return output.values

    np.testing.assert_array_equal(run(True), run(False))


def test_reset_reproduces_a_fresh_python_member():
    template, scenario = counter_template()
    model = template.instantiate(scenario)
    model.run()
    model.reset(scenario)
    model.run()

    np.testing.assert_array_equal(
        model.timeseries()["Out"].values(), counter_reference()
    )


def test_a_member_of_an_uncopyable_python_component_fails():
    forcing = Timeseries(np.arange(5.0), AXIS, "W/m^2", InterpolationStrategy.Linear)
    builder = (
        ModelBuilder()
        .with_time_axis(AXIS)
        .with_component(DictForcingReader())
        .with_prescribed_variable("Forcing", forcing)
    )
    builder.build()
    template = builder.compile()
    data = TimeseriesCollection()
    data.add_timeseries("Forcing", forcing)

    with pytest.raises(ValueError, match="Could not copy component DictForcingReader"):
        template.instantiate(template.prepare(data))


class InterruptingCopy(DictForcingReader):
    def __deepcopy__(self, memo):
        raise KeyboardInterrupt


def test_an_interrupt_while_copying_a_component_stops_compile():
    forcing = Timeseries(np.arange(5.0), AXIS, "W/m^2", InterpolationStrategy.Linear)
    builder = (
        ModelBuilder()
        .with_time_axis(AXIS)
        .with_component(InterruptingCopy())
        .with_prescribed_variable("Forcing", forcing)
    )

    with pytest.raises(KeyboardInterrupt):
        builder.compile()


def test_branches_leave_their_record_unchanged():
    model = build(Counter())
    model.step()
    record = model.checkpoint()
    saved = record.to_json()
    first, second = Model.branch(record), Model.branch(record)
    first.run()
    second.run()

    assert record.to_json() == saved
    np.testing.assert_array_equal(
        second.timeseries()["Out"].values(), counter_reference()
    )


def test_template_branches_leave_their_record_unchanged():
    template, scenario = counter_template()
    model = template.instantiate(scenario)
    model.step()
    record = model.checkpoint()
    saved = record.to_json()
    first = template.branch(scenario, None, record)
    second = template.branch(scenario, None, record)
    first.run()
    second.run()

    assert record.to_json() == saved
    np.testing.assert_array_equal(
        second.timeseries()["Out"].values(), counter_reference()
    )


def test_branch_replaces_future_emissions_and_python_parameters():
    new_emissions = Timeseries(
        np.array([1.0, 2.0, 30.0, 40.0, 50.0]),
        AXIS,
        "GtC/yr",
        InterpolationStrategy.Previous,
    )
    fresh = (
        ModelBuilder()
        .with_time_axis(AXIS)
        .with_component(Accumulator(rate=3.0))
        .with_prescribed_variable("Emissions|CO2", new_emissions)
        .with_initial_values({"Carbon Stock": 0.0})
        .build()
    )
    fresh.run()

    model = build(Accumulator(rate=3.0))
    model.step()
    model.step()
    branched = Model.branch(
        model.checkpoint(),
        prescribed={"Emissions|CO2": new_emissions},
        parameters={"Accumulator": Accumulator(rate=3.0)},
    )
    branched.run()

    np.testing.assert_allclose(
        branched.timeseries()["Carbon Stock"].values(),
        fresh.timeseries()["Carbon Stock"].values(),
    )


def test_branch_rejects_another_component_type():
    record = build(Accumulator(rate=2.0)).checkpoint()

    with pytest.raises(ValueError, match="has type Accumulator"):
        Model.branch(record, parameters={"Accumulator": Failing()})


def test_record_of_another_format_is_rejected():
    saved = json.loads(build(Accumulator(rate=2.0)).checkpoint().to_json())
    saved["format"] = 99

    with pytest.raises(ValueError, match="format 99, but this rscm reads format 1"):
        Record.from_json(json.dumps(saved))


def test_record_of_another_rscm_version_warns():
    saved = json.loads(build(Accumulator(rate=2.0)).checkpoint().to_json())
    saved["rscm"] = "0.0.1"

    with pytest.warns(UserWarning, match="written by rscm 0.0.1"):
        Model.restore(Record.from_json(json.dumps(saved)))


def test_record_reports_unserialisable_attributes():
    model = build(Unserialisable(rate=2.0))

    with pytest.raises(ValueError, match=r"Override to_json\(\) and from_json\(\)"):
        model.checkpoint()


def test_record_rejects_slotted_attributes():
    model = build(Slotted(rate=2.0))

    with pytest.raises(ValueError, match=r"__slots__.*Override to_json\(\)"):
        model.checkpoint()


def run_forcing_reader(reader, forcing: Timeseries | None = None):
    schema = VariableSchema()
    schema.add_variable("Forcing", "W/m^2")
    schema.add_variable("Seen", "mW/m^2")
    builder = (
        ModelBuilder().with_time_axis(AXIS).with_schema(schema).with_component(reader)
    )
    if forcing is None:
        builder = builder.with_component(NextForcingProducer())
    else:
        builder = builder.with_prescribed_variable("Forcing", forcing)
    builder.build().run()
    return reader.seen_values


@pytest.mark.parametrize("prescribed", [True, False], ids=["prescribed", "upstream"])
def test_dict_component_reads_inputs_as_typed_component_does(prescribed):
    forcing = (
        Timeseries(np.arange(5.0), AXIS, "W/m^2", InterpolationStrategy.Linear)
        if prescribed
        else None
    )

    typed = run_forcing_reader(TypedForcingReader(), forcing)
    untyped = run_forcing_reader(DictForcingReader(), forcing)

    # Points are read at the step's end and converted to the declared unit.
    np.testing.assert_allclose(typed, [1000.0, 2000.0, 3000.0, 4000.0])
    np.testing.assert_allclose(untyped, typed)


def run_four_box_forcing_reader(reader, weights=None):
    schema = VariableSchema()
    schema.add_variable("Forcing", "W/m^2", GridType.FourBox)
    schema.add_variable("Seen", "mW/m^2")
    regional = np.outer(np.arange(1.0, 6.0), [1.0, 2.0, 3.0, 4.0])
    builder = ModelBuilder().with_time_axis(AXIS).with_schema(schema)
    if weights is not None:
        builder = builder.with_grid_weights(GridType.FourBox, weights)
    (
        builder.with_component(reader)
        .with_prescribed_variable(
            "Forcing",
            FourBoxTimeseries(regional, AXIS, "W/m^2", InterpolationStrategy.Linear),
        )
        .build()
        .run()
    )
    return reader.seen_values


@pytest.mark.parametrize("grid", [GridType.Scalar, GridType.FourBox])
def test_dict_component_aggregates_grid_input_with_model_weights(grid):
    weights = [0.4, 0.1, 0.4, 0.1]

    typed = run_four_box_forcing_reader(TypedForcingReader(), weights)
    untyped = run_four_box_forcing_reader(DictForcingReader(grid), weights)

    np.testing.assert_allclose(typed, 2200.0 * np.arange(2.0, 6.0))
    np.testing.assert_allclose(untyped, typed)


def test_dict_component_aggregates_grid_input_with_stored_weights():
    untyped = run_four_box_forcing_reader(DictForcingReader(GridType.FourBox))

    np.testing.assert_allclose(untyped, 2500.0 * np.arange(2.0, 6.0))


def test_dict_component_undeclared_output_fails_and_writes_nothing():
    model = (
        ModelBuilder()
        .with_time_axis(AXIS)
        .with_component(Producer())
        .with_component(DictUndeclaredWriter())
        .build()
    )

    with pytest.raises(
        RuntimeError,
        match=r"DictUndeclaredWriter returned undeclared output Forcing during 2000",
    ):
        model.step()

    out = model.timeseries().get_timeseries_by_name("Out").values()
    assert np.isnan(out).all()
