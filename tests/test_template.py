"""Compiling a model once and instantiating members from it."""

from dataclasses import replace

import numpy as np
import pytest
import stages

from rscm.core import (
    GridType,
    InterpolationStrategy,
    Patch,
    PrescribedLayout,
    Template,
    TimeAxis,
    Timeseries,
    TimeseriesCollection,
)
from rscm.example_components import LinearConcentration
from rscm.magicc import CH4OxidationBuilder
from rscm.spec import ComponentSpec, ModelSpec

EMISSIONS = "Emissions|CO2"
CONCENTRATION = "Atmospheric Concentrations|CO2"


@pytest.fixture
def spec():
    return ModelSpec(
        components={"Carbon": ComponentSpec(LinearConcentration)},
        initial_values={CONCENTRATION: 278.0},
    )


def emissions(time_axis, scale=1.0, unit="Gt CO2/yr"):
    values = scale * np.linspace(1.0, 10.0, len(time_axis))
    return Timeseries(values, time_axis, unit, InterpolationStrategy.Linear)


def collection(**series):
    out = TimeseriesCollection()
    for name, timeseries in series.items():
        out.add_timeseries(name, timeseries)
    return out


@pytest.fixture
def template(spec, time_axis) -> Template:
    data = collection(**{EMISSIONS: emissions(time_axis)})
    return spec.compile(time_axis, PrescribedLayout.of(data))


def concentration(model):
    series = model.timeseries().get_timeseries_by_name(CONCENTRATION)
    return series.values()


def test_members_match_built_models(spec, template, time_axis):
    scenario = template.prepare(collection(**{EMISSIONS: emissions(time_axis, 2.0)}))
    patch = Patch(
        components={"Carbon": LinearConcentration(airborne_fraction=0.3)},
        initial_values={CONCENTRATION: 300.0},
    )
    member = template.instantiate(scenario, patch)
    member.run()

    patched = ModelSpec(
        components={
            "Carbon": ComponentSpec(LinearConcentration, {"airborne_fraction": 0.3})
        },
        initial_values={CONCENTRATION: 300.0},
    )
    expected = stages.run(patched, {EMISSIONS: emissions(time_axis, 2.0)}, time_axis)
    assert np.array_equal(concentration(member), concentration(expected))

    unpatched = template.instantiate(scenario)
    unpatched.run()
    expected = stages.run(spec, {EMISSIONS: emissions(time_axis, 2.0)}, time_axis)
    assert np.array_equal(concentration(unpatched), concentration(expected))


def test_layout(template, time_axis):
    assert template.layout == PrescribedLayout.of(
        collection(**{EMISSIONS: emissions(time_axis)})
    )
    assert EMISSIONS in template.layout
    assert len(template.layout) == 1


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ({}, f"'{EMISSIONS}' is missing"),
        ({EMISSIONS: "Mt CO2/yr"}, f"'{EMISSIONS}' is in 'Mt CO2/yr'"),
        ({EMISSIONS: "Gt CO2/yr", "Other": "Gt CO2/yr"}, "'Other' is not in"),
    ],
)
def test_prepare_fails_for_another_layout(template, time_axis, data, match):
    series = {name: emissions(time_axis, unit=unit) for name, unit in data.items()}
    with pytest.raises(ValueError, match=match):
        template.prepare(collection(**series))


def test_instantiate_fails_for_another_templates_scenario(spec, template, time_axis):
    data = collection(**{EMISSIONS: emissions(time_axis)})
    other = spec.compile(time_axis, PrescribedLayout.of(data))
    scenario = other.prepare(data)
    with pytest.raises(ValueError, match="prepared by another template"):
        template.instantiate(scenario)


def test_instantiate_fails_for_a_replacement_with_other_definitions(
    template, time_axis
):
    replacement = LinearConcentration()
    definitions = [
        d for d in replacement.definitions() if d.name != "Airborne Emissions|CO2"
    ]
    replacement.definitions = lambda: definitions
    scenario = template.prepare(collection(**{EMISSIONS: emissions(time_axis)}))
    with pytest.raises(ValueError, match="cannot be replaced by one with other"):
        template.instantiate(scenario, Patch(components={"Carbon": replacement}))


def test_instantiate_fails_for_an_unknown_initial_value(template, time_axis):
    scenario = template.prepare(collection(**{EMISSIONS: emissions(time_axis)}))
    with pytest.raises(ValueError, match="Atmospheric Concentrations"):
        template.instantiate(
            scenario, Patch(initial_values={"Atmospheric Concentrations|CO": 1.0})
        )


def test_reset_matches_a_fresh_member(template, time_axis):
    first = template.prepare(collection(**{EMISSIONS: emissions(time_axis)}))
    second = template.prepare(collection(**{EMISSIONS: emissions(time_axis, 2.0)}))
    patch = Patch(
        components={"Carbon": LinearConcentration(airborne_fraction=0.3)},
        initial_values={CONCENTRATION: 300.0},
    )
    fresh = template.instantiate(second, patch)
    fresh.run()

    member = template.instantiate(first)
    member.run()
    member.reset(second, patch)
    assert not member.finished()
    member.run()
    assert np.array_equal(concentration(member), concentration(fresh))

    member.reset(first)
    member.run()
    unpatched = template.instantiate(first)
    unpatched.run()
    assert np.array_equal(concentration(member), concentration(unpatched))


def test_reset_fails_for_another_templates_scenario(spec, template, time_axis):
    data = collection(**{EMISSIONS: emissions(time_axis)})
    other = spec.compile(time_axis, PrescribedLayout.of(data))
    member = template.instantiate(template.prepare(data))
    member.step()
    with pytest.raises(ValueError, match="another template"):
        member.reset(other.prepare(data))
    assert member.current_time() == time_axis.values()[1]


def test_a_reset_whose_hook_fails_leaves_the_model_at_its_first_step():
    time_axis = TimeAxis.from_values(np.arange(2000.0, 2006.0))
    data = TimeseriesCollection()
    for name, unit in [
        ("Atmospheric Concentrations|CH4", "ppb"),
        ("Lifetime|CH4|OH", "yr"),
        ("Emissions|CH4|Fossil", "Mt CH4/yr"),
        ("Emissions|CH4|Biosphere", "Mt CH4/yr"),
    ]:
        values = np.full(len(time_axis), 10.0)
        series = Timeseries(values, time_axis, unit, InterpolationStrategy.Previous)
        data.add_timeseries(name, series)
    spec = ModelSpec(components={"Oxidation": ComponentSpec(CH4OxidationBuilder)})
    template = spec.compile(time_axis, PrescribedLayout.of(data))
    scenario = template.prepare(data)
    member = template.instantiate(scenario)
    member.run()

    unset = Patch(initial_values={"Atmospheric Burden|CH4|Natural": float("nan")})
    with pytest.raises(ValueError, match="Missing initial value"):
        member.reset(scenario, unset)
    assert not member.finished()
    assert member.current_time() == time_axis.values()[0]


def test_restore_continues_a_member(template, time_axis):
    scenario = template.prepare(collection(**{EMISSIONS: emissions(time_axis)}))
    patch = Patch(components={"Carbon": LinearConcentration(airborne_fraction=0.3)})
    member = template.instantiate(scenario, patch)
    for _ in range(3):
        member.step()
    restored = template.restore(member.checkpoint())
    member.run()
    restored.run()
    assert np.array_equal(concentration(restored), concentration(member))


def test_restore_fails_for_another_structure(time_axis, template):
    other = ModelSpec(
        components={"Other": ComponentSpec(LinearConcentration)},
        initial_values={CONCENTRATION: 278.0},
    )
    record = stages.instantiate(
        other, {EMISSIONS: emissions(time_axis)}, time_axis
    ).checkpoint()
    with pytest.raises(ValueError, match="components are labelled Other"):
        template.restore(record)


def test_restore_and_branch_fail_for_other_grid_weights(spec, template, time_axis):
    data = collection(**{EMISSIONS: emissions(time_axis)})
    weighted = replace(spec, grid_weights={GridType.FourBox: [0.4, 0.3, 0.2, 0.1]})
    weighted = weighted.compile(time_axis, PrescribedLayout.of(data))
    record = template.instantiate(template.prepare(data)).checkpoint()
    match = "its weights for the four_box grid differ"
    with pytest.raises(ValueError, match=match):
        weighted.restore(record)
    with pytest.raises(ValueError, match=match):
        weighted.branch(weighted.prepare(data), None, record)


def test_branch_keeps_the_history_and_takes_the_new_scenario(template, time_axis):
    base = template.prepare(collection(**{EMISSIONS: emissions(time_axis)}))
    doubled = template.prepare(collection(**{EMISSIONS: emissions(time_axis, 2.0)}))
    member = template.instantiate(base)
    for _ in range(3):
        member.step()
    record = member.checkpoint()
    before = concentration(member)[:4]

    branched = template.branch(doubled, None, record)
    branched.run()
    member.run()
    after = concentration(branched)
    assert np.array_equal(after[:4], before)
    assert after[-1] > concentration(member)[-1]

    patch = Patch(components={"Carbon": LinearConcentration(airborne_fraction=0.3)})
    patched = template.branch(base, patch, record)
    patched.run()
    assert np.array_equal(concentration(patched)[:4], before)
    assert not np.array_equal(concentration(patched), concentration(member))
