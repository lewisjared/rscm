"""Compiling a model once and instantiating members from it."""

import numpy as np
import pytest

from rscm.core import (
    InterpolationStrategy,
    Patch,
    PrescribedLayout,
    Template,
    Timeseries,
    TimeseriesCollection,
)
from rscm.example_components import LinearConcentration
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
    expected = patched.bind({EMISSIONS: emissions(time_axis, 2.0)}, time_axis).run()
    assert np.array_equal(concentration(member), concentration(expected))

    unpatched = template.instantiate(scenario)
    unpatched.run()
    expected = spec.bind({EMISSIONS: emissions(time_axis, 2.0)}, time_axis).run()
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
