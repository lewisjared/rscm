"""Building members' patches by parameter name."""

import numpy as np
import pandas as pd
import pytest

from rscm._lib.core import TestComponentBuilder as ConversionBuilder
from rscm.core import (
    InterpolationStrategy,
    Parameter,
    ParameterKind,
    ParameterSpace,
    Patch,
    PrescribedLayout,
    Template,
    Timeseries,
    TimeseriesCollection,
    run_ensemble,
)
from rscm.example_components import LinearConcentration
from rscm.spec import ComponentSpec, ModelSpec
from rscm.two_layer import TwoLayerBuilder

EMISSIONS = "Emissions|CO2"
ERF = "Effective Radiative Forcing"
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


def collection(time_axis):
    n = len(time_axis)
    out = TimeseriesCollection()
    out.add_timeseries(
        EMISSIONS,
        Timeseries(
            np.linspace(1.0, 10.0, n),
            time_axis,
            "GtC / yr",
            InterpolationStrategy.Linear,
        ),
    )
    out.add_timeseries(
        ERF,
        Timeseries(
            np.linspace(0.0, 3.0, n), time_axis, "W / m^2", InterpolationStrategy.Linear
        ),
    )
    return out


@pytest.fixture
def template(time_axis) -> Template:
    spec = ModelSpec(
        components={
            "Conversion": ComponentSpec(ConversionBuilder, {"conversion_factor": 1.0}),
            "Climate": ComponentSpec(TwoLayerBuilder, TWO_LAYER),
        },
        initial_values={TEMPERATURE: 0.0, DEEP: 0.0},
    )
    return spec.compile(time_axis, PrescribedLayout.of(collection(time_axis)))


@pytest.fixture
def space() -> ParameterSpace:
    return ParameterSpace(
        [
            Parameter(
                "conversion_factor",
                ParameterKind.Value,
                1.0,
                targets=[("Conversion", "/parameters/conversion_factor")],
            ),
            Parameter(
                "lambda0",
                ParameterKind.Value,
                1.0,
                targets=[("Climate", "/parameters/lambda0")],
            ),
            Parameter(
                "warming_start", ParameterKind.Value, 0.0, initial_values=[TEMPERATURE]
            ),
            Parameter(
                "ssp",
                ParameterKind.Scenario,
                0.0,
                targets=[("Climate", "/parameters/a")],
            ),
            Parameter(
                "layers",
                ParameterKind.Structure,
                2.0,
                targets=[("Climate", "/parameters/a")],
            ),
        ]
    )


def hand_built(conversion_factor, lambda0, warming_start) -> Patch:
    return Patch(
        components={
            "Conversion": ConversionBuilder.from_parameters(
                {"conversion_factor": conversion_factor}
            ).build(),
            "Climate": TwoLayerBuilder.from_parameters(
                {**TWO_LAYER, "lambda0": lambda0}
            ).build(),
        },
        initial_values={TEMPERATURE: warming_start},
    )


def run(template, time_axis, patch):
    model = template.instantiate(template.prepare(collection(time_axis)), patch)
    model.run()
    return model.timeseries()


def assert_same_members(template, time_axis, patch, expected):
    actual, reference = (
        run(template, time_axis, patch),
        run(template, time_axis, expected),
    )
    assert list(actual) == list(reference)
    for name in reference:
        assert np.array_equal(
            actual[name].values(), reference[name].values(), equal_nan=True
        ), name


ROWS = {
    "conversion_factor": [2.0, 0.5, 1.25],
    "lambda0": [0.8, 1.2, 1.5],
    "warming_start": [0.1, 0.0, -0.2],
}


def test_patch_matches_a_hand_built_patch(template, space, time_axis):
    values = {"conversion_factor": 2.0, "lambda0": 0.8, "warming_start": 0.1}
    patch = space.patch(template, values)
    expected = hand_built(**values)
    assert_same_members(template, time_axis, patch, expected)

    unpatched = run(template, time_axis, None)
    assert not np.array_equal(
        unpatched[TEMPERATURE].values(),
        run(template, time_axis, expected)[TEMPERATURE].values(),
    )


@pytest.mark.parametrize(
    "table",
    [
        {name: np.asarray(column) for name, column in ROWS.items()},
        pd.DataFrame(ROWS),
    ],
    ids=["dict", "dataframe"],
)
def test_patches_match_hand_built_patches(template, space, time_axis, table):
    patches = space.patches(template, table)
    assert len(patches) == 3
    for row, patch in enumerate(patches):
        values = {name: column[row] for name, column in ROWS.items()}
        assert_same_members(template, time_axis, patch, hand_built(**values))


def test_an_empty_table_makes_no_patches(template, space):
    assert space.patches(template, {}) == []
    assert space.patches(template, {"lambda0": []}) == []


def test_a_patch_table_makes_the_patches_patches_does(template, space, time_axis):
    table = space.patch_table(template, ROWS)
    assert len(table) == 3
    assert table.names == list(ROWS)
    for row, patch in enumerate(table):
        values = {name: column[row] for name, column in ROWS.items()}
        assert_same_members(template, time_axis, patch, hand_built(**values))
    assert_same_members(template, time_axis, table[-1], table[2])
    with pytest.raises(IndexError, match="member 3 is out of range"):
        table[3]


def test_a_patch_table_runs_as_its_patches_do(template, space, time_axis):
    scenario = template.prepare(collection(time_axis))
    table = space.patch_table(template, ROWS)
    lazy = run_ensemble(template, [scenario], table, [TEMPERATURE])
    eager = run_ensemble(template, [scenario], list(table), [TEMPERATURE])
    np.testing.assert_array_equal(lazy.values, eager.values)


def test_a_patch_table_checks_every_row(template, space):
    table = {"lambda0": [1.0, 2.0], "ssp": [0.0, 1.0]}
    with pytest.raises(ValueError, match="Row 0: Parameter 'ssp' is a Scenario"):
        space.patch_table(template, table)


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ({"ssp": 1.0}, "'ssp' is a Scenario parameter"),
        ({"layers": 3.0}, "'layers' is a Structure parameter"),
        ({"lamda0": 1.0}, "Unknown parameter 'lamda0', did you mean lambda0"),
    ],
)
def test_patch_fails_naming_the_parameter(template, space, values, match):
    with pytest.raises(ValueError, match=match):
        space.patch(template, values)


def test_patches_fail_naming_the_row(template, space):
    table = {"lambda0": [1.0, 2.0], "ssp": [0.0, 1.0]}
    with pytest.raises(ValueError, match="Row 0: Parameter 'ssp' is a Scenario"):
        space.patches(template, table)


def test_patches_fail_for_columns_of_unequal_length(template, space):
    table = {"lambda0": [1.0, 2.0], "conversion_factor": [1.0]}
    with pytest.raises(ValueError, match="'conversion_factor' has 1 values"):
        space.patches(template, table)


def test_patches_fail_for_a_column_that_is_not_one_dimensional(template, space):
    with pytest.raises(ValueError, match="'lambda0' is not one-dimensional"):
        space.patches(template, {"lambda0": [[1.0, 2.0]]})


def test_patch_fails_for_a_python_component(time_axis):
    spec = ModelSpec(
        components={"Carbon": ComponentSpec(LinearConcentration)},
        initial_values={"Atmospheric Concentrations|CO2": 278.0},
    )
    data = TimeseriesCollection()
    data.add_timeseries(
        EMISSIONS,
        Timeseries(
            np.ones(len(time_axis)),
            time_axis,
            "Gt CO2/yr",
            InterpolationStrategy.Linear,
        ),
    )
    template = spec.compile(time_axis, PrescribedLayout.of(data))
    space = ParameterSpace(
        [
            Parameter(
                "airborne_fraction",
                ParameterKind.Value,
                0.5,
                targets=[("Carbon", "/airborne_fraction")],
            )
        ]
    )
    with pytest.raises(ValueError, match=r"'airborne_fraction'.*Python component"):
        space.patch(template, {"airborne_fraction": 0.3})


def test_a_parameter_space_holds_parameters_by_name(space):
    assert len(space) == 5
    assert "lambda0" in space
    assert "lamda0" not in space
    assert space.names() == [p.name for p in space]
    assert space.get("missing") is None

    parameter = space.get("warming_start")
    assert parameter.kind == ParameterKind.Value
    assert parameter.default == 0.0
    assert parameter.targets == []
    assert parameter.initial_values == [TEMPERATURE]

    replacement = Parameter("lambda0", ParameterKind.Value, 2.0)
    assert space.with_parameter(replacement) is space
    assert len(space) == 5
    assert space.get("lambda0") == replacement
    assert space.names()[1] == "lambda0"
    assert 'Parameter("lambda0", ParameterKind.Value, 2.0' in repr(space)
