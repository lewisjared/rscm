"""AR6 members instantiated from one compiled template, against each one's own spec."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from rscm.core import PrescribedLayout
from rscm.magicc import magicc7
from rscm.names import (
    EFFICACY_ADJUSTED_ERF,
    HEAT_UPTAKE,
    NORMALISED_ERF_AEROSOLS_DIRECT_EFFECT_NO3,
    Convention,
)
from rscm.spec import _changed, collection

from . import full_run

if TYPE_CHECKING:
    from rscm.core import GridType, Model, Scenario, Template
    from rscm.spec import ModelSpec

MEMBERS = (0, 126, 444)


def assert_same_timeseries(model: Model, expected: Model) -> None:
    actual, reference = model.timeseries(), expected.timeseries()
    assert list(actual) == list(reference)
    for name in reference:
        assert np.array_equal(
            actual[name].values(), reference[name].values(), equal_nan=True
        ), name


def schema(spec: ModelSpec) -> dict[str, tuple[str, GridType]] | None:
    if spec.schema is None:
        return None
    assert not spec.schema.aggregates
    return {n: (v.unit, v.grid) for n, v in spec.schema.variables.items()}


@pytest.fixture(scope="module")
def specs() -> list[ModelSpec]:
    return [
        magicc7.spec(full_run.magicc7_structure(full_run.load_ar6(member)))
        for member in MEMBERS
    ]


def test_members_share_a_structure(specs):
    first = specs[0]
    for spec in specs[1:]:
        assert list(spec.components) == list(first.components)
        assert all(
            spec.components[label].builder is first.components[label].builder
            for label in first.components
        )
        assert spec.lags == first.lags
        assert spec.initial_values.keys() == first.initial_values.keys()
        assert spec.initial_grid_values.keys() == first.initial_grid_values.keys()
        assert HEAT_UPTAKE not in spec.initial_values
        assert EFFICACY_ADJUSTED_ERF not in spec.initial_grid_values
        assert schema(spec) == schema(first)
        assert not any(
            _changed(np.asarray(first.grid_weights[g]), np.asarray(w))
            for g, w in spec.grid_weights.items()
        )


@pytest.fixture(scope="module")
def template() -> tuple[ModelSpec, Template, Scenario]:
    """A template compiled once from the first member's spec, and ssp245 prepared."""
    run = full_run.load_ar6(MEMBERS[0])
    emissions = full_run.magicc7_emissions(run)
    structure = {
        "time_axis": run.time_axis,
        "parameters": run.parameters,
        "convention": Convention.MAGICC7,
    }
    structure["natural_emissions"] = magicc7.natural_emissions(structure, emissions)
    spec = magicc7.spec(structure)
    data = collection(magicc7.inputs(spec, emissions))
    compiled = spec.compile(run.time_axis, PrescribedLayout.of(data))
    return spec, compiled, compiled.prepare(data)


def members(
    template: tuple[ModelSpec, Template, Scenario], ids: tuple[int, ...]
) -> list[Model]:
    """The members patched from a table of their configurations, and run."""
    spec, compiled, scenario = template
    out = []
    for patch in magicc7.patches(spec, compiled, full_run.ar6_table(ids)):
        model = compiled.instantiate(scenario, patch)
        model.run()
        out.append(model)
    return out


def test_members_match_their_own_spec(template):
    for member, model in zip(MEMBERS, members(template, MEMBERS), strict=True):
        assert_same_timeseries(model, full_run.ar6_model(member))


@pytest.mark.slow
def test_every_fixture_member_matches_its_own_spec(template):
    ids = full_run.AR6_MEMBERS
    for member, model in zip(ids, members(template, ids), strict=True):
        assert_same_timeseries(model, full_run.ar6_model(member))


def test_members_set_their_nitrate_pattern(template):
    """One template and scenario serve each member, with its own nitrate pattern."""
    patterns = {
        tuple(
            np.asarray(
                model.timeseries()[NORMALISED_ERF_AEROSOLS_DIRECT_EFFECT_NO3].values()
            )[0]
        )
        for model in members(template, MEMBERS)
    }
    assert len(patterns) == len(MEMBERS)
