"""AR6 members instantiated from one compiled template, against building each."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from rscm.core import Patch, PrescribedLayout
from rscm.magicc import emissions_driven, full
from rscm.names import Convention
from rscm.spec import _changed, _flatten

from . import full_run

if TYPE_CHECKING:
    from rscm.core import GridType, Model
    from rscm.spec import ComponentSpec, ModelSetup, ModelSpec

MEMBERS = (0, 126, 444)


def setup(member: int) -> ModelSetup:
    """The setup of an AR6 member, as `full_run.ar6_model` builds it."""
    run = full_run.load_ar6(member)
    config, inputs = full.from_magicc7(
        run.time_axis,
        full_run.magicc7_emissions(run),
        parameters=run.parameters,
        convention=Convention.MAGICC7,
    )
    return emissions_driven.setup_model(config, inputs, run.time_axis)


def differs(a: ComponentSpec, b: ComponentSpec) -> bool:
    pa, pb = _flatten(dict(a.parameters), ""), _flatten(dict(b.parameters), "")
    return any(_changed(pa.get(k), pb.get(k)) for k in pa.keys() | pb.keys())


def patch(first: ModelSetup, member: ModelSetup) -> Patch:
    """The components and initial values in which `member` differs from `first`."""
    a, b = first.spec, member.spec
    components = {
        label: spec.build()
        for label, spec in b.components.items()
        if differs(a.components[label], spec)
    }
    initial_values = {
        name: value
        for name, value in b.initial_values.items()
        if _changed(a.initial_values[name], value)
    }
    initial_grid_values = {
        name: list(values)
        for name, values in b.initial_grid_values.items()
        if _changed(np.asarray(a.initial_grid_values[name]), np.asarray(values))
    }
    return Patch(components, initial_values, initial_grid_values)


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
def setups() -> list[ModelSetup]:
    return [setup(member) for member in MEMBERS]


def test_members_share_a_structure(setups):
    first = setups[0].spec
    for member in setups[1:]:
        spec = member.spec
        assert list(spec.components) == list(first.components)
        assert all(
            spec.components[label].builder is first.components[label].builder
            for label in first.components
        )
        assert spec.lags == first.lags
        assert spec.initial_values.keys() == first.initial_values.keys()
        assert spec.initial_grid_values.keys() == first.initial_grid_values.keys()
        assert schema(spec) == schema(first)
        assert not any(
            _changed(np.asarray(first.grid_weights[g]), np.asarray(w))
            for g, w in spec.grid_weights.items()
        )


def test_members_match_built_models(setups):
    first = setups[0]
    layout = PrescribedLayout.of(first.collection())
    template = first.spec.compile(first.time_axis, layout)
    for member in setups:
        scenario = template.prepare(member.collection())
        model = template.instantiate(scenario, patch(first, member))
        model.run()
        assert_same_timeseries(model, member.run())
