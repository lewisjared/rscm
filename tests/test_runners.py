"""Running a fixed ensemble through an adapter."""

from typing import Any

import numpy as np
import pandas as pd
import pytest
import stages

import rscm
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
)
from rscm.runners import EnsembleResult
from rscm.spec import Adapter, ComponentSpec, ModelSpec
from rscm.two_layer import TwoLayerBuilder

EMISSIONS = "Emissions|CO2"
ERF = "Effective Radiative Forcing"
TEMPERATURE = "Surface Air Temperature Change"
DEEP = "Ocean Temperature|Layer 2"
OUTPUTS = [TEMPERATURE, DEEP]

TWO_LAYER = dict(
    lambda0=1.0,
    a=0.0,
    deep_ocean_efficacy=1.0,
    ocean_heat_transfer=0.7,
    heat_capacity_deep=100.0,
    heat_capacity_surface=8.0,
)


class TwoLayer:
    """A two-component model whose deep ocean efficacy chooses its spec."""

    def spec(self, structure: dict[str, Any]) -> ModelSpec:
        efficacy = structure.get("deep_ocean_efficacy", 1.0)
        return ModelSpec(
            components={
                "Conversion": ComponentSpec(
                    ConversionBuilder, {"conversion_factor": 1.0}
                ),
                "Climate": ComponentSpec(
                    TwoLayerBuilder, {**TWO_LAYER, "deep_ocean_efficacy": efficacy}
                ),
            },
            initial_values={TEMPERATURE: 0.0, DEEP: 0.0},
        )

    def inputs(self, spec: ModelSpec, scenario: tuple[Any, float]) -> dict[str, Any]:
        time_axis, scale = scenario
        n = len(time_axis)
        return {
            EMISSIONS: Timeseries(
                scale * np.linspace(1.0, 10.0, n),
                time_axis,
                "GtC / yr",
                InterpolationStrategy.Linear,
            ),
            ERF: Timeseries(
                scale * np.linspace(0.0, 3.0, n),
                time_axis,
                "W / m^2",
                InterpolationStrategy.Linear,
            ),
        }

    def parameters(self, spec: ModelSpec) -> ParameterSpace:
        return ParameterSpace(
            [
                Parameter(
                    "lambda0",
                    ParameterKind.Value,
                    1.0,
                    targets=[("Climate", "/parameters/lambda0")],
                ),
                Parameter(
                    "deep_ocean_efficacy",
                    ParameterKind.Structure,
                    spec.components["Climate"].parameters["deep_ocean_efficacy"],
                ),
                Parameter("ssp", ParameterKind.Scenario, 0.0),
            ]
        )

    def patches(self, spec: ModelSpec, template: Template, table: Any) -> list[Patch]:
        space = self.parameters(spec)
        unknown = [name for name in table if name not in space]
        if unknown:
            msg = f"{unknown[0]!r} is not a parameter"
            raise ValueError(msg)
        return space.patches(template, table)


ADAPTER: Adapter = TwoLayer()


@pytest.fixture
def scenarios(time_axis):
    return {"low": (time_axis, 0.5), "high": (time_axis, 2.0)}


TABLE = {
    "lambda0": [0.8, 1.2, 1.0, 1.5],
    "deep_ocean_efficacy": [1.0, 1.3, 1.0, 1.3],
}


def run(scenarios, time_axis, table=TABLE, **kwargs) -> EnsembleResult:
    return rscm.run_ensemble(
        ADAPTER, {}, scenarios, table, OUTPUTS, time_axis, **kwargs
    )


def expected(scenario, time_axis, lambda0, efficacy) -> dict[str, np.ndarray]:
    spec = ADAPTER.spec({"deep_ocean_efficacy": efficacy})
    collection = stages.collection(ADAPTER.inputs(spec, scenario))
    template = spec.compile(time_axis, PrescribedLayout.of(collection))
    patch = ADAPTER.parameters(spec).patch(template, {"lambda0": lambda0})
    model = template.instantiate(template.prepare(collection), patch)
    model.run()
    return {name: model.timeseries()[name].values() for name in OUTPUTS}


def test_run_ensemble_is_exported():
    assert rscm.run_ensemble is rscm.runners.run_ensemble
    assert rscm.EnsembleResult is EnsembleResult


def test_members_split_over_structure_values_match_single_runs(scenarios, time_axis):
    result = run(scenarios, time_axis, n_threads=2)
    assert result.groups == 2
    assert result.scenarios == ["low", "high"]
    assert result.members == [0, 1, 2, 3]
    assert result.outputs == OUTPUTS
    assert result.errors == []
    assert result.values.shape == (2, 4, 2, len(result.time))
    for s, scenario in enumerate(scenarios.values()):
        for m, (lambda0, efficacy) in enumerate(
            zip(TABLE["lambda0"], TABLE["deep_ocean_efficacy"], strict=True)
        ):
            reference = expected(scenario, time_axis, lambda0, efficacy)
            for v, name in enumerate(OUTPUTS):
                assert np.array_equal(
                    result.values[s, m, v], reference[name], equal_nan=True
                ), (s, m, name)


def test_a_dataframe_keeps_its_index(scenarios, time_axis):
    frame = pd.DataFrame(TABLE, index=["a", "b", "c", "d"])
    from_frame = run(scenarios, time_axis, frame)
    assert from_frame.members == ["a", "b", "c", "d"]
    assert np.array_equal(from_frame.values, run(scenarios, time_axis).values)


def test_one_structure_value_makes_one_group(scenarios, time_axis):
    result = run(scenarios, time_axis, {"lambda0": np.array([0.8, 1.2])})
    assert result.groups == 1
    assert result.values.shape[1] == 2


def test_a_scenario_column_is_rejected(scenarios, time_axis):
    with pytest.raises(ValueError, match="'ssp' is a Scenario parameter"):
        run(scenarios, time_axis, {**TABLE, "ssp": [0.0] * 4})


def test_an_unknown_column_is_rejected(scenarios, time_axis):
    with pytest.raises(ValueError, match="ecs"):
        run(scenarios, time_axis, {**TABLE, "ecs": [3.0] * 4})


def test_an_unknown_text_column_is_rejected(scenarios, time_axis):
    with pytest.raises(ValueError, match="'typo' is not a parameter"):
        run(scenarios, time_axis, {**TABLE, "typo": ["a", "a", "b", "b"]})


@pytest.mark.parametrize(
    ("efficacy", "groups"), [([1.3, 1.3], 1), ([1.0, 1.3], 2)], ids=["one", "two"]
)
def test_structure_columns_alone_run_every_member(
    scenarios, time_axis, efficacy, groups
):
    result = run(scenarios, time_axis, {"deep_ocean_efficacy": efficacy})
    assert result.groups == groups
    for m, value in enumerate(efficacy):
        reference = expected(scenarios["high"], time_axis, 1.0, value)
        assert np.array_equal(result.values[1, m, 0], reference[TEMPERATURE])


def test_an_empty_table_is_rejected(scenarios, time_axis):
    with pytest.raises(ValueError, match="at least one member"):
        run(scenarios, time_axis, {"lambda0": []})


def test_to_xarray_labels_every_axis(scenarios, time_axis):
    pytest.importorskip("xarray")
    result = run(scenarios, time_axis)
    array = result.to_xarray()
    assert array.dims == ("scenario", "member", "variable", "time")
    assert list(array["unit"].values) == result.units
    assert np.array_equal(
        array.sel(scenario="high", member=1, variable=DEEP).values,
        result.values[1, 1, 1],
    )


def test_result_records_the_version_and_adapter(scenarios, time_axis):
    result = run(scenarios, time_axis)
    assert result.rscm_version == rscm.__version__
    assert result.adapter == "test_runners.TwoLayer"


def test_a_module_adapter_is_named_by_its_module():
    from rscm.magicc import magicc7  # noqa: PLC0415
    from rscm.runners import _adapter_name  # noqa: PLC0415

    assert _adapter_name(magicc7) == "rscm.magicc.magicc7"


def test_to_xarray_carries_the_version_and_adapter(scenarios, time_axis):
    pytest.importorskip("xarray")
    result = run(scenarios, time_axis)
    assert result.to_xarray().attrs == {
        "rscm_version": rscm.__version__,
        "adapter": "test_runners.TwoLayer",
    }
