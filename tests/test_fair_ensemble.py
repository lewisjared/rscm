"""Grouping and failures of `rscm.fair.run_ensemble`."""

from __future__ import annotations

import copy
import dataclasses
import re
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import rscm
from rscm.core import TimeAxis
from rscm.fair import ensemble, naming, read_calibration, run_ensemble

if TYPE_CHECKING:
    from collections.abc import Hashable

    from rscm.runners import EnsembleResult

pytest.importorskip("xarray")

CALIBRATION = Path(__file__).parent / "regression" / "data" / "fair" / "calibration"
N_BOUNDS = 11


@cache
def _calibration() -> dict[Any, dict[str, Any]]:
    return read_calibration(
        CALIBRATION / "species_configs_properties.csv",
        CALIBRATION / "calibrated_constrained_parameters.csv",
    )


def _configs() -> dict[Hashable, dict[str, Any]]:
    return copy.deepcopy(_calibration())


def _species(config: dict[str, Any], name: str) -> dict[str, Any]:
    return next(s for s in config["species"] if s["name"] == name)


def _time_axis() -> TimeAxis:
    return TimeAxis.from_values(np.arange(1750.0, 1750.0 + N_BOUNDS))


def _inputs(*configs: dict[str, Any]) -> dict[str, tuple[Any, str]]:
    inputs = {}
    for config in configs:
        for s in config["species"]:
            prescribed = naming.prescribed_variable(s)
            if prescribed is not None:
                variable, unit = prescribed
                n = N_BOUNDS - 1 if s["input_mode"] == "emissions" else N_BOUNDS
                inputs[variable] = (np.full(n, 280.0 if n == N_BOUNDS else 1.0), unit)
    return inputs


@pytest.fixture
def groups(monkeypatch: pytest.MonkeyPatch) -> list[list[Hashable]]:
    """The members of each `rscm.run_ensemble` call, in call order."""
    calls: list[list[Hashable]] = []
    real = ensemble._run_members

    def spy(*args: Any, **kwargs: Any) -> EnsembleResult:
        result = real(*args, **kwargs)
        calls.append(result.members)
        return result

    monkeypatch.setattr(ensemble, "_run_members", spy)
    return calls


def test_calibrated_members_share_a_structure(groups: list[list[Hashable]]) -> None:
    configs = _configs()
    members = list(configs)
    other = copy.deepcopy(configs[members[0]])
    _species(other, "CO2")["input_mode"] = "concentration"
    configs["concentration"] = other

    result = run_ensemble(
        configs, {"s": _inputs(*configs.values())}, _time_axis(), n_threads=1
    )

    assert groups == [members, ["concentration"]]
    assert not np.isnan(result.temperature.values).any()
    assert result.attrs == {
        "rscm_version": rscm.__version__,
        "adapter": "rscm.fair.adapter",
    }


def test_zero_coefficient_has_its_own_structure(groups: list[list[Hashable]]) -> None:
    configs = _configs()
    first, *others = configs
    _species(configs[first], "BC")["erfari_radiative_efficiency"] = 0.0

    run_ensemble(configs, {"s": _inputs(*configs.values())}, _time_axis())

    assert groups == [[first], others]


def test_matches_each_configuration_alone() -> None:
    configs = _configs()
    inputs = {"s": _inputs(*configs.values())}
    together = run_ensemble(configs, inputs, _time_axis())
    for name, config in configs.items():
        alone = run_ensemble({name: config}, inputs, _time_axis())
        for variable in alone.data_vars:
            assert np.array_equal(
                together[variable].sel(config=name),
                alone[variable].sel(config=name),
                equal_nan=True,
            ), (name, variable)


def test_failed_member_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    configs = _configs()
    member = list(configs)[1]
    real = ensemble._run_members

    def failing(*args: Any, **kwargs: Any) -> EnsembleResult:
        result = real(*args, **kwargs)
        return dataclasses.replace(result, errors=[("s", member, "boom")])

    monkeypatch.setattr(ensemble, "_run_members", failing)
    expected = (
        f"1 of 3 members failed to run. Scenario 's', configuration {member}: boom"
    )
    with pytest.raises(RuntimeError, match=re.escape(expected)):
        run_ensemble(configs, {"s": _inputs(*configs.values())}, _time_axis())


def test_scenarios_with_other_variables(groups: list[list[Hashable]]) -> None:
    configs = _configs()
    inputs = _inputs(*configs.values())
    extra = {**inputs, naming.concentration("CO2"): (np.full(N_BOUNDS, 280.0), "ppm")}

    result = run_ensemble(configs, {"a": inputs, "b": extra, "c": inputs}, _time_axis())

    assert len(groups) == 2
    for variable in result.data_vars:
        assert np.array_equal(
            result[variable].sel(scenario="a"),
            result[variable].sel(scenario="b"),
            equal_nan=True,
        ), variable


def test_climate_tuples_match_lists(groups: list[list[Hashable]]) -> None:
    configs = _configs()
    tuples = copy.deepcopy(configs)
    for config in tuples.values():
        climate = config["climate"]
        for key in ("ocean_heat_capacity", "ocean_heat_transfer"):
            climate[key] = tuple(climate[key])
    inputs = {"s": _inputs(*configs.values())}

    expected = run_ensemble(configs, inputs, _time_axis())
    result = run_ensemble(tuples, inputs, _time_axis())

    assert groups == [list(configs), list(configs)]
    for variable in expected.data_vars:
        assert np.array_equal(result[variable], expected[variable], equal_nan=True), (
            variable
        )
