"""Registration order does not change a model's results."""

from __future__ import annotations

import dataclasses
import json
from functools import cache

import numpy as np
import pytest
import stages

import rscm
from regression import full_run, test_fair
from rscm.fair import adapter as fair_adapter
from rscm.magicc import full, magicc7
from rscm.names import (
    ANNUAL_MEAN_SURFACE_AIR_TEMPERATURE_CHANGE,
    ATMOSPHERIC_CONCENTRATIONS_CO2,
    SURFACE_AIR_TEMPERATURE_CHANGE,
)


def _outputs(model):
    ts = model.timeseries()
    return {name: np.asarray(ts[name].values()) for name in ts}


def _assert_identical(actual, expected):
    assert actual.keys() == expected.keys()
    for name, values in expected.items():
        np.testing.assert_array_equal(actual[name], values, err_msg=name)


def _lags(model):
    coupling = json.loads(model.coupling("json"))
    return {(e["variable"], e["consumer"]): e["lagged"] for e in coupling["edges"]}


def _shuffle(components, seed):
    components = list(components)
    return [
        components[i] for i in np.random.default_rng(seed).permutation(len(components))
    ]


class _Shuffled:
    """An adapter whose spec has the components of ``adapter``'s in a shuffled order."""

    def __init__(self, adapter, seed):
        self.adapter = adapter
        self.seed = seed

    def spec(self, structure):
        spec = self.adapter.spec(structure)
        components = dict(_shuffle(spec.components.items(), self.seed))
        assert list(components) != list(spec.components)
        return dataclasses.replace(spec, components=components)

    def inputs(self, spec, scenario):
        return self.adapter.inputs(spec, scenario)

    def parameters(self, spec):
        return self.adapter.parameters(spec)

    def patches(self, spec, template, table):
        return self.adapter.patches(spec, template, table)


@cache
def _input_files():
    return full.load_inputs(full_run.load().parameters)


def _run_magicc7(adapter=magicc7, *, concentrations=False, **parameters):
    run = full_run.load()
    emissions = full_run.emissions(run)
    structure = stages.magicc7_structure(
        run.time_axis,
        emissions,
        parameters={**run.parameters, **parameters},
        input_files=_input_files(),
        concentration_driven=concentrations,
    )
    return rscm.run_one(adapter, structure, emissions, run.time_axis)


MAGICC7_CASES = {
    "reference": {},
    "permafrost": {"pf_apply": True},
    "sea level": {"out_sealevel": True},
    "permafrost and sea level": {"pf_apply": True, "out_sealevel": True},
    "concentration-driven": {"concentrations": True, "pf_apply": True},
}


@pytest.mark.parametrize("parameters", MAGICC7_CASES.values(), ids=MAGICC7_CASES)
def test_magicc7_shuffled(parameters):
    expected = _outputs(_run_magicc7(**parameters))
    for seed in range(3):
        shuffled = _run_magicc7(_Shuffled(magicc7, seed), **parameters)
        _assert_identical(_outputs(shuffled), expected)


@pytest.mark.parametrize("case", ["ssp245", "ssp245_prescribed", "calibrated_1939"])
def test_fair_shuffled(case):
    run = test_fair.load(case)
    inputs = test_fair._inputs(run.config, run.timebounds, run.timepoints)
    structure = {"config": run.config, "time_axis": run.time_axis}
    expected = _outputs(rscm.run_one(fair_adapter, structure, inputs, run.time_axis))
    for seed in range(3):
        shuffled = rscm.run_one(
            _Shuffled(fair_adapter, seed), structure, inputs, run.time_axis
        )
        _assert_identical(_outputs(shuffled), expected)


def test_magicc7_coupling_lags():
    """Forcing sees this year's CO2 and sea level this year's temperature."""
    lags = _lags(_run_magicc7(out_sealevel=True))
    assert not lags[ATMOSPHERIC_CONCENTRATIONS_CO2, "GHGForcing"]
    assert not lags[ANNUAL_MEAN_SURFACE_AIR_TEMPERATURE_CHANGE, "SeaLevelRise"]
    for consumer in ("TerrestrialCarbon", "OceanCarbon"):
        assert lags[ATMOSPHERIC_CONCENTRATIONS_CO2, consumer]
        assert lags[SURFACE_AIR_TEMPERATURE_CHANGE, consumer]
