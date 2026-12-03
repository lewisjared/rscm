"""AR6 members through `rscm.run_ensemble` against running each one's own spec."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

import rscm
from rscm.magicc import magicc7
from rscm.names import Convention

from . import full_run

OUTPUTS = [
    "Surface Air Temperature Change",
    "Effective Radiative Forcing",
    "Atmospheric Concentrations|CO2",
]

DRAWNSET = Path(
    os.environ.get(
        "MAGICC_AR6_CONFIG",
        Path.home()
        / ".local/share/magicc/magicc-ar6-0fd0f62-f023edb-drawnset"
        / "0fd0f62-derived-metrics-id-f023edb-drawnset.json",
    )
)


def structure() -> dict:
    run = full_run.load_default()
    kwargs = {
        "time_axis": run.time_axis,
        "parameters": run.parameters,
        "convention": Convention.MAGICC7,
    }
    natural = magicc7.natural_emissions(kwargs, full_run.magicc7_emissions(run))
    return {**kwargs, "natural_emissions": natural}


def run_ensemble(table: dict) -> rscm.EnsembleResult:
    run = full_run.load_default()
    return rscm.run_ensemble(
        magicc7,
        structure(),
        {"ssp245": full_run.magicc7_emissions(run)},
        table,
        OUTPUTS,
        run.time_axis,
    )


def assert_matches_own_spec(result: rscm.EnsembleResult, row: int, member: int) -> None:
    model = full_run.ar6_model(member)
    for v, name in enumerate(OUTPUTS):
        series = model.timeseries()[name]
        if hasattr(series, "global_mean"):
            series = series.global_mean()
        assert np.array_equal(
            result.values[0, row, v], series.values(), equal_nan=True
        ), (member, name)


def test_ar6_members_match_their_own_spec():
    result = run_ensemble(full_run.ar6_table(full_run.AR6_MEMBERS))
    assert result.groups == 1
    assert result.errors == []
    for row, member in enumerate(full_run.AR6_MEMBERS):
        assert_matches_own_spec(result, row, member)


@pytest.mark.slow
@pytest.mark.skipif(not DRAWNSET.exists(), reason="the AR6 drawnset is not installed")
def test_every_ar6_member_runs_in_one_group():
    with DRAWNSET.open() as f:
        configs = sorted(json.load(f)["configurations"], key=lambda c: c["paraset_id"])
    # The fixtures run on the default run's years, as the table does.
    members = [{k.lower(): v for k, v in c["nml_allcfgs"].items()} for c in configs]
    table = {
        key: [m[key] for m in members]
        for key in members[0]
        if key not in ("startyear", "endyear")
    }
    result = run_ensemble(table)
    assert result.groups == 1
    assert result.errors == []
    assert result.values.shape[1] == 600
    for member in (9, 167, 489, 570):
        assert_matches_own_spec(result, member, member)


def test_a_group_without_an_output_gets_nan():
    member = full_run.AR6_MEMBERS[0]
    table = full_run.ar6_table([member, member])
    table["pf_apply"] = [0, 1]
    run = full_run.load_default()
    permafrost = "Emissions|CH4|Permafrost"
    result = rscm.run_ensemble(
        magicc7,
        structure(),
        {"ssp245": full_run.magicc7_emissions(run)},
        table,
        [*OUTPUTS, permafrost],
        run.time_axis,
    )
    assert result.groups == 2
    assert result.errors == []
    assert result.outputs == [*OUTPUTS, permafrost]
    assert np.isnan(result.values[0, 0, 3]).all()
    assert np.isfinite(result.values[0, 1, 3, :-1]).all()
    assert np.isfinite(result.values[0, :, 0]).all()


def test_a_group_storing_no_requested_output_still_runs():
    member = full_run.AR6_MEMBERS[0]
    table = full_run.ar6_table([member, member])
    table["pf_apply"] = [0, 1]
    run = full_run.load_default()
    permafrost = "Emissions|CH4|Permafrost"
    result = rscm.run_ensemble(
        magicc7,
        structure(),
        {"ssp245": full_run.magicc7_emissions(run)},
        table,
        [permafrost],
        run.time_axis,
    )
    assert result.errors == []
    assert result.outputs == [permafrost]
    assert np.isnan(result.values[0, 0, 0]).all()
    assert np.isfinite(result.values[0, 1, 0, :-1]).all()


def test_a_repeated_output_fills_every_column():
    run = full_run.load_default()
    result = rscm.run_ensemble(
        magicc7,
        structure(),
        {"ssp245": full_run.magicc7_emissions(run)},
        full_run.ar6_table(full_run.AR6_MEMBERS[:1]),
        [OUTPUTS[0], OUTPUTS[0]],
        run.time_axis,
    )
    np.testing.assert_array_equal(result.values[0, 0, 0], result.values[0, 0, 1])
    assert np.isfinite(result.values[0, 0, 0]).all()


def test_no_outputs_is_rejected():
    run = full_run.load_default()
    with pytest.raises(ValueError):
        rscm.run_ensemble(
            magicc7,
            structure(),
            {"ssp245": full_run.magicc7_emissions(run)},
            full_run.ar6_table(full_run.AR6_MEMBERS[:1]),
            [],
            run.time_axis,
        )
