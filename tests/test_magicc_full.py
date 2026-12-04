"""Set-up helpers of the full MAGICC7 chain."""

from types import SimpleNamespace

import numpy as np
import pytest

from rscm.core import GridType, TimeAxis
from rscm.interop import from_inputs
from rscm.magicc import full, model
from rscm.magicc import prescribed as pr
from rscm.names import ERF, Convention

YEARS = np.arange(2000.0, 2006.0)


@pytest.fixture
def budget_inputs():
    parameters = full.default_parameters() | {
        "ch4_tautot_init": 10.0,
        "ch4_ppb2tgch4": 2.0,
        "ch4_mixboxsize": 1.0,
        "ch4_lastbudgetyear": 2004,
        "ch4_budget_avgyears": 2,
        "n2o_tauinit": 100.0,
        "n2o_ppb2tgn": 5.0,
        "n2o_lastbudgetyear": 2005,
        "n2o_budget_avgyears": 3,
    }
    emissions = {
        "CH4|Fossil": np.ones(len(YEARS)),
        "CH4|Biosphere": 10.0 * (YEARS - 2000),
        "N2O|Fossil": np.ones(len(YEARS)),
        "N2O|Biosphere": np.full(len(YEARS), 2.0),
    }
    inputs = {
        "file_ch4_conc": pr.AerosolHistory(YEARS, 1000.0 + 10.0 * (YEARS - 2000)),
        "file_n2o_conc": pr.AerosolHistory(YEARS, np.full(len(YEARS), 300.0)),
    }
    return parameters, emissions, inputs


def test_natural_emissions_close_budget(budget_inputs):
    parameters, emissions, inputs = budget_inputs

    out = full.natural_emissions(
        YEARS, emissions, parameters, inputs, Convention.MAGICC7
    )

    # CH4 over 2002 to 2004: 2 * mean(10 + [1025, 1035] / 10) less mean emissions 31
    assert out["CH4"] == pytest.approx(195.0, rel=1e-12)
    # N2O: 5 * 300 / 100 less emissions of 3
    assert out["N2O"] == pytest.approx(12.0, rel=1e-12)


def test_natural_emissions_convert_rscm_units(budget_inputs):
    parameters, emissions, inputs = budget_inputs
    kt_n2o = full.magicc7_units({"N2O|Fossil": np.ones(1)})["N2O|Fossil"][0]
    rscm = {k: v / kt_n2o if k.startswith("N2O") else v for k, v in emissions.items()}

    out = full.natural_emissions(YEARS, rscm, parameters, inputs)

    assert out["N2O"] == pytest.approx(12.0, rel=1e-12)


def test_natural_emissions_skip_budget_outside_years(budget_inputs):
    parameters, emissions, inputs = budget_inputs
    years = YEARS[3:]
    emissions = {k: v[3:] for k, v in emissions.items()}

    out = full.natural_emissions(years, emissions, parameters, inputs)

    assert out == {}


def test_load_inputs_skips_missing_concentration_files():
    p = {**full.default_parameters(), "file_co2_conc": "missing_co2_conc.IN"}

    inputs = full.load_inputs(p)

    assert "file_co2_conc" not in inputs
    with pytest.raises(KeyError, match="file_co2_conc"):
        full.prescribed_concentrations(np.arange(1750.0, 1800.0), p, inputs)


def test_schema_keeps_the_finest_grid():
    erf = SimpleNamespace(name="ERF", unit="W/m^2", grid=GridType.Scalar)
    temperature = SimpleNamespace(name="T", unit="K", grid=GridType.FourBox)
    component = SimpleNamespace(definitions=lambda: [erf, temperature])

    axis = TimeAxis.from_values([2000.0, 2001.0, 2002.0])
    prescribed = from_inputs({"ERF": (np.zeros((3, 2)), "W/m^2")}, axis)
    schema = model._schema([component], prescribed)

    assert schema.variables["ERF"].grid == GridType.Hemispheric
    assert schema.variables["T"].grid == GridType.FourBox


def test_reproduced_bugs():
    assert full.reproduced_bugs("7.5.3") == set(full.MAGICC7_BUGS)
    assert full.reproduced_bugs(["unset_lamcalc_error"]) == {"unset_lamcalc_error"}
    assert full.reproduced_bugs(()) == set()
    with pytest.raises(ValueError, match="bugs must be one of"):
        full.reproduced_bugs("7.6.0")
    with pytest.raises(ValueError, match="unknown MAGICC7 bugs"):
        full.reproduced_bugs(["lamcalc"])


def test_nitrogen_deposition_from_emissions_passes_nox_and_nh3():
    p = full.default_parameters() | {
        "ncycle_apply": 1,
        "ncycle_apply_ndep_from_emis": 1,
        "ncycle_apply_prognostic_nfix": 1,
        "ncycle_frac_ndep_land": 0.5,
    }
    n = len(YEARS)
    emissions = {
        f"{gas}|{sector}": np.full(n, 1.0)
        for gas in ("NOx", "NH3")
        for sector in ("Fossil", "Biosphere")
    }

    inputs = full.nitrogen_inputs(YEARS, emissions, p, {})
    reproduced = full.nitrogen_parameters(p)["deposition_from_emissions"]
    fixed = full.nitrogen_parameters(p, bugs=())["deposition_from_emissions"]

    assert sorted(inputs) == [
        "Emissions|NH3|Biosphere",
        "Emissions|NH3|Fossil",
        "Emissions|NOx|Biosphere",
        "Emissions|NOx|Fossil",
    ]
    assert reproduced == {"land_fraction": 0.5, "include_nh3_counted_twice": True}
    assert not fixed["include_nh3_counted_twice"]


@pytest.mark.parametrize(("end", "last"), [(2000.0, 2000.0), (2100.0, 2015.0)])
def test_volcanic_pattern_stops_at_the_run_end(end, last):
    p = full.default_parameters()
    files = full.load_inputs(p)

    climate = full.climate_parameters(p, files, 1750.0, end)
    forcing = climate["subannual_forcing"]

    assert forcing["regional_pattern_years"] == [1750.0, last]
    assert forcing["scale"] == p["rf_volcanic_scale"]
    assert forcing["internal_efficacy"] is None


@pytest.mark.parametrize(
    ("mode", "agents", "volcanic"),
    [
        ("ALL", None, True),
        ("natural", ["Solar"], True),
        ("CO2CH4N2O", ["CO2", "CH4", "N2O"], False),
        ("QEXTRA", [], False),
    ],
)
def test_run_mode_selects_total_agents_and_volcanic_forcing(mode, agents, volcanic):
    p = {**full.default_parameters(), "rf_total_runmodus": mode}

    climate = full.climate_parameters(p, full.load_inputs(p), 1750.0, 2100.0)

    assert full._total_agents(p) == (
        None if agents is None else [f"{ERF}|{a}" for a in agents]
    )
    assert (climate["subannual_forcing"] is not None) == volcanic
