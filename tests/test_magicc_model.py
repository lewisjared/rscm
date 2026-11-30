"""Building the emissions- and concentration-driven MAGICC models."""

import copy
import math

import numpy as np
import pandas as pd
import pytest
import stages

import rscm
from rscm._lib.magicc import N2OChemistryBuilder
from rscm.core import GridType, TimeAxis
from rscm.magicc import concentration_driven, emissions_driven, full, magicc7, model
from rscm.names import (
    EFFICACY_ADJUSTED_ERF,
    ERF,
    ERF_F_GASES,
    NITROGEN_FLUX_DEPOSITION,
    SECTORS,
    prescribed,
)
from rscm.spec import diff, run_all
from rscm.validation import InputValidationError, IssueKind

# MAGICC7 harmonises prescribed forcing in 2019.
YEARS = np.arange(1750.0, 2021.0)
N2O_CONCENTRATION = "Atmospheric Concentrations|N2O"


@pytest.fixture(scope="module")
def emissions():
    n = len(YEARS)
    out = {
        f"{species}|{sector}": np.linspace(0.1, 1.0, n)
        for species in full.SECTORAL_EMISSIONS
        for sector in SECTORS
    }
    return out | {species: np.zeros(n) for species in full.halocarbon_species()}


@pytest.fixture(scope="module")
def input_files():
    return full.load_inputs()


@pytest.fixture(scope="module")
def translated(emissions, input_files):
    return full.from_magicc7(
        TimeAxis.from_values(YEARS), emissions, input_files=input_files
    )


def _translate(emissions, input_files, **options):
    """The translated configuration, its inputs and their layout."""
    time_axis = TimeAxis.from_values(YEARS)
    structure = stages.magicc7_structure(
        time_axis, emissions, input_files=input_files, **options
    )
    config, translation = full.translate_configuration(**structure)
    inputs = full.translate_inputs(translation, emissions)
    return config, inputs, full.input_layout(translation)


@pytest.fixture(scope="module")
def configured(emissions, input_files):
    return _translate(emissions, input_files)


def instantiate(config, inputs, layout, driven=emissions_driven):
    """The unrun model of a configuration, through the template stages."""
    time_axis = TimeAxis.from_values(YEARS)
    spec = driven.spec(config, layout)
    return stages.instantiate(spec, model.prescribe(spec, inputs, time_axis), time_axis)


def run(config, inputs, layout, driven=emissions_driven):
    member = instantiate(config, inputs, layout, driven)
    member.run()
    return member


def setup_issues(config, inputs, years=YEARS):
    with pytest.raises(InputValidationError) as error:
        emissions_driven.setup_model(config, inputs, TimeAxis.from_values(years))
    return {(i.kind, i.location): i.message for i in error.value.issues}


def test_setup_builds_an_unrun_model(translated):
    config, inputs = translated
    model = emissions_driven.setup_model(
        config, inputs, TimeAxis.from_values(YEARS)
    ).build()

    assert not model.finished()
    model.run()
    assert model.finished()


def test_setup_model_rejects_unknown_components(translated):
    config, inputs = translated
    config = {**config, "components": {**config["components"], "Unknown": {}}}

    with pytest.raises(ValueError, match="not in this model: Unknown"):
        emissions_driven.setup_model(config, inputs, TimeAxis.from_values(YEARS))


def test_setup_model_rejects_missing_components(translated):
    config, inputs = translated
    components = dict(config["components"])
    del components["ClimateUDEB"]

    with pytest.raises(ValueError, match="no parameters for components: ClimateUDEB"):
        emissions_driven.setup_model(
            {**config, "components": components}, inputs, TimeAxis.from_values(YEARS)
        )


def test_setup_model_rejects_inputs_off_the_axis(translated):
    config, inputs = translated
    name = next(iter(inputs))
    values, unit = inputs[name]

    found = setup_issues(config, {**inputs, name: (values[:-1], unit)})

    assert set(found) == {(IssueKind.SHAPE, name)}


def test_setup_model_reports_bad_inputs_together(translated):
    config, inputs = translated
    co2 = "Emissions|CO2|Fossil"
    values, unit = inputs[co2]
    nan = np.array(values, dtype=np.float64)
    nan[100] = np.nan
    columns = np.zeros((len(YEARS), 3))

    found = setup_issues(
        config,
        {
            **inputs,
            co2: (nan, unit),
            "Emissions|CH4": (columns, "Mt CH4 / yr"),
            "Emissions|CO2|Fosil": (values, unit),
        },
    )

    assert set(found) == {
        (IssueKind.NON_FINITE, co2),
        (IssueKind.SHAPE, "Emissions|CH4"),
        (IssueKind.UNKNOWN_KEY, "Emissions|CO2|Fosil"),
    }
    assert "2 or 4 columns" in found[(IssueKind.SHAPE, "Emissions|CH4")]
    assert co2 in found[(IssueKind.UNKNOWN_KEY, "Emissions|CO2|Fosil")]


def test_setup_model_needs_components():
    found = setup_issues({}, {})

    assert set(found) == {
        (IssueKind.MISSING, "components"),
        (IssueKind.MISSING, "initial_values"),
    }


def test_setup_model_rejects_a_series_off_the_axis(translated):
    config, inputs = translated
    name = "Emissions|CO2|Fossil"
    values, unit = inputs[name]
    aligned = pd.Series(values, index=YEARS)
    emissions_driven.setup_model(
        config, {**inputs, name: (aligned, unit)}, TimeAxis.from_values(YEARS)
    )

    found = setup_issues(config, {**inputs, name: (aligned[::-1], unit)})

    assert set(found) == {(IssueKind.SHAPE, name)}


@pytest.mark.parametrize(
    "series",
    [pd.Series([], dtype=float), pd.Series(1.0, index=[f"y{y:g}" for y in YEARS])],
    ids=["empty", "text-index"],
)
def test_setup_model_names_a_series_with_a_bad_index(translated, series):
    config, inputs = translated
    name = "Emissions|CO2|Fossil"
    unit = inputs[name][1]

    found = setup_issues(config, {**inputs, name: (series, unit)})

    assert set(found) == {(IssueKind.SHAPE, name)}


@pytest.mark.parametrize("years", [YEARS + 0.5, np.arange(1750.0, 1761.0, 2.0)])
def test_check_axis_needs_whole_annual_years(years):
    with pytest.raises(InputValidationError, match="time_axis"):
        model.check_axis(TimeAxis.from_values(years))


def test_concentration_driven_follows_prescribed_concentrations(emissions, input_files):
    time_axis = TimeAxis.from_values(YEARS)
    structure = stages.magicc7_structure(
        time_axis, emissions, input_files=input_files, concentration_driven=True
    )
    spec = magicc7.spec(structure)
    inputs = full.translate_inputs(spec.translation, emissions)

    budget = spec.components["CO2Budget"].parameters
    assert budget["concentration_switch_year"] == math.inf
    model = rscm.run_one(magicc7, structure, emissions, time_axis)
    for gas in ("CO2", "CH4", "N2O", "CFC11"):
        name = f"Atmospheric Concentrations|{gas}"
        np.testing.assert_array_equal(
            model.timeseries().get_timeseries_by_name(name).values()[1:],
            inputs[prescribed(name)][0][1:],
            err_msg=gas,
        )


def test_forcing_aggregation_uses_rust_agent_defaults(configured):
    config, inputs, layout = configured
    agents = copy.deepcopy(config["components"]["ForcingAggregation"]["agents"])
    for agent in agents:
        if agent["variable"] == f"{ERF}|CO2":
            del agent["regional"]
        if agent["variable"] == f"{ERF}|Solar":
            agent["sum_of"] = []
    components = {
        **config["components"],
        "ForcingAggregation": {
            **config["components"]["ForcingAggregation"],
            "agents": agents,
        },
    }

    expected = run(config, inputs, layout)
    actual = run({**config, "components": components}, inputs, layout)
    np.testing.assert_array_equal(
        actual.timeseries().get_timeseries_by_name(ERF).values(),
        expected.timeseries().get_timeseries_by_name(ERF).values(),
    )


def test_initial_forcing_of_a_sum_of_agent_goes_to_its_first_variable():
    agents = [
        {"variable": "A"},
        {"variable": "B", "sum_of": ["B1", "B2"], "regional": True},
        {"variable": "C", "sum_of": ["C1", "C2"], "regional": True},
    ]
    given = {"A": [0.5], "B": [1.0, 2.0, 3.0, 4.0], "C": [1.0] * 4}

    scalars, grids = model._agent_initial_values(agents, given, declared={"B"})

    assert scalars == {"A": 0.5}
    assert grids == {
        "B1": [1.0, 2.0, 3.0, 4.0],
        "B2": [0.0] * 4,
        "B": [1.0, 2.0, 3.0, 4.0],
        "C1": [1.0] * 4,
        "C2": [0.0] * 4,
    }


def test_setups_differ_only_in_switch_years(translated):
    config, inputs = translated
    time_axis = TimeAxis.from_values(YEARS)
    emissions = emissions_driven.setup_model(config, inputs, time_axis)
    concentrations = concentration_driven.setup_model(config, inputs, time_axis)

    lines = diff(emissions, concentrations).splitlines()[1:]
    assert len(lines) == 6
    assert all("switch_year" in line and line.endswith("-> inf") for line in lines)
    assert all(i.supplied for i in emissions.prescribed_inputs())


def test_run_all_matches_running_each_setup(translated):
    config, inputs = translated
    time_axis = TimeAxis.from_values(YEARS)
    setups = [
        module.setup_model(config, inputs, time_axis)
        for module in (emissions_driven, concentration_driven)
    ] * 2
    for setup, actual in zip(setups, run_all(setups, n_threads=2), strict=True):
        np.testing.assert_array_equal(
            actual.timeseries().get_timeseries_by_name(ERF).values(),
            setup.run().timeseries().get_timeseries_by_name(ERF).values(),
        )


def test_ipcctar_runs_from_an_initial_co2_below_the_olbl_range(emissions, input_files):
    time_axis = TimeAxis.from_values(YEARS)
    structure = stages.magicc7_structure(
        time_axis,
        emissions,
        input_files=input_files,
        concentration_driven=True,
        parameters={"core_co2ch4n2o_rfmethod": "IPCCTAR"},
        initial_concentrations={"CO2": 179.0},
    )

    model = rscm.run_one(magicc7, structure, emissions, time_axis)
    forcing = model.timeseries().get_timeseries_by_name(f"{ERF}|CO2").values()

    assert np.isfinite(forcing[1:]).all()


def test_run_fails_past_the_maximum_temperature(configured):
    config, inputs, layout = configured
    climate = {**config["components"]["ClimateUDEB"], "maximum_temperature": 0.1}
    components = {**config["components"], "ClimateUDEB": climate}
    member = instantiate({**config, "components": components}, inputs, layout)

    with pytest.raises(RuntimeError, match=r"above the maximum_temperature of 0\.1 K"):
        member.run()


@pytest.fixture(scope="module")
def fgas_emitted(emissions, input_files):
    """A translation whose short- and long-lived F-gases are emitted from the start."""
    n = len(YEARS)
    emitted = emissions | {
        species: np.linspace(5.0, 50.0, n) for species in ("HFC152a", "HFC134a", "CF4")
    }
    return _translate(
        emitted, input_files, parameters={"fgas_switchfromconc2emis_year": 1750}
    )


def _with(config, component, **parameters):
    components = copy.deepcopy(config["components"])
    components[component] |= parameters
    return {**config, "components": components}


def _fgas_agent(config):
    agents = config["components"]["ForcingAggregation"]["agents"]
    return next(a for a in agents if a["variable"] == ERF_F_GASES)


def _first_bound(config, inputs, layout):
    """First and second rows of the efficacy-adjusted ERF and each F-gas ERF."""
    timeseries = run(config, inputs, layout).timeseries()
    names = [EFFICACY_ADJUSTED_ERF, ERF_F_GASES, *_fgas_agent(config)["sum_of"]]
    return {
        name: np.asarray(timeseries.get_four_box_timeseries_by_name(name).values())[:2]
        for name in names
    }


def test_fgas_forcing_starts_from_the_first_step(fgas_emitted):
    config, inputs, layout = fgas_emitted
    rows = _first_bound(config, inputs, layout)

    assert "initial_forcing" not in config
    assert np.all(rows[ERF_F_GASES][0] != 0.0)
    for name in [ERF_F_GASES, *_fgas_agent(config)["sum_of"]]:
        np.testing.assert_array_equal(rows[name][0], rows[name][1], err_msg=name)
    assert np.all(np.isfinite(rows[EFFICACY_ADJUSTED_ERF][0]))


def test_first_fgas_forcing_follows_the_forcing_scale(fgas_emitted):
    config, inputs, layout = fgas_emitted
    scaled = _with(config, "HalocarbonChemistry", fgas_forcing_scale=2.0)

    actual = _first_bound(scaled, inputs, layout)

    np.testing.assert_array_equal(actual[ERF_F_GASES][0], actual[ERF_F_GASES][1])
    first = _first_bound(config, inputs, layout)[EFFICACY_ADJUSTED_ERF][0]
    assert not np.array_equal(actual[EFFICACY_ADJUSTED_ERF][0], first)


def test_given_initial_forcing_overrides_the_first_step(fgas_emitted):
    config, inputs, layout = fgas_emitted
    zero = {**config, "initial_forcing": {ERF_F_GASES: [0.0] * 4}}

    actual = _first_bound(zero, inputs, layout)

    for name in [ERF_F_GASES, *_fgas_agent(config)["sum_of"]]:
        np.testing.assert_array_equal(actual[name][0], 0.0, err_msg=name)
    first = _first_bound(config, inputs, layout)[EFFICACY_ADJUSTED_ERF][0]
    assert not np.array_equal(actual[EFFICACY_ADJUSTED_ERF][0], first)


def test_v8_fgas_split_follows_the_global_pattern(fgas_emitted):
    config, inputs, layout = fgas_emitted
    v8 = full.v8_fgas_split(config)
    pattern = np.asarray(
        config["components"]["HalocarbonChemistry"]["fgas_regions"]["regional_pattern"]
    )

    first_bound, first_step = _first_bound(v8, inputs, layout)[ERF_F_GASES]
    magicc7 = _first_bound(config, inputs, layout)[ERF_F_GASES][1]

    assert v8["initial_forcing"] == {ERF_F_GASES: [0.0] * 4}
    np.testing.assert_array_equal(first_bound, 0.0)
    np.testing.assert_allclose(first_step / pattern, first_step[0] / pattern[0])
    assert not np.array_equal(first_step, magicc7)


def test_natural_n2o_in_balance_holds_the_starting_concentration(configured):
    config, inputs, layout = configured
    start = config["initial_values"][N2O_CONCENTRATION]
    first_step = float(inputs["Emissions|N2O"][0][0])
    emissions = _with(config, "N2OChemistry", concentration_switch_year=None)
    inputs = {k: v for k, v in inputs.items() if k != prescribed(N2O_CONCENTRATION)}
    layout = {k: v for k, v in layout.items() if k in inputs}

    natural = N2OChemistryBuilder.from_parameters(
        emissions["components"]["N2OChemistry"]
    ).natural_emissions_in_balance(start, first_step)
    balanced = _with(emissions, "N2OChemistry", natural_emissions=natural)
    model = run(balanced, inputs, layout)
    concentration = model.timeseries().get_timeseries_by_name(N2O_CONCENTRATION)

    assert concentration.values()[1] == pytest.approx(start, rel=1e-14)


def test_natural_n2o_in_balance_follows_the_lifetime(configured):
    config, _, _ = configured
    n2o = config["components"]["N2OChemistry"]
    shorter = {**n2o, "initial_n2o_lifetime": n2o["initial_n2o_lifetime"] / 2}

    def balance(parameters):
        builder = N2OChemistryBuilder.from_parameters(parameters)
        return builder.natural_emissions_in_balance(270.0, 1.0)

    assert balance(shorter) + 1.0 == pytest.approx(2 * (balance(n2o) + 1.0))


@pytest.mark.parametrize("bugs", ["7.5.3", ()])
def test_nitrogen_deposition_from_emissions_matches_a_prescribed_deposition(
    emissions, input_files, bugs
):
    parameters = {"ncycle_apply": 1, "ncycle_apply_ndep_from_emis": 1}
    config, inputs, layout = _translate(
        emissions, input_files, parameters=parameters, bugs=bugs
    )
    nitrogen = config["components"]["TerrestrialCarbon"]["nitrogen"]
    deposition = nitrogen["deposition_from_emissions"]
    nh3 = "Fossil" if deposition["include_nh3_counted_twice"] else "Biosphere"
    e = {name: values for name, (values, _) in inputs.items()}
    prescribed_deposition = (
        1e-3
        * deposition["land_fraction"]
        * (
            e["Emissions|NOx|Fossil"]
            + e["Emissions|NOx|Biosphere"]
            + (e["Emissions|NH3|Fossil"] + e[f"Emissions|NH3|{nh3}"])
        )
    )
    file_driven = _with(
        config,
        "TerrestrialCarbon",
        nitrogen={**nitrogen, "deposition_from_emissions": None},
    )
    file_inputs = {
        **inputs,
        NITROGEN_FLUX_DEPOSITION: (prescribed_deposition, "Gt N/yr"),
    }
    file_layout = {**layout, NITROGEN_FLUX_DEPOSITION: ("Gt N/yr", GridType.Scalar)}

    def pool(config, inputs, layout):
        model = run(config, inputs, layout)
        return model.timeseries().get_timeseries_by_name("Nitrogen Pool").values()

    assert NITROGEN_FLUX_DEPOSITION not in inputs
    assert deposition["include_nh3_counted_twice"] == (bugs == "7.5.3")
    np.testing.assert_array_equal(
        pool(config, inputs, layout), pool(file_driven, file_inputs, file_layout)
    )


def test_nitrogen_deposition_follows_the_land_fraction(emissions, input_files):
    parameters = {"ncycle_apply": 1, "ncycle_apply_ndep_from_emis": 1}
    config, inputs, layout = _translate(emissions, input_files, parameters=parameters)
    nitrogen = config["components"]["TerrestrialCarbon"]["nitrogen"]
    halved = _with(
        config,
        "TerrestrialCarbon",
        nitrogen={
            **nitrogen,
            "deposition_from_emissions": {
                **nitrogen["deposition_from_emissions"],
                "land_fraction": 0.35,
            },
        },
    )

    def pool(config):
        model = run(config, inputs, layout)
        return model.timeseries().get_timeseries_by_name("Nitrogen Pool").values()

    assert not np.array_equal(pool(config)[1:], pool(halved)[1:])


NITRATE_FOSSIL = f"{ERF}|{full.NITRATE}"


def _nitrate_agent(config):
    agents = config["components"]["ForcingAggregation"]["agents"]
    return next(a for a in agents if a["variable"] == NITRATE_FOSSIL)


def test_nitrate_agent_keeps_its_pattern_without_a_pattern_year(configured):
    config, inputs, layout = configured
    nitrate = copy.deepcopy(config["components"]["NitrateCloudForcing"])
    nitrate["nitrate"]["efficacy_pattern_year"] = None
    without_year = _with(config, "NitrateCloudForcing", **nitrate)
    components = copy.deepcopy(without_year["components"])
    del _nitrate_agent({"components": components})["pattern_variable"]
    configured = {**without_year, "components": components}

    def forcing(config):
        timeseries = run(config, inputs, layout).timeseries()
        return timeseries.get_four_box_timeseries_by_name(
            EFFICACY_ADJUSTED_ERF
        ).values()

    assert "pattern_variable" in _nitrate_agent(without_year)
    np.testing.assert_array_equal(forcing(without_year), forcing(configured))
    assert not np.array_equal(forcing(without_year), forcing(config))


def test_initial_forcing_of_an_agent_with_a_run_pattern_is_unsupported(configured):
    config, _, layout = configured
    given = {**config, "initial_forcing": {NITRATE_FOSSIL: [-0.1] * 4}}

    with pytest.raises(InputValidationError) as error:
        emissions_driven.spec(given, layout)
    issues = {(i.kind, i.location) for i in error.value.issues}

    assert (IssueKind.UNSUPPORTED, f"initial_forcing.{NITRATE_FOSSIL}") in issues
