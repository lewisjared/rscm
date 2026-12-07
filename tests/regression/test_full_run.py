"""Component parity against the full emissions-driven MAGICC run.

Each test drives one RSCM component with the reference run's own inputs
and compares its outputs with MAGICC7's, so differences point at that
component alone. See ``regression/full_run.py`` for the fixture.
"""

from __future__ import annotations

import copy
import dataclasses
from functools import partial

import numpy as np
import numpy.testing as npt
import pytest
import stages

import rscm
from regression import full_run
from rscm._lib.magicc import (
    ClimateUDEBBuilder,
    ForcingAggregationBuilder,
    GHGForcingBuilder,
    HalocarbonChemistryBuilder,
    NitrateCloudForcingBuilder,
    OzoneForcingBuilder,
    PermafrostBuilder,
)
from rscm.core import VariableRole
from rscm.interop import from_inputs
from rscm.magicc import full, magicc7
from rscm.magicc import prescribed as pr
from rscm.names import (
    EFFICACY_ADJUSTED_ERF,
    EQUIVALENT_EFFECTIVE_STRATOSPHERIC_CHLORINE,
    ERF,
    ERF_AEROSOLS,
    ERF_ANTHROPOGENIC,
    ERF_GREENHOUSE_GASES,
    LIFETIME_CH4_OH,
    MAGICC7_HEAT_UPTAKE,
    MAGICC7_OCEAN_HEAT_CONTENT,
    SECTORS,
    SURFACE_AIR_TEMPERATURE_CHANGE,
)


def _lag_temperature(builder):
    return builder.with_lag(SURFACE_AIR_TEMPERATURE_CHANGE)


def test_halocarbons():
    """Concentrations, forcing and EESC of all 41 halocarbons from emissions."""
    run = full_run.load()
    builder = HalocarbonChemistryBuilder.from_parameters({})
    component = builder.build()
    species = [
        d.name.removeprefix("Emissions|")
        for d in component.definitions()
        if d.name.startswith("Emissions|")
    ]
    prescribed = {
        f"Emissions|{s}": (run.series(f"Emissions|{s}"), f"kt {s}/yr") for s in species
    }
    prescribed[LIFETIME_CH4_OH] = (run.series("CH4_TAUOH"), "yr")
    prescribed[SURFACE_AIR_TEMPERATURE_CHANGE] = (
        run.series(SURFACE_AIR_TEMPERATURE_CHANGE),
        "K",
    )
    # MAGICC7 reports an F-gas's second-year concentration in its first year
    fgases = set(full.halocarbon_species()[: run.parameters["fgas_n"]])
    defaults = full.default_initial_concentrations()
    initial = {
        f"Atmospheric Concentrations|{s}": defaults[s]
        if s in fgases
        else run.series(f"Atmospheric Concentrations|{s}")[0]
        for s in species
    }
    model = full_run.run_from_components(
        run.time_axis,
        [component],
        prescribed=prescribed,
        initial_values=initial,
        lags=_lag_temperature,
    )

    for s in species:
        full_run.assert_close(
            full_run.output(model, f"Atmospheric Concentrations|{s}")[1:],
            run.series(f"Atmospheric Concentrations|{s}")[1:],
            err_msg=s,
        )
    for group in ("F-Gases", "Montreal Protocol Halogen Gases"):
        reported = [
            full_run.reported().erf(group, full_run.output(model, name))
            for name in full.halocarbon_forcing(group)
        ]
        full_run.assert_close(
            sum(reported)[1:], run.series(f"{full_run.ERF}|{group}")[1:], err_msg=group
        )
    # MAGICC7 reports no EESC in its first year
    full_run.assert_close(
        full_run.output(model, EQUIVALENT_EFFECTIVE_STRATOSPHERIC_CHLORINE)[1:],
        run.series("EESC_CONC")[1:],
    )


def test_ozone():
    """Stratospheric, tropospheric, N2O and temperature ozone forcing."""
    run = full_run.load()
    component = OzoneForcingBuilder.from_parameters(
        full.ozone_parameters(run.parameters)
    ).build()
    prescribed = {
        EQUIVALENT_EFFECTIVE_STRATOSPHERIC_CHLORINE: (run.series("EESC_CONC"), "ppt"),
        "Atmospheric Concentrations|CH4": (
            run.series("Atmospheric Concentrations|CH4"),
            "ppb",
        ),
        "Atmospheric Concentrations|N2O": (
            run.series("Atmospheric Concentrations|N2O"),
            "ppb",
        ),
        **{
            f"Emissions|{gas}|{sector}": (run.series(f"Emissions|{gas}|{sector}"), unit)
            for gas, unit in (
                ("NOx", "Mt N/yr"),
                ("CO", "Mt CO/yr"),
                ("NMVOC", "Mt NMVOC/yr"),
            )
            for sector in SECTORS
        },
        SURFACE_AIR_TEMPERATURE_CHANGE: (
            run.series(SURFACE_AIR_TEMPERATURE_CHANGE),
            "K",
        ),
    }
    model = full_run.run_from_components(
        run.time_axis, [component], prescribed=prescribed, lags=_lag_temperature
    )

    for ours, magicc in (
        ("Ozone|Stratospheric", f"{ERF}|Ozone|Stratospheric"),
        ("Ozone|N2O Feedback", "OZDUETOEffective Radiative Forcing|N2O"),
        ("Ozone|Temperature Feedback", "OZDUETOTEMPERATURE_ERF"),
    ):
        full_run.assert_close(
            full_run.reported().erf(ours, full_run.output(model, f"{ERF}|{ours}"))[1:],
            run.series(magicc)[1:],
            err_msg=ours,
        )
    trop = "Ozone|Tropospheric"
    name = f"{ERF}|{trop}"
    boxes = model.timeseries().get_four_box_timeseries_by_name(name).values()
    reported = full_run.reported()
    full_run.assert_close(reported.erf(trop, boxes)[1:], run.boxes(name)[1:])
    full_run.assert_close(
        reported.erf(trop, pr.area_mean(boxes))[1:], run.series(name)[1:]
    )


def test_ch4_oxidation_strat_h2o():
    """Stratospheric H2O forcing from CH4 oxidation."""
    run = full_run.load()
    ch4 = run.series("Atmospheric Concentrations|CH4")
    n2o = run.series("Atmospheric Concentrations|N2O")
    builder = GHGForcingBuilder.from_parameters(
        {
            "ch4_pi": ch4[0],
            "n2o_pi": n2o[0],
            "ch4_stratospheric_h2o_fraction": run.parameters[
                "ch4_addedstrath2o_percent"
            ],
        }
    )
    prescribed = {
        "Atmospheric Concentrations|CO2": (
            run.series("Atmospheric Concentrations|CO2"),
            "ppm",
        ),
        "Atmospheric Concentrations|CH4": (ch4, "ppb"),
        "Atmospheric Concentrations|N2O": (n2o, "ppb"),
    }
    model = full_run.run_from_components(
        run.time_axis, [builder.build()], prescribed=prescribed
    )
    agent = "CH4 Oxidation Stratospheric H2O"
    name = f"Effective Radiative Forcing|{agent}"
    full_run.assert_close(
        full_run.reported().erf(agent, full_run.output(model, name))[1:],
        run.series(name)[1:],
    )


def test_climate():
    """Temperature from MAGICC7's own box forcing and concentrations."""
    run = full_run.load()
    conc = {
        gas: run.series(f"Atmospheric Concentrations|{gas}")
        for gas in ("CO2", "CH4", "N2O")
    }
    ghg = GHGForcingBuilder.from_parameters(
        {f"{gas.lower()}_pi": values[0] for gas, values in conc.items()}
    )
    climate = ClimateUDEBBuilder.from_parameters(full_run.climate_parameters(run))
    boxes = run.boxes("TOTAL_EFFRF")
    units = {"CO2": "ppm", "CH4": "ppb", "N2O": "ppb"}
    model = full_run.run_from_components(
        run.time_axis,
        [ghg.build(), climate.build()],
        prescribed={
            **{
                f"Atmospheric Concentrations|{gas}": (values, units[gas])
                for gas, values in conc.items()
            },
            EFFICACY_ADJUSTED_ERF: (boxes, "W/m^2"),
            ERF: (boxes @ full_run.AREA, "W/m^2"),
        },
        initial_values=climate.initial_values(float(boxes[0] @ full_run.AREA)),
    )
    temperature = model.timeseries().get_four_box_timeseries_by_name(
        SURFACE_AIR_TEMPERATURE_CHANGE
    )
    full_run.assert_close(
        temperature.values(), run.boxes(SURFACE_AIR_TEMPERATURE_CHANGE)
    )


@pytest.mark.parametrize("agent", list(full_run.PRESCRIBED))
def test_prescribed_forcing(agent):
    """Aerosol, land-use and solar forcing from input files and emissions."""
    run = full_run.load()
    expected = run.boxes(f"{ERF}|{agent}")
    full_run.assert_close(
        full_run.reported().erf(agent, full_run.prescribed_forcing()[agent]), expected
    )


@pytest.mark.parametrize(
    "name", [ERF_GREENHOUSE_GASES, ERF_AEROSOLS, ERF_ANTHROPOGENIC]
)
def test_forcing_subtotals(name):
    """ForcingAggregation's subtotals of the coupled run against MAGICC7's."""
    run = full_run.load()
    actual = full_run.output(full_run.reported().model, name)
    # Summed in a different order from MAGICC7's
    full_run.assert_close(actual[1:], run.series(name)[1:], rtol=1e-13)


PERMAFROST_FLUX = "Net Land to Atmosphere Flux|{}|Earth System Feedbacks|Permafrost"


def test_permafrost():
    """Permafrost thaw and emissions driven by MAGICC7's own temperature."""
    run = full_run.load_permafrost()
    component = PermafrostBuilder.from_parameters(
        full.permafrost_parameters(run.parameters)
    ).build()
    model = full_run.run_from_components(
        run.time_axis,
        [component],
        prescribed={
            SURFACE_AIR_TEMPERATURE_CHANGE: (
                run.series(SURFACE_AIR_TEMPERATURE_CHANGE),
                "K",
            )
        },
        lags=_lag_temperature,
    )
    full_run.assert_close(
        full_run.output(model, "Permafrost Thawed Area")[1:],
        run.series("PFTHAWED_AREA")[1:],
    )
    for gas in ("CO2", "CH4"):
        full_run.assert_close(
            full_run.output(model, f"Emissions|{gas}|Permafrost")[:-1],
            run.series(PERMAFROST_FLUX.format(gas))[:-1],
            err_msg=gas,
        )


def _all_outputs(model):
    ts = model.timeseries()
    return {name: ts[name].values().copy() for name in ts}


WRITES = (VariableRole.Output, VariableRole.State)


def _prescribing(spec, prescribed, time_axis, modelled, variable):
    """``spec`` with ``variable``'s producer replaced by its outputs in ``modelled``.

    Every output of the producer that another component reads is prescribed.
    The lags stay as they are.
    Returns the new spec and prescribed data,
    and the producer's other outputs, which the new spec leaves unset.
    """
    outputs = _all_outputs(modelled)
    built = {key: c.build() for key, c in spec.components.items()}

    def writes(c):
        return {d.name: d for d in c.definitions() if d.role in WRITES}

    (producer,) = [key for key, c in built.items() if variable in writes(c)]
    written = writes(built.pop(producer))
    read = {
        d.name
        for c in built.values()
        for d in c.definitions()
        if d.role == VariableRole.Input
    }
    series = from_inputs(
        {
            name: (outputs[name][: len(time_axis)], d.unit)
            for name, d in written.items()
            if name in read
        },
        time_axis,
    )
    replaced = {name: series[name] for name in series}
    assert variable in replaced
    replacement = dataclasses.replace(
        spec,
        components={k: c for k, c in spec.components.items() if k != producer},
        initial_values={
            k: v for k, v in spec.initial_values.items() if k not in written
        },
    )
    return replacement, {**prescribed, **replaced}, written.keys() - replaced


@pytest.mark.parametrize(
    ("load", "variable"),
    [
        (full_run.load_permafrost, "Emissions|CO2|Permafrost"),
        (full_run.load, "Atmospheric Concentrations|CO2"),
        (full_run.load, SURFACE_AIR_TEMPERATURE_CHANGE),
    ],
)
def test_prescribed_output_matches_modelled(load, variable):
    """Prescribing a variable with its modelled values reproduces the run exactly."""
    run = load()
    spec, prescribed = full_run.setup_coupled(run)
    modelled = stages.run(spec, prescribed, run.time_axis)
    replacement, replaced, unset = _prescribing(
        spec, prescribed, run.time_axis, modelled, variable
    )
    prescribed = _all_outputs(stages.run(replacement, replaced, run.time_axis))
    expected = _all_outputs(modelled)
    assert variable in prescribed
    for name in unset:
        assert np.isnan(prescribed.pop(name)).all(), name
    for name, values in prescribed.items():
        npt.assert_array_equal(values, expected[name], err_msg=name)
        assert values.tobytes() == expected[name].tobytes(), name


def _assert_temperature(model, run):
    temperature = model.timeseries().get_four_box_timeseries_by_name(
        SURFACE_AIR_TEMPERATURE_CHANGE
    )
    full_run.assert_close(
        temperature.values(), run.boxes(SURFACE_AIR_TEMPERATURE_CHANGE)
    )


def _assert_concentrations(model, run, gases):
    for gas in gases:
        full_run.assert_close(
            full_run.output(model, f"Atmospheric Concentrations|{gas}"),
            run.series(f"Atmospheric Concentrations|{gas}"),
            err_msg=gas,
        )


def _assert_total_erf(model, run):
    total = full_run.Reported(run, model).total()
    full_run.assert_close(total[1:], run.series(full_run.ERF)[1:])


@pytest.mark.parametrize(
    "load",
    [
        pytest.param(full_run.load, id="default"),
        pytest.param(full_run.load_permafrost, id="permafrost"),
        *(
            pytest.param(partial(full_run.load_variant, name), id=name)
            for name in full_run.VARIANTS
        ),
    ],
)
def test_coupled_run(load):
    """The full RSCM chain from emissions against MAGICC7's coupled run."""
    run = load()
    model = full_run.run_coupled(run)
    _assert_temperature(model, run)
    _assert_concentrations(model, run, ("CO2", "CH4", "N2O"))
    _assert_total_erf(model, run)


@pytest.mark.parametrize("mode", full_run.RUN_MODES)
def test_run_mode(mode):
    """Each ``rf_total_runmodus`` but ALL in the coupled chain against MAGICC7."""
    run = full_run.load_run_mode(mode)
    model = full_run.run_coupled(run)
    _assert_temperature(model, run)
    _assert_concentrations(model, run, ("CO2", "CH4", "N2O"))
    _assert_total_erf(model, run)


# RSCM nitrogen averages and their CARBONCYCLE.OUT columns.
NITROGEN_OUTPUTS = {
    "Nitrogen Limitation Factor": ("NCYCLE_LIMIT_FACTOR", 1e-7),
    "Net Primary Production": ("CURRENT_NPP", 1e-7),
}


def test_nitrogen_coupled_run():
    """Nitrogen limitation, with deposition from emissions, in the coupled chain.

    MAGICC7 writes the nitrogen columns only to CARBONCYCLE.OUT, at ASCII precision.
    """
    run = full_run.load_nitrogen()
    model = full_run.run_coupled(run)
    for name, (theirs, rtol) in NITROGEN_OUTPUTS.items():
        npt.assert_allclose(
            full_run.output(model, name)[:-1],
            run.series(theirs)[:-1],
            rtol=rtol,
            err_msg=name,
        )
    # MAGICC7 labels the pool at the end of a year by the year's start
    npt.assert_allclose(
        full_run.output(model, "Nitrogen Pool")[1:],
        run.series("NCYCLE_NPOOL")[:-1],
        rtol=1e-7,
    )
    _assert_temperature(model, run)
    _assert_concentrations(model, run, ("CO2", "CH4", "N2O"))


def test_default_run():
    """The packaged defaults reproduce MAGICC7's default run.

    It prescribes concentrations up to 2015 and has permafrost.
    """
    run = full_run.load_default()
    model = full_run.default_model()
    _assert_temperature(model, run)
    _assert_concentrations(
        model, run, ("CO2", "CH4", "N2O", *full.halocarbon_species())
    )
    _assert_total_erf(model, run)
    _assert_diagnostics(model, run)


def _assert_diagnostics(model, run):
    """The N2O lifetime, CH4 inverse emissions, ocean surface pCO2 and MAGICC7 heat.

    MAGICC7 writes them only when asked.
    """
    full_run.assert_close(
        full_run.output(model, "Inverse Emissions|CH4")[:-1],
        run.series("CH4_INVERSE_EMMS")[:-1],
    )
    full_run.assert_close(
        full_run.output(model, "Lifetime|N2O")[:-1], run.series("N2O_TAUTOT")[:-1]
    )
    # MAGICC7 reports the second year's pCO2 in the first
    full_run.assert_close(
        full_run.output(model, "Ocean Surface Partial Pressure|CO2")[1:],
        run.series("PCO2S_CONC")[1:],
    )
    # MAGICC7 writes heat content in 1e22 J
    full_run.assert_close(
        full_run.output(model, MAGICC7_OCEAN_HEAT_CONTENT)[:-1],
        run.series(MAGICC7_OCEAN_HEAT_CONTENT)[:-1] * 1e22,
    )
    # MAGICC7 copies its third-last year's ocean heat uptake into the last two
    full_run.assert_close(
        full_run.output(model, MAGICC7_HEAT_UPTAKE)[:-2],
        run.series(MAGICC7_HEAT_UPTAKE)[:-2],
    )


def test_default_run_to_2300():
    """The default run beyond 500 years, so the ocean convolves its whole flux history.

    SSP245 fossil CO2 emissions reach zero, so the F-gas pattern keeps its split.
    """
    run = full_run.load_long()
    model = full_run.long_model()
    _assert_temperature(model, run)
    _assert_concentrations(model, run, ("CO2", "CH4", "N2O"))
    _assert_total_erf(model, run)


def test_concentration_driven_run():
    """The concentration-driven model against MAGICC7 with switches after the run."""
    run = full_run.load_concentrations()
    model = full_run.concentration_model()
    _assert_temperature(model, run)
    _assert_concentrations(
        model, run, ("CO2", "CH4", "N2O", *full.halocarbon_species())
    )
    _assert_total_erf(model, run)
    land = "Net Atmosphere to Land Flux|CO2"
    # RSCM differences pools of about 500 GtC, which rounds to 1e-13
    full_run.assert_close(
        full_run.output(model, land)[:-1], run.series(land)[:-1], atol=1e-12
    )
    # MAGICC7 labels the ocean flux by the end of its year
    ocean = "Net Atmosphere to Ocean Flux|CO2"
    full_run.assert_close(full_run.output(model, ocean)[:-1], run.series(ocean)[1:])
    _assert_diagnostics(model, run)


@pytest.mark.parametrize("member", full_run.AR6_MEMBERS)
def test_ar6_member(member):
    """Members of the AR6 ensemble, run like MAGICC7's default run."""
    run = full_run.load_ar6(member)
    model = full_run.ar6_model(member)
    _assert_temperature(model, run)
    _assert_concentrations(model, run, ("CO2", "CH4", "N2O"))
    _assert_total_erf(model, run)


def test_translation_fixes_bugs():
    """Fixing the MAGICC7 bugs switches each off and moves the member it affects."""
    run = full_run.load_ar6(444)
    parameters = {**run.parameters, "out_sealevel": 1}
    structure = full_run.magicc7_structure(run, parameters=parameters, bugs=())
    spec = magicc7.spec(structure)
    components = {k: c.parameters for k, c in spec.components.items()}
    assert not components["ClimateUDEB"]["include_unset_lamcalc_error"]
    assert not components["ForcingAggregation"]["climate"][
        "include_unset_lamcalc_error"
    ]
    assert components["SeaLevelRise"]["antarctic_discharge"] == {
        "include_response_overflow": False,
        "include_early_release": False,
    }
    fixed = rscm.run_one(
        magicc7, structure, full_run.magicc7_emissions(run), run.time_axis
    )

    def temperature(model):
        series = model.timeseries().get_four_box_timeseries_by_name(
            SURFACE_AIR_TEMPERATURE_CHANGE
        )
        return series.values()[:-1]

    assert not np.allclose(
        temperature(fixed), temperature(full_run.ar6_model(444)), rtol=1e-9, atol=0
    )


def test_translation_reads_no_files_given_input_files(monkeypatch):
    """Loaded inputs reproduce the default run without reading a file."""
    run = full_run.load_default()
    inputs = full.load_inputs()
    expected = full_run.default_model()

    def no_reads(path):
        pytest.fail(f"read {path}")

    monkeypatch.setattr(full.pr, "read_input", no_reads)
    structure = full_run.magicc7_structure(run, parameters={}, input_files=inputs)
    result = rscm.run_one(
        magicc7, structure, full_run.magicc7_emissions(run), run.time_axis
    )
    for name in ("Atmospheric Concentrations|CO2", ERF):
        npt.assert_array_equal(
            full_run.output(result, name),
            full_run.output(expected, name),
            err_msg=name,
        )


def test_translation_zero_nitrate_factor():
    """A zero nitrate factor keeps the cloud forcing and regional patterns finite."""
    run = full_run.load_default()
    parameters = {
        **run.parameters,
        "rf_no3t_dir_apply": 2,
        "rf_no3t_dir_factor": 0.0,
    }
    structure = full_run.magicc7_structure(run, parameters=parameters)
    model = rscm.run_one(
        magicc7, structure, full_run.magicc7_emissions(run), run.time_axis
    )

    temperature = model.timeseries().get_four_box_timeseries_by_name(
        SURFACE_AIR_TEMPERATURE_CHANGE
    )
    assert np.isfinite(temperature.values()[:-1]).all()


def _magicc7(parameters, run=None):
    """The MAGICC7 adapter's spec of a run with ``parameters``, and its inputs."""
    run = full_run.load_default() if run is None else run
    structure = full_run.magicc7_structure(
        run, parameters={**run.parameters, **parameters}
    )
    spec = magicc7.spec(structure)
    emissions = full_run.magicc7_emissions(run)
    return spec, full.translate_inputs(spec.translation, emissions)


def _edited(spec, label, edit):
    """``spec`` with ``edit`` applied to a copy of the parameters of ``label``."""
    component = spec.components[label]
    parameters = copy.deepcopy(dict(component.parameters))
    edit(parameters)
    replaced = dataclasses.replace(component, parameters=parameters)
    return dataclasses.replace(spec, components={**spec.components, label: replaced})


def _temperature(spec):
    """The regional temperature of the spec's model on the default run's emissions."""
    run = full_run.load_default()
    prescribed = magicc7.inputs(spec, full_run.magicc7_emissions(run))
    model = stages.run(spec, prescribed, run.time_axis)
    boxes = model.timeseries().get_four_box_timeseries_by_name(
        SURFACE_AIR_TEMPERATURE_CHANGE
    )
    return boxes.values()


def _box_forcing(spec, inputs):
    agents = spec.components["ForcingAggregation"].parameters["agents"]
    time = full_run.load_default().years
    erf = {k: v for k, (v, _) in inputs.items() if k.startswith(ERF)}
    return ForcingAggregationBuilder.from_parameters(
        {"agents": agents}
    ).variable_box_forcing(erf, list(time))


@pytest.mark.parametrize(
    ("parameters", "agent", "fields"),
    [
        (
            {"rf_soxi_dir_wm2": -0.5},
            "Aerosols|Direct Effect|SOx|Fossil",
            {"harmonisation": {"target": -0.5}},
        ),
        (
            {"rf_landuse_albedo_apply": 2, "rf_landuse_albedo_factor": 0.7},
            "Land-use Change",
            {"harmonisation": None, "scale": 0.7},
        ),
        (
            {"rf_bcsnow_albedo_yr": 2000},
            "Black Carbon on Snow",
            {"harmonisation": {"reference_year": 2000.0}},
        ),
        (
            {"rf_regions_dust": [1.0, 2.0, 3.0, 4.0]},
            "Aerosols|Direct Effect|Mineral Dust",
            {"spreading_pattern": [1.0, 2.0, 3.0, 4.0]},
        ),
        (
            {"rf_mineraldust_constantafteryr": 1990},
            "Aerosols|Direct Effect|Mineral Dust",
            {"constant_after_year": 1990.0},
        ),
    ],
)
def test_direct_aerosol_scaling_follows_spec(parameters, agent, fields):
    """Changing a scaling on the spec matches rebuilding with the MAGICC7 parameter.

    The prescribed ERF inputs are unscaled, so they do not change.
    """
    spec, inputs = _magicc7({})
    expected_spec, expected_inputs = _magicc7(parameters)
    for name, (values, _) in expected_inputs.items():
        if name.startswith(ERF):
            npt.assert_array_equal(values, inputs[name][0], err_msg=name)

    def scale(aggregation):
        for a in aggregation["agents"]:
            if a["variable"] == f"{ERF}|{agent}":
                for key, value in fields.items():
                    if isinstance(value, dict):
                        a[key] = {**a[key], **value}
                    elif value is None:
                        a.pop(key)
                    else:
                        a[key] = value

    actual = _box_forcing(_edited(spec, "ForcingAggregation", scale), inputs)
    expected = _box_forcing(expected_spec, expected_inputs)
    for name, values in expected.items():
        npt.assert_array_equal(actual[name], values, err_msg=name)


@pytest.mark.parametrize(
    ("parameters", "agent", "fields"),
    [
        (
            {"rf_bci_dir_wm2": 0.4},
            "Aerosols|Direct Effect|BC|Fossil",
            {"harmonisation": {"target": 0.4}},
        ),
        (
            {"rf_landuse_albedo_yr": 2000},
            "Land-use Change",
            {"harmonisation": {"reference_year": 2000.0}},
        ),
    ],
)
def test_model_follows_direct_aerosol_scaling_on_spec(parameters, agent, fields):
    """A model with a scaling changed on its spec runs as if rebuilt from MAGICC7.

    The scaled forcing and the regional patterns taken from it both follow the spec.
    """
    spec, _ = _magicc7({})
    expected_spec, _ = _magicc7(parameters)

    def scale(aggregation):
        for a in aggregation["agents"]:
            if a["variable"] == f"{ERF}|{agent}":
                for key, value in fields.items():
                    a[key] = {**a[key], **value}

    expected = _temperature(expected_spec)
    npt.assert_array_equal(
        _temperature(_edited(spec, "ForcingAggregation", scale)), expected
    )
    assert not np.array_equal(expected, _temperature(spec))


NITRATE_CLOUD_FIELDS = {
    "sox_natural_emissions": ("natural_sox_emissions",),
    "rf_noxn_emis": ("nitrate", "natural_nox_emissions"),
    "rf_nh3n_emis": ("nitrate", "natural_nh3_emissions"),
    "rf_no3_lambdaso2": ("nitrate", "lambda_so2"),
    "rf_no3_preindburden": ("nitrate", "burden_pi"),
    "rf_no3_preindot": ("nitrate", "optical_thickness_pi"),
    "rf_no3_burden2ot_exp": ("nitrate", "burden_to_optical_thickness_exponent"),
    "rf_regions_no3": ("nitrate", "regional_pattern"),
    "rf_no3t_dir_factor": ("nitrate", "scale"),
    "cloud_weight_no3": ("cloud_albedo", "weights", "nitrate"),
    "cloud_weight_bc": ("cloud_albedo", "weights", "bc"),
    "cloud_weight_oc": ("cloud_albedo", "weights", "oc"),
    "cloud_weight_sox": ("cloud_albedo", "weights", "sox"),
    "cloud_weight_ss": ("cloud_albedo", "weights", "sea_salt"),
    "cloud_bci2bcb_soluble_ratio": ("cloud_albedo", "bci_soluble_ratio"),
    "rf_regions_cloud_albedo": ("cloud_albedo", "regional_pattern"),
    "rf_cloud_albedo_aer_factor": ("cloud_albedo", "scale"),
}
"""Spec field of each MAGICC7 nitrate and cloud parameter the AR6 ensemble varies."""


def _nitrate_cloud(spec, inputs, time):
    """NitrateCloudForcing outputs and its nitrate pattern."""
    parameters = dict(spec.components["NitrateCloudForcing"].parameters)
    builder = NitrateCloudForcingBuilder.from_parameters(parameters)
    names = [
        d.name for d in builder.build().definitions() if d.role == VariableRole.Input
    ]
    drivers = {n: inputs[n][0] for n in names}
    forcing = builder.forcing(drivers, list(time))
    year = parameters["nitrate"]["efficacy_pattern_year"]
    return forcing, builder.nitrate_pattern(drivers, list(time), year)


@pytest.mark.parametrize("member", full_run.AR6_MEMBERS[:5])
def test_nitrate_cloud_follows_ar6_member_on_spec(member):
    """Setting an AR6 member's nitrate and cloud parameters on a built spec
    matches building that member from MAGICC7.
    """
    run = full_run.load_ar6(member)
    p = run.parameters
    defaults = full.default_parameters()
    reset = {
        k: defaults[k]
        for k in (
            *NITRATE_CLOUD_FIELDS,
            "rf_no3t_dir_apply",
            "rf_cloud_albedo_aer_apply",
        )
    }

    spec, inputs = _magicc7(reset, run)
    expected_spec, expected_inputs = _magicc7({}, run)
    assert p["rf_no3t_dir_apply"] == p["rf_cloud_albedo_aer_apply"] == 2

    def set_member(nitrate_cloud):
        nitrate_cloud["nitrate"]["harmonisation"] = None
        nitrate_cloud["cloud_albedo"]["harmonisation"] = None
        for key, path in NITRATE_CLOUD_FIELDS.items():
            target = nitrate_cloud
            for field in path[:-1]:
                target = target[field]
            value = p[key]
            target[path[-1]] = list(value) if isinstance(value, list) else value

    member_spec = _edited(spec, "NitrateCloudForcing", set_member)
    actual, pattern = _nitrate_cloud(member_spec, inputs, run.years)
    expected, expected_pattern = _nitrate_cloud(
        expected_spec, expected_inputs, run.years
    )
    assert pattern == expected_pattern
    for name, values in expected.items():
        npt.assert_array_equal(actual[name], values, err_msg=name)


@pytest.mark.parametrize(
    ("parameters", "path", "value"),
    [
        ({"rf_no3t_dir_wm2": -0.08}, ("nitrate", "harmonisation", "target"), -0.08),
        (
            {"rf_regions_no3": [-1.0, -2.0, -0.5, -0.6]},
            ("nitrate", "regional_pattern"),
            [-1.0, -2.0, -0.5, -0.6],
        ),
        ({"cloud_weight_bc": 0.2}, ("cloud_albedo", "weights", "bc"), 0.2),
    ],
)
def test_model_follows_nitrate_cloud_on_spec(parameters, path, value):
    """A model with a nitrate or cloud parameter changed on its spec
    runs as if rebuilt from MAGICC7, including nitrate's efficacy pattern.
    """
    spec, _ = _magicc7({})
    expected_spec, _ = _magicc7(parameters)

    def set_value(nitrate_cloud):
        target = nitrate_cloud
        for field in path[:-1]:
            target = target[field]
        target[path[-1]] = value

    expected = _temperature(expected_spec)
    npt.assert_array_equal(
        _temperature(_edited(spec, "NitrateCloudForcing", set_value)), expected
    )
    assert not np.array_equal(expected, _temperature(spec))
