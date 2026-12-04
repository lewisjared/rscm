"""Translate MAGICC7's configuration and input files into an RSCM MAGICC model.

`translate_configuration` turns MAGICC7 parameters and input files
into the configuration that [rscm.magicc.emissions_driven][]
and [rscm.magicc.concentration_driven][] build,
and `translate_inputs` turns each scenario's emissions into the inputs.
[rscm.magicc.magicc7][] runs both as an adapter.
It covers chemistry, the carbon cycle, permafrost, GHG and ozone forcing,
the forcing MAGICC7 prescribes from its input files, forcing aggregation
with efficacies and regional patterns, and ClimateUDEB with monthly volcanic forcing.

Parameters use MAGICC7's configuration names in lower case,
such as ``core_climatesensitivity``.
`default_parameters` gives MAGICC7 v7.5.3's defaults
for every name the translation reads,
and the packaged input files are those of its default SSP245 run.
"""

from __future__ import annotations

import copy
import json
import numbers
from collections import ChainMap
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from rscm._lib.magicc import (
    CH4ChemistryBuilder,
    ForcingAggregationBuilder,
    HalocarbonChemistryBuilder,
)
from rscm.core import GridType, TimeAxis
from rscm.magicc import checks, model
from rscm.magicc import prescribed as pr
from rscm.names import (
    ATMOSPHERIC_CONCENTRATIONS,
    CARBON_POOL_DETRITUS,
    CARBON_POOL_PLANT,
    CARBON_POOL_SOIL,
    CUMULATIVE_CARBON_UPTAKE_OCEAN,
    EMISSIONS,
    EMISSIONS_UNITS,
    ERF,
    ERF_F_GASES,
    MAGICC7_EMISSIONS_UNITS,
    NITROGEN_FLUX_DEPOSITION,
    NITROGEN_FLUX_FIXATION,
    NORMALISED_ERF_AEROSOLS_DIRECT_EFFECT_NO3,
    OCEAN_SURFACE_PARTIAL_PRESSURE_CO2,
    OPTICAL_THICKNESS,
    SECTORS,
    Convention,
    child,
    emissions_conversion_factor,
    emissions_unit,
)
from rscm.names import prescribed as prescribed_input
from rscm.validation import IssueKind, Validator

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from numpy.typing import ArrayLike, NDArray

    from rscm.magicc.model import ModelConfig

    Inputs = dict[str, tuple[NDArray[np.float64], str]]

__all__ = [
    "BUG_COMPATIBILITY",
    "EFFICACY_METHODS",
    "FITTED_CONCENTRATIONS",
    "INPUT_FILES",
    "MAGICC7_BUGS",
    "PREINDUSTRIAL_YEAR",
    "PRESCRIBED_AGENTS",
    "REWRITTEN_PARAMETERS",
    "SECTORAL_EMISSIONS",
    "THERMAL_EXPANSION_FILES",
    "Translation",
    "check_parameters",
    "climate_parameters",
    "concentration_switch_years",
    "default_initial_concentrations",
    "default_parameters",
    "efficacy_climate",
    "file_initial_concentrations",
    "forcing_agents",
    "halocarbon_species",
    "input_layout",
    "load_inputs",
    "magicc7_units",
    "natural_emissions",
    "nitrate_cloud_inputs",
    "nitrate_cloud_parameters",
    "nitrogen_inputs",
    "nitrogen_parameters",
    "ozone_parameters",
    "permafrost_parameters",
    "prescribed_concentrations",
    "prescribed_forcing",
    "reproduced_bugs",
    "resolve_scales",
    "suspect_members",
    "translate_configuration",
    "translate_inputs",
    "v8_fgas_split",
]

DATA = Path(__file__).parent / "data" / "magicc7"
SECTORAL_EMISSIONS = {
    species: EMISSIONS_UNITS[species]
    for species in ("CO2", "CH4", "N2O", "SOx", "BC", "OC", "NOx", "NH3", "CO", "NMVOC")
}
"""
Emissions given by sector (``"CO2|Fossil"`` and ``"CO2|Biosphere"``) and their units,
on the gcages mass basis.
"""

INPUT_FILES = (
    *(f"file_{name}_rf" for name in ("soxi", "soxb", "bci", "bcb", "oci", "ocb")),
    "file_bcsnow_rf",
    *(
        f"file_{name}_ot"
        for name in ("soxi", "soxnb", "oci", "ocb", "ocn", "bci", "bcb", "ss")
    ),
    "file_landuse_rf",
    "file_solar_rf",
    "file_volcanic_rf",
)
"""Configuration keys of the MAGICC7 input files the chain reads."""

CONCENTRATION_UNITS = {
    "co2": "ppm",
    "ch4": "ppb",
    "n2o": "ppb",
    "fgas": "ppt",
    "mhalo": "ppt",
}
"""
Gas groups that MAGICC7 switches from prescribed concentrations to emissions,
and their concentration units.
"""

REWRITTEN_PARAMETERS = (
    "cloud_weight_bc",
    "cloud_weight_no3",
    "cloud_weight_oc",
    "cloud_weight_sox",
    "cloud_weight_ss",
    "core_delq2xco2",
    "rf_bcsnow_albedo_wm2",
    "rf_cloud_albedo_aer_wm2",
    "rf_mineraldust_dir_wm2",
    "rf_regions_no3",
)
"""
Configuration keys MAGICC7 overwrites during a run,
so its parameter dump does not hold their input values.
"""

NITROGEN_INPUT_FILES = ("file_nfix_in", "file_ndep_in")
"""Configuration keys of the nitrogen input files, read when they exist."""

DIRECT = "Aerosols|Direct Effect"
DIRECT_SPECIES = {"sox": "SOx", "bc": "BC", "oc": "OC"}
"""MAGICC7 keys of the direct aerosol species with industrial and biomass forcing."""

PRESCRIBED_AGENTS = {
    f"{DIRECT}|SOx|Fossil": "sox",
    f"{DIRECT}|BC|Fossil": "bc",
    f"{DIRECT}|OC|Fossil": "oc",
    f"{DIRECT}|NO3|Fossil": "no3",
    f"{DIRECT}|Mineral Dust": "aer_dir",
    "Aerosols|Indirect Effect": "cloud_albedo",
    "Black Carbon on Snow": "bcsnow",
    "Land-use Change": "landuse",
    "Solar": "solar",
}
"""
Aerosol, land-use and solar agents, and the MAGICC7 efficacy key of each.
`NitrateCloudForcing` calculates the nitrate and cloud albedo forcing,
and the others are prescribed.
MAGICC7's total uses the direct aerosol efficacy for biomass aerosols and dust.
"""

OPTICAL_THICKNESS_FILES = {
    "BCI": "BC|Fossil",
    "BCB": "BC|Biosphere",
    "OCI": "OC|Fossil",
    "OCB": "OC|Biosphere",
    "OCN": "OC|Natural",
    "SOXI": "SOx|Fossil",
    "SOXNB": "SOx|Biosphere",
    "SS": "Sea Salt",
}
"""MAGICC7 optical thickness files of the cloud-active species, and their species."""

CLOUD_SPECIES = {
    "bc": ("BCI", "BCB"),
    "oc": ("OCI", "OCB", "OCN"),
    "sox": ("SOXI", "SOXNB"),
    "sea_salt": ("SS",),
}
"""Cloud-active species of `NitrateCloudForcing` and their optical thickness files."""

CLOUD_WEIGHT_KEYS = {"sea_salt": "ss"}

CLOUD_NITRATE_SWITCH_YEAR = 2014.0
"""Year from which MAGICC7 v7.5.3 extends cloud nitrate with NOx emissions."""

NITRATE_CLOUD_EMISSIONS = ("NOx", "NH3", "SOx", "BC", "OC")
"""Species whose emissions by sector `NitrateCloudForcing` reads."""

DUST = f"{DIRECT}|Mineral Dust"
NITRATE = f"{DIRECT}|NO3|Fossil"
_PRESCRIBED_FORCING = (
    *(f"{DIRECT}|{s}|{sector}" for s in ("SOx", "BC", "OC") for sector in SECTORS),
    "Land-use Change",
    DUST,
    "Black Carbon on Snow",
    "Solar",
)
"""Agents `prescribed_forcing` gives, in order."""

AGENT_SCALES = {
    "Solar": "rf_solar_scale",
    f"{DIRECT}|SOx|Fossil": "rf_soxi_dir",
    f"{DIRECT}|BC|Fossil": "rf_bci_dir",
    f"{DIRECT}|OC|Fossil": "rf_oci_dir",
    DUST: "rf_mineraldust_dir",
    "Black Carbon on Snow": "rf_bcsnow_albedo",
    "Land-use Change": "rf_landuse_albedo",
}
"""Prescribed agents that ForcingAggregation scales, and the MAGICC7 scale of each.

A key that is not itself a parameter is scaled as its ``<key>_apply`` sets,
see `SCALING_APPLY`.
"""

HELD_AGENTS = {
    "Land-use Change": "rf_landuse_constantafteryr",
    DUST: "rf_mineraldust_constantafteryr",
}
"""Prescribed agents MAGICC7 holds constant after a year, and the key of that year."""

NORMYEAR_PATTERNS: dict[str, list[Any]] = {
    "bcsnow": ["Black Carbon on Snow"],
    "landuse": ["Land-use Change"],
    **{
        key: [f"{DIRECT}|{species}|Fossil", f"{DIRECT}|{species}|Biosphere"]
        for key, species in DIRECT_SPECIES.items()
    },
    "aer_dir": [
        [
            [f"{DIRECT}|OC|Fossil", f"{DIRECT}|BC|Fossil"],
            f"{DIRECT}|SOx|Fossil",
        ],
        [
            [f"{DIRECT}|SOx|Biosphere", f"{DIRECT}|OC|Biosphere"],
            f"{DIRECT}|BC|Biosphere",
        ],
        f"{DIRECT}|Mineral Dust",
    ],
}
"""
Patterns MAGICC7 takes from scaled forcing in ``rf_regions_normyear``,
as the agents summed in order, nested lists first.
"""

GREENHOUSE_GASES = ("CO2", "CH4", "N2O", "F-Gases", "Montreal Protocol Halogen Gases")
"""
Agents in MAGICC7's greenhouse gas ERF.
Agents under ``Aerosols|`` form its aerosol ERF.
"""

NATURAL_AGENTS = ("Solar",)
"""Agents left out of MAGICC7's anthropogenic ERF, along with volcanic forcing."""

HALOCARBON_GROUPS = ("F-Gases", "Montreal Protocol Halogen Gases")
"""Halocarbon agents whose efficacy MAGICC7 applies to each species."""

BIOMASS_AGENTS = tuple(
    f"{DIRECT}|{species}|Biosphere" for species in ("SOx", "NO3", "OC", "BC")
)
"""Prescribed agents MAGICC7 adds into one biomass burning aerosol agent."""
BIOMASS = f"{DIRECT}|Biomass Burning"

SUMMATION: list[Any] = [
    "CO2",
    "CH4",
    "N2O",
    "F-Gases",
    "Montreal Protocol Halogen Gases",
    [
        *(f"{DIRECT}|{species}|Fossil" for species in ("BC", "OC", "SOx", "NO3")),
        BIOMASS,
        f"{DIRECT}|Mineral Dust",
    ],
    "Aerosols|Indirect Effect",
    [
        "Ozone|Stratospheric",
        "Ozone|Tropospheric",
        "Ozone|N2O Feedback",
        "Ozone|Temperature Feedback",
    ],
    "CH4 Oxidation Stratospheric H2O",
    "Land-use Change",
    "Black Carbon on Snow",
    "Solar",
]
"""Order in which MAGICC7 adds the agents into its total, nesting its subtotals."""


def _agents_in(terms: list[Any]) -> tuple[str, ...]:
    return tuple(
        name
        for term in terms
        for name in (_agents_in(term) if isinstance(term, list) else (term,))
    )


_AGENTS = _agents_in(SUMMATION)

TOTAL_RUN_MODES: dict[str, tuple[str, ...] | None] = {
    "ALL": None,
    "ANTHROPOGENIC": tuple(a for a in _AGENTS if a not in NATURAL_AGENTS),
    "NATURAL": NATURAL_AGENTS,
    "CO2": ("CO2",),
    "CO2CH4N2O": ("CO2", "CH4", "N2O"),
    "GHG": GREENHOUSE_GASES,
    "AEROSOL": tuple(a for a in _AGENTS if a.startswith("Aerosols|")),
    "STRATO3": ("Ozone|Stratospheric",),
    "TROPO3": ("Ozone|Tropospheric",),
    "QEXTRA": (),
}
"""
Agents in the total of each ``rf_total_runmodus``, or None for every agent.

``QEXTRA`` totals only extra forcing, which is zero without ``rf_extra_read``.
``NONCO2EMISSIONS`` is missing, as it also zeroes CO2 emissions in the carbon cycle.
"""

VOLCANIC_RUN_MODES = ("ALL", "NATURAL")
"""``rf_total_runmodus`` values whose climate model adds monthly volcanic forcing."""

EFFICACY_ERF_2XCO2 = 3.71
"""
2xCO2 effective radiative forcing behind MAGICC7's internal efficacies
until the run calculates one.
"""

CALCULATED_AGENTS = {
    "CO2": "co2",
    "CH4": "ch4",
    "N2O": "n2o",
    "F-Gases": "fgas",
    "Montreal Protocol Halogen Gases": "mhalo",
    "Ozone|Stratospheric": "stratoz",
    "CH4 Oxidation Stratospheric H2O": "ch4oxstrath2o",
    "Ozone|N2O Feedback": "ozdueton2o",
    "Ozone|Temperature Feedback": "ozduetotemperature",
}
"""Agents calculated during the run, and the MAGICC7 efficacy key of each."""

MAGICC7_BUGS = {
    "unset_lamcalc_error": "LAMCALC reads its first error, DIFF(1), before setting it.",
    "nh3_deposition_counted_twice": (
        "Deposition from emissions counts industrial NH3 twice"
        " and leaves out biomass NH3."
    ),
    "antarctic_response_overflow": (
        "Antarctic discharge raises the response age to powers in 32-bit integers."
    ),
    "antarctic_early_release": (
        "A delayed Antarctic region releases a year of melt before it starts."
    ),
}
"""Known MAGICC7 bugs that the translation can reproduce, by name."""

BUG_COMPATIBILITY = {"7.5.3": frozenset(MAGICC7_BUGS)}
"""The `MAGICC7_BUGS` of each MAGICC7 release."""


def reproduced_bugs(bugs: str | Collection[str]) -> frozenset[str]:
    """Return the names in `MAGICC7_BUGS` that ``bugs`` reproduces.

    ``bugs`` is a release in `BUG_COMPATIBILITY` or names from `MAGICC7_BUGS`.
    """
    if isinstance(bugs, str):
        if bugs not in BUG_COMPATIBILITY:
            msg = f"bugs must be one of {sorted(BUG_COMPATIBILITY)}, not {bugs!r}"
            raise ValueError(msg)
        return BUG_COMPATIBILITY[bugs]
    unknown = set(bugs) - MAGICC7_BUGS.keys()
    if unknown:
        msg = f"unknown MAGICC7 bugs: {sorted(unknown)}"
        raise ValueError(msg)
    return frozenset(bugs)


def _included(bugs: str | Collection[str]) -> dict[str, bool]:
    """Whether ``bugs`` reproduces each of `MAGICC7_BUGS`."""
    reproduced = reproduced_bugs(bugs)
    return {name: name in reproduced for name in MAGICC7_BUGS}


EFFICACY_METHODS = {0: "none", 1: "unit", 2: "ar6"}
"""Efficacy methods by MAGICC7's ``rf_efficacy_apply``."""

TERRESTRIAL_PARAMETERS = {
    "fertilisation_factor": "co2_fertilization_factor",
    "fertilisation_factor2": "co2_fertilization_factor2",
    "fertilisation_method": "co2_fertilization_method",
    "fertilisation_start_year": "co2_fertilization_yrstart",
    "gifford_concentration_for_zero_npp": "co2_gifford_conc_for_zeronpp",
    "temperature_feedback_start_year": "co2_tempfeedback_yrstart",
    "plant_respiration_fertilisation_scale": "co2_plantboxresp_fertscale",
    "respiration_pi": "co2_respiration_initial",
    "npp_to_plant_fraction": "co2_fraction_npp_2_plant",
    "npp_to_detritus_fraction": "co2_fraction_npp_2_detritus",
    "plant_to_detritus_fraction": "co2_fraction_plant_2_detritus",
    "detritus_to_soil_fraction": "co2_fraction_detritus_2_soil",
    "deforestation_plant_fraction": "co2_fraction_deforest_plant",
    "deforestation_detritus_fraction": "co2_fraction_deforest_detritus",
    "deforestation_no_regrowth_fraction": "co2_norgrwth_frac_defo",
}
"""TerrestrialCarbon parameters and their MAGICC7 names."""

TERRESTRIAL_FEEDBACKS = {
    "npp": "npp",
    "respiration": "respiration",
    "detritus": "detritus",
    "soil": "soil",
}
"""
TerrestrialCarbon temperature sensitivities and their ``co2_feedbackfactor_*`` names.
"""

OCEAN_CARBON_PARAMETERS = {
    "method": "oceancc_model",
    "gas_exchange_scale": "oceancc_scale_gasxchange",
    "irf_scale": "oceancc_scale_impulseresponse",
    "temperature_sensitivity": "oceancc_tempfeedback",
    "temperature_feedback_start_year": "co2_tempfeedback_yrstart",
}
"""OceanCarbon parameters and their MAGICC7 names."""

CLIMATE_PARAMETERS = {
    "ecs": "core_climatesensitivity",
    "erf_2xco2": "core_delq2xco2",
    "land_ocean_warming_ratio": "core_rlo",
    "land_ocean_heat_exchange": "core_heatxchange_landocean",
    "north_south_heat_exchange": "core_heatxchange_northsouth",
    "amplify_ocean_to_land": "core_amplify_ocn2land_heatxchng",
    "vertical_diffusivity": "core_verticaldiffusivity",
    "minimum_vertical_diffusivity": "core_verticaldiffusivity_min",
    "vertical_diffusivity_gradient_sensitivity": "core_verticaldiff_top_dkdt",
    "initial_upwelling_rate": "core_initial_upwelling_rate",
    "upwelling_variable_fraction": "core_upwelling_variable_part",
    "feedback_forcing_sensitivity": "core_feedback_qsensitivity",
    "feedback_cumulative_temperature_sensitivity": "core_feedback_cumtsensitivity",
    "feedback_cumulative_temperature_period": "core_feedback_cumtperiod",
    "temperature_adjustment_alpha": "core_tempadjust_ocn2atm_alpha",
    "temperature_adjustment_gamma": "core_tempadjust_ocn2atm_gamma",
    "polar_sinking_ratio": "core_polarsinkwater_tempratio",
    "land_ground_heat_exchange": "core_heatxchange_landground",
    "mixed_layer_depth": "core_mixedlayer_depth",
    "co2_regional_pattern": "rf_regions_co2",
    "upwelling_threshold_temperature_nh": "core_upwell_thresh_temp_nh",
    "land_heat_capacity_effective_thickness": "core_landhc_effthickness",
}
"""ClimateUDEB parameters and their MAGICC7 names."""


CH4_PARAMETERS = {
    "feedback_start_year": "ch4_feed_yrstart",
    "initial_ch4_lifetime": "ch4_tautot_init",
    "soil_lifetime": "ch4_tausoil",
    "stratospheric_lifetime": "ch4_taustrat",
    "tropospheric_cl_lifetime": "ch4_tautropcl",
    "ch4_self_feedback": "ch4_s",
    "oh_sensitivity_scale": "ch4_scaleohsens",
    "oh_nox_sensitivity": "ch4_anox",
    "oh_co_sensitivity": "ch4_aco",
    "oh_nmvoc_sensitivity": "ch4_avoc",
    "temperature_sensitivity": "ch4_tautempsensitivity",
    "tg_per_ppb": "ch4_ppb2tgch4",
    "mixing_box_size": "ch4_mixboxsize",
}
"""CH4Chemistry parameters and their MAGICC7 names."""

N2O_PARAMETERS = {
    "feedback_start_year": "n2o_feed_yrstart",
    "initial_n2o_lifetime": "n2o_tauinit",
    "lifetime_feedback": "n2o_s",
    "stratospheric_delay": "n2o_stratmixdelay",
    "tg_per_ppb": "n2o_ppb2tgn",
    "meridional_flux_change_per_degree": "gen_meridflux_chngperdeg",
    "lifetime_sensitivity_to_meridional_flux": "n2o_taustrat_sens2meridflux",
    "meridional_flux_reference_year": "gen_change_meridionalflux_yr",
}
"""N2OChemistry parameters and their MAGICC7 names."""

CH4_LIFETIMES = {
    "soil_lifetime": "ch4_tausoil",
    "stratospheric_lifetime": "ch4_taustrat",
    "tropospheric_cl_lifetime": "ch4_tautropcl",
}
"""CH4 sink lifetimes other than OH, and their MAGICC7 names."""

HALOCARBON_PARAMETERS = {
    "initial_ch4_lifetime": "ch4_tautot_init",
    **{f"ch4_{ours}": theirs for ours, theirs in CH4_LIFETIMES.items()},
    "br_cl_ratio": "stratoz_br_vs_cl_scale",
    "cfc11_release_factor": "mhalo_releasefactorc11",
    "stratospheric_delay": "gen_eesc_stratmixdelay",
    "air_molar_mass": "gen_air_grammpromol",
    "atmosphere_mass": "gen_atm_totmass_1e21gramm",
    "meridional_flux_reference_year": "gen_change_meridionalflux_yr",
    "meridional_flux_change_per_degree": "gen_meridflux_chngperdeg",
}
"""HalocarbonChemistry parameters and their MAGICC7 names."""


THERMAL_EXPANSION_FILES = {
    "SLR_THEXP_PARAMS_CMIP5MEAN.CFG": (
        52.2368,
        0.9938,
        1.0333,
        0.6065,
        24.2643,
        0.7408,
    ),
}
"""
``slr_expansion_params`` in each ``file_slr_thexp_params`` MAGICC7 v7.5.3 ships.
MAGICC7 reads the file after the configuration, so it overrides the parameter.
"""


def _thermal_expansion_coefficients(parameters: Mapping[str, Any]) -> Sequence[float]:
    given = parameters["slr_expansion_params"]
    file = str(parameters["file_slr_thexp_params"]).strip()
    return THERMAL_EXPANSION_FILES[file] if file else given


def _ch4_chemistry(parameters: Mapping[str, Any]) -> CH4ChemistryBuilder:
    return CH4ChemistryBuilder.from_parameters(
        cast(
            "Any", {ours: parameters[theirs] for ours, theirs in CH4_PARAMETERS.items()}
        )
    )


@cache
def _defaults() -> dict[str, Any]:
    with open(DATA / "defaults.json") as f:
        result: dict[str, Any] = json.load(f)
    return result


def default_parameters() -> dict[str, Any]:
    """MAGICC7 v7.5.3's default configuration, for every name the chain reads."""
    return copy.deepcopy(_defaults()["parameters"])


def default_initial_concentrations() -> dict[str, float]:
    """MAGICC7's 1750 concentrations.

    CO2 is in ppm, CH4 and N2O in ppb and halocarbons in ppt.
    """
    return dict(_defaults()["initial_concentrations"])


def file_initial_concentrations(
    start_year: float,
    parameters: Mapping[str, Any] | None = None,
    inputs: Mapping[str, pr.AerosolHistory] | None = None,
) -> dict[str, float]:
    """Concentrations in ``start_year`` from the concentration files, as MAGICC7 starts.

    A file that starts later gives its first value.
    Species without a file in ``inputs`` keep `default_initial_concentrations`.
    ``inputs`` defaults to `load_inputs` of ``parameters``.
    """
    p = parameters or default_parameters()
    files = inputs if inputs is not None else load_inputs(p)
    out = default_initial_concentrations()
    for group in _concentration_files(p).values():
        for species, _ in group:
            key = _concentration_key(species)
            if key in files:
                out[species] = float(pr.on_axis(files[key], [start_year])[0, 0])
    return out


@cache
def _halocarbon_variables() -> tuple[str, ...]:
    component = HalocarbonChemistryBuilder.from_parameters({}).build()
    return tuple(d.name for d in component.definitions())


def halocarbon_forcing(group: str) -> list[str]:
    """ERF variables of each species in a halocarbon `group`, in MAGICC7's order."""
    prefix = f"{ERF}|{group}|"
    return [name for name in _halocarbon_variables() if name.startswith(prefix)]


def halocarbon_species() -> list[str]:
    """Names of the halocarbons the chain reads emissions of, in kt per year."""
    prefix = f"{EMISSIONS}|"
    return [
        name.removeprefix(prefix)
        for name in _halocarbon_variables()
        if name.startswith(prefix)
    ]


def load_inputs(
    parameters: Mapping[str, Any] | None = None, directory: Path | None = None
) -> dict[str, pr.AerosolHistory]:
    """Read every input file named in ``parameters``, for any number of runs.

    Forcing files are keyed by `INPUT_FILES` and the concentration files that exist
    by ``file_<species>_conc`` in lower case, such as ``file_cfc11_conc``.
    With ``ncycle_apply`` this also reads the `NITROGEN_INPUT_FILES` that exist.
    ``directory`` defaults to the packaged files of MAGICC7's SSP245 run,
    which are also read gzipped.
    """
    p = parameters or default_parameters()
    root = directory or DATA
    out = {key: pr.read_input(_find(root, p[key])) for key in INPUT_FILES}
    for group in _concentration_files(p).values():
        for species, file in group:
            if file.strip() and (path := _find(root, file)).exists():
                out[_concentration_key(species)] = pr.read_input(path)
    if p["ncycle_apply"]:
        for key in NITROGEN_INPUT_FILES:
            if (path := _find(root, p[key])).exists():
                out[key] = pr.read_input(path)
    return out


def _find(root: Path, name: str) -> Path:
    path = root / name
    gzipped = path.with_name(path.name + ".gz")
    return gzipped if not path.exists() and gzipped.exists() else path


def _concentration_key(species: str) -> str:
    return f"file_{species.lower()}_conc"


def _concentration_input(
    inputs: Mapping[str, pr.AerosolHistory], species: str
) -> pr.AerosolHistory:
    key = _concentration_key(species)
    if key not in inputs:
        msg = f"inputs has no {key}: its file is missing or not from load_inputs"
        raise KeyError(msg)
    return inputs[key]


def _concentration_files(
    parameters: Mapping[str, Any],
) -> dict[str, list[tuple[str, str]]]:
    """Species and concentration file of each gas group."""
    p = parameters
    species = halocarbon_species()
    n_fgas = p["fgas_n"]
    return {
        "co2": [("CO2", p["file_co2_conc"])],
        "ch4": [("CH4", p["file_ch4_conc"])],
        "n2o": [("N2O", p["file_n2o_conc"])],
        # MAGICC7 pads the file lists beyond its species
        "fgas": list(zip(species[:n_fgas], p["fgas_files_conc"], strict=False)),
        "mhalo": list(zip(species[n_fgas:], p["mhalo_files_conc"], strict=False)),
    }


def concentration_switch_years(
    years: ArrayLike, parameters: Mapping[str, Any]
) -> dict[str, float | None]:
    """Last year of prescribed concentrations of each gas group after the first year.

    The groups are ``co2``, ``ch4``, ``n2o``, ``fgas`` and ``mhalo``,
    from MAGICC7's ``<group>_switchfromconc2emis_year``.
    """
    first = float(np.asarray(years, dtype=np.float64)[0])
    out: dict[str, float | None] = {}
    for group in CONCENTRATION_UNITS:
        year = float(parameters[f"{group}_switchfromconc2emis_year"])
        out[group] = year if year > first else None
    return out


def prescribed_concentrations(
    years: ArrayLike,
    parameters: Mapping[str, Any] | None = None,
    inputs: Mapping[str, pr.AerosolHistory] | None = None,
) -> dict[str, tuple[NDArray[np.float64], str]]:
    """Concentrations and units of each species prescribed before its switch year.

    Only species whose switch year is after the first year are included.
    A species without a concentration file (Halon1202 in MAGICC7) stays at zero.
    ``inputs`` defaults to `load_inputs` of ``parameters``.
    """
    p = parameters or default_parameters()
    files = inputs if inputs is not None else load_inputs(p)
    y = np.asarray(years, dtype=np.float64)
    groups = _concentration_files(p)
    out = {}
    for group, year in concentration_switch_years(y, p).items():
        if year is None:
            continue
        for name, file in groups[group]:
            values = (
                pr.on_axis(_concentration_input(files, name), y)[:, 0]
                if file.strip()
                else np.zeros(len(y))
            )
            out[name] = (values, CONCENTRATION_UNITS[group])
    return out


def _natural(natural: Mapping[str, float], gas: str) -> dict[str, float]:
    return {"natural_emissions": natural[gas]} if gas in natural else {}


def _sequential_sum(values: Iterable[float]) -> float:
    # Python 3.12+ `sum` compensates rounding, unlike MAGICC7's plain loop.
    total = 0.0
    for value in values:
        total += value
    return total


def _total(
    emissions: Mapping[str, NDArray[np.float64]], species: str
) -> NDArray[np.float64]:
    return emissions[f"{species}|Fossil"] + emissions[f"{species}|Biosphere"]


SCALING_APPLY = {1: "harmonise", 2: "factor"}
"""How MAGICC7's ``rf_<agent>_apply`` scales a prescribed agent's forcing."""


def _scaling(parameters: Mapping[str, Any], key: str) -> dict[str, Any]:
    """Keyword arguments that scale a prescribed agent as ``rf_<key>_apply`` sets.

    1 harmonises to ``rf_<key>_wm2`` in ``rf_<key>_yr``
    and 2 scales by ``rf_<key>_factor``.
    """
    p = parameters
    apply = p[f"rf_{key}_apply"]
    if SCALING_APPLY.get(apply) == "harmonise":
        return {
            "harmonisation_target": p[f"rf_{key}_wm2"],
            "harmonisation_reference_year": p[f"rf_{key}_yr"],
        }
    if SCALING_APPLY.get(apply) == "factor":
        return {"factor": p[f"rf_{key}_factor"]}
    msg = f"rf_{key}_apply must be one of {sorted(SCALING_APPLY)}, not {apply}"
    raise ValueError(msg)


def _component_scaling(parameters: Mapping[str, Any], key: str) -> dict[str, Any]:
    """``scale`` or ``harmonisation`` of a component, as ``rf_<key>_apply`` sets."""
    scaling = _scaling(parameters, key)
    if "factor" in scaling:
        return {"scale": scaling["factor"], "harmonisation": None}
    return {
        "harmonisation": {
            "target": scaling["harmonisation_target"],
            "reference_year": float(scaling["harmonisation_reference_year"]),
        }
    }


def nitrate_cloud_parameters(
    parameters: Mapping[str, Any], inputs: Mapping[str, pr.AerosolHistory]
) -> dict[str, Any]:
    """`NitrateCloudForcing` parameters from MAGICC7's.

    Each cloud-active species follows emissions after its optical thickness files end.
    """
    p = parameters
    return {
        "natural_sox_emissions": p["sox_natural_emissions"],
        "nitrate": {
            "natural_nox_emissions": p["rf_noxn_emis"],
            "natural_nh3_emissions": p["rf_nh3n_emis"],
            "lambda_so2": p["rf_no3_lambdaso2"],
            "burden_pi": p["rf_no3_preindburden"],
            "optical_thickness_pi": p["rf_no3_preindot"],
            "burden_to_optical_thickness_exponent": p["rf_no3_burden2ot_exp"],
            "regional_pattern": list(p["rf_regions_no3"]),
            "efficacy_pattern_year": float(p["rf_regions_normyear"]),
            **_component_scaling(p, "no3t_dir"),
        },
        "cloud_albedo": {
            "weights": {
                "nitrate": p["cloud_weight_no3"],
                **{
                    s: p[f"cloud_weight_{CLOUD_WEIGHT_KEYS.get(s, s)}"]
                    for s in CLOUD_SPECIES
                },
            },
            "switch_years": {
                "nitrate": CLOUD_NITRATE_SWITCH_YEAR,
                **{
                    species: min(
                        inputs[f"file_{name.lower()}_ot"].last_year() for name in names
                    )
                    for species, names in CLOUD_SPECIES.items()
                },
            },
            "bci_soluble_ratio": p["cloud_bci2bcb_soluble_ratio"],
            "regional_pattern": list(p["rf_regions_cloud_albedo"]),
            **_component_scaling(p, "cloud_albedo_aer"),
        },
    }


def nitrate_cloud_inputs(
    years: NDArray[np.float64],
    emissions: Mapping[str, NDArray[np.float64]],
    inputs: Mapping[str, pr.AerosolHistory],
) -> Inputs:
    """Emissions and optical thicknesses `NitrateCloudForcing` reads, with their units.

    ``emissions`` are in MAGICC7's units, see `magicc7_units`.
    Optical thicknesses take their first value before their files start
    and their last value after they end.
    """
    out: Inputs = {
        child(child(EMISSIONS, gas), sector): (
            emissions[f"{gas}|{sector}"],
            MAGICC7_EMISSIONS_UNITS[gas],
        )
        for gas in NITRATE_CLOUD_EMISSIONS
        for sector in SECTORS
    }
    for name, species in OPTICAL_THICKNESS_FILES.items():
        history = inputs[f"file_{name.lower()}_ot"]
        values = pr._hold_after(pr.on_axis(history, years), years, history.last_year())
        out[child(OPTICAL_THICKNESS, species)] = (values, "1")
    return out


def _agent_scaling(parameters: Mapping[str, Any], name: str) -> dict[str, Any]:
    """`ForcingAggregation` agent fields that scale and hold a prescribed agent."""
    p = parameters
    out: dict[str, Any] = {}
    if name in HELD_AGENTS:
        out["constant_after_year"] = float(p[HELD_AGENTS[name]])
    if name == "Black Carbon on Snow":
        out["relative_to_year"] = PREINDUSTRIAL_YEAR
    key = AGENT_SCALES.get(name)
    if key is None:
        return out
    if key in p:
        return {**out, "scale": p[key]}
    scaling = _scaling(p, key.removeprefix("rf_"))
    if "factor" in scaling:
        return {**out, "scale": scaling["factor"]}
    harmonisation = {
        "target": scaling["harmonisation_target"],
        "reference_year": float(scaling["harmonisation_reference_year"]),
        "preindustrial_reference_year": PREINDUSTRIAL_YEAR,
    }
    return {**out, "harmonisation": harmonisation}


def prescribed_forcing(
    years: NDArray[np.float64],
    emissions: Mapping[str, NDArray[np.float64]],
    parameters: Mapping[str, Any],
    inputs: Mapping[str, pr.AerosolHistory],
) -> dict[str, NDArray[np.float64]]:
    """ERF of each agent in `PRESCRIBED_AGENTS` and `BIOMASS_AGENTS`, before efficacies.

    Nitrate and cloud albedo forcing come from `NitrateCloudForcing` instead.

    Values are four-box, apart from global mineral dust.
    Agents in `AGENT_SCALES` are unscaled, and `ForcingAggregation` scales them.
    ``emissions`` are in MAGICC7's units, see `magicc7_units`.
    """
    out = {}
    for species in ("SOx", "BC", "OC"):
        code = species.lower()
        fossil, biosphere = (
            f"{DIRECT}|{species}|Fossil",
            f"{DIRECT}|{species}|Biosphere",
        )
        out[fossil], out[biosphere] = pr.direct_aerosol(
            years,
            inputs[f"file_{code}i_rf"],
            inputs[f"file_{code}b_rf"],
            emissions[f"{species}|Fossil"],
            emissions[f"{species}|Biosphere"],
        )
    land_use = inputs["file_landuse_rf"]
    co2_biosphere = emissions["CO2|Biosphere"]
    out["Land-use Change"] = pr.land_use(years, land_use, co2_biosphere)
    out[f"{DIRECT}|Mineral Dust"] = pr.area_mean(out["Land-use Change"])
    out["Black Carbon on Snow"] = pr.bc_on_snow(
        years, inputs["file_bcsnow_rf"], _total(emissions, "BC")
    )
    solar = pr.on_axis(inputs["file_solar_rf"], years)[:, 0]
    out["Solar"] = np.repeat(solar[:, None], 4, axis=1)
    return out


def climate_parameters(
    parameters: Mapping[str, Any],
    inputs: Mapping[str, pr.AerosolHistory],
    start_year: float,
    end_year: float | None = None,
    bugs: str | Collection[str] = "7.5.3",
) -> dict[str, Any]:
    """ClimateUDEB parameters, with regional and monthly volcanic forcing.

    The run modes in `VOLCANIC_RUN_MODES` alone have volcanic forcing.

    With ``end_year``, months after the run ends are left out,
    also from the regional pattern.
    ``bugs`` selects the bugs to reproduce, see `reproduced_bugs`.
    """
    p = parameters
    volcanic = inputs["file_volcanic_rf"]
    values = np.asarray(volcanic.values)
    last_year = min(p["rf_volc_forc_pattern_max_last_year"], end_year or np.inf)
    base = {ours: p[theirs] for ours, theirs in CLIMATE_PARAMETERS.items()}
    if not p["core_upwell_thresh_oneglobal"]:
        base["upwelling_threshold_temperature_sh"] = p["core_upwell_thresh_temp_sh"]
    base["include_unset_lamcalc_error"] = _included(bugs)["unset_lamcalc_error"]
    method = EFFICACY_METHODS[p["rf_efficacy_apply"]]
    with_volcanic = _upper(p["rf_total_runmodus"]) in VOLCANIC_RUN_MODES
    return {
        **base,
        "include_land_heat_capacity": bool(p["core_landheatcapacity_apply"]),
        "depth_dependent_area": float(p["core_ocn_depthdependent"]),
        "include_regional_forcing": True,
        "time_varying_erf_2xco2": True,
        "subannual_forcing": pr.volcanic_substeps(
            volcanic.years,
            values[:, 0],
            values[:, 1],
            scale=p["rf_volcanic_scale"],
            efficacy=p["rf_efficacy_volc"] if method == "ar6" else 1.0,
            internal_efficacy=None if method != "none" else 1.0,
            regional_pattern_years=(
                (start_year, float(last_year)) if method != "none" else None
            ),
            initial_erf_2xco2=EFFICACY_ERF_2XCO2,
            until=end_year,
        )
        if with_volcanic
        else None,
    }


def _agent(
    parameters: Mapping[str, Any],
    name: str,
    key: str,
    *,
    regional: bool = False,
    **extra: Any,
) -> dict[str, Any]:
    p = parameters
    return {
        "variable": child(ERF, name),
        "category": _category(name),
        "regional": regional,
        "efficacy": p.get(f"rf_efficacy_{key}", 1.0),
        "internal_efficacy": p[f"rf_intefficacy_{key}"],
        "regional_pattern": p.get(f"rf_regions_{key}", [1.0] * 4),
        **_agent_scaling(p, name),
        **extra,
    }


def _category(name: str) -> str:
    if name in GREENHOUSE_GASES:
        return "greenhouse_gas"
    if name.startswith("Aerosols|"):
        return "aerosol"
    if name in NATURAL_AGENTS:
        return "natural"
    return "anthropogenic"


def forcing_agents(
    parameters: Mapping[str, Any],
    years: NDArray[np.float64],
    prescribed: Mapping[str, NDArray[np.float64]],
    emissions: Mapping[str, NDArray[np.float64]],
) -> list[dict[str, Any]]:
    """ForcingAggregation agents of MAGICC7, apart from volcanic forcing.

    ``emissions`` are in MAGICC7's units, see `magicc7_units`.
    `ForcingAggregation` takes the patterns in `NORMYEAR_PATTERNS`
    from the agents' scaled forcing in its ``pattern_year``.
    The nitrate agent reads its pattern from `NitrateCloudForcing`,
    see `nitrate_cloud_parameters`.
    """
    p = parameters
    agents = [
        _agent(
            p,
            name,
            key,
            regional=name == "F-Gases",
            use_co2_internal_efficacy=name == "CO2",
        )
        for name, key in CALCULATED_AGENTS.items()
    ]
    for agent in agents:
        group = agent["variable"].removeprefix(f"{ERF}|")
        if group in HALOCARBON_GROUPS:
            agent["sum_of"] = halocarbon_forcing(group)
            agent["efficacy_per_variable"] = True
    agents.append(_agent(p, "Ozone|Tropospheric", "tropoz", regional=True))
    prescribed_agents = [
        _agent(p, name, key, regional=name != DUST)
        for name, key in PRESCRIBED_AGENTS.items()
    ]
    dust = next(a for a in prescribed_agents if a["variable"] == child(ERF, DUST))
    dust["spreading_pattern"] = p["rf_regions_dust"]
    nitrate = next(a for a in prescribed_agents if a["variable"] == child(ERF, NITRATE))
    nitrate["pattern_variable"] = NORMALISED_ERF_AEROSOLS_DIRECT_EFFECT_NO3
    agents.extend(prescribed_agents)
    agents.append(
        _agent(
            p,
            BIOMASS,
            "aer_dir",
            regional=True,
            sum_of=[child(ERF, name) for name in BIOMASS_AGENTS],
            sum_of_scale_from=[
                child(ERF, name.replace("|Biosphere", "|Fossil"))
                if name.replace("|Biosphere", "|Fossil") in AGENT_SCALES
                else ""
                for name in BIOMASS_AGENTS
            ],
        )
    )
    for agent in agents:
        key = _PATTERN_KEYS.get(agent["variable"].removeprefix(f"{ERF}|"))
        if key in NORMYEAR_PATTERNS:
            agent["pattern_terms"] = _summation(NORMYEAR_PATTERNS[key])
            agent["pattern_year"] = float(p["rf_regions_normyear"])
    return agents


_PATTERN_KEYS = {
    **{name: key for name, key in PRESCRIBED_AGENTS.items() if key != "aer_dir"},
    DUST: "aer_dir",
    BIOMASS: "aer_dir",
}


def _total_agents(parameters: Mapping[str, Any]) -> list[str] | None:
    """ForcingAggregation ``total_agents`` of ``rf_total_runmodus``."""
    agents = TOTAL_RUN_MODES[_upper(parameters["rf_total_runmodus"])]
    return None if agents is None else [child(ERF, a) for a in agents]


def _summation(terms: list[Any]) -> list[Any]:
    return [
        _summation(term) if isinstance(term, list) else child(ERF, term)
        for term in terms
    ]


def efficacy_climate(climate: Mapping[str, Any]) -> dict[str, Any]:
    """ForcingAggregation ``climate`` from ClimateUDEB parameters."""
    keys = (
        "ecs",
        "land_ocean_heat_exchange",
        "north_south_heat_exchange",
        "land_ocean_warming_ratio",
        "amplify_ocean_to_land",
        "co2_regional_pattern",
        "include_unset_lamcalc_error",
    )
    return {**{k: climate[k] for k in keys}, "erf_2xco2": EFFICACY_ERF_2XCO2}


OLBL_COEFFICIENTS = {
    "co2": ("a1", "b1", "c1", "d1"),
    "ch4": ("a3", "b3", "d3"),
    "n2o": ("a2", "b2", "c2", "d2"),
}
"""Coefficients of MAGICC7's OLBL formulas, ``core_olbl_<gas>_<coefficient>``."""


def _ghg_method(parameters: Mapping[str, Any]) -> dict[str, Any]:
    p = parameters
    method = _upper(p["core_co2ch4n2o_rfmethod"])
    if method == "OLBL":
        return {
            "method": method,
            **{
                f"olbl_{gas}_{c}": p[f"core_olbl_{gas}_{c}"]
                for gas, coefficients in OLBL_COEFFICIENTS.items()
                for c in coefficients
            },
            **{
                f"adjust_{gas}": p[f"core_rfrapidadjust_{gas}"]
                for gas in OLBL_COEFFICIENTS
            },
        }
    # MAGICC7 applies no rapid adjustment with IPCCTAR
    return {
        "method": method,
        "erf_2xco2": p["core_delq2xco2"],
        "ch4_radiative_efficiency": p["ch4_radeff_wm2perppb"],
        "n2o_radiative_efficiency": p["n2o_radeff_wm2perppb"],
        **{f"adjust_{gas}": 1.0 for gas in ("co2", "ch4", "n2o")},
    }


def ozone_parameters(parameters: Mapping[str, Any]) -> dict[str, Any]:
    """OzoneForcing parameters."""
    p = parameters
    return {
        "stratospheric_o3_scale": p["stratoz_o3scale"],
        "stratospheric_cl_exponent": p["stratoz_clexpon"],
        "stratospheric_reference_year": p["stratoz_threshold_year"],
        "tropospheric_ozone_radiative_efficiency": p["tropoz_radeff_wm2perdu"],
        "tropospheric_ozone_ch4_sensitivity": p["tropoz_ozch4"],
        "tropospheric_ozone_nox_sensitivity": p["tropoz_oznox"],
        "tropospheric_ozone_co_sensitivity": p["tropoz_ozco"],
        "tropospheric_ozone_nmvoc_sensitivity": p["tropoz_ozvoc"],
        "n2o_ozone_radiative_efficiency": p["ozdueton2o_radeff"],
        "temperature_scale": p["ozduetotemperature_scale"],
        "tropospheric_ozone_regions": {"regional_pattern": p["rf_regions_tropoz"]},
    }


def permafrost_parameters(parameters: Mapping[str, Any]) -> dict[str, Any]:
    """Permafrost parameters from the ``pf_*`` configuration."""
    p = parameters

    def soil(name: str, decomposition_ratio: float) -> dict[str, float]:
        return {
            "thaw_rate": p[f"pf_{name}_thawfreeze_percperk_rate"],
            "thaw_exponent": p[f"pf_{name}_thawfreeze_exp_temp"],
            "decomposition_ratio": decomposition_ratio,
            "q10_aerobic_alpha": p[f"pf_q10_{name}_aerob_alpha"],
            "q10_anaerobic_alpha": p[f"pf_q10_{name}_anaerob_alpha"],
            "initial_anaerobic_fraction": p[f"pf_{name}_anaerob_initial_areafraction"],
            "maximum_anaerobic_fraction": p[f"pf_{name}_anaerob_max_areafraction"],
            "anaerobic_moisture_sensitivity": p[f"pf_{name}_anaerob_moistsens"],
            "ch4_oxidation_fraction": p[f"pf_{name}_ch4oxidisation_fraction"],
        }

    return {
        "n_bands": p["pf_nbands"],
        "minimum_melting_temperature": p["pf_meltingtemp_min"],
        "maximum_melting_temperature": p["pf_meltingtemp_max"],
        "arctic_amplification": p["pf_arctic_amplification"],
        "soil_annual_cycle_amplitude": p["pf_tsoilannualcycle_ampl"],
        "aerobic_turnover_time": p["pf_ms_aerob_decomp_turnovertime"],
        "anaerobic_decomposition_ratio": p["pf_decomprate_anaerob_over_aerob_ratio"],
        "q10_temperature1": p["pf_q10_temp1"],
        "q10_temperature2": p["pf_q10_temp2"],
        "soil_water_slope": p["pf_soilwater_m"],
        "soil_water_offset": p["pf_soilwater_offset"],
        "minimum_soil_water": p["pf_soilwater_minw"],
        "total_pool": p["pf_tot_pool"],
        "mineral_soil_fraction_south": p["pf_minsoil_southern_poolfraction"],
        "mineral_soil_fraction_north": p["pf_minsoil_northern_poolfraction"],
        "zonal_pool_distribution": p["pf_zonal_pooldistr"],
        "mineral_soil": soil("ms", 1.0),
        "peat": soil("peat", p["pf_decomprate_peat_over_ms_ratio"]),
    }


def nitrogen_parameters(
    parameters: Mapping[str, Any], bugs: str | Collection[str] = "7.5.3"
) -> dict[str, Any] | None:
    """Nitrogen limitation parameters from the ``ncycle_*`` configuration.

    ``bugs`` selects the bugs to reproduce, see `reproduced_bugs`.
    Returns None when ``ncycle_apply`` is off.
    """
    p = parameters
    if not p["ncycle_apply"]:
        return None
    fixation = {
        "maximum_fixation_rate": p["ncycle_nfix_vmax"],
        "half_saturation_npp": p["ncycle_nfix_km"],
    }
    deposition = {
        "land_fraction": p["ncycle_frac_ndep_land"],
        "include_nh3_counted_twice": _included(bugs)["nh3_deposition_counted_twice"],
    }
    return {
        "uptake_nc_ratio": p["ncycle_ncratio_uptake"],
        "recycling_nc_ratio": p["ncycle_ncratio_recyc"],
        "recycling_cn_factor": p["ncycle_recyc2cnratio_factor"],
        "uptake_supply": p["ncycle_ncratio_uptake_supply"],
        "availability_factor_a": p["ncycle_npp2navail_factor_a"],
        "availability_factor_c": p["ncycle_npp2navail_factor_c"],
        "loss_turnover_time": p["ncycle_turnovertime_losses"],
        "prognostic_fixation": fixation if p["ncycle_apply_prognostic_nfix"] else None,
        "deposition_from_emissions": (
            deposition if p["ncycle_apply_ndep_from_emis"] else None
        ),
    }


def nitrogen_inputs(
    years: ArrayLike,
    emissions: Mapping[str, NDArray[np.float64]],
    parameters: Mapping[str, Any],
    inputs: Mapping[str, pr.AerosolHistory],
) -> dict[str, tuple[NDArray[np.float64], str]]:
    """Return the inputs driving the nitrogen limitation, with their units.

    With ``ncycle_apply_ndep_from_emis`` these are the NOx and NH3 emissions by sector,
    from which TerrestrialCarbon calculates deposition.
    Otherwise deposition is read from its file.
    Fixation is read from its file unless it is prognostic.
    ``emissions`` are in MAGICC7's units, see `magicc7_units`.
    A deposition file missing from ``inputs`` gives no deposition,
    as in MAGICC7 v7.5.3, which ships without its default deposition file.
    """
    p = parameters
    y = np.asarray(years, dtype=np.float64)

    def series(key: str) -> NDArray[np.float64]:
        if key not in inputs:
            return np.zeros(len(y))
        values = pr.on_axis(inputs[key], y)[:, 0]
        last = values[~np.isnan(values)][-1]
        return np.where(np.isnan(values), last, values)

    if p["ncycle_apply_ndep_from_emis"]:
        out = {
            child(child(EMISSIONS, gas), sector): (
                emissions[f"{gas}|{sector}"],
                MAGICC7_EMISSIONS_UNITS[gas],
            )
            for gas in ("NOx", "NH3")
            for sector in SECTORS
        }
    else:
        out = {NITROGEN_FLUX_DEPOSITION: (series("file_ndep_in"), "Gt N/yr")}
    if not p["ncycle_apply_prognostic_nfix"]:
        out[NITROGEN_FLUX_FIXATION] = (series("file_nfix_in"), "Gt N/yr")
    return out


def magicc7_units(
    emissions: Mapping[str, NDArray[np.float64]],
) -> dict[str, NDArray[np.float64]]:
    """Emissions as `translate_inputs` takes them, in the units MAGICC7 calculates in.

    NH3 becomes Mt N/yr, which the unit parser cannot convert to.
    """
    return {
        name: np.asarray(values, dtype=np.float64)
        * emissions_conversion_factor(
            child(EMISSIONS, name), Convention.RSCM, Convention.MAGICC7
        )
        for name, values in emissions.items()
    }


def _native(
    emissions: Mapping[str, NDArray[np.float64]], convention: Convention | str
) -> dict[str, NDArray[np.float64]]:
    if Convention(convention) == Convention.MAGICC7:
        return dict(emissions)
    return magicc7_units(emissions)


def _check_emissions(
    v: Validator,
    emissions: Mapping[str, ArrayLike],
    time: NDArray[np.float64],
    halocarbons: Sequence[str],
) -> dict[str, NDArray[np.float64]]:
    n = len(time)
    required = [f"{s}|{sector}" for s in SECTORAL_EMISSIONS for sector in SECTORS]
    for name in (*required, *halocarbons):
        v.check(name in emissions, IssueKind.MISSING, name, "no emissions given")
    known = {*required, *halocarbons}
    out = {}
    for name, values in emissions.items():
        if not v.check(
            name in known, IssueKind.UNKNOWN_KEY, name, "not an emitted species"
        ):
            continue
        array = model.check_on_axis(v, name, values, time)
        if (
            array is not None
            and v.check(
                array.shape == (n,),
                IssueKind.SHAPE,
                name,
                f"has shape {array.shape}, not {n} values, one per year of the run",
            )
            and v.finite(name, array)
        ):
            out[name] = array
    return out


def _check_initial_concentrations(
    v: Validator, given: Mapping[str, float] | None, method: str
) -> None:
    species = default_initial_concentrations()
    for name, value in (given or {}).items():
        location = f"initial_concentrations[{name}]"
        if not v.check(
            name in species, IssueKind.UNKNOWN_KEY, location, "not a species"
        ):
            continue
        if not isinstance(value, numbers.Real):
            v.add(IssueKind.TYPE, location, f"{value!r} is not a number")
        elif v.finite(location, value):
            lowest, unit = FITTED_CONCENTRATIONS.get(name, (0.0, ""))
            if not unit:
                v.check(
                    value >= 0,
                    IssueKind.OUT_OF_RANGE,
                    location,
                    f"{value} must be zero or more",
                )
            elif method == "IPCCTAR":
                v.check(
                    value > 0,
                    IssueKind.OUT_OF_RANGE,
                    location,
                    f"{value} must be positive for the IPCCTAR forcing",
                )
            else:
                v.check(
                    value >= lowest,
                    IssueKind.OUT_OF_RANGE,
                    location,
                    f"{value} is below {lowest:g} {unit}, "
                    "the lowest the OLBL forcing formulae are fitted to",
                )


def _is_year(key: str) -> bool:
    return "year" in key or "yr" in key


def _is_real(value: Any) -> bool:
    return isinstance(value, float | int) or isinstance(value, numbers.Real)


def _check_types(
    v: Validator, given: Mapping[str, Any], defaults: Mapping[str, Any]
) -> set[str]:
    """Check given values have the type of the default, returning the keys that do not.

    Numbers must be finite, apart from years, and switches 0 or 1.
    """
    bad = set()
    for key in sorted(given.keys() & defaults.keys()):
        value, default = given[key], defaults[key]
        names = isinstance(default, list) and isinstance(default[0], str)
        if isinstance(default, list):
            expected = "a list of strings" if names else "a list of numbers"
            ok = isinstance(value, list | tuple | np.ndarray) and all(
                isinstance(x, str) if names else _is_real(x) for x in value
            )
        elif isinstance(default, str):
            expected, ok = "a string", isinstance(value, str)
        else:
            expected, ok = "a number", _is_real(value)
        if not ok:
            v.add(IssueKind.TYPE, key, f"{value!r} is not {expected}")
            bad.add(key)
        elif isinstance(default, str) or names or _is_year(key):
            continue
        elif not v.finite(key, value) or not v.check(
            key not in SWITCHES or value in (0, 1),
            IssueKind.OUT_OF_RANGE,
            key,
            f"{value!r} must be 0 or 1",
        ):
            bad.add(key)
    return bad


def check_parameters(
    validator: Validator,
    given: Mapping[str, Any],
    parameters: Mapping[str, Any],
    run: tuple[float, float],
) -> None:
    """Check the ``given`` MAGICC7 parameters as `translate_configuration` does.

    ``parameters`` resolves every key, ``given`` among them.
    ``run`` holds the first and last run years.
    """
    _check_keys(validator, given, run)
    resolved: ChainMap[str, Any] = ChainMap(cast("dict[str, Any]", parameters))
    _check_values(validator, given, _defaults()["parameters"], resolved)


def _check_keys(
    validator: Validator, given: Mapping[str, Any], run: tuple[float, float]
) -> None:
    defaults = _defaults()
    checks.check_parameters(
        validator,
        given,
        defaults["parameters"],
        defaults.get("unsupported", {}),
        run,
    )


def _check_values(
    v: Validator,
    given: Mapping[str, Any],
    defaults: Mapping[str, Any],
    p: ChainMap[str, Any],
) -> None:
    """Check types, then choices and ranges with mistyped values set to defaults."""
    bad = _check_types(v, given, defaults)
    typed = p.new_child({key: defaults[key] for key in bad})
    _check_choices(v, typed)
    _check_ranges(v, typed)


def _check_bugs(v: Validator, bugs: Any) -> None:
    names = [bugs] if isinstance(bugs, str) else bugs
    if not isinstance(names, Collection) or not all(isinstance(n, str) for n in names):
        v.add(
            IssueKind.TYPE,
            "bugs",
            f"{bugs!r} is not a release name or a collection of MAGICC7_BUGS names",
        )
        return
    try:
        reproduced_bugs(bugs)
    except ValueError as error:
        v.add(IssueKind.UNKNOWN_KEY, "bugs", str(error))


OCEAN_CARBON_METHODS = ("3D-GFDL", "2D-BERN", "HILDA")
"""``oceancc_model`` values RSCM implements, out of MAGICC7's four."""

FITTED_CONCENTRATIONS = {
    "CO2": (180.0, "ppm"),
    "CH4": (340.0, "ppb"),
    "N2O": (200.0, "ppb"),
}
"""Lowest concentration and unit of each gas the forcing formulae are fitted to.

The ranges are those of Etminan et al. (2016), which the OLBL formulae fit.
IPCCTAR is not fitted to them, so it only needs positive concentrations.
"""

PREINDUSTRIAL_YEAR = 1750.0
"""MAGICC7's ``rf_preind_referenceyr``, the year its forcing is measured from."""

SWITCHES = (
    "ch4_include_tempfeedback",
    "co2_tempfeedback_switch",
    "core_landheatcapacity_apply",
    "core_upwell_thresh_oneglobal",
    "mhalo_use_tauoh_var",
    "mhalo_use_taustrat_var",
    "n2o_use_taustrat_var",
    "ncycle_apply",
    "ncycle_apply_cn_initial_values",
    "ncycle_apply_ndep_from_emis",
    "ncycle_apply_prognostic_nfix",
    "out_sealevel",
    "pf_apply",
)
"""Parameters that switch a process on with 1 or off with 0."""

POSITIVE_PARAMETERS = (
    "core_climatesensitivity",
    "core_delq2xco2",
    "core_mixedlayer_depth",
    "ch4_tautot_init",
    "n2o_tauinit",
)
"""Parameters that must be positive."""

SCALED_AGENTS = (
    "soxi_dir",
    "bci_dir",
    "oci_dir",
    "no3t_dir",
    "landuse_albedo",
    "mineraldust_dir",
    "bcsnow_albedo",
    "cloud_albedo_aer",
)
"""Prescribed agents scaled as ``rf_<agent>_apply`` sets, see `SCALING_APPLY`."""

COMPUTED_PATTERNS = ("aer_dir", "bc", "bcsnow", "landuse", "no3", "oc", "sox")
"""``rf_regions_<agent>`` that `forcing_agents` replaces with forcing patterns."""

HEMISPHERIC_PATTERNS = ("fgas", "tropoz")
"""``rf_regions_<agent>`` normalised within each hemisphere."""

BOX_AREAS = np.array([0.58, 0.42, 0.79, 0.21]) / 2.0
"""Area fraction of each box, as `ForcingAggregation` weights the patterns."""


_ZERO_MEAN = 1e-15

_PATTERN_AGENTS = sorted(
    {*CALCULATED_AGENTS.values(), *PRESCRIBED_AGENTS.values(), "tropoz", "dust"}
    - set(COMPUTED_PATTERNS)
)
"""Agents whose ``rf_regions_<agent>`` pattern `_check_ranges` checks."""


def _upper(value: Any) -> str:
    return str(value).strip().upper()


def _check_choices(v: Validator, p: Mapping[str, Any]) -> None:
    choices: list[tuple[str, Any, Collection[Any]]] = [
        ("oceancc_model", _upper(p["oceancc_model"]), OCEAN_CARBON_METHODS),
        ("co2_plantboxresp_method", p["co2_plantboxresp_method"], (2,)),
        (
            "core_co2ch4n2o_rfmethod",
            _upper(p["core_co2ch4n2o_rfmethod"]),
            ("OLBL", "IPCCTAR"),
        ),
        ("rf_efficacy_apply", p["rf_efficacy_apply"], tuple(EFFICACY_METHODS)),
        ("rf_total_runmodus", _upper(p["rf_total_runmodus"]), tuple(TOTAL_RUN_MODES)),
        *(
            (f"rf_{agent}_apply", p[f"rf_{agent}_apply"], tuple(SCALING_APPLY))
            for agent in SCALED_AGENTS
        ),
        ("fgas_n", p["fgas_n"], (len(halocarbon_species()) - 18,)),
    ]
    if p["out_sealevel"]:
        choices.append(
            (
                "file_slr_thexp_params",
                str(p["file_slr_thexp_params"]).strip(),
                ("", *THERMAL_EXPANSION_FILES),
            )
        )
    for key, value, implemented in choices:
        v.check(
            value in implemented,
            IssueKind.UNSUPPORTED,
            key,
            f"{value!r} is not implemented, only {', '.join(map(repr, implemented))}",
        )


def _check_ranges(v: Validator, p: Mapping[str, Any]) -> None:
    land = ("core_landhc_effthickness",) if p["core_landheatcapacity_apply"] else ()
    for key in (*POSITIVE_PARAMETERS, *land):
        v.check(
            float(p[key]) > 0.0,
            IssueKind.OUT_OF_RANGE,
            key,
            f"{p[key]} must be positive",
        )
    if p["out_sealevel"] and not str(p["file_slr_thexp_params"]).strip():
        key = "slr_expansion_params"
        coefficients = np.asarray(p[key], dtype=np.float64)
        if v.check(
            coefficients.shape == (6,), IssueKind.SHAPE, key, "must have 6 coefficients"
        ):
            v.finite(key, coefficients)
    sinks = ("ch4_tausoil", "ch4_taustrat", "ch4_tautropcl")
    for key in sinks:
        value = float(p[key])
        if value == 0.0:
            v.add(
                IssueKind.UNSUPPORTED,
                key,
                "0 leaves the sink out in MAGICC7, but RSCM needs all three CH4 sinks",
            )
        else:
            v.check(
                value > 0.0, IssueKind.OUT_OF_RANGE, key, f"{value} must be positive"
            )
    if all(float(p[k]) > 0.0 for k in (*sinks, "ch4_tautot_init")):
        non_oh = _ch4_chemistry(p).non_oh_lifetime()
        v.check(
            p["ch4_tautot_init"] < non_oh,
            IssueKind.OUT_OF_RANGE,
            "ch4_tautot_init",
            f"{p['ch4_tautot_init']} must be shorter than the {non_oh:.4g} yr lifetime"
            " against the other sinks, or the OH lifetime is negative",
        )
    for agent in _PATTERN_AGENTS:
        key = f"rf_regions_{agent}"
        if key not in p:
            continue
        pattern = np.asarray(p[key], dtype=np.float64)
        if not (
            v.check(pattern.shape == (4,), IssueKind.SHAPE, key, "must have 4 boxes")
            and v.finite(key, pattern)
        ):
            continue
        weighted = pattern * BOX_AREAS
        halves = (
            (weighted[:2], weighted[2:])
            if agent in HEMISPHERIC_PATTERNS
            else (weighted,)
        )
        v.check(
            not any(abs(h.sum()) <= _ZERO_MEAN for h in halves),
            IssueKind.OUT_OF_RANGE,
            key,
            f"{pattern.tolist()} has a zero area-weighted mean"
            f"{' in a hemisphere' if len(halves) > 1 else ''},"
            " so it cannot be normalised",
        )


def suspect_members(
    columns: Mapping[str, Sequence[Any]],
    parameters: Mapping[str, Any],
    run: tuple[float, float],
) -> NDArray[np.bool_]:
    """Return which members `check_parameters` may find issues in, never missing one.

    ``columns`` holds each given key's value for every member,
    ``parameters`` resolves every other key and ``run`` holds the first and last years.
    Types, positive values and forcing patterns are checked a column at a time.
    The other checks run once for each group of members
    that agree on every given value those checks read.
    So checking only the members returned finds every issue, much faster.
    """
    n = len(next(iter(columns.values()), ()))
    defaults = _defaults()["parameters"]
    suspect = np.zeros(n, dtype=np.bool_)
    for key, column in columns.items():
        if key in defaults:
            suspect |= _mistyped(key, column, defaults)
        if key in _COLUMN_CHECKS:
            suspect |= _column_fails(_COLUMN_CHECKS[key], column)
    pending = np.flatnonzero(~suspect)
    while pending.size:
        first = int(pending[0])
        given = _Reads({key: column[first] for key, column in columns.items()})
        v = Validator()
        _check_keys(v, given, run)
        p = ChainMap(cast("dict[str, Any]", given), cast("dict[str, Any]", parameters))
        _check_choices(v, p)
        _check_ranges(v, p)
        same = np.ones(pending.size, dtype=np.bool_)
        for key in given.read - _COLUMN_CHECKS.keys():
            value = _identity(columns[key][first])
            same &= [_identity(columns[key][i]) == value for i in pending.tolist()]
        suspect[pending[same]] = bool(v.issues)
        pending = pending[~same]
    return suspect


class _Reads(Mapping[str, Any]):
    """A member's given values, recording the keys looked up."""

    def __init__(self, values: dict[str, Any]) -> None:
        self._values = values
        self.read: set[str] = set()

    def __getitem__(self, key: str) -> Any:
        value = self._values[key]
        self.read.add(key)
        return value

    def __contains__(self, key: object) -> bool:
        return key in self._values

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)


def _identity(value: Any) -> Any:
    """Return a key equal for two values only if every check treats them alike."""
    if isinstance(value, list | tuple):
        return type(value), tuple(_identity(v) for v in value)
    if isinstance(value, np.ndarray):
        return type(value), value.dtype.str, value.shape, value.tobytes()
    return type(value), repr(value)


_PLAIN_NUMBERS = frozenset({bool, int, float})


def _mistyped(
    key: str, column: Sequence[Any], defaults: Mapping[str, Any]
) -> NDArray[np.bool_]:
    """Return which members `_check_types` finds issues in for ``key``."""
    default = defaults[key]
    plain = (
        not isinstance(default, str)
        and not (isinstance(default, list) and isinstance(default[0], str))
        and (
            all(
                type(row) in (list, tuple) and set(map(type, row)) <= _PLAIN_NUMBERS
                for row in column
            )
            if isinstance(default, list)
            else set(map(type, column)) <= _PLAIN_NUMBERS
        )
    )
    if plain:
        try:
            values = np.asarray(column, dtype=np.float64)
        except (ValueError, OverflowError):
            pass
        else:
            bad = np.zeros(len(column), dtype=np.bool_)
            if _is_year(key):
                return bad
            bad |= ~np.isfinite(values.reshape(len(column), -1)).all(axis=1)
            if key in SWITCHES:
                bad |= (values != 0) & (values != 1)
            return bad
    return np.array(
        [bool(_check_types(Validator(), {key: value}, defaults)) for value in column],
        dtype=np.bool_,
    )


def _column_fails(
    check: Callable[[NDArray[np.float64]], NDArray[np.bool_]], column: Sequence[Any]
) -> NDArray[np.bool_]:
    try:
        fails = check(np.asarray(column, dtype=np.float64))
    except (TypeError, ValueError, OverflowError):
        fails = None
    if fails is None or fails.shape != (len(column),):
        return np.ones(len(column), dtype=np.bool_)
    return fails


def _not_positive(values: NDArray[np.float64]) -> NDArray[np.bool_]:
    return ~(values > 0.0)


def _unnormalisable(
    hemispheric: bool,
) -> Callable[[NDArray[np.float64]], NDArray[np.bool_]]:
    def check(patterns: NDArray[np.float64]) -> NDArray[np.bool_]:
        if patterns.shape[1:] != (4,):
            return np.ones(len(patterns), dtype=np.bool_)
        weighted = patterns * BOX_AREAS
        halves = (weighted[:, :2], weighted[:, 2:]) if hemispheric else (weighted,)
        # Twice the threshold, so the order of summation cannot hide a member.
        zero = np.any([np.abs(h.sum(axis=1)) <= 2 * _ZERO_MEAN for h in halves], axis=0)
        return ~np.isfinite(patterns).all(axis=1) | zero

    return check


_COLUMN_CHECKS: dict[str, Callable[[NDArray[np.float64]], NDArray[np.bool_]]] = {
    **{key: _not_positive for key in POSITIVE_PARAMETERS if key != "ch4_tautot_init"},
    **{
        f"rf_regions_{agent}": _unnormalisable(agent in HEMISPHERIC_PATTERNS)
        for agent in _PATTERN_AGENTS
    },
}
"""Checks in `_check_ranges` of keys no other check reads, run on a column at once.

Each returns which members may fail, from an array of the key's values.
"""


def _check_files(
    v: Validator,
    time: NDArray[np.float64],
    p: Mapping[str, Any],
    files: Mapping[str, pr.AerosolHistory],
) -> None:
    for key in INPUT_FILES:
        v.check(key in files, IssueKind.MISSING, key, f"no input file {p[key]!r}")
    forcing = [files[k] for k in INPUT_FILES if k in files and k != "file_solar_rf"]
    if forcing:
        latest_start = np.floor(min(f.last_year() for f in forcing)) - 1
        earliest_end = max(float(np.asarray(f.years)[0]) for f in forcing) + 1
        v.check(
            time[0] <= latest_start and time[-1] >= earliest_end,
            IssueKind.OUT_OF_RANGE,
            "time_axis",
            f"runs {time[0]:g} to {time[-1]:g}, but the forcing files support runs"
            f" starting in or before {latest_start:g} and ending in or after"
            f" {earliest_end:g}, in steps of one year",
        )
    if "file_solar_rf" in files:
        last = files["file_solar_rf"].last_year()
        v.check(
            last >= time[-1],
            IssueKind.SHAPE,
            "file_solar_rf",
            f"{p['file_solar_rf']!r} ends in {last:g},"
            f" before the run ends in {time[-1]:g}",
        )
    budget_years = {}
    for gas in ("ch4", "n2o"):
        last = float(p[f"{gas}_lastbudgetyear"])
        first = last - p[f"{gas}_budget_avgyears"]
        if first >= time[0] and last <= time[-1]:
            budget_years[gas.upper()] = last
    groups = _concentration_files(p)
    for group, switch in concentration_switch_years(time, p).items():
        for species, file in groups[group]:
            key = _concentration_key(species)
            if switch is None and species not in budget_years:
                _check_initial_file_value(v, time[0], key, files)
                continue
            if not file.strip():
                continue
            if not v.check(
                key in files, IssueKind.MISSING, key, f"no input file {file!r}"
            ):
                continue
            prescribed_until = time[0] if switch is None else min(switch, time[-1])
            until = max(prescribed_until, budget_years.get(species, time[0]))
            history = files[key]
            v.check(
                history.last_year() >= until,
                IssueKind.SHAPE,
                key,
                f"{file!r} ends in {history.last_year():g}, before the concentrations"
                f" it prescribes end in {until:g}",
            )
            values = np.asarray(history.values, dtype=np.float64)
            if v.finite(key, values) and np.any(values < 0.0):
                v.add(
                    IssueKind.OUT_OF_RANGE,
                    key,
                    f"{file!r} has negative concentrations,"
                    f" first {values[values < 0][0]}",
                )


def _check_aerosol_extension(
    v: Validator,
    time: NDArray[np.float64],
    emissions: Mapping[str, NDArray[np.float64]],
    files: Mapping[str, pr.AerosolHistory],
) -> None:
    """Check the emissions that extend aerosol forcing files are nonzero where they end.

    MAGICC7 extends these files in proportion to the emissions, so zero cannot scale.
    """
    extenders: list[tuple[str, tuple[str, ...], str, bool]] = [
        *(
            (f"{s}|Fossil", (f"{s}|Fossil",), f"file_{s.lower()}i_rf", True)
            for s in ("SOx", "BC", "OC")
        ),
        (
            "BC|Fossil + BC|Biosphere",
            ("BC|Fossil", "BC|Biosphere"),
            "file_bcsnow_rf",
            False,
        ),
    ]
    for location, names, key, relative in extenders:
        if key not in files or not all(n in emissions for n in names):
            continue
        values = np.sum([emissions[n] for n in names], axis=0)
        if relative:
            values = values - values[0]
        what = "change since the first year" if relative else "total"
        i = pr._switch_index(time, files[key].last_year())
        v.check(
            i == len(time) - 1 or pr.forward_midyear(values)[i] != 0.0,
            IssueKind.OUT_OF_RANGE,
            location,
            f"the midyear {what} is zero in {time[i]:g}, where {key} ends,"
            " so its forcing cannot be extended",
        )


def _load_checked(v: Validator, p: Mapping[str, Any]) -> dict[str, pr.AerosolHistory]:
    """`load_inputs`, after reporting the packaged forcing files that do not exist."""
    for key in INPUT_FILES:
        v.check(
            _find(DATA, p[key]).exists(),
            IssueKind.MISSING,
            key,
            f"no input file {p[key]!r}",
        )
    v.raise_if_any()
    return load_inputs(p)


def _check_initial_file_value(
    v: Validator, start: float, key: str, files: Mapping[str, pr.AerosolHistory]
) -> None:
    """Check the first-year value of a file read only for initialisation."""
    if key not in files:
        return
    value = float(pr.on_axis(files[key], [start])[0, 0])
    if v.check(
        bool(np.isfinite(value)), IssueKind.NON_FINITE, key, f"{value} in {start:g}"
    ):
        v.check(
            value >= 0.0,
            IssueKind.OUT_OF_RANGE,
            key,
            f"{value} in {start:g} is a negative concentration",
        )


def _check_prescribed(
    v: Validator, prescribed: Mapping[str, NDArray[np.float64]]
) -> None:
    for name, values in prescribed.items():
        v.finite(child(ERF, name), values)


def natural_emissions(
    years: ArrayLike,
    emissions: Mapping[str, ArrayLike],
    parameters: Mapping[str, Any] | None = None,
    inputs: Mapping[str, pr.AerosolHistory] | None = None,
    convention: Convention | str = Convention.RSCM,
) -> dict[str, float]:
    """Natural CH4 and N2O emissions that close the prescribed concentrations' budget.

    The result is in MAGICC7's units, Mt CH4/yr and Mt N2ON/yr.

    As in MAGICC7, the budget covers the ``<gas>_budget_avgyears`` years
    up to ``<gas>_lastbudgetyear``, with mid-year concentrations and emissions
    and the initial lifetime.
    ``emissions`` is as for `translate_inputs`, on ``years``,
    in the units of ``convention``.
    Gases whose budget years are not all in ``years`` are left out.
    ``inputs`` defaults to `load_inputs` of ``parameters``.
    """
    p = parameters or default_parameters()
    files = inputs if inputs is not None else load_inputs(p)
    y = np.asarray(years, dtype=np.float64)
    keys = [f"{gas}|{sector}" for gas in ("CH4", "N2O") for sector in SECTORS]
    v = Validator()
    for key in keys:
        v.check(key in emissions, IssueKind.MISSING, key, "no emissions given")
    v.raise_if_any()
    native = _native({key: np.asarray(emissions[key]) for key in keys}, convention)
    ch4 = _ch4_chemistry(p)
    non_oh_lifetime = ch4.non_oh_lifetime()
    oh_lifetime = ch4.initial_oh_lifetime()
    budget = {
        "CH4": (
            (oh_lifetime, non_oh_lifetime),
            p["ch4_ppb2tgch4"] * p["ch4_mixboxsize"],
        ),
        "N2O": ((p["n2o_tauinit"],), p["n2o_ppb2tgn"]),
    }
    out = {}
    for gas, (lifetimes, tg_per_ppb) in budget.items():
        key = gas.lower()
        last = float(p[f"{key}_lastbudgetyear"])
        window = np.arange(last - p[f"{key}_budget_avgyears"], last + 1)
        index = np.searchsorted(y, window)
        if window[0] < y[0] or window[-1] > y[-1]:
            continue
        c = pr.on_axis(_concentration_input(files, gas), window)[:, 0].tolist()
        n = len(c) - 1
        # MAGICC7 sums each series in turn, which sets the rounding
        mean = _sequential_sum((c[k] + c[k + 1]) * 0.5 for k in range(n))
        removal = mean / lifetimes[0] + _sequential_sum(
            c[k + 1] - c[k] for k in range(n)
        )
        for lifetime in lifetimes[1:]:
            removal += mean / lifetime
        anthropogenic = 0.0
        for sector in SECTORS:
            e = native[f"{gas}|{sector}"][index]
            anthropogenic += _sequential_sum(e[1:].tolist())
            anthropogenic += _sequential_sum(e[:-1].tolist())
        out[gas] = removal * tg_per_ppb / n - anthropogenic * 0.5 / n
    return out


def resolve_scales(
    agents: Sequence[Mapping[str, Any]],
    erf: Mapping[str, NDArray[np.float64]],
    time: ArrayLike,
) -> list[dict[str, Any]]:
    """ForcingAggregation ``agents`` with each harmonisation replaced by its scale.

    The scales come from the prescribed ``erf`` on ``time``,
    so a run shorter than ``time`` keeps them.
    """
    scales = ForcingAggregationBuilder.from_parameters(
        {"agents": cast("Any", agents)}
    ).variable_scales(dict(erf), list(np.asarray(time, dtype=np.float64)))
    out = []
    for agent in agents:
        resolved = dict(agent)
        if resolved.pop("harmonisation", None) is not None:
            resolved["scale"] = scales[agent["variable"]]
        out.append(resolved)
    return out


@dataclass(frozen=True)
class Translation:
    """What a MAGICC7 configuration fixes about a run's inputs, apart from emissions."""

    time_axis: TimeAxis
    parameters: Mapping[str, Any]
    """MAGICC7 parameters, with every default and override resolved."""
    input_files: Mapping[str, pr.AerosolHistory]
    convention: Convention
    bugs: str | Collection[str]

    @property
    def time(self) -> NDArray[np.float64]:
        """The time axis values, the years the inputs are given for."""
        return np.asarray(self.time_axis.values(), dtype=np.float64)


def translate_inputs(
    translation: Translation, emissions: Mapping[str, ArrayLike]
) -> Inputs:
    """Return a scenario's inputs, translated from its ``emissions``.

    ``emissions`` has one value per year for ``"<species>|Fossil"`` and
    ``"<species>|Biosphere"`` of each species in `SECTORAL_EMISSIONS`, in its unit,
    and for each name from `halocarbon_species`, in kt of the gas per year.
    The translation's convention set to MAGICC7 takes them
    in `MAGICC7_EMISSIONS_UNITS` instead.
    """
    t = translation
    time, files = t.time, t.input_files
    v = Validator()
    data = _check_emissions(v, emissions, time, halocarbon_species())
    v.raise_if_any()
    _check_aerosol_extension(v, time, data, files)
    v.raise_if_any()
    native = _native(data, t.convention)
    prescribed = prescribed_forcing(time, native, t.parameters, files)
    _check_prescribed(v, prescribed)
    v.raise_if_any()
    return _inputs(t, native, prescribed)


def input_layout(translation: Translation) -> dict[str, tuple[str, GridType]]:
    """Return the unit and grid of each input `translate_inputs` gives."""
    t = translation
    p = t.parameters
    scalar = GridType.Scalar
    out = {
        **{
            child(EMISSIONS, gas): (MAGICC7_EMISSIONS_UNITS[gas], scalar)
            for gas in ("CH4", "N2O", "NOx", "CO", "NMVOC")
        },
        **{
            child(child(EMISSIONS, gas), sector): (MAGICC7_EMISSIONS_UNITS[gas], scalar)
            for gas in ("CO2", "CH4", "NOx", "CO", "NMVOC")
            for sector in SECTORS
        },
        **{
            child(EMISSIONS, s): (emissions_unit(child(EMISSIONS, s)), scalar)
            for s in halocarbon_species()
        },
    }
    groups = _concentration_files(p)
    for group, year in concentration_switch_years(t.time, p).items():
        if year is not None:
            out |= {
                prescribed_input(child(ATMOSPHERIC_CONCENTRATIONS, name)): (
                    CONCENTRATION_UNITS[group],
                    scalar,
                )
                for name, _ in groups[group]
            }
    if nitrogen_parameters(p, t.bugs):
        if p["ncycle_apply_ndep_from_emis"]:
            out |= {
                child(child(EMISSIONS, gas), sector): (
                    MAGICC7_EMISSIONS_UNITS[gas],
                    scalar,
                )
                for gas in ("NOx", "NH3")
                for sector in SECTORS
            }
        else:
            out[NITROGEN_FLUX_DEPOSITION] = ("Gt N/yr", scalar)
        if not p["ncycle_apply_prognostic_nfix"]:
            out[NITROGEN_FLUX_FIXATION] = ("Gt N/yr", scalar)
    out |= {
        child(child(EMISSIONS, gas), sector): (MAGICC7_EMISSIONS_UNITS[gas], scalar)
        for gas in NITRATE_CLOUD_EMISSIONS
        for sector in SECTORS
    }
    out |= {
        child(OPTICAL_THICKNESS, species): ("1", GridType.FourBox)
        for species in OPTICAL_THICKNESS_FILES.values()
    }
    out |= {
        child(ERF, name): ("W/m^2", scalar if name == DUST else GridType.FourBox)
        for name in _PRESCRIBED_FORCING
    }
    return out


def translate_configuration(  # noqa: PLR0913
    time_axis: TimeAxis,
    *,
    natural_emissions: Mapping[str, float],
    parameters: Mapping[str, Any] | None = None,
    input_files: Mapping[str, pr.AerosolHistory] | None = None,
    initial_concentrations: Mapping[str, float] | None = None,
    convention: Convention | str = Convention.RSCM,
    concentration_driven: bool = False,
    bugs: str | Collection[str] = "7.5.3",
) -> tuple[ModelConfig, Translation]:
    """Translate the part of a MAGICC7 run that no scenario's emissions change.

    ``time_axis`` has annual steps starting in `PREINDUSTRIAL_YEAR`.
    ``natural_emissions`` gives the natural CH4 and N2O emissions,
    which MAGICC7 calculates from a scenario's emissions, see `natural_emissions`.
    `translate_inputs` translates each scenario's emissions,
    in the ``convention`` given here.

    ``parameters`` overrides `default_parameters`.
    Concentrations follow MAGICC7's files until ``<gas>_switchfromconc2emis_year``,
    see `prescribed_concentrations`.
    ``concentration_driven`` prescribes them for the whole run,
    for [rscm.magicc.concentration_driven][].
    ``input_files`` replaces the files from `load_inputs`.
    Load them once and pass them to every translation of an ensemble.
    ``initial_concentrations`` overrides `file_initial_concentrations`,
    the concentration files in the first year.
    ``bugs`` names the MAGICC7 release whose known bugs to reproduce,
    or the names from `MAGICC7_BUGS` to reproduce, so ``()`` fixes them all.
    """
    model.check_axis(time_axis)
    time = np.asarray(time_axis.values(), dtype=np.float64)
    given = dict(parameters or {})
    driver = (
        {f"{group}_switchfromconc2emis_year": np.inf for group in CONCENTRATION_UNITS}
        if concentration_driven
        else {}
    )
    p = ChainMap(driver, cast("dict[str, Any]", parameters or {}), default_parameters())
    v = Validator()
    check_parameters(v, given, p, (time[0], time[-1]))
    v.check(
        time[0] == PREINDUSTRIAL_YEAR,
        IssueKind.OUT_OF_RANGE,
        "time_axis",
        f"starts in {time[0]:g}, but must start in {PREINDUSTRIAL_YEAR:g},"
        " MAGICC7's preindustrial reference year, as RSCM measures forcing"
        " from the first year",
    )
    _check_initial_concentrations(
        v, initial_concentrations, _upper(p["core_co2ch4n2o_rfmethod"])
    )
    _check_bugs(v, bugs)
    v.raise_if_any()
    files = dict(input_files) if input_files is not None else _load_checked(v, p)
    _check_files(v, time, p, files)
    v.raise_if_any()
    conc = {
        **file_initial_concentrations(time[0], p, files),
        **(initial_concentrations or {}),
    }
    include = _included(bugs)
    climate = climate_parameters(p, files, time[0], time[-1], bugs)
    if p["out_sealevel"]:
        climate["thermal_expansion"] = {
            "coefficients": list(_thermal_expansion_coefficients(p)),
            "scaling": p["slr_expansion_scaling"],
            "start_year": float(p["slr_expansion_startyear"]),
        }
    if climate["subannual_forcing"]:
        v.finite("file_volcanic_rf", climate["subannual_forcing"]["values"])
    v.raise_if_any()
    agents = forcing_agents(p, time, {}, {})
    permafrost = {"include_permafrost": bool(p["pf_apply"])}
    switch = concentration_switch_years(time, p)
    nitrogen = nitrogen_parameters(p, bugs)
    source = "ncycle" if nitrogen and p["ncycle_apply_cn_initial_values"] else "co2"
    components: dict[str, dict[str, Any]] = {
        "CH4Chemistry": {
            **permafrost,
            **{ours: p[theirs] for ours, theirs in CH4_PARAMETERS.items()},
            "concentration_switch_year": switch["ch4"],
            "include_temperature_feedback": p["ch4_include_tempfeedback"] == 1,
            "include_emissions_feedback": p["ch4_taufeedback_bynoxvocco"] != 0,
            **_natural(natural_emissions, "CH4"),
        },
        "CH4Oxidation": {
            **permafrost,
            "permafrost_fraction": p["pf_co2fromch4oxinatm_fraction"],
            **{ours: p[theirs] for ours, theirs in CH4_LIFETIMES.items()},
            "tg_per_ppb": p["ch4_ppb2tgch4"],
            "mixing_box_size": p["ch4_mixboxsize"],
            **_natural(natural_emissions, "CH4"),
        },
        "N2OChemistry": {
            **{ours: p[theirs] for ours, theirs in N2O_PARAMETERS.items()},
            "concentration_switch_year": switch["n2o"],
            "include_meridional_flux_feedback": p["n2o_use_taustrat_var"] == 1,
            **_natural(natural_emissions, "N2O"),
        },
        "HalocarbonChemistry": {
            **{ours: p[theirs] for ours, theirs in HALOCARBON_PARAMETERS.items()},
            "include_variable_oh_lifetime": p["mhalo_use_tauoh_var"] == 1,
            "include_variable_stratospheric_lifetime": p["mhalo_use_taustrat_var"] == 1,
            "stratospheric_lifetime_sensitivity": p["mhalo_taustrat_sens2meridflux"],
            "fgas_switch_year": switch["fgas"],
            "montreal_gases_switch_year": switch["mhalo"],
            "fgas_forcing_scale": p["rf_fgassum_scale"],
            "montreal_gases_forcing_scale": p["rf_mhalosum_scale"],
            "fgas_regions": {
                "regional_pattern": p["rf_regions_fgas"],
                "lower_lifetime": p["fgas_rf_regionscaling_lowertau"],
                "upper_lifetime": p["fgas_rf_regionscaling_uppertau"],
            },
        },
        "TerrestrialCarbon": {
            **{
                f"{pool}_pool_pi": p[f"{source}_{pool}pool_initial"]
                for pool in ("plant", "detritus", "soil")
            },
            **{
                f"{ours}_temperature_sensitivity": p[f"co2_feedbackfactor_{theirs}"]
                for ours, theirs in TERRESTRIAL_FEEDBACKS.items()
            },
            "include_temperature_feedback": bool(p["co2_tempfeedback_switch"]),
            **{ours: p[theirs] for ours, theirs in TERRESTRIAL_PARAMETERS.items()},
            "npp_pi": p[f"{source}_npp_initial"],
            "nitrogen": nitrogen,
        },
        "OceanCarbon": {
            **{k: p[v] for k, v in OCEAN_CARBON_PARAMETERS.items()},
            "method": _upper(p["oceancc_model"]),
            **permafrost,
            "concentration_switch_year": switch["co2"],
        },
        "CO2Budget": {
            **permafrost,
            "concentration_switch_year": switch["co2"],
            "ocean_end_of_year": True,
        },
        "GHGForcing": {
            **{f"{gas.lower()}_pi": conc[gas] for gas in ("CO2", "CH4", "N2O")},
            **_ghg_method(p),
            "ch4_stratospheric_h2o_fraction": p["ch4_addedstrath2o_percent"],
        },
        "OzoneForcing": ozone_parameters(p),
        "NitrateCloudForcing": nitrate_cloud_parameters(p, files),
        "ForcingAggregation": {
            "agents": agents,
            "efficacy_method": EFFICACY_METHODS[p["rf_efficacy_apply"]],
            "climate": efficacy_climate(climate),
            "summation": _summation(SUMMATION),
            "total_agents": _total_agents(p),
        },
        "ClimateUDEB": climate,
    }
    if permafrost["include_permafrost"]:
        components["Permafrost"] = permafrost_parameters(p)
    if p["out_sealevel"]:
        components["SeaLevelRise"] = {
            "antarctic_discharge": {
                "include_response_overflow": include["antarctic_response_overflow"],
                "include_early_release": include["antarctic_early_release"],
            }
        }
    terrestrial = components["TerrestrialCarbon"]
    initial = {
        **{child(ATMOSPHERIC_CONCENTRATIONS, gas): c for gas, c in conc.items()},
        OCEAN_SURFACE_PARTIAL_PRESSURE_CO2: conc["CO2"],
        CUMULATIVE_CARBON_UPTAKE_OCEAN: 0.0,
        CARBON_POOL_PLANT: terrestrial["plant_pool_pi"],
        CARBON_POOL_DETRITUS: terrestrial["detritus_pool_pi"],
        CARBON_POOL_SOIL: terrestrial["soil_pool_pi"],
    }
    config: ModelConfig = {"components": components, "initial_values": initial}
    # Copies, so later edits to the caller's files or parameters leave inputs unchanged.
    # Merged by items, since `dict(p)` would look up every key the caller passed.
    translation = Translation(
        time_axis,
        copy.deepcopy({k: v for m in reversed(p.maps) for k, v in m.items()}),
        copy.deepcopy(files),
        Convention(convention),
        bugs,
    )
    return config, translation


def _inputs(
    translation: Translation,
    native: Mapping[str, NDArray[np.float64]],
    prescribed: Mapping[str, NDArray[np.float64]],
) -> Inputs:
    t = translation
    time, p, files = t.time, t.parameters, t.input_files
    species = halocarbon_species()
    # In the units MAGICC's components declare, so reading them needs no conversion.
    inputs: Inputs = {
        **{
            child(EMISSIONS, gas): (_total(native, gas), MAGICC7_EMISSIONS_UNITS[gas])
            for gas in ("CH4", "N2O", "NOx", "CO", "NMVOC")
        },
        **{
            child(child(EMISSIONS, gas), sector): (
                native[f"{gas}|{sector}"],
                MAGICC7_EMISSIONS_UNITS[gas],
            )
            for gas in ("CO2", "CH4", "NOx", "CO", "NMVOC")
            for sector in SECTORS
        },
        **{
            child(EMISSIONS, s): (native[s], emissions_unit(child(EMISSIONS, s)))
            for s in species
        },
        **{
            prescribed_input(child(ATMOSPHERIC_CONCENTRATIONS, s)): values
            for s, values in prescribed_concentrations(time, p, files).items()
        },
    }
    if nitrogen_parameters(p, t.bugs):
        inputs |= nitrogen_inputs(time, native, p, files)
    inputs |= nitrate_cloud_inputs(time, native, files)
    inputs |= {child(ERF, name): (v, "W/m^2") for name, v in prescribed.items()}

    return inputs


def v8_fgas_split(config: ModelConfig) -> ModelConfig:
    """Return ``config`` with MAGICC v8's F-gas forcing split.

    Every F-gas follows ``rf_regions_fgas`` normalised globally, whatever its lifetime,
    and the F-gas forcing at the first time bound is zero
    rather than MAGICC7 v7.5.3's forcing over the first step.
    """
    out = copy.deepcopy(config)
    halocarbon = out["components"]["HalocarbonChemistry"]
    halocarbon["fgas_regions"] |= {"lower_lifetime": 0.0, "upper_lifetime": 0.0}
    out["initial_forcing"] = {**out.get("initial_forcing", {}), ERF_F_GASES: [0.0] * 4}
    return out
