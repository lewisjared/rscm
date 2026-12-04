r"""
Generate the full emissions-driven MAGICC reference run.

Runs SSP245 with MAGICC7's default configuration, emissions-driven from 1750
for CO2, CH4, N2O and all halocarbons. Permafrost is disabled. Every agent's
forcing is written for all four boxes, so each RSCM component can be checked
against its own MAGICC counterpart as well as the coupled model.

A second run enables permafrost and a third nitrogen limitation with deposition
from emissions. A fourth writes sea level rise,
the variants each change one climate, efficacy, method or run mode switch,
a run prescribes concentrations throughout,
and a last run is the default run extended to 2300.
Their emissions and inputs are unchanged,
so only the variables compared against the coupled model are kept.

Usage (`utils.DEFAULT_MAGICC_ROOT` unless `MAGICC_ROOT` is set):
    uv run --group regression scripts/regression/generate_full_run.py
    uv run --group regression scripts/regression/generate_full_run.py <case> ...

Output:
    tests/regression/data/full_run/01_ssp245_emissions.csv.gz
    tests/regression/data/full_run/01_ssp245_emissions_config.json
    tests/regression/data/full_run/01_ssp245_emissions_parameters.json
    tests/regression/data/full_run/02_ssp245_emissions_permafrost*
    tests/regression/data/full_run/03_ssp245_emissions_nitrogen*
    tests/regression/data/full_run/04_ssp245_emissions_sealevel*
    tests/regression/data/full_run/05_ssp245_default*
    tests/regression/data/full_run/06_ssp245_emissions_<variant>*
    tests/regression/data/full_run/07_ssp245_concentrations*
    tests/regression/data/full_run/08_ssp245_default_2300*
    python/rscm/magicc/data/magicc7/*.gz (the run's forcing input files)
    python/rscm/magicc/data/magicc7/defaults.json (the configuration the chain reads)
"""

import gzip
import json
import shutil
import sys
from dataclasses import replace
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
import pandas as pd
from utils import MAGICC_ROOT, make_config, output_dir, run_magicc_ctx

OUT = output_dir("full_run")

# Variables kept for every box, rather than only for the World.
BOX_VARIABLES = (
    "Surface Temperature",
    "TOTAL_EFFRF",
    "Effective Radiative Forcing|Aerosols|Direct Effect|*|MAGICC *",
    "Effective Radiative Forcing|Aerosols|Direct Effect|Mineral Dust",
    "Effective Radiative Forcing|Aerosols|Indirect Effect",
    "Effective Radiative Forcing|Black Carbon on Snow",
    "Effective Radiative Forcing|Land-use Change",
    "Effective Radiative Forcing|Solar",
    "Effective Radiative Forcing|Tropospheric Ozone",
)

# Variables kept from the reference run, which drives the component tests.
REFERENCE_VARIABLES = (
    *BOX_VARIABLES,
    "Atmospheric Concentrations|*",
    "Emissions|*",
    "Effective Radiative Forcing",
    *(
        f"Effective Radiative Forcing|{agent}"
        for agent in (
            "Aerosols",
            "Anthropogenic",
            "CH4 Oxidation Stratospheric H2O",
            "F-Gases",
            "Greenhouse Gases",
            "Montreal Protocol Halogen Gases",
            "Stratospheric Ozone",
            "Volcanic",
        )
    ),
    "CH4_TAUOH",
    "EESC_CONC",
    "OZDUETOEffective Radiative Forcing|N2O",
    "OZDUETOTEMPERATURE_ERF",
)

CONFIG = make_config(
    startyear=1750,
    endyear=2105,
    core_climatesensitivity=3.0,
    pf_apply=0,
    co2_switchfromconc2emis_year=1750,
    ch4_switchfromconc2emis_year=1750,
    n2o_switchfromconc2emis_year=1750,
    mhalo_switchfromconc2emis_year=1750,
    fgas_switchfromconc2emis_year=1750,
)

PERMAFROST = make_config(
    CONFIG,
    pf_apply=1,
    out_dynamic_vars=["DAT_CO2PF_EMIS", "DAT_CH4PF_EMIS", "DAT_PFTHAWED_AREA"],
)

# Variables kept from the permafrost run.
PERMAFROST_VARIABLES = (
    "Surface Temperature",
    "Atmospheric Concentrations|CO2",
    "Atmospheric Concentrations|CH4",
    "Atmospheric Concentrations|N2O",
    "Effective Radiative Forcing",
    "Effective Radiative Forcing|Volcanic",
    "Net Land to Atmosphere Flux|CO2|Earth System Feedbacks|Permafrost",
    "Net Land to Atmosphere Flux|CH4|Earth System Feedbacks|Permafrost",
    "PFTHAWED_AREA",
)

NITROGEN = make_config(CONFIG, ncycle_apply=1, ncycle_apply_ndep_from_emis=1)

# Variables kept from the nitrogen run.
NITROGEN_VARIABLES = (
    "Surface Temperature",
    "Atmospheric Concentrations|CO2",
    "Atmospheric Concentrations|CH4",
    "Atmospheric Concentrations|N2O",
)

# CARBONCYCLE.OUT columns kept from the nitrogen run, which pymagicc does not read.
NITROGEN_CARBONCYCLE = ("NCYCLE_LIMIT_FACTOR", "NCYCLE_NPOOL", "CURRENT_NPP")

SEALEVEL = make_config(CONFIG, out_sealevel=1)

# Variables kept from the sea level run.
SEALEVEL_VARIABLES = (
    "Surface Temperature",
    "Sea Level Rise",
    *(
        f"SLR_{name}"
        for name in ("EXPANSION", "GL", "GIS_SMB", "GIS_SID", "AIS_SMB", "AIS_SID")
    ),
)

# Diagnostics that MAGICC7 writes only when asked.
DIAGNOSTICS = [
    "DAT_N2O_TAUTOT",
    "DAT_PCO2S_CONC",
    "DAT_CH4_INVERSE_EMMS",
    "DAT_HEATCONTENT_AGGREG_TOTAL",
    "DAT_HEATUPTK_EARTH",
]

# MAGICC7's own default: concentrations prescribed until 2015, and permafrost on.
DEFAULT_SWITCHES = make_config(
    startyear=1750, endyear=2105, core_climatesensitivity=3.0
)
DEFAULT = make_config(DEFAULT_SWITCHES, out_dynamic_vars=DIAGNOSTICS)

# Variables kept from the default run.
DEFAULT_VARIABLES = (
    "Surface Temperature",
    "Atmospheric Concentrations|*",
    "Effective Radiative Forcing",
    "Effective Radiative Forcing|Volcanic",
    "N2O_TAUTOT",
    "PCO2S_CONC",
    "CH4_INVERSE_EMMS",
    "Heat Content|Ocean",
    "Heat Uptake",
)

# Variables kept from each variant.
VARIANT_VARIABLES = (
    "Surface Temperature",
    "Atmospheric Concentrations|CO2",
    "Atmospheric Concentrations|CH4",
    "Atmospheric Concentrations|N2O",
    "Effective Radiative Forcing",
    "Effective Radiative Forcing|Volcanic",
)

# Concentrations prescribed for the whole run, which switches after it ends.
CONCENTRATIONS = make_config(
    DEFAULT,
    **{
        f"{gas}_switchfromconc2emis_year": 2500
        for gas in ("co2", "ch4", "n2o", "mhalo", "fgas")
    },
    out_dynamic_vars=[
        "DAT_CO2_AIR2LAND_FLUX",
        "DAT_CO2_AIR2OCEAN_FLUX",
        *DIAGNOSTICS,
    ],
)

# Variables kept from the concentration-driven run.
CONCENTRATIONS_VARIABLES = (
    *DEFAULT_VARIABLES,
    "Net Atmosphere to Land Flux|CO2",
    "Net Atmosphere to Ocean Flux|CO2",
)

# The default run beyond 500 years, longer than any cap on the ocean flux history.
LONG = make_config(DEFAULT_SWITCHES, endyear=2300)

# Variables kept from the long run, with its emissions after the reference run ends.
LONG_VARIABLES = (*VARIANT_VARIABLES, "Emissions|*")

# Climate, efficacy, method and run mode switches of the emissions run, each alone.
# NONCO2EMISSIONS is left out, as RSCM does not implement it.
VARIANTS = {
    "ecs_1p5": {"core_climatesensitivity": 1.5},
    "ecs_4p5": {"core_climatesensitivity": 4.5},
    "no_upwelling": {"core_initial_upwelling_rate": 0},
    "constant_upwelling": {"core_upwelling_variable_part": 0},
    "cylindrical_ocean": {"core_ocn_depthdependent": 0},
    "constant_diffusivity": {"core_verticaldiff_top_dkdt": 0},
    "no_ground_heat": {"core_landheatcapacity_apply": 0},
    "no_interhemispheric_exchange": {"core_heatxchange_northsouth": 0},
    "constant_feedback": {
        "core_feedback_qsensitivity": 0,
        "core_feedback_cumtsensitivity": 0,
    },
    "no_efficacy": {"rf_efficacy_apply": 0},
    "prescribed_efficacy": {"rf_efficacy_apply": 1},
    "ipcctar": {"core_co2ch4n2o_rfmethod": "IPCCTAR"},
    "gifford_fertilisation": {"co2_fertilization_method": 2.0},
    "respiration_fertscale": {"co2_plantboxresp_fertscale": 0.5},
    "no_carbon_temperature_feedback": {"co2_tempfeedback_switch": 0},
    "hilda_ocean": {"oceancc_model": "HILDA"},
    "bern_2d_ocean": {"oceancc_model": "2D-BERN"},
    **{
        f"runmodus_{mode.lower()}": {"rf_total_runmodus": mode}
        for mode in (
            "ANTHROPOGENIC",
            "NATURAL",
            "CO2",
            "CO2CH4N2O",
            "GHG",
            "AEROSOL",
            "STRATO3",
            "TROPO3",
            "QEXTRA",
        )
    },
}


# Name, configuration, kept variables, CARBONCYCLE.OUT columns
# and whether to write the run's parameters.
# A variant's parameters are the reference run's with its switches.
CASES = (
    ("01_ssp245_emissions", CONFIG, REFERENCE_VARIABLES, (), True),
    ("02_ssp245_emissions_permafrost", PERMAFROST, PERMAFROST_VARIABLES, (), True),
    (
        "03_ssp245_emissions_nitrogen",
        NITROGEN,
        NITROGEN_VARIABLES,
        NITROGEN_CARBONCYCLE,
        True,
    ),
    ("04_ssp245_emissions_sealevel", SEALEVEL, SEALEVEL_VARIABLES, (), True),
    ("05_ssp245_default", DEFAULT, DEFAULT_VARIABLES, (), True),
    (
        "07_ssp245_concentrations",
        CONCENTRATIONS,
        CONCENTRATIONS_VARIABLES,
        (),
        True,
    ),
    ("08_ssp245_default_2300", LONG, LONG_VARIABLES, (), True),
    *(
        (
            f"06_ssp245_emissions_{name}",
            make_config(CONFIG, **switches),
            VARIANT_VARIABLES,
            (),
            False,
        )
        for name, switches in VARIANTS.items()
    ),
)

# MAGICC7 input files behind the forcing that RSCM prescribes.
INPUTS = (
    *(f"HISTSSP_{name}_RF.IN" for name in ("SOXI", "SOXB", "BCI", "BCB", "OCI", "OCB")),
    "HISTSSP_BCSNOW_RF.IN",
    *(
        f"HISTSSP_{name}_OT.IN"
        for name in ("SOXI", "SOXNB", "OCI", "OCB", "OCN", "BCI", "BCB", "SS")
    ),
    "GISS_LANDUSE_RF.IN",
    "SSP245_SOLAR_RF.IN",
    "SSP245_VOLCANIC_RF.MON",
    "NCYCLE_NFIX3.IN",
)


PACKAGE_DATA = Path(__file__).parents[2] / "python/rscm/magicc/data/magicc7"


def default_config() -> dict:
    """MAGICC7's default configuration, as recorded by the default run.

    Keys MAGICC7 overwrites during a run come from its input configuration.
    """
    import f90nml  # noqa: PLC0415

    from rscm.magicc import full  # noqa: PLC0415

    with open(OUT / "05_ssp245_default_parameters.json") as f:
        raw = json.load(f)
    cfg = f90nml.read(MAGICC_ROOT / "run" / "MAGCFG_DEFAULTALL.CFG")["nml_allcfgs"]
    inputs = {key: cfg[key] for key in full.REWRITTEN_PARAMETERS}
    return {**raw["allcfgs"], **raw["outputcfgs"], **inputs}


def concentration_inputs() -> list[str]:
    """Concentration files the default run prescribes before switching to emissions."""
    config = default_config()
    names = [config[f"file_{gas}_conc"] for gas in ("co2", "ch4", "n2o")]
    names += config["fgas_files_conc"] + config["mhalo_files_conc"]
    return [name for name in names if name.strip()]


def copy_inputs() -> None:
    """Copy the forcing and concentration input files, compressed, into the package."""
    for name in (*INPUTS, *concentration_inputs()):
        with (
            open(MAGICC_ROOT / "run" / name, "rb") as src,
            open(PACKAGE_DATA / f"{name}.gz", "wb") as raw,
            gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as dst,
        ):
            shutil.copyfileobj(src, dst)


def _translate(time_axis, emissions, parameters) -> None:
    """Translate the configuration and inputs of a run, reading ``parameters``."""
    from rscm.magicc import full  # noqa: PLC0415
    from rscm.names import Convention  # noqa: PLC0415

    natural = full.natural_emissions(
        time_axis.values(), emissions, parameters, convention=Convention.MAGICC7
    )
    _, translation = full.translate_configuration(
        time_axis,
        natural_emissions=natural,
        parameters=parameters,
        convention=Convention.MAGICC7,
    )
    # The translation holds a plain copy, so record what the inputs read from it too.
    recorded = _Recorder(translation.parameters, used=parameters.used)
    full.translate_inputs(replace(translation, parameters=recorded), emissions)


class _Recorder(dict):
    """A configuration that records the keys read from it."""

    def __init__(self, *args, used: set[str] | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.used: set[str] = set() if used is None else used

    def __getitem__(self, key: str):
        self.used.add(key)
        return super().__getitem__(key)


def write_defaults() -> None:
    """Write the configuration values and 1750 concentrations the full chain reads."""
    from rscm.core import TimeAxis  # noqa: PLC0415
    from rscm.magicc import full  # noqa: PLC0415
    from rscm.names import SECTORS, convert_variable_name  # noqa: PLC0415

    config = default_config()
    data = pd.read_csv(OUT / f"{CASES[0][0]}.csv.gz")
    data = data[data.region == "World"].set_index("variable")
    data.index = data.index.map(convert_variable_name)
    data = data[[c for c in data.columns if c[:4].isdigit()]]
    species = ("CO2", "CH4", "N2O", *full.halocarbon_species())
    concentrations = {
        s: float(data.loc[f"Atmospheric Concentrations|{s}"].iloc[0]) for s in species
    }
    # MAGICC7 reports an F-gas's second-year concentration in its first year.
    files = full.prescribed_concentrations([1750.0, 1751.0], config)
    for s in full.halocarbon_species()[: config["fgas_n"]]:
        concentrations[s] = float(files[s][0][0])
    emissions = {
        **{
            f"{s}|{sector}": data.loc[f"Emissions|{s}|{sector}"].to_numpy()
            for s in full.SECTORAL_EMISSIONS
            for sector in SECTORS
        },
        **{s: data.loc[f"Emissions|{s}"].to_numpy() for s in full.halocarbon_species()},
    }
    time_axis = TimeAxis.from_values(np.array([float(c[:4]) for c in data.columns]))
    defaults = {"parameters": {}, "initial_concentrations": concentrations}
    full._defaults = lambda: defaults
    # Every key is unknown until the defaults are written.
    full.checks.check_parameters = lambda *args: None
    recorder = _Recorder(config)
    for pf_apply, ncycle_apply in ((0, 0), (1, 0), (0, 1)):
        recorder["pf_apply"] = pf_apply
        recorder["ncycle_apply"] = ncycle_apply
        for flag in ("ndep_from_emis", "prognostic_nfix", "cn_initial_values"):
            recorder[f"ncycle_apply_{flag}"] = ncycle_apply
        _translate(time_axis, emissions, recorder)
    # Keys read only with fixed-factor aerosol scaling, per-hemisphere upwelling
    # or IPCCTAR greenhouse gas forcing
    switched = {k: 2 for k in config if k.startswith("rf_") and k.endswith("_apply")}
    switched = {
        k: v
        for k, v in switched.items()
        if k.removesuffix("_apply") + "_factor" in config
    }
    # A plain dict, since copying a ChainMap would read every key
    switched_recorder = _Recorder(
        {
            **config,
            **switched,
            "core_upwell_thresh_oneglobal": 0,
            "out_sealevel": 1,
            "core_co2ch4n2o_rfmethod": "IPCCTAR",
        }
    )
    _translate(time_axis, emissions, switched_recorder)
    used = recorder.used | switched_recorder.used
    assert used < config.keys(), "a copy of the configuration recorded every key"
    parameters = {key: config[key] for key in sorted(used)}
    with open(PACKAGE_DATA / "defaults.json", "w") as f:
        json.dump(
            {
                "parameters": parameters,
                "initial_concentrations": concentrations,
                "unsupported": unsupported_defaults(config),
            },
            f,
            indent=1,
        )
        f.write("\n")


def unsupported_defaults(config: dict) -> dict:
    """MAGICC7's defaults of the unsupported keys, before a run overwrites them."""
    import f90nml  # noqa: PLC0415

    from rscm.magicc import checks  # noqa: PLC0415

    cfg = f90nml.read(MAGICC_ROOT / "run" / "MAGCFG_DEFAULTALL.CFG")["nml_allcfgs"]
    return {
        key: cfg.get(key, config[key])
        for key in sorted(checks.UNSUPPORTED_PARAMETERS)
        if key in config
    }


def read_carboncycle(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    """Read columns of CARBONCYCLE.OUT in the layout of a pymagicc timeseries."""
    lines = path.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith("YEARS"))
    header = lines[start].split()
    rows = [[float(v) for v in line.split()] for line in lines[start + 1 :] if line]
    data = pd.DataFrame(rows, columns=header).set_index("YEARS")
    data = data.loc[1750:2105, list(columns)].T
    data.columns = data.columns.astype(int)
    return data.rename_axis("variable").reset_index().assign(region="World")


def _kept(variable: str, region: str, variables: tuple[str, ...]) -> bool:
    def matches(patterns: tuple[str, ...]) -> bool:
        return any(fnmatchcase(variable, p) for p in patterns)

    return matches(variables) and (region == "World" or matches(BOX_VARIABLES))


def run_case(  # noqa: PLR0913
    name: str,
    config: dict,
    variables: tuple[str, ...],
    carboncycle: tuple[str, ...],
    parameters: bool,
    out: Path = OUT,
) -> None:
    """Run MAGICC with one configuration and write its fixture in ``out``."""
    with run_magicc_ctx() as m:
        # CARBONCYCLE.OUT is only written as ASCII, the rest at full precision
        if carboncycle:
            m.set_output_variables(
                write_ascii=True, write_binary=False, carboncycle=True
            )
            m.run(**config)
            extra = read_carboncycle(Path(m.out_dir) / "CARBONCYCLE.OUT", carboncycle)
        m.set_output_variables(
            write_ascii=False,
            write_binary=True,
            forcing=True,
            concentrations=True,
            emissions=True,
            temperature=True,
            lifetimes=True,
            carboncycle=True,
            parameters=True,
        )
        res = m.run(**config)

    years = range(config["startyear"], config["endyear"] + 1)
    table = res.filter(year=years).timeseries().reset_index()
    rows = zip(table.variable, table.region)
    table = table[[_kept(v, r, variables) for v, r in rows]]
    if carboncycle:
        times = {t.year: t for t in table.columns if hasattr(t, "year")}
        table = pd.concat([table, extra.rename(columns=times)])
    table.to_csv(out / f"{name}.csv.gz", index=False)
    with open(out / f"{name}_config.json", "w") as f:
        json.dump(config, f, indent=2)
    if parameters:
        with open(out / f"{name}_parameters.json", "w") as f:
            json.dump(
                res.metadata["parameters"], f, indent=1, sort_keys=True, default=str
            )
    print(f"Wrote {name} ({len(res.get_unique_meta('variable'))} variables)")


def main() -> None:
    """Run MAGICC for every case and copy the inputs, or only the cases named."""
    names = sys.argv[1:]
    for case in CASES:
        if not names or case[0] in names:
            run_case(*case)
    if not names:
        copy_inputs()
        write_defaults()


if __name__ == "__main__":
    main()
