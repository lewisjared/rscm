"""MAGICC7 as an [Adapter][rscm.spec.Adapter].

`spec` translates a MAGICC7 configuration once,
so one compiled template serves every scenario.
`inputs` translates one scenario's emissions,
and `parameters` names what a member's patch can change.
`patches` makes every member's patch from a table of MAGICC7 parameters,
such as AR6's calibrated drawnset.

>>> structure = {"time_axis": time_axis, "parameters": {"core_climatesensitivity": 3.0}}
>>> structure["natural_emissions"] = magicc7.natural_emissions(structure, emissions)
>>> spec = magicc7.spec(structure)
>>> prescribed = magicc7.inputs(spec, emissions)
>>> data = rscm.spec.collection(prescribed)
>>> template = spec.compile(time_axis, PrescribedLayout.of(data))
>>> patch = magicc7.parameters(spec).patch(template, {"core_climatesensitivity": 4.0})
>>> model = template.instantiate(template.prepare(data), patch)

`parameters` declares the keys in `AR6_KEYS`.
Some set nothing in an AR6 member, so they have no targets and `patches` drops them:

- ``slr_expansion_params`` and ``slr_expansion_scaling``, as sea level is off.
- ``rf_<agent>_wm2``, as each ``rf_<agent>_apply`` is 2, which scales by the factor.
- ``rf_regions_seasalt``, which MAGICC7 never reads.
"""

from __future__ import annotations

from collections import ChainMap, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any

import numpy as np

from rscm.core import Parameter, ParameterKind, ParameterSpace, Patch
from rscm.magicc import concentration_driven, emissions_driven, full, model
from rscm.names import (
    CARBON_POOL_DETRITUS,
    CARBON_POOL_PLANT,
    CARBON_POOL_SOIL,
    ERF,
    Convention,
)
from rscm.spec import ComponentSpec, ModelSpec
from rscm.validation import InputValidationError, Issue, Validator

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import pandas as pd
    from numpy.typing import ArrayLike, NDArray

    from rscm.core import PatchTable, Template
    from rscm.spec import Prescribed

__all__ = [
    "AR6_KEYS",
    "AR6_STRUCTURE_KEYS",
    "ECS_TARGETS",
    "STRUCTURE_KEYS",
    "MAGICC7Spec",
    "inputs",
    "natural_emissions",
    "parameters",
    "patches",
    "spec",
]

STRUCTURE_KEYS = (
    "time_axis",
    "parameters",
    "input_files",
    "initial_concentrations",
    "convention",
    "concentration_driven",
    "bugs",
    "natural_emissions",
)
"""Keys a structure can hold.

They are the arguments of `rscm.magicc.full.translate_configuration`.
"""

ECS_TARGETS = (
    ("ClimateUDEB", "/parameters/ecs"),
    ("ForcingAggregation", "/parameters/climate/ecs"),
)
"""The fields ``core_climatesensitivity`` sets."""

AR6_KEYS = tuple(
    """
    startyear endyear core_climatesensitivity co2_detrituspool_initial
    co2_feedbackfactor_detritus co2_feedbackfactor_npp
    co2_feedbackfactor_respiration co2_feedbackfactor_soil co2_fertilization_factor
    co2_fertilization_factor2 co2_fertilization_method
    co2_fraction_deforest_detritus co2_fraction_deforest_plant
    co2_fraction_detritus_2_soil co2_fraction_npp_2_detritus
    co2_fraction_npp_2_plant co2_fraction_plant_2_detritus co2_npp_initial
    co2_plantboxresp_fertscale co2_plantboxresp_method co2_plantpool_initial
    co2_respiration_initial co2_soilpool_initial ncycle_apply
    oceancc_scale_gasxchange oceancc_scale_impulseresponse oceancc_tempfeedback
    pf_apply pf_nbands pf_meltingtemp_max pf_meltingtemp_min
    pf_ms_thawfreeze_percperk_rate pf_peat_thawfreeze_percperk_rate
    pf_ms_thawfreeze_exp_temp pf_peat_thawfreeze_exp_temp pf_arctic_amplification
    pf_tsoilannualcycle_ampl pf_ms_aerob_decomp_turnovertime pf_q10_ms_aerob_alpha
    pf_q10_ms_anaerob_alpha pf_q10_peat_aerob_alpha pf_q10_peat_anaerob_alpha
    pf_q10_temp1 pf_q10_temp2 pf_soilwater_m pf_soilwater_offset pf_soilwater_minw
    pf_decomprate_peat_over_ms_ratio pf_decomprate_anaerob_over_aerob_ratio
    pf_ms_anaerob_initial_areafraction pf_ms_anaerob_max_areafraction
    pf_ms_anaerob_moistsens pf_peat_anaerob_initial_areafraction
    pf_peat_anaerob_max_areafraction pf_peat_anaerob_moistsens
    pf_ms_ch4oxidisation_fraction pf_peat_ch4oxidisation_fraction pf_tot_pool
    pf_minsoil_southern_poolfraction pf_minsoil_northern_poolfraction
    pf_zonal_pooldistr slr_expansion_scaling oceancc_model ch4_addedstrath2o_percent
    cloud_bci2bcb_soluble_ratio cloud_weight_bc cloud_weight_no3 cloud_weight_oc
    cloud_weight_sox cloud_weight_ss core_amplify_ocn2land_heatxchng
    core_feedback_cumtsensitivity core_feedback_qsensitivity
    core_heatxchange_landground core_heatxchange_landocean
    core_heatxchange_northsouth core_initial_upwelling_rate core_olbl_ch4_a3
    core_olbl_ch4_b3 core_olbl_ch4_d3 core_olbl_co2_a1 core_olbl_co2_b1
    core_olbl_co2_c1 core_olbl_co2_d1 core_olbl_n2o_a2 core_olbl_n2o_b2
    core_olbl_n2o_c2 core_olbl_n2o_d2 core_polarsinkwater_tempratio
    core_rfrapidadjust_ch4 core_rfrapidadjust_co2 core_rlo
    core_tempadjust_ocn2atm_alpha core_tempadjust_ocn2atm_gamma
    core_upwelling_variable_part core_upwell_thresh_temp_nh core_verticaldiffusivity
    core_verticaldiffusivity_min core_verticaldiff_top_dkdt ozdueton2o_radeff
    ozduetotemperature_scale rf_bci_dir_wm2 rf_bcsnow_albedo_wm2
    rf_cloud_albedo_aer_wm2 rf_efficacy_aer_dir rf_efficacy_bc rf_efficacy_bcsnow
    rf_efficacy_ch4oxstrath2o rf_efficacy_cloud_albedo rf_efficacy_fgas
    rf_efficacy_landuse rf_efficacy_mhalo rf_efficacy_n2o rf_efficacy_no3
    rf_efficacy_oc rf_efficacy_solar rf_efficacy_sox rf_efficacy_stratoz
    rf_efficacy_tropoz rf_efficacy_volc rf_fgassum_scale rf_landuse_albedo_wm2
    rf_mhalosum_scale rf_mineraldust_dir_wm2 rf_nh3n_emis rf_no3t_dir_wm2
    rf_no3_burden2ot_exp rf_no3_lambdaso2 rf_no3_preindot rf_noxn_emis
    rf_oci_dir_wm2 rf_solar_scale rf_soxi_dir_wm2 rf_volcanic_scale
    sox_natural_emissions stratoz_clexpon stratoz_o3scale tropoz_ozch4 tropoz_ozco
    tropoz_oznox tropoz_ozvoc tropoz_radeff_wm2perdu rf_bci_dir_apply
    rf_bci_dir_factor rf_bcsnow_albedo_apply rf_bcsnow_albedo_factor
    rf_cloud_albedo_aer_apply rf_cloud_albedo_aer_factor rf_landuse_albedo_apply
    rf_landuse_albedo_factor rf_mineraldust_dir_apply rf_mineraldust_dir_factor
    rf_no3t_dir_apply rf_no3t_dir_factor rf_soxi_dir_apply rf_soxi_dir_factor
    rf_oci_dir_apply rf_oci_dir_factor slr_expansion_params rf_regions_cloud_albedo
    rf_regions_dust rf_regions_no3 rf_regions_seasalt rf_regions_stratoz
    rf_regions_tropoz
    """.split()
)
"""The MAGICC7 keys of each AR6 member's configuration."""

AR6_STRUCTURE_KEYS = (
    "startyear",
    "endyear",
    "co2_plantboxresp_method",
    "ncycle_apply",
    "pf_apply",
    "oceancc_model",
    *(f"rf_{agent}_apply" for agent in full.SCALED_AGENTS),
)
"""`AR6_KEYS` that choose the spec, so `parameters` makes them Structure parameters.

``oceancc_model`` names a method rather than a number, so it is not a parameter,
but `patches` checks it as one.
"""

_TEXT_KEYS = ("oceancc_model", "rf_total_runmodus")

_STRUCTURE_PARAMETERS = frozenset(
    {
        *AR6_STRUCTURE_KEYS,
        "rf_total_runmodus",
        *(f"{group}_switchfromconc2emis_year" for group in full.CONCENTRATION_UNITS),
    }
)

_POOLS = {
    "plant": CARBON_POOL_PLANT,
    "detritus": CARBON_POOL_DETRITUS,
    "soil": CARBON_POOL_SOIL,
}

_PATTERN_KEYS = {"nitrate": "no3", "cloud_albedo": "cloud_albedo"}

_AGENT_KEYS = {
    **full.CALCULATED_AGENTS,
    "Ozone|Tropospheric": "tropoz",
    **full.PRESCRIBED_AGENTS,
    full.BIOMASS: "aer_dir",
}

_OZONE_PARAMETERS = {
    "stratoz_o3scale": "stratospheric_o3_scale",
    "stratoz_clexpon": "stratospheric_cl_exponent",
    "stratoz_threshold_year": "stratospheric_reference_year",
    "tropoz_radeff_wm2perdu": "tropospheric_ozone_radiative_efficiency",
    "tropoz_ozch4": "tropospheric_ozone_ch4_sensitivity",
    "tropoz_oznox": "tropospheric_ozone_nox_sensitivity",
    "tropoz_ozco": "tropospheric_ozone_co_sensitivity",
    "tropoz_ozvoc": "tropospheric_ozone_nmvoc_sensitivity",
    "ozdueton2o_radeff": "n2o_ozone_radiative_efficiency",
    "ozduetotemperature_scale": "temperature_scale",
}

_PERMAFROST_PARAMETERS = {
    "pf_nbands": "n_bands",
    "pf_meltingtemp_min": "minimum_melting_temperature",
    "pf_meltingtemp_max": "maximum_melting_temperature",
    "pf_arctic_amplification": "arctic_amplification",
    "pf_tsoilannualcycle_ampl": "soil_annual_cycle_amplitude",
    "pf_ms_aerob_decomp_turnovertime": "aerobic_turnover_time",
    "pf_decomprate_anaerob_over_aerob_ratio": "anaerobic_decomposition_ratio",
    "pf_q10_temp1": "q10_temperature1",
    "pf_q10_temp2": "q10_temperature2",
    "pf_soilwater_m": "soil_water_slope",
    "pf_soilwater_offset": "soil_water_offset",
    "pf_soilwater_minw": "minimum_soil_water",
    "pf_tot_pool": "total_pool",
    "pf_minsoil_southern_poolfraction": "mineral_soil_fraction_south",
    "pf_minsoil_northern_poolfraction": "mineral_soil_fraction_north",
    "pf_zonal_pooldistr": "zonal_pool_distribution",
    "pf_decomprate_peat_over_ms_ratio": "peat/decomposition_ratio",
    **{
        f"pf_{theirs}": f"{ours}/{field}"
        for ours, soil in (("mineral_soil", "ms"), ("peat", "peat"))
        for field, theirs in {
            "thaw_rate": f"{soil}_thawfreeze_percperk_rate",
            "thaw_exponent": f"{soil}_thawfreeze_exp_temp",
            "q10_aerobic_alpha": f"q10_{soil}_aerob_alpha",
            "q10_anaerobic_alpha": f"q10_{soil}_anaerob_alpha",
            "initial_anaerobic_fraction": f"{soil}_anaerob_initial_areafraction",
            "maximum_anaerobic_fraction": f"{soil}_anaerob_max_areafraction",
            "anaerobic_moisture_sensitivity": f"{soil}_anaerob_moistsens",
            "ch4_oxidation_fraction": f"{soil}_ch4oxidisation_fraction",
        }.items()
    },
}

_NITRATE_CLOUD_PARAMETERS = {
    "sox_natural_emissions": "natural_sox_emissions",
    "rf_noxn_emis": "nitrate/natural_nox_emissions",
    "rf_nh3n_emis": "nitrate/natural_nh3_emissions",
    "rf_no3_lambdaso2": "nitrate/lambda_so2",
    "rf_no3_preindburden": "nitrate/burden_pi",
    "rf_no3_preindot": "nitrate/optical_thickness_pi",
    "rf_no3_burden2ot_exp": "nitrate/burden_to_optical_thickness_exponent",
    "cloud_weight_no3": "cloud_albedo/weights/nitrate",
    **{
        f"cloud_weight_{full.CLOUD_WEIGHT_KEYS.get(s, s)}": f"cloud_albedo/weights/{s}"
        for s in full.CLOUD_SPECIES
    },
    "cloud_bci2bcb_soluble_ratio": "cloud_albedo/bci_soluble_ratio",
}


@dataclass(frozen=True)
class MAGICC7Spec(ModelSpec):
    """A MAGICC spec with the MAGICC7 configuration it was translated from."""

    translation: full.Translation = field(kw_only=True)
    """The resolved MAGICC7 parameters, input files and time axis."""


def natural_emissions(
    structure: Mapping[str, Any], emissions: Mapping[str, ArrayLike]
) -> dict[str, float]:
    """Return the natural CH4 and N2O emissions MAGICC7 calculates from ``emissions``.

    They close the budget over MAGICC7's budget years,
    so scenarios that share those years' emissions share them, and their spec.
    Store them as ``structure["natural_emissions"]``.
    """
    time_axis = _required(structure, "time_axis")
    p = ChainMap(dict(structure.get("parameters") or {}), full.default_parameters())
    files = structure.get("input_files")
    return full.natural_emissions(
        np.asarray(time_axis.values(), dtype=np.float64),
        emissions,
        p,
        dict(files) if files is not None else full.load_inputs(p),
        structure.get("convention", Convention.RSCM),
    )


def spec(structure: Mapping[str, Any]) -> MAGICC7Spec:
    """Return the spec of the MAGICC model a MAGICC7 configuration describes.

    ``structure`` holds the arguments of `rscm.magicc.full.translate_configuration`,
    with ``time_axis`` required
    and ``natural_emissions`` from `natural_emissions`.
    ``concentration_driven`` chooses [rscm.magicc.concentration_driven][].
    A key of `AR6_STRUCTURE_KEYS`, ``rf_total_runmodus``
    or a ``<group>_switchfromconc2emis_year``
    replaces that MAGICC7 parameter, as `rscm.run_ensemble` sets a group's values.

    Raises `ValueError` for a missing or unknown key,
    and `InputValidationError` for an invalid configuration.
    """
    choices = {k: v for k, v in structure.items() if k in _STRUCTURE_PARAMETERS}
    unknown = sorted(set(structure) - set(STRUCTURE_KEYS) - set(choices))
    if unknown:
        msg = f"structure has unknown keys: {', '.join(unknown)}"
        raise ValueError(msg)
    _required(structure, "time_axis")
    natural = _required(structure, "natural_emissions")
    kwargs = {
        k: v
        for k, v in structure.items()
        if k != "natural_emissions" and k not in choices
    }
    if choices:
        kwargs["parameters"] = {**(structure.get("parameters") or {}), **choices}
    config, translation = full.translate_configuration(
        **kwargs, natural_emissions=natural
    )
    driven = (
        concentration_driven
        if structure.get("concentration_driven", False)
        else emissions_driven
    )
    base = driven.spec(config, full.input_layout(translation))
    return MAGICC7Spec(
        **{f.name: getattr(base, f.name) for f in fields(ModelSpec)},
        translation=translation,
    )


def inputs(spec: ModelSpec, scenario: Mapping[str, ArrayLike]) -> dict[str, Prescribed]:
    """Return the prescribed series of a scenario's emissions on the spec's time axis.

    ``scenario`` holds the emissions as `rscm.magicc.full.translate_inputs` takes them,
    in the spec's convention.
    Raises `InputValidationError` for invalid emissions or inputs off the axis.
    """
    translation = _translation(spec)
    raw = full.translate_inputs(translation, scenario)
    return model.prescribe(spec, raw, translation.time_axis)


def parameters(spec: ModelSpec) -> ParameterSpace:
    """Return the parameters a member of ``spec`` can set, by MAGICC7 name.

    Every key in `AR6_KEYS` the spec has but ``oceancc_model`` is declared,
    those in `AR6_STRUCTURE_KEYS` as Structure parameters and the others as Value.
    So is each ``<group>_switchfromconc2emis_year``, a Structure parameter
    as it chooses the prescribed concentrations.
    A list key gives one parameter per element, named ``<key>[<index>]``.
    Defaults are the spec's values.
    A key that sets nothing under the spec's switches has no targets.
    """
    translation = _translation(spec)
    p = translation.parameters
    run = {"startyear": translation.time[0], "endyear": translation.time[-1]}
    targets = _targets(spec)
    initial = _initial_values(p)
    out = []
    for key in AR6_KEYS:
        if key in _TEXT_KEYS:
            continue
        kind = (
            ParameterKind.Structure
            if key in AR6_STRUCTURE_KEYS
            else ParameterKind.Value
        )
        value = run.get(key, p.get(key))
        if value is None:
            continue
        elements = (
            {f"{key}[{i}]": v for i, v in enumerate(value)}
            if isinstance(value, list | tuple | np.ndarray)
            else {key: value}
        )
        out += [
            Parameter(
                name,
                kind,
                float(default),
                targets=targets.get(name, ()),
                initial_values=initial.get(name, ()),
            )
            for name, default in elements.items()
        ]
    for group in full.CONCENTRATION_UNITS:
        name = f"{group}_switchfromconc2emis_year"
        out.append(Parameter(name, ParameterKind.Structure, float(p[name])))
    return ParameterSpace(out)


def patches(
    spec: ModelSpec,
    template: Template,
    table: Mapping[str, Sequence[Any] | ArrayLike] | pd.DataFrame,
) -> list[Patch] | PatchTable:
    """Return one patch per member from a table of MAGICC7 parameters.

    The patches are a `PatchTable`, made only as each member runs,
    unless no column sets anything.

    ``table`` maps each MAGICC7 key to one value per member, a list key to one list
    per member, or is a `pandas.DataFrame` with a column per key.
    Keys without targets are dropped, as are keys in `AR6_KEYS` the spec lacks.

    Raises `ValueError` for a key `parameters` does not declare,
    and naming the member and key for a Structure value that differs from the spec's.
    Raises `InputValidationError` naming each member's invalid values,
    checked as `spec` checks the configuration.
    """
    space = parameters(spec)
    translation = _translation(spec)
    columns = _columns(table)
    n = _members(columns)
    names = {key: _names(space, key) for key in columns if key not in _TEXT_KEYS}
    if not n:
        return []
    # The table builds on the thread pool, without the GIL, while the checks run.
    with ThreadPoolExecutor(1) as executor:
        built = executor.submit(_patch_table, space, template, columns, names, n)
        _check_members(translation, columns)
        _check_structure(space, translation, columns)
        return built.result()


def _patch_table(
    space: ParameterSpace,
    template: Template,
    columns: Mapping[str, list[Any]],
    names: Mapping[str, list[str]],
    n: int,
) -> list[Patch] | PatchTable:
    values: dict[str, NDArray[np.float64]] = {}
    for key, split in names.items():
        values |= _split(key, columns[key], split)
    used = {
        name: column
        for name, column in values.items()
        if (parameter := space.get(name)) is not None
        and (parameter.targets or parameter.initial_values)
    }
    if not used:
        return [Patch() for _ in range(n)]
    return space.patch_table(template, used)


def _columns(
    table: Mapping[str, Sequence[Any] | ArrayLike] | pd.DataFrame,
) -> dict[str, list[Any]]:
    frame: Any = table
    keys = frame.columns if hasattr(frame, "columns") else frame.keys()
    return {
        str(key): (
            frame[key].tolist() if hasattr(frame[key], "tolist") else list(frame[key])
        )
        for key in keys
    }


def _members(columns: Mapping[str, list[Any]]) -> int:
    lengths = {len(column) for column in columns.values()}
    if len(lengths) > 1:
        msg = f"the table's columns differ in length: {sorted(lengths)}"
        raise ValueError(msg)
    return lengths.pop() if lengths else 0


def _names(space: ParameterSpace, key: str) -> list[str]:
    """Return the parameters a MAGICC7 key gives, one per element of a list key."""
    if key in space:
        return [key]
    names = [name for name in space.names() if name.startswith(f"{key}[")]
    if not names and key not in AR6_KEYS:
        msg = f"{key!r} is not a parameter of the spec"
        raise ValueError(msg)
    return names


def _split(
    key: str, column: list[Any], names: list[str]
) -> dict[str, NDArray[np.float64]]:
    """Return the column of each parameter in ``names`` from a MAGICC7 key's column."""
    if names == [key]:
        return {key: np.asarray(column, dtype=np.float64)}
    array = np.asarray(column, dtype=np.float64).reshape(len(column), -1)
    if names and array.shape[1] != len(names):
        msg = f"{key!r} needs {len(names)} values per member"
        raise ValueError(msg)
    return {name: array[:, i] for i, name in enumerate(names)}


def _check_structure(
    space: ParameterSpace,
    translation: full.Translation,
    columns: Mapping[str, list[Any]],
) -> None:
    for key, column in columns.items():
        parameter = space.get(key)
        if key in _TEXT_KEYS:
            expected: Any = full._upper(translation.parameters[key])
            differs = [full._upper(v) != expected for v in column]
        elif parameter is not None and parameter.kind == ParameterKind.Structure:
            expected = parameter.default
            differs = [float(v) != expected for v in column]
        else:
            continue
        if any(differs):
            member = differs.index(True)
            msg = (
                f"member {member}: {key} is {column[member]!r}, but the spec has"
                f" {expected!r}, so it needs its own spec"
            )
            raise ValueError(msg)


def _check_members(
    translation: full.Translation, columns: Mapping[str, list[Any]]
) -> None:
    run = (float(translation.time[0]), float(translation.time[-1]))
    resolved = dict(translation.parameters)
    issues = []
    suspects = full.suspect_members(columns, resolved, run)
    for member in np.flatnonzero(suspects).tolist():
        given = {key: column[member] for key, column in columns.items()}
        v = Validator()
        full.check_parameters(v, given, ChainMap(given, resolved), run)
        issues += [
            Issue(i.kind, f"member {member} {i.location}", i.message) for i in v.issues
        ]
    if issues:
        raise InputValidationError(issues)


@dataclass
class _Targets:
    """The fields each parameter sets in a spec's components, collected by name."""

    parameters: Mapping[str, Any]
    components: Mapping[str, ComponentSpec]
    out: dict[str, list[tuple[str, str]]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def add(self, name: str, label: str, path: str) -> None:
        if label in self.components:
            self.out[name].append((label, f"/parameters/{path}"))

    def add_list(self, key: str, label: str, path: str) -> None:
        for i in range(len(self.parameters[key])):
            self.add(f"{key}[{i}]", label, f"{path}/{i}")

    def add_scaling(self, key: str, label: str, path: str) -> None:
        """Add the field ``rf_<key>_apply`` scales ``path`` with."""
        if full.SCALING_APPLY[self.parameters[f"rf_{key}_apply"]] == "factor":
            self.add(f"rf_{key}_factor", label, f"{path}/scale")
        else:
            self.add(f"rf_{key}_wm2", label, f"{path}/harmonisation/target")


def _targets(spec: ModelSpec) -> dict[str, list[tuple[str, str]]]:
    t = _Targets(_translation(spec).parameters, spec.components)
    _carbon_targets(t)
    _climate_targets(t)
    _forcing_targets(t)
    _agent_targets(t)
    return t.out


def _carbon_targets(t: _Targets) -> None:
    source = "co2" if _initial_values(t.parameters) else "ncycle"
    terrestrial = {
        **full.TERRESTRIAL_PARAMETERS,
        **{
            f"{ours}_temperature_sensitivity": f"co2_feedbackfactor_{theirs}"
            for ours, theirs in full.TERRESTRIAL_FEEDBACKS.items()
        },
        **{f"{pool}_pool_pi": f"{source}_{pool}pool_initial" for pool in _POOLS},
        "npp_pi": f"{source}_npp_initial",
    }
    for ours, theirs in terrestrial.items():
        t.add(theirs, "TerrestrialCarbon", ours)
    for ours, theirs in full.OCEAN_CARBON_PARAMETERS.items():
        if ours != "method":
            t.add(theirs, "OceanCarbon", ours)
    for theirs, ours in _PERMAFROST_PARAMETERS.items():
        t.add(theirs, "Permafrost", ours)


def _climate_targets(t: _Targets) -> None:
    p = t.parameters
    copied = t.components["ForcingAggregation"].parameters["climate"]
    for ours, theirs in full.CLIMATE_PARAMETERS.items():
        if isinstance(p[theirs], list | tuple):
            continue
        t.add(theirs, "ClimateUDEB", ours)
        if ours in copied:
            t.add(theirs, "ForcingAggregation", f"climate/{ours}")
    if t.components["ClimateUDEB"].parameters["subannual_forcing"]:
        t.add("rf_volcanic_scale", "ClimateUDEB", "subannual_forcing/scale")
        if _efficacies(p):
            t.add("rf_efficacy_volc", "ClimateUDEB", "subannual_forcing/efficacy")
    if "thermal_expansion" in t.components["ClimateUDEB"].parameters:
        t.add("slr_expansion_scaling", "ClimateUDEB", "thermal_expansion/scaling")
        if not str(p["file_slr_thexp_params"]).strip():
            t.add_list(
                "slr_expansion_params", "ClimateUDEB", "thermal_expansion/coefficients"
            )


def _forcing_targets(t: _Targets) -> None:
    if full._upper(t.parameters["core_co2ch4n2o_rfmethod"]) == "OLBL":
        for gas, coefficients in full.OLBL_COEFFICIENTS.items():
            for c in coefficients:
                t.add(f"core_olbl_{gas}_{c}", "GHGForcing", f"olbl_{gas}_{c}")
            t.add(f"core_rfrapidadjust_{gas}", "GHGForcing", f"adjust_{gas}")
    t.add("ch4_addedstrath2o_percent", "GHGForcing", "ch4_stratospheric_h2o_fraction")
    t.add("rf_fgassum_scale", "HalocarbonChemistry", "fgas_forcing_scale")
    t.add("rf_mhalosum_scale", "HalocarbonChemistry", "montreal_gases_forcing_scale")
    for theirs, ours in _OZONE_PARAMETERS.items():
        t.add(theirs, "OzoneForcing", ours)
    t.add_list(
        "rf_regions_tropoz",
        "OzoneForcing",
        "tropospheric_ozone_regions/regional_pattern",
    )
    for theirs, ours in _NITRATE_CLOUD_PARAMETERS.items():
        t.add(theirs, "NitrateCloudForcing", ours)
    for key, group in (("no3t_dir", "nitrate"), ("cloud_albedo_aer", "cloud_albedo")):
        t.add_scaling(key, "NitrateCloudForcing", group)
        t.add_list(
            f"rf_regions_{_PATTERN_KEYS[group]}",
            "NitrateCloudForcing",
            f"{group}/regional_pattern",
        )


def _agent_targets(t: _Targets) -> None:
    p = t.parameters
    label = "ForcingAggregation"
    for index, agent in enumerate(t.components[label].parameters["agents"]):
        name = agent["variable"].removeprefix(f"{ERF}|")
        path = f"agents/{index}"
        key = _AGENT_KEYS.get(name)
        if key is not None and _efficacies(p) and f"rf_efficacy_{key}" in p:
            t.add(f"rf_efficacy_{key}", label, f"{path}/efficacy")
        if key is not None and f"rf_regions_{key}" in p:
            t.add_list(f"rf_regions_{key}", label, f"{path}/regional_pattern")
        if name == full.DUST:
            t.add_list("rf_regions_dust", label, f"{path}/spreading_pattern")
        scale = full.AGENT_SCALES.get(name)
        if scale is not None and scale in p:
            t.add(scale, label, f"{path}/scale")
        elif scale is not None:
            t.add_scaling(scale.removeprefix("rf_"), label, path)


def _efficacies(parameters: Mapping[str, Any]) -> bool:
    """Return whether agents' efficacies apply, as only the AR6 method reads them."""
    return full.EFFICACY_METHODS[parameters["rf_efficacy_apply"]] == "ar6"


def _initial_values(parameters: Mapping[str, Any]) -> dict[str, list[str]]:
    """Return the carbon pools each parameter starts, unless nitrogen starts them."""
    p = parameters
    if full.nitrogen_parameters(p) is not None and p["ncycle_apply_cn_initial_values"]:
        return {}
    return {f"co2_{pool}pool_initial": [name] for pool, name in _POOLS.items()}


def _required(structure: Mapping[str, Any], key: str) -> Any:
    if key not in structure:
        hint = ", see magicc7.natural_emissions" if key == "natural_emissions" else ""
        msg = f"structure has no {key!r}{hint}"
        raise ValueError(msg)
    return structure[key]


def _translation(spec: ModelSpec) -> full.Translation:
    if not isinstance(spec, MAGICC7Spec):
        msg = f"expected a spec from magicc7.spec, not {type(spec).__name__}"
        raise TypeError(msg)
    return spec.translation
