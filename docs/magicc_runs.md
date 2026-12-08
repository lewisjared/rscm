# MAGICC runs

`rscm.magicc` builds two MAGICC models on annual steps.
MAGICC7 runs both from one model with switches.
RSCM keeps them apart, because the concentration-driven model lacks the inverse emissions
of every gas but CH4.

| Model                              | Concentrations                                     | Parity tested |
| ---------------------------------- | -------------------------------------------------- | ------------- |
| `rscm.magicc.emissions_driven`     | From emissions, optionally prescribed until a year | Yes           |
| `rscm.magicc.concentration_driven` | Prescribed for the whole run                       | Yes           |

`rscm.magicc.magicc7` is the adapter that translates MAGICC7's configuration, input files and emissions
into either model.
`rscm.run_one` runs one configuration and returns the run `Model`.
`rscm.run_ensemble` runs a table of members in several scenarios in parallel,
compiling each model once rather than once per member.
`rscm.magicc.full.translate_configuration` and `translate_inputs` give the same translation
as a plain `config` and `inputs`, see [Configuration and inputs](#configuration-and-inputs).

The [coupled MAGICC model](notebooks/magicc_coupled_model.py) tutorial wires the components in by hand.
The [module specifications](modules/README.md) describe each MAGICC7 module and its implementation status.

## Running a MAGICC7 configuration

```python
import numpy as np

import rscm
from rscm.core import TimeAxis
from rscm.magicc import full, magicc7

years = np.arange(1750.0, 2101.0)
time_axis = TimeAxis.from_values(years)
# A linear ramp stands in for a scenario such as MAGICC7's SSP2-4.5 emissions.
ramp = np.linspace(0.1, 1.0, len(years))
emissions = {
    f"{species}|{sector}": ramp
    for species in full.SECTORAL_EMISSIONS
    for sector in ("Fossil", "Biosphere")
}
emissions |= {species: np.zeros(len(years)) for species in full.halocarbon_species()}

structure = {"time_axis": time_axis, "parameters": {"core_climatesensitivity": 3.0}}
structure["natural_emissions"] = magicc7.natural_emissions(structure, emissions)
model = rscm.run_one(magicc7, structure, emissions, time_axis)
timeseries = model.timeseries()
co2 = timeseries["Atmospheric Concentrations|CO2"].values()
temperature = timeseries["Surface Air Temperature Change"].global_mean().values()
results = timeseries.to_dataframe(global_mean=True)
```

`structure` holds what chooses the model: the keyword arguments of `full.translate_configuration`.
It must hold `time_axis`, although `run_one` takes the time axis as an argument too.
It must also hold `natural_emissions`, the natural CH4 and N2O emissions that close MAGICC7's budget,
which `magicc7.natural_emissions(structure, emissions)` calculates.
Scenarios with the same emissions in MAGICC7's budget years share them,
so `run_ensemble` runs such scenarios with one structure.

`global_mean()` weights the four boxes by the model's grid weights, `prescribed.area_fractions()`.
`to_dataframe` holds every variable, with a `World` row for each four-box variable,
see [Pandas and xarray](interop.md).

The time axis must have annual steps on whole years and start in 1750, MAGICC7's preindustrial reference year.
RSCM measures forcing from the first year's concentrations,
so a run that starts in another year would not match MAGICC7.
The run must end in or after 1766, the year after the last aerosol or land-use forcing file starts,
and no later than the solar forcing file ends, 2500 for the packaged one.
`magicc7.spec` rejects any other time axis, stating the years it allows.
A run that ends before 2019 scales its aerosol and land-use forcing in its last year, as MAGICC7 does.

`emissions` holds one value per year for `"<species>|Fossil"` and `"<species>|Biosphere"`
of each species in `full.SECTORAL_EMISSIONS`, in the units that mapping gives.
These are the gcages units, such as `Mt CO2/yr` and `Mt SO2/yr`.
It also holds one array per halocarbon in `full.halocarbon_species()`, in kt of the gas per year.
`convention=Convention.MAGICC7`, with `Convention` from `rscm.names`,
takes the emissions in the units MAGICC7 reads instead, such as `GtC/yr` and `Mt S/yr`.
Missing, unknown, misshapen or non-finite emissions raise `InputValidationError`,
see [Validation and exit codes](#validation-and-exit-codes).
Emissions are annual mean rates, labelled by the year they start, as MAGICC7 input files are.

The `emissions` keys are species and sector, such as `CO2|Fossil` or `CFC12`,
not RSCM variable names such as `Emissions|CO2|Fossil`.
MAGICC7 and its output files name the sectors `MAGICC Fossil and Industrial` and `MAGICC AFOLU`.
`rscm.names.convert_variable_name` translates those names, and the few species names that differ,
to RSCM's:

```python
from rscm.names import convert_variable_name

convert_variable_name("Emissions|CO2|MAGICC AFOLU")  # "Emissions|CO2|Biosphere"
```

Drop the leading `Emissions|` from the translated name to get the `emissions` key.

`run_one` returns the `Model` after its last step.
Read outputs from `model.timeseries()`.
A CO2, CH4 or N2O concentration that falls to zero or below, such as under large negative emissions,
stops the run with a `RuntimeError` naming the gas and year, where MAGICC7 stops on the NaN forcing it gives.
An ocean or land temperature change above the `ClimateUDEB` `maximum_temperature`, 25 K by default,
stops the run with a `RuntimeError` naming the year.
MAGICC7 caps the temperature there and warns that the run is invalid.
Surface air temperature change and other regional variables are four-box timeseries
in northern ocean, northern land, southern ocean, southern land order.
Their grid weights are always MAGICC7's default land fractions, 42% of the northern hemisphere
and 21% of the southern, as `prescribed.area_fractions()` gives.
Overriding the `ClimateUDEB` land fractions in the configuration does not change them.

The keys of `structure` override MAGICC7's setup:

- `parameters` takes MAGICC7 configuration names in lower case, such as `core_climatesensitivity`.
  `run_one`'s own `parameters` takes the same names for one member, see [Ensembles](#ensembles).
  `full.default_parameters()` gives MAGICC7 v7.5.3's defaults for every name the translation reads.
  A name that is neither read nor known to MAGICC7 is rejected, with the closest known name as a hint.
  A MAGICC7 name for a feature RSCM lacks is rejected when its value would change the run.
- `initial_concentrations` overrides the concentrations the run starts from.
  As in MAGICC7 these are the concentration files' values in the first year,
  which `full.file_initial_concentrations()` gives.
  A gas the translation does not track, or a negative or non-finite value, is rejected.
  With the default OLBL forcing, so are CO2 below 180 ppm, CH4 below 340 ppb and N2O below 200 ppb,
  the lowest concentrations its formulae are fitted to (Etminan et al. 2016).
  With IPCCTAR, only CO2, CH4 or N2O that is not positive is rejected.
  A very low initial CO2 can then warm past `maximum_temperature`, which stops the run.
- `input_files` replaces the input files that `full.load_inputs` reads.
  Load them once and pass them to every translation of an ensemble.
- `concentration_driven=True` prescribes every concentration for the whole run,
  for the concentration-driven model.
- `bugs` chooses the MAGICC7 bugs to reproduce, see [MAGICC7 bugs](#magicc7-bugs).
- `convention` chooses the units of the emissions.

The forcing MAGICC7 prescribes before the run comes from `rscm.magicc.prescribed`
and MAGICC7's input files packaged in `rscm.magicc`.
This covers direct aerosols, black carbon on snow, land-use albedo, solar and volcanic forcing.
`full.prescribed_forcing` returns the four-box ERF of each of these agents before efficacies.
The direct SOx, BC and OC, mineral dust, land-use and BC on snow ERF it returns are unscaled.
`ForcingAggregation` scales them with each agent's `scale` or `harmonisation`,
so changing those on the built configuration needs no new translation.
It also holds land-use and dust forcing after `constant_after_year`,
spreads global dust forcing with `spreading_pattern`,
and takes BC on snow relative to 1750 with `relative_to_year`.
The regional patterns MAGICC7 takes from these agents' forcing in `rf_regions_normyear`
come from `pattern_terms` in `ForcingAggregation` too.

Nitrate and cloud albedo forcing come from the `NitrateCloudForcing` component instead.
It reads the emissions and the optical thickness of each cloud-active species,
which `full.nitrate_cloud_inputs` gives on the time axis.
Its parameters hold the nitrate and cloud factors, harmonisation targets, weights and patterns,
so these also follow a change on the built configuration.
The component also writes nitrate's efficacy pattern from its forcing in
`nitrate.efficacy_pattern_year`, which the translation sets to `rf_regions_normyear`.
`ForcingAggregation`'s nitrate agent reads it with `pattern_variable`, so each member sets its own.
With the year unset, the build drops `pattern_variable` and the agent keeps its `regional_pattern`.
`initial_forcing` cannot hold the nitrate agent, because its pattern is known only once the run starts.
Like the other agents, the nitrate agent's first forcing comes from `ForcingAggregation`'s initialise hook,
which keeps the agent's `regional_pattern` for its internal efficacy there.
`full.natural_emissions` calculates the natural CH4 and N2O emissions that close MAGICC7's budget.
They are stated parameters of the components, so they can be changed on the configuration.
`N2OChemistryBuilder.natural_emissions_in_balance` instead gives the natural N2O emissions
that hold the starting concentration over the first step, as MAGICC v8 can.

## Ensembles

`rscm.run_ensemble` runs every member of a table in every scenario, on one thread pool.
The table is a mapping from column name to one value per member, or a `pandas.DataFrame`.

```python
import pandas as pd

members = pd.DataFrame({"core_climatesensitivity": [2.0, 3.0, 4.5]})
result = rscm.run_ensemble(
    magicc7,
    structure,
    {"ramp": emissions},
    members,
    ["Surface Air Temperature Change", "Atmospheric Concentrations|CO2"],
    time_axis,
)
temperature = result.to_xarray().sel(variable="Surface Air Temperature Change")
```

`to_xarray()` returns a `DataArray` with `scenario`, `member`, `variable` and `time` dimensions,
and a `unit` coordinate on `variable`.
A four-box output, such as surface air temperature change, is its global mean.
A member that fails holds NaN, and `result.errors` names its scenario, member and error.
`result.rscm_version` and `result.adapter` record what produced the run,
here `"rscm.magicc.magicc7"`, and the `DataArray` carries both as attrs.

`run_ensemble` sorts the columns by the parameters of `magicc7.parameters(magicc7.spec(structure))`:

- A Structure parameter, such as `pf_apply` or `co2_switchfromconc2emis_year`, chooses the model.
  Its values are merged into `structure` by name, and members are grouped by them.
- A column of text that is not a parameter, such as `oceancc_model`, groups the members too.
  It still goes to `magicc7.patches`, which checks it against the group's model.
- Every other column goes to `magicc7.patches`, which rejects a name it does not take.

Each group compiles one model and prepares each scenario once, and `result.groups` counts them.
`magicc7.spec` takes each key of `magicc7.AR6_STRUCTURE_KEYS` and each `<group>_switchfromconc2emis_year`
as a key of `structure`, which is how a group's values reach it.
With more than one group, an error from `magicc7.patches` numbers the member within its group,
not within the table.

`run_one` takes one row of such a table as `parameters`, and sorts its columns the same way.
So an AR6 member's configuration runs as it is,
or the configurations of the AR6 drawnset make a table with one row per member:

<!-- docs-test: skip (needs the AR6 drawnset file, which is not public) -->
```python
import json

with open("0fd0f62-derived-metrics-id-f023edb-drawnset.json") as f:
    configurations = json.load(f)["configurations"]
configs = [{k.lower(): v for k, v in c["nml_allcfgs"].items()} for c in configurations]

model = rscm.run_one(magicc7, structure, emissions, time_axis, parameters=configs[0])
table = {key: [config[key] for config in configs] for key in configs[0]}
result = rscm.run_ensemble(
    magicc7, structure, {"ramp": emissions}, table, ["Surface Air Temperature Change"], time_axis
)
```

All 600 AR6 members share one model, so `result.groups` is 1.
`magicc7.parameters` lists what a member can set, as `magicc7.AR6_KEYS` names them.
A list key, such as `slr_expansion_params`, gives one parameter per element, named `<key>[<index>]`.

## Validation and exit codes

`magicc7.spec` and `magicc7.inputs` check the configuration, emissions and input files
before anything is built.
They collect every problem and raise them together as one `rscm.validation.InputValidationError`,
a `ValueError` whose `issues` name the kind, location and reason of each.
Its `exit_code` follows BSD `sysexits.h`, from the first issue:

| Kind           | Exit code | Rejects                                                                                                   |
| -------------- | --------- | --------------------------------------------------------------------------------------------------------- |
| `unknown-key`  | 78        | A configuration name MAGICC7 does not have, or an emissions or initial concentration name RSCM does not track |
| `missing`      | 78        | An absent emissions series, input file or concentration file needed before its switch year               |
| `unsupported`  | 69        | A MAGICC7 switch or value for a feature RSCM lacks, such as `oceancc_model = "BOXDIFF"`                   |
| `non-finite`   | 65        | NaN or infinity in emissions, initial concentrations, concentration files or the prescribed forcing      |
| `out-of-range` | 65        | Negative concentrations, initial concentrations below the fitted range, a run not starting in 1750 or ending too early, a non-positive climate sensitivity, depth or lifetime, or an all-zero pattern |
| `shape`        | 65        | Emissions not one per year, a pattern without four boxes, or a file that ends before the years it covers |

`rscm.magicc.checks` holds the classification of every MAGICC7 configuration name RSCM does not read.
`IGNORED_PARAMETERS` lists those with no effect on RSCM's outputs, such as output switches,
with the reason for each.
`UNSUPPORTED_PARAMETERS` lists those RSCM lacks, with the values each rejects.
Most reject only a value other than MAGICC7's default,
so a full MAGICC7 configuration dump passes unchanged.

Like MAGICC7, the translation moves feedback start years and harmonisation years outside the run
onto its first or last year.

## Configuration and inputs

`magicc7.spec` builds on `full.translate_configuration`, which returns the translation as plain data.
It takes the keys of a structure as keyword arguments and returns a `config` and a `Translation`.
`full.translate_inputs(translation, emissions)` gives the `inputs`,
and `full.input_layout(translation)` the unit and grid of each one.
The configuration is a dict that can be edited before building:

- `components` maps each component name, such as `"TerrestrialCarbon"`, to its Rust parameters.
  A model rejects a configuration that lacks one of its `COMPONENTS`
  or names a component outside `COMPONENTS` and `OPTIONAL_COMPONENTS`.
  `Permafrost` and `SeaLevelRise` are optional.
- `initial_values` holds the value at the first time bound of each state variable.
  `ClimateUDEB`'s temperatures and ocean heat content start at zero.
- `initial_forcing`, optional, holds the forcing of `ForcingAggregation` agents at the first time bound.
  The build configures it as the initial value of the agent's variables.
  A summed agent's forcing goes to its first variable and its own variable, and its others start at zero.
  Initialise hooks set the rest when each member is built:
  - `HalocarbonChemistry` starts the four-box F-gas forcing of each species and in total
    from its value over the first step, as MAGICC7 does.
    It solves its first step after CH4Chemistry and Permafrost.
  - `ForcingAggregation` aggregates each agent's first forcing, or zero, into the first total
    and efficacy-adjusted ERF.
  - `ClimateUDEB` sets the first heat uptake from the first total ERF.

  So the first forcing follows the configuration and parameters each member is built from.
  `full.v8_fgas_split` switches to MAGICC v8's split instead:
  every F-gas follows `rf_regions_fgas`, and the F-gas forcing starts from zero.

```python
from rscm.magicc import emissions_driven, model

config, translation = full.translate_configuration(
    time_axis,
    natural_emissions=structure["natural_emissions"],
    parameters={"core_climatesensitivity": 3.0},
)
config["components"]["ClimateUDEB"]["ecs"] = 2.5
inputs = full.translate_inputs(translation, emissions)
spec = emissions_driven.spec(config, full.input_layout(translation))
prescribed = model.prescribe(spec, inputs, time_axis)
```

`rscm.run_one` takes an adapter, so run the edited spec through a template:

```python
from rscm.core import PrescribedLayout
from rscm.spec import collection

data = collection(prescribed)
template = spec.compile(time_axis, PrescribedLayout.of(data))
edited = template.instantiate(template.prepare(data))
edited.run()
```

A MAGICC7 parameter in `magicc7.parameters` needs no edit, because each member patches it in.
`parameters={"core_climatesensitivity": 2.5}` in `run_one` sets the `ecs` of `ClimateUDEB`
and `ForcingAggregation`, the fields `magicc7.ECS_TARGETS` lists.

`inputs` maps each prescribed variable to its values and unit, with one value per time bound.
Four-box values have four columns and hemispheric values two.
An input off the time axis raises `ValueError`.

The models carry MAGICC7's feedback lags, `rscm.magicc.model.LAGS`.
So chemistry and the carbon cycle use the temperature and CO2 at the start of each year,
and forcing uses the concentrations at its end.
`rscm.magicc.with_lags(builder)` adds the same lags to a `ModelBuilder` of MAGICC components wired by hand.

## Inspecting a model before building

A spec is the model as data: its components with the parameters they are built from,
its lags and its initial values.
`spec.describe()` summarises them.

```python
spec = magicc7.spec(structure)
print(spec.describe())
```

```text
MAGICC emissions-driven
  components (13, in the order added)
    Permafrost           18 parameters
    CH4Chemistry         18 parameters
    ...
    ClimateUDEB          28 parameters
  lags (3)
    Surface Air Temperature Change -> every consumer
    Atmospheric Concentrations|CO2 -> TerrestrialCarbon, OceanCarbon
    Equilibrium Climate Sensitivity -> ForcingAggregation
  initial values: 52 scalar, 0 gridded
```

`spec.components["CO2Budget"].parameters` gives one component's parameters,
and `spec.builder(time_axis).prescribed_inputs()` lists every input no component produces,
with its unit and its consumers.
`spec.diff(other)` shows what changes between two specs.
Here the concentration-driven model differs only in its switch years:

```python
print(spec.diff(magicc7.spec({**structure, "concentration_driven": True})))
```

```text
MAGICC emissions-driven -> MAGICC concentration-driven
  ~ CH4Chemistry.concentration_switch_year: 2015.0 -> inf
  ~ N2OChemistry.concentration_switch_year: 2015.0 -> inf
  ~ HalocarbonChemistry.fgas_switch_year: 2015.0 -> inf
  ~ HalocarbonChemistry.montreal_gases_switch_year: 2015.0 -> inf
  ~ OceanCarbon.concentration_switch_year: 2015.0 -> inf
  ~ CO2Budget.concentration_switch_year: 2015.0 -> inf
```

To change the model, change the structure or the configuration and build the spec again,
because the initial values follow from the parameters and the first year's forcing.

## Emissions-driven model

`rscm.magicc.emissions_driven` couples chemistry, the carbon cycle, permafrost, GHG and ozone forcing,
forcing aggregation with efficacies and regional patterns, and ClimateUDEB with monthly volcanic forcing.
Its module docstring lists the role of each component.

Like MAGICC7's default configuration, the translation prescribes the concentrations of CO2,
CH4, N2O and every halocarbon up to 2015 from the packaged input files,
and the model calculates them from emissions afterwards.
`co2_switchfromconc2emis_year` and its `ch4`, `n2o`, `fgas` and `mhalo` counterparts move the switch.
A switch year after the first year must fall within the time axis.
While concentrations are prescribed, the ocean sees CO2 interpolated within the year
and fossil CH4 oxidation scales with the inverse CH4 emissions, as in MAGICC7.
With every switch year at or before the first year, the chain runs from emissions throughout.

## Concentration-driven model

`rscm.magicc.concentration_driven` has the components of the emissions-driven model.
It sets every concentration switch year to infinity, whatever the configuration holds,
so CO2, CH4, N2O and every halocarbon follow their prescribed concentrations for the whole run.
The carbon cycle still runs, so land and ocean fluxes and pools follow the prescribed CO2.

```python
structure = {"time_axis": time_axis, "concentration_driven": True}
structure["natural_emissions"] = magicc7.natural_emissions(structure, emissions)
model = rscm.run_one(magicc7, structure, emissions, time_axis)
```

`CH4Chemistry` writes the anthropogenic CH4 emissions that balance the prescribed concentration change
against the year's sink as `Inverse Emissions|CH4`, net of any permafrost emissions.
The model calculates no other inverse emissions, so `Net Emissions|CO2` of `CO2Budget`
is the net source the prescribed CO2 implies rather than fossil emissions.
The components still read their emissions inputs:
fossil CO2 spreads short-lived F-gases between the hemispheres,
and NOx, CO and NMVOC drive tropospheric ozone.

## MAGICC7 switches

The translation maps these MAGICC7 switches:

- `core_co2ch4n2o_rfmethod` selects the GHG forcing formulas:
  OLBL (after Etminan et al., 2016, the default) or IPCCTAR (from the IPCC Third Assessment Report).
  With IPCCTAR it applies no rapid adjustment, because MAGICC7 ignores `core_rfrapidadjust_*` there,
  and reads `ch4_radeff_wm2perppb` and `n2o_radeff_wm2perppb`.
- `co2_fertilization_method` and `co2_plantboxresp_fertscale` set CO2 fertilisation.
- `co2_feedbackfactor_*` and `co2_tempfeedback_switch` set the carbon cycle temperature feedbacks.
- `co2_plantboxresp_method` must be 2, the only respiration method implemented.
  Other values are rejected as unsupported.
- `oceancc_model` selects the ocean carbon IRF: 3D-GFDL (the default), 2D-BERN or HILDA.
  BOXDIFF is rejected as unsupported.
- The `ch4_*`, `n2o_*` and `mhalo_*` lifetime, feedback and meridional flux parameters
  set `CH4Chemistry`, `CH4Oxidation`, `N2OChemistry` and `HalocarbonChemistry`.
  The `fgas_*` lifetime switches must agree with their `mhalo_*` counterparts,
  because RSCM shares one setting between both groups.
- `rf_efficacy_apply` sets how efficacies apply, including to the monthly volcanic forcing.
  `full.EFFICACY_METHODS` maps its 0, 1 and 2 to the `none`, `unit` and `ar6` efficacy methods.
  With 1, forcing is divided by each agent's internal efficacy and efficacies are ignored,
  as in MAGICC7.
- `rf_<agent>_apply` sets how each prescribed aerosol, albedo and cloud forcing scales:
  1 harmonises it to `rf_<agent>_wm2` in `rf_<agent>_yr`, and 2 scales it by `rf_<agent>_factor`.
  The AR6 ensemble uses 2.
- `rf_fgassum_scale` and `rf_mhalosum_scale` scale the ERF of every F-gas and Montreal Protocol gas.
- `pf_apply=0` leaves `Permafrost` out of the configuration.
  MAGICC7 enables it by default.
- `ncycle_apply=1` limits NPP by nitrogen, reading fixation from MAGICC7's packaged `NCYCLE_NFIX3.IN`.
  `ncycle_apply_ndep_from_emis=1` adds deposition from NOx and NH3.
- `out_sealevel=1` adds `SeaLevelRise` and thermal expansion in `ClimateUDEB`.
  As in MAGICC7, a non-blank `file_slr_thexp_params` replaces `slr_expansion_params`,
  and `slr_expansion_scaling` scales the result.
  `full.THERMAL_EXPANSION_FILES` lists the files RSCM knows.

With `Permafrost`, set `include_permafrost` on `CH4Chemistry`, `CH4Oxidation`, `OceanCarbon`
and `CO2Budget` to feed permafrost emissions back, as the translation does.
They then read `Emissions|CH4|Permafrost` and `Emissions|CO2|Permafrost`.

## MAGICC7 bugs

The translation reproduces the known bugs of MAGICC7 v7.5.3 by default, so its runs match that release.
`full.MAGICC7_BUGS` names and describes each:

- `unset_lamcalc_error`: LAMCALC reads its first error before setting it.
- `nh3_deposition_counted_twice`: nitrogen deposition from emissions counts industrial NH3 twice
  and leaves out biomass NH3.
- `antarctic_response_overflow`: Antarctic discharge raises the response age to powers in 32-bit integers.
- `antarctic_early_release`: a delayed Antarctic region releases a year of melt before it starts.

The `bugs` key of `structure` takes a release in `full.BUG_COMPATIBILITY` or the names to reproduce:

```python
structure = {"time_axis": time_axis, "bugs": ()}  # fix them all
structure = {"time_axis": time_axis, "bugs": ["unset_lamcalc_error"]}
```

Add `natural_emissions` to the structure as in [the first run](#running-a-magicc7-configuration).

The LAMCALC and Antarctic bugs set an `include_*` parameter of the component they affect,
`ClimateUDEB` and `ForcingAggregation` for LAMCALC and `SeaLevelRise` for Antarctic discharge.
The components default to reproducing them too.
The NH3 bug changes the deposition input that the translation builds.

## Agreement with MAGICC7

`tests/regression/test_full_run.py` compares both models with MAGICC7 v7.5.3 runs of SSP2-4.5
in every year from 1750 to 2105.
It checks four-box surface air temperature change, the CO2, CH4 and N2O concentrations and total ERF
to the last bit, so any change in rounding fails it.
This holds on x86-64 Linux with FMA, which CI runs on, because glibc there rounds exp and pow
as MAGICC7's binary does.
On other hosts about one call in a thousand rounds differently,
so `tests/regression/full_run.py` relaxes the check to a relative 1e-9 and an absolute 1e-12.
The cases are:

- MAGICC7's default run, which prescribes concentrations until 2015 and includes permafrost.
  This case also checks every halocarbon concentration and the MAGICC7 heat content and heat uptake.
- The emissions-driven run with every switch year at 1750, with and without permafrost.
- The emissions-driven run with nitrogen limitation and deposition from emissions.
  Its nitrogen pool, limitation factor and NPP agree within a relative 1e-7,
  because MAGICC7 writes them only at ASCII precision.
- 17 variants of the emissions-driven run without permafrost,
  each changing one climate, efficacy, method or ocean carbon switch.
  `VARIANTS` in `tests/regression/full_run.py` lists them.
- The concentration-driven run, with every switch year after the run and permafrost.
  This case also checks every halocarbon concentration, the land and ocean CO2 fluxes,
  the inverse CH4 emissions and the MAGICC7 heat content and heat uptake.
- 28 members of the AR6 probabilistic ensemble, run like MAGICC7's default run with each member's parameters.
  `AR6_MEMBERS` in `tests/regression/full_run.py` lists them.
  Members 85, 243 and 371 refreeze permafrost completely, which amplifies any last-bit difference
  to about 1e-6 K, so they also catch rounding changes on hosts that use the relaxed check.

In the default, emissions-driven, permafrost and concentration-driven runs,
temperature, concentrations and total ERF match MAGICC7 to the last bit in every year.
So do temperature and concentrations in the nitrogen-limited run.
All 17 variants match to the last bit in temperature and CO2 concentration.
In the default and concentration-driven runs,
`MAGICC7 Ocean Heat Content` matches to the last bit in every year but the last,
and `MAGICC7 Heat Uptake` in every year but the last two,
where MAGICC7 copies the third-last year's ocean heat uptake.
The ERF subtotals agree within a relative 1e-13, because RSCM sums them in a different order.
The concentration-driven land CO2 flux agrees within 1e-12 GtC/yr,
because RSCM takes it as the change in pools of about 500 GtC.
The inverse CH4 emissions agree within 0.2% in the 1750s and to about a relative 1e-6 after.

Run locally against the MAGICC7 binary, all 600 members of the AR6 ensemble match MAGICC7's temperature,
concentrations and permafrost emissions to the last bit in every year.
The test suite checks the 28 members above, because the binary and the AR6 parameter sets are not public.
With both installed,
`scripts/regression/generate_ar6_ensemble.py --members all` writes the whole ensemble to check.

The bisection on the nitrogen pool makes the nitrogen-limited run chaotic in MAGICC7 too:
a 1e-13 relative change in one year's emissions moves CO2 by 0.03 ppm.

The same file also drives single components with MAGICC7's own inputs,
so a difference points at that component alone.
`tests/regression/test_sea_level.py` checks each sea level contribution of the `out_sealevel=1` run.
Only SSP2-4.5 and these configurations have a reference run.
Other scenarios use the same code without a MAGICC7 comparison.

Run the tests with:

```sh
make build-dev
uv run pytest tests/test_magicc_model.py tests/test_magicc_full.py tests/test_magicc_prescribed.py \
    tests/regression/test_full_run.py tests/regression/test_sea_level.py
```
