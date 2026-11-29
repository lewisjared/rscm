# MAGICC runs

`rscm.magicc` builds two MAGICC models on annual steps.
MAGICC7 runs both from one model with switches.
RSCM keeps them apart, because the concentration-driven model lacks the inverse emissions
of every gas but CH4.

| Model                              | Concentrations                                     | Parity tested |
| ---------------------------------- | -------------------------------------------------- | ------------- |
| `rscm.magicc.emissions_driven`     | From emissions, optionally prescribed until a year | Yes           |
| `rscm.magicc.concentration_driven` | Prescribed for the whole run                       | Yes           |

As in FaIR, building a model is separate from running it.
Each module has `setup_model(config, inputs, time_axis)`, which returns a `rscm.spec.ModelSetup`.
`setup.build()` returns an unrun `Model` and `setup.run()` a run one.
`rscm.spec.run_all` runs many setups in parallel, from either model or from FaIR.
`rscm.magicc.full.from_magicc7` translates MAGICC7's configuration, input files and emissions
into the `config` and `inputs` both models take.

The [coupled MAGICC model](notebooks/magicc_coupled_model.py) tutorial wires the components in by hand.
The [module specifications](modules/README.md) describe each MAGICC7 module and its implementation status.

## Running a MAGICC7 configuration

```python
import numpy as np
from rscm.core import TimeAxis
from rscm.magicc import emissions_driven, full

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

config, inputs = full.from_magicc7(
    time_axis, emissions, parameters={"core_climatesensitivity": 3.0}
)
model = emissions_driven.setup_model(config, inputs, time_axis).run()
timeseries = model.timeseries()
co2 = timeseries["Atmospheric Concentrations|CO2"].values()
temperature = timeseries["Surface Air Temperature Change"].global_mean().values()
results = timeseries.to_dataframe(global_mean=True)
```

`global_mean()` weights the four boxes by the model's grid weights, `prescribed.area_fractions()`.
`to_dataframe` holds every variable, with a `World` row for each four-box variable,
see [Pandas and xarray](interop.md).

The time axis must have annual steps on whole years and start in 1750, MAGICC7's preindustrial reference year.
RSCM measures forcing from the first year's concentrations,
so a run that starts in another year would not match MAGICC7.
The run must end in or after 1766, the year after the last aerosol or land-use forcing file starts,
and no later than the solar forcing file ends, 2500 for the packaged one.
`from_magicc7` rejects any other time axis, stating the years it allows.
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

`run()` returns the `Model` after its last step.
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

The keyword arguments of `from_magicc7` override MAGICC7's setup:

- `parameters` takes MAGICC7 configuration names in lower case, such as `core_climatesensitivity`.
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
`nitrate.efficacy_pattern_year`, which `from_magicc7` sets to `rf_regions_normyear`.
`ForcingAggregation`'s nitrate agent reads it with `pattern_variable`, so each member sets its own.
With the year unset, the build drops `pattern_variable` and the agent keeps its `regional_pattern`.
`initial_forcing` cannot hold the nitrate agent, because its pattern is known only once the run starts.
Like the other agents, the nitrate agent's first forcing comes from `ForcingAggregation`'s initialise hook,
which keeps the agent's `regional_pattern` for its internal efficacy there.
`full.natural_emissions` calculates the natural CH4 and N2O emissions that close MAGICC7's budget.
They are stated parameters of the components, so they can be changed on the configuration.
`N2OChemistryBuilder.natural_emissions_in_balance` instead gives the natural N2O emissions
that hold the starting concentration over the first step, as MAGICC v8 can.

## Validation and exit codes

`from_magicc7` checks the configuration, emissions and input files before it builds anything.
It collects every problem and raises them together as one `rscm.validation.InputValidationError`,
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

The configuration is a plain dict that can be edited before building:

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
config["components"]["ClimateUDEB"]["ecs"] = 2.5
model = emissions_driven.setup_model(config, inputs, time_axis).run()
```

`inputs` maps each prescribed variable to its values and unit, with one value per time bound.
Four-box values have four columns and hemispheric values two.
An input off the time axis raises `ValueError`.

The models carry MAGICC7's feedback lags, `rscm.magicc.model.LAGS`.
So chemistry and the carbon cycle use the temperature and CO2 at the start of each year,
and forcing uses the concentrations at its end.
`rscm.magicc.with_lags(builder)` adds the same lags to a `ModelBuilder` of MAGICC components wired by hand.

## Inspecting a model before building

`setup_model` returns the model as data: its components with the parameters they are built from,
its lags, initial values and prescribed data.
Printing it summarises them and names any input that nothing supplies.

```python
from rscm.magicc import concentration_driven
from rscm.spec import diff

setup = emissions_driven.setup_model(config, inputs, time_axis)
print(setup)
```

```text
MAGICC emissions-driven
  time axis  1750 to 2101, 351 steps
  components (13, in the order added)
    Permafrost           18 parameters
    CH4Chemistry         18 parameters
    ...
    ClimateUDEB          29 parameters
  lags (3)
    Surface Air Temperature Change -> every consumer
    Atmospheric Concentrations|CO2 -> TerrestrialCarbon, OceanCarbon
    Equilibrium Climate Sensitivity -> ForcingAggregation
  prescribed data (126)
    Effective Radiative Forcing            10
    Emissions                              64
    Optical Thickness                      8
    Prescribed Atmospheric Concentrations  44
  missing inputs: none
  initial values: 57 scalar, 1 gridded
```

`setup.spec.components["CO2Budget"].parameters` gives one component's parameters,
and `setup.prescribed_inputs()` lists every input no component produces,
with its unit, its consumers and whether the setup supplies it.
`diff` shows what changes between two setups.
Here the concentration-driven model differs only in its switch years:

```python
print(diff(setup, concentration_driven.setup_model(config, inputs, time_axis)))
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

`setup.build()` returns the unrun model and `setup.run()` the run one.
To change the model, edit the configuration and call `setup_model` again,
because the initial values follow from the parameters and the first year's forcing.

## Emissions-driven model

`rscm.magicc.emissions_driven` couples chemistry, the carbon cycle, permafrost, GHG and ozone forcing,
forcing aggregation with efficacies and regional patterns, and ClimateUDEB with monthly volcanic forcing.
Its module docstring lists the role of each component.

Like MAGICC7's default configuration, `from_magicc7` prescribes the concentrations of CO2,
CH4, N2O and every halocarbon up to 2015 from the packaged input files,
and the model calculates them from emissions afterwards.
`co2_switchfromconc2emis_year` and its `ch4`, `n2o`, `fgas` and `mhalo` counterparts move the switch.
A switch year after the first year must fall within the time axis.
While concentrations are prescribed, the ocean sees CO2 interpolated within the year
and fossil CH4 oxidation scales with the inverse CH4 emissions, as in MAGICC7.
With every switch year at or before the first year, the chain runs from emissions throughout.

## Concentration-driven model

`rscm.magicc.concentration_driven` has the components of the emissions-driven model.
`setup_model` sets every concentration switch year to infinity, whatever the configuration holds,
so CO2, CH4, N2O and every halocarbon follow their prescribed concentrations for the whole run.
The carbon cycle still runs, so land and ocean fluxes and pools follow the prescribed CO2.

```python
from rscm.magicc import concentration_driven

config, inputs = full.from_magicc7(time_axis, emissions, concentration_driven=True)
model = concentration_driven.setup_model(config, inputs, time_axis).run()
```

`CH4Chemistry` writes the anthropogenic CH4 emissions that reproduce the prescribed concentration
as `Inverse Emissions|CH4`, net of any permafrost emissions.
The model calculates no other inverse emissions, so `Net Emissions|CO2` of `CO2Budget`
is the net source the prescribed CO2 implies rather than fossil emissions.
The components still read their emissions inputs:
fossil CO2 spreads short-lived F-gases between the hemispheres,
and NOx, CO and NMVOC drive tropospheric ozone.

## MAGICC7 switches

`from_magicc7` maps these MAGICC7 switches:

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
and `CO2Budget` to feed permafrost emissions back, as `from_magicc7` does.
They then read `Emissions|CH4|Permafrost` and `Emissions|CO2|Permafrost`.

## MAGICC7 bugs

`from_magicc7` reproduces the known bugs of MAGICC7 v7.5.3 by default, so its runs match that release.
`full.MAGICC7_BUGS` names and describes each:

- `unset_lamcalc_error`: LAMCALC reads its first error before setting it.
- `nh3_deposition_counted_twice`: nitrogen deposition from emissions counts industrial NH3 twice
  and leaves out biomass NH3.
- `antarctic_response_overflow`: Antarctic discharge raises the response age to powers in 32-bit integers.
- `antarctic_early_release`: a delayed Antarctic region releases a year of melt before it starts.

`bugs` takes a release in `full.BUG_COMPATIBILITY` or the names to reproduce:

```python
config, inputs = full.from_magicc7(time_axis, emissions, bugs=())  # fix them all
config, inputs = full.from_magicc7(time_axis, emissions, bugs=["unset_lamcalc_error"])
```

The LAMCALC and Antarctic bugs set an `include_*` parameter of the component they affect,
`ClimateUDEB` and `ForcingAggregation` for LAMCALC and `SeaLevelRise` for Antarctic discharge.
The components default to reproducing them too.
The NH3 bug changes the deposition input that `from_magicc7` builds.

## Agreement with MAGICC7

`tests/regression/test_full_run.py` compares both models with MAGICC7 v7.5.3 runs of SSP2-4.5
in every year from 1750 to 2105.
It checks four-box surface air temperature change, the CO2, CH4 and N2O concentrations and total ERF
at a relative tolerance of 1e-9 and an absolute tolerance of 1e-12, set in `tests/regression/full_run.py`.
The tolerance asks for scientific parity rather than bit-for-bit agreement,
but most cases agree to the last bit.
The cases are:

- MAGICC7's default run, which prescribes concentrations until 2015 and includes permafrost.
  This case also checks every halocarbon concentration.
- The emissions-driven run with every switch year at 1750, with and without permafrost.
- The emissions-driven run with nitrogen limitation and deposition from emissions.
  Its nitrogen pool, limitation factor and NPP agree within a relative 1e-4,
  because MAGICC7 writes them only at ASCII precision.
- 15 variants of the emissions-driven run without permafrost,
  each changing one climate, efficacy or method switch.
  `VARIANTS` in `tests/regression/full_run.py` lists them.
- The concentration-driven run, with every switch year after the run and permafrost.
  This case also checks every halocarbon concentration, the land and ocean CO2 fluxes
  and the inverse CH4 emissions.
- 25 members of the AR6 probabilistic ensemble, run like MAGICC7's default run with each member's parameters.
  `AR6_MEMBERS` in `tests/regression/full_run.py` lists them.

In the default, emissions-driven, permafrost and concentration-driven runs,
temperature, concentrations and total ERF match MAGICC7 to the last bit in every year.
So do temperature and concentrations in the nitrogen-limited run.
Seven of the 15 variants also match to the last bit.
The others stay within 7.1e-15 K in temperature and a relative 1.4e-15 in concentrations.
The inverse CH4 emissions agree within 0.2% in the 1750s and to about a relative 1e-6 after.

All 600 members of the AR6 ensemble agree within the tolerance,
with the largest difference a fifth of it.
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
