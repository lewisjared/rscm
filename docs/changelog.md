## rscm 0.11.0 (2026-12-13)

### ⚠️ Breaking Changes ⚠️

- `rscm.magicc.magicc7.patches` returns a `PatchTable` rather than a list,
  and an adapter's `patches` may return either.
  A `PatchTable` has a length and can be indexed and iterated, but cannot be extended or sliced. ([#311](https://github.com/lewisjared/rscm/pull/311))
- `ClimateUDEB` rejected `temperature_adjustment_alpha` below 1 and a positive `temperature_adjustment_gamma`,
  as MAGICC7 does. ([#312](https://github.com/lewisjared/rscm/pull/312))
- A record of a model with `ClimateUDEB` saved before this release no longer restores,
  because its state lacks the MAGICC7 heat content baselines that `MAGICC7 Heat Uptake` differences against.
  Rerun the model to make a new record. ([#320](https://github.com/lewisjared/rscm/pull/320))

### Features

- Added `rscm.core.PatchTable`, members of an ensemble as rows of parameter values,
  patched only as each runs.
  `ParameterSpace.patch_table` makes one, checking every row up front,
  and `rscm.core.run_ensemble` takes it in place of a list of patches,
  so an ensemble no longer holds every member's patch at once. ([#311](https://github.com/lewisjared/rscm/pull/311))
- `rscm.run_ensemble` and `rscm.core.run_ensemble` take `share_history`, off by default.
  Each member then runs the steps every scenario's prescribed data agrees on once,
  and continues each scenario from there.
  The results are bit-identical to running each scenario on its own,
  unless a component reads prescribed data more than a step ahead,
  its initialise hook reads data past the shared steps,
  or its state holds a NaN or infinity in a field without `rscm_core::non_finite`.
  For the AR6 ensemble over 10 SSP scenarios, this took about 60% less CPU. ([#314](https://github.com/lewisjared/rscm/pull/314))
- The MAGICC7 translation now supports `rf_total_runmodus` run modes other than `ALL`, apart from `NONCO2EMISSIONS`.
  `ForcingAggregation` gained `total_agents`, which selects the agents in the total forcing
  while the reported subtotals still count every agent.
  See [forcing aggregation](modules/module_07b_rf_aggregation.md#run-modes). ([#319](https://github.com/lewisjared/rscm/pull/319))
- `ClimateUDEB` now writes `MAGICC7 Ocean Heat Content` and `MAGICC7 Heat Uptake`,
  MAGICC7's definitions of ocean heat content and heat uptake,
  so they compare with MAGICC7's `Heat Content|Ocean` and `Heat Uptake` directly.
  `Ocean Heat Content` and `Heat Uptake` are unchanged. ([#320](https://github.com/lewisjared/rscm/pull/320))
- Added `EnsembleResult.rscm_version` and `EnsembleResult.adapter`,
  which record the rscm version and the adapter that ran an ensemble.
  `EnsembleResult.to_xarray()` and the dataset from `rscm.fair.run_ensemble` carry both
  as the attrs `rscm_version` and `adapter`. ([#322](https://github.com/lewisjared/rscm/pull/322))

### Improvements

- Sped up calibration and large ensembles.

  - `ParameterSpace.patches` and `rscm.calibrate.Runner` serialise each patched component once per table
    instead of once per member.
  - `EnsembleSampler` stops each run at the target's last observation,
    because its likelihood reads nothing later.
    MCMC on MAGICC7 took about 25% less CPU per posterior evaluation, with identical chains.
  - `PointEstimator`'s random search runs its samples on the runner's threads in batches,
    instead of one model at a time.
  - `rscm.run_ensemble` holds about 0.3 kB per member for the members' parameters,
    instead of about 320 kB of patches,
    so a 4000-member AR6 ensemble peaked at 0.28 GB instead of 1.57 GB.
  - `EnsembleSampler` no longer starts threads beyond the runner's `n_threads`,
    and `rscm.run_ensemble` without `n_threads` reuses the shared thread pool.
  - `rscm.run_ensemble` runs every group of members on the thread pool at once,
    instead of one group after another.
  - `magicc7.patches` checks its members while their patch table builds,
    and the checks are faster, so 600 AR6 members take 0.35 s instead of 0.68 s.

  ([#311](https://github.com/lewisjared/rscm/pull/311))
- `rscm.run_ensemble` gave NaN for an output that a group's structure does not store,
  so members with and without permafrost could run in one call. ([#312](https://github.com/lewisjared/rscm/pull/312))
- Sped up MAGICC7 runs by about 35%, with bit-identical results.
  The ocean carbon convolution adds each new flux into running sums instead of re-summing the whole history every substep,
  and release builds use link-time optimisation. ([#314](https://github.com/lewisjared/rscm/pull/314))
- Sped up checking the parameters of a MAGICC7 ensemble in `magicc7.patches`, which `rscm.run_ensemble` calls.
  Members are checked a column at a time, so 600 AR6 members take about 5 ms rather than 0.2 s.
  The issues reported are unchanged. ([#315](https://github.com/lewisjared/rscm/pull/315))
- Python components no longer copy every input's history each step.
  Their input windows now read values from the model's storage when accessed,
  so the cost of a step no longer grows with the length of the run. ([#317](https://github.com/lewisjared/rscm/pull/317))

### Bug Fixes

- The MAGICC7 components now match MAGICC v7.5.3 to the last bit
  in temperature, concentrations and permafrost emissions,
  for all 600 AR6 members and wide samples of parameters around them.

  - Removed land carbon floors that MAGICC7 does not have:
    the 1 year detritus turnover floor, the zero floors on the detritus, soil and no-feedback pools,
    and the 0.1 fertilisation floor.
    Members with a short detritus turnover time or heavy deforestation moved by up to 2.8 K.
  - Applied the volcanic forcing scale before the efficacy, as MAGICC7 does.
    Since #227 every run differed in the last bits, and 19 AR6 members by up to 1.7e-6 K.
  - Reproduced MAGICC7's rounding in the HILDA and 2D-BERN ocean impulse responses,
    the Gifford fertilisation factor, the sigmoid fertilisation offset,
    the rescaled soil fraction and the permafrost band pools.

  ([#312](https://github.com/lewisjared/rscm/pull/312))
- `Lifetime|N2O` and `Inverse Emissions|CH4` now match MAGICC7 to the last bit while concentrations are prescribed,
  and `Ocean Surface Partial Pressure|CO2` does from the second year.
  The N2O lifetime follows the prescribed concentration,
  and the CH4 inverse emissions balance the concentration change against the year's sink. ([#316](https://github.com/lewisjared/rscm/pull/316))
- Fixed Ctrl-C during `Model.run`, `run_models` and `run_ensemble`, which now stop within about 50 ms instead of after every member has finished. ([#318](https://github.com/lewisjared/rscm/pull/318))

### Improved Documentation

- Removed references to deleted MAGICC functions and components from the module status page,
  fixed the install instructions in the crate READMEs and stated which AR6 members the test suite checks.
  Added a test that runs the Python snippets in the getting started, MAGICC, FaIR and interop pages,
  apart from five that need inputs the pages do not build. ([#323](https://github.com/lewisjared/rscm/pull/323))


## rscm 0.10.0 (2026-12-01)

### ⚠️ Breaking Changes ⚠️

- `TimeseriesCollection.get_timeseries_by_name`, `get_four_box_timeseries_by_name`
  and `get_hemispheric_timeseries_by_name` raise `TypeError` for a variable on another grid
  instead of returning `None`.
  Index the collection, `collection[name]`, to get a series on any grid.

  The grids' `region_names()` use MAGICC7's output labels, which `rscm.interop` writes:
  `World` for the scalar grid,
  `World|Northern Hemisphere` and `World|Southern Hemisphere` for the hemispheric grid,
  and `World|Northern Hemisphere|Ocean`, `World|Northern Hemisphere|Land`, `World|Southern Hemisphere|Ocean`
  and `World|Southern Hemisphere|Land` for the four-box grid. ([#242](https://github.com/lewisjared/rscm/pull/242))
- Moved MAGICC7 preparation that depends on parameters from the MAGICC7 translation into the components,
  so a parameter changed on a built spec or configuration takes effect without translating again.

  - `ClimateUDEB`'s `subannual_forcing` gained `regional_pattern_years` and `initial_erf_2xco2`.
    It derives the regional pattern from the scaled forcing and, when `internal_efficacy` is unset,
    the first-years internal efficacy from LAMCALC.
    `rscm.magicc.prescribed.volcanic_pattern` and `rscm.magicc.prescribed.solar` were removed.
  - `ClimateUDEB`'s `upwelling_threshold_temperature_sh` is optional,
    and follows the northern threshold when unset.
  - `ForcingAgent` gained `scale`, a factor on the input before the efficacy.
    `rscm.magicc.full.translate_configuration` sets it to `rf_solar_scale` for solar forcing,
    so the `Effective Radiative Forcing|Solar` input is now unscaled.
    Solar inputs saved by rscm 0.9 or earlier are already scaled and would be scaled twice,
    so regenerate them.
  - `CH4Oxidation` takes `soil_lifetime`, `stratospheric_lifetime` and `tropospheric_cl_lifetime`
    in place of `non_oh_lifetime`.
    `HalocarbonChemistry` takes `initial_ch4_lifetime` and the three `ch4_*_lifetime` parameters
    in place of `initial_ch4_oh_lifetime`.
  - `CH4Oxidation` sets its initial CH4 burdens itself unless the configuration sets them.
    Configured fossil, biosphere or permafrost burdens are taken out of the natural burden.
  - `TerrestrialCarbon` gained `include_temperature_feedback`, which `co2_tempfeedback_switch` sets.
  - Feedback start years outside the run are no longer moved into it,
    because the components already treat them as the run's first or last year.

  ([#244](https://github.com/lewisjared/rscm/pull/244))
- The MAGICC7 translation no longer runs a two-year model to set the F-gas forcing at the first time bound.
  It is now calculated from HalocarbonChemistry's first step when the model is built,
  so it follows parameters changed on the configuration.
  Configurations no longer carry an F-gas entry in `initial_forcing`.

  With `ncycle_apply_ndep_from_emis`, `TerrestrialCarbon` now calculates nitrogen deposition
  from the NOx and NH3 emissions through its new `nitrogen.deposition_from_emissions` parameters.
  `rscm.magicc.full.nitrogen_inputs` now returns those emissions with their units instead of the deposition,
  and its `bugs` argument moved to `rscm.magicc.full.nitrogen_parameters`. ([#245](https://github.com/lewisjared/rscm/pull/245))
- Moved MAGICC7 aerosol, land-use and BC on snow preparation that depends on parameters into the components,
  so the AR6 ensemble's aerosol parameters take effect when changed on a built configuration.

  - `ForcingAgent` gained `harmonisation`, `sum_of_scale_from`, `spreading_pattern`, `constant_after_year`,
    `relative_to_year`, `pattern_terms` and `pattern_year`.
    `rscm.magicc.full.translate_configuration` uses them for the direct SOx, BC and OC, mineral dust,
    land-use and BC on snow agents,
    so their `Effective Radiative Forcing|...` inputs are now unscaled,
    and their regional patterns come from the scaled forcing in `rf_regions_normyear`.
  - `ForcingAggregationBuilder.aggregate` takes the prescribed inputs and time axis,
    which harmonised, held and relative agents read.
    `variable_scales` and `variable_box_forcing` give the scales and scaled box forcing.
  - Added the `NitrateCloudForcing` component, required by the MAGICC models.
    It calculates nitrate and cloud albedo forcing in the run from emissions and the
    `Optical Thickness|...` inputs, which `full.nitrate_cloud_inputs` provides.
    `full.prescribed_forcing` no longer returns them.
    `rscm.magicc.prescribed.nitrate`, `nitrate_pattern` and `cloud_albedo` were removed.
  - Removed `AerosolDirectBuilder` and `AerosolIndirectBuilder` and their parameters.
    These simplified stand-ins were not part of the MAGICC models,
    and `NitrateCloudForcing` replaces the cloud albedo one.

  ([#246](https://github.com/lewisjared/rscm/pull/246))
- `rscm.magicc.model.spec` now rejects an `initial_forcing` entry for the fossil nitrate agent
  when `nitrate.efficacy_pattern_year` is set, because the run sets its pattern. ([#268](https://github.com/lewisjared/rscm/pull/268))
- With `scale_prescribed_forcing`, FaIR models now keep prescribed forcing inputs unscaled
  and `ForcingAggregation` applies each species' `forcing_scale`.
  `ForcingAggregation` agents now take a `scale` on their prescribed input.
  `rscm.fair.initial_values` no longer holds the first forcing, total, subtotals,
  stochastic forcing or energy imbalance,
  which `ForcingAggregation` and `EnergyBalance` now set in their initialise hooks.
  `rscm.fair.config.forcing_subtotals` was removed.
  First-step totals may change in the last bits, because the hooks sum in agent order. ([#286](https://github.com/lewisjared/rscm/pull/286))
- `ClimateUDEB` with `include_regional_forcing` now also reads `Effective Radiative Forcing`,
  whose first value sets the first heat uptake, so a standalone model needs it prescribed. ([#290](https://github.com/lewisjared/rscm/pull/290))
- Removed the old entry points, so packaged models run through their adapters, `rscm.run_one`
  and `rscm.run_ensemble`.

  - `rscm.spec.ModelSetup`, `ModelSpec.bind` and `rscm.spec.diff` were removed.
    `ModelSpec.describe()` and `ModelSpec.diff(other)` replace the summary and diff,
    without the time axis or prescribed data.
    `rscm.spec.collection(prescribed)` replaces `spec.bind(prescribed, time_axis).collection()`.
  - `rscm.spec.run_all` and `rscm.core.run_builders` were removed. Use `rscm.run_ensemble`.
  - `rscm.magicc.emissions_driven.setup_model`, `concentration_driven.setup_model`, `rscm.magicc.model.setup`
    and `rscm.fair.setup_model` were removed.
    Pass the `rscm.magicc.magicc7` or `rscm.fair.adapter` adapter to `rscm.run_one`,
    which calls its `spec` and `inputs`.
  - `rscm.magicc.from_magicc7` and `rscm.magicc.full.from_magicc7` were removed.
    Use `rscm.magicc.magicc7.spec` and `inputs`,
    or `full.translate_configuration`, `full.translate_inputs`, `full.input_layout` and `full.natural_emissions`
    for the plain configuration and inputs.
  - `rscm.calibrate.ModelRunner` was renamed `FunctionRunner`, and its `model_factory` argument `function`.
    `DefaultModelRunner` was removed from `rscm-calibrate`. The Rust `ModelRunner` trait stays.
  - `rscm_core::model::run_each`, `build_and_run` and `Pool::map_each` were removed.
    Use `build_models` and `run_models`.

  ([#302](https://github.com/lewisjared/rscm/pull/302))

### Features

- Added `rscm.interop`, which converts timeseries on every grid to and from pandas and xarray,
  see [Pandas and xarray](interop.md).

  - `TimeseriesCollection.to_dataframe()` returns a wide DataFrame indexed by `variable`, `unit` and `region`,
    and `to_xarray()` an xarray Dataset. `TimeseriesCollection.from_dataframe` and `from_xarray` read them back,
    keeping the time axis, interpolation strategies and grid weights.
  - `rscm.interop.to_inputs` and `from_inputs` convert a DataFrame or collection
    to and from the `(values, unit)` inputs
    that `rscm.magicc.model.prescribe` and `rscm.fair.adapter.inputs` take.
  - `FourBoxTimeseries` and `HemisphericTimeseries` gained `global_mean()`, `grid`, `interpolation_strategy`,
    `interpolate_into()` and a `grid` keyword to set their weights.
    `Timeseries` gained `interpolate_into()`, and `Timeseries.from_values` takes a `unit`.
  - `TimeseriesCollection` iterates over the names of the series on every grid.
  - xarray is installed with the new `xarray` extra.

  ([#242](https://github.com/lewisjared/rscm/pull/242))
- Added `N2OChemistryBuilder.natural_emissions_in_balance`,
  which gives the natural N2O emissions that hold the starting concentration over the first step,
  as MAGICC v8 can.

  Added `rscm.magicc.full.v8_fgas_split`, which switches a configuration to MAGICC v8's F-gas forcing split. ([#245](https://github.com/lewisjared/rscm/pull/245))
- Added `ModelBuilder::compile`, which plans a model once into a `Template`.
  `Template::prepare` converts prescribed data into a `Scenario`,
  and `Template::instantiate` makes a model from a scenario and a `Patch` of replacement components
  and initial values, so ensemble members skip the planning a full build repeats.
  `ModelBuilder::with_prescribed_layout` declares the prescribed variables' units and grids without their data. ([#260](https://github.com/lewisjared/rscm/pull/260))
- Added `ModelBuilder.compile`, `Template`, `Scenario`, `Patch` and `PrescribedLayout` to the Python API,
  and `ModelSpec.compile`.
  A template compiled once prepares a scenario's prescribed data once,
  then instantiates each ensemble member with a patch of replacement components and initial values.
  `Model.reset` returns a member to its first step for another scenario and patch, reusing its storage.
  `Template.restore` and `Template.branch` make a member from a record without compiling again. ([#261](https://github.com/lewisjared/rscm/pull/261))
- Added `ParameterSpace` and `Template::patch` in Rust.
  A parameter space maps each parameter name to fields of a template's components,
  so a member's parameters are set by name without building replacement components. ([#262](https://github.com/lewisjared/rscm/pull/262))
- Added `Template::restore` and `Template::branch`, which make a model from a record without compiling it again.
  They fail, naming the difference, unless the record has the template's components, time axis
  and prescribed layout.
  `Model::restore` and `Model::branch` now go through them. ([#263](https://github.com/lewisjared/rscm/pull/263))
- Added `Model::reset` in Rust,
  which returns a model to its first step for another scenario and patch while reusing its storage.
  Members of a template now share their scenario's prescribed data instead of copying it. ([#264](https://github.com/lewisjared/rscm/pull/264))
- Added initialise hooks,
  which let a component set its own initial values when a model is built or a template member is instantiated.
  A component lists the variables in `initialised_variables` and sets them in `initialise`.
  Configured and prescribed values still win.
  `CH4Oxidation` now sets its initial CH4 burdens this way, so they follow a patched component. ([#265](https://github.com/lewisjared/rscm/pull/265))
- Initialise hooks can now read the full prescribed series of an input with `InitialValues::prescribed`
  and `InitialValues::prescribed_four_box`.
  `NitrateCloudForcing` uses this to write MAGICC's nitrate pattern
  as `Normalised Effective Radiative Forcing|Aerosols|Direct Effect|NO3`
  when `nitrate.efficacy_pattern_year` is set.
  `ForcingAggregation` agents take a `pattern_variable`, which `full.forcing_agents` sets on the nitrate agent,
  so each template member sets its own nitrate pattern without a Python step.
  With `nitrate.efficacy_pattern_year` unset, `rscm.magicc.model.spec` drops the agent's `pattern_variable`,
  so the agent keeps its `regional_pattern`. ([#268](https://github.com/lewisjared/rscm/pull/268))
- Added `rscm.core.run_ensemble`, the template-level runner under `rscm.run_ensemble`, which runs every scenario
  and patch of a template in parallel with the GIL released.
  It returns an `EnsembleOutput` holding the named outputs as a dense (scenario, member, variable, time) array,
  with each failed member recorded rather than stopping the others. ([#287](https://github.com/lewisjared/rscm/pull/287))
- Added `ParameterSpace`, `Parameter` and `ParameterKind` to the Python API.
  `ParameterSpace.patch` makes one member's `Patch` from parameter values by name,
  and `ParameterSpace.patches` makes one patch per row of a table of values, such as a `DataFrame`.
  A parameter sets component fields, initial values or both. ([#289](https://github.com/lewisjared/rscm/pull/289))
- Added `rscm.calibrate.Runner`, which calibrates over a compiled template and a prepared scenario.
  It patches the template per proposal by the names of Value parameters in a `ParameterSpace`,
  and runs each batch of proposals in parallel on a thread pool.
  `EnsembleSampler` and `PointEstimator` accept it in place of a `FunctionRunner`. ([#292](https://github.com/lewisjared/rscm/pull/292))
- Added `rscm.Adapter`, the interface ensemble runners call to translate a model into a spec,
  each scenario's inputs, a parameter space and each member's patch.
  `rscm.magicc.magicc7` is its MAGICC7 implementation.
  `magicc7.spec` translates a MAGICC7 configuration once, without a scenario,
  so one compiled template serves every scenario.
  `magicc7.natural_emissions` calculates the natural CH4 and N2O emissions the spec holds,
  `magicc7.inputs` translates a scenario's emissions,
  and `magicc7.parameters` names what a member's patch can change. ([#293](https://github.com/lewisjared/rscm/pull/293))
- Added `rscm.fair.adapter`, which compiles one FaIR configuration
  and makes each fair-calibrate posterior member from a patch.
  `adapter.parameters` names each calibration column as fair-calibrate's CSV does,
  and `adapter.patches` makes one patch per row of that CSV.
  A member runs bitwise like a model of its own configuration. ([#294](https://github.com/lewisjared/rscm/pull/294))
- The MAGICC adapter patches every AR6 parameter from a table.
  `magicc7.parameters` declares each key of an AR6 member's configuration,
  and `magicc7.patches` builds every member's patch from a table or DataFrame of MAGICC7 keys. ([#295](https://github.com/lewisjared/rscm/pull/295))
- Added `rscm.run_ensemble`, which runs a table of members in every scenario through an adapter.
  It groups members by the values that choose the spec, compiles once per group
  and runs every member on one thread pool.
  It returns an `EnsembleResult`, whose `to_xarray` gives a `DataArray` on `scenario`, `member`, `variable`
  and `time`.
  `rscm.magicc.magicc7.spec` takes AR6 Structure values by name. ([#296](https://github.com/lewisjared/rscm/pull/296))
- Added `rscm.run_one`, which runs one member of an adapter's model
  through the same stages as `rscm.run_ensemble` and returns the model.
  It takes the member's parameters as one row of the table `run_ensemble` takes.
  `rscm.calibrate.Runner` also takes an adapter, a structure, one scenario's inputs and a time axis,
  which it stages as `run_one` does. ([#297](https://github.com/lewisjared/rscm/pull/297))

### Improvements

- `HalocarbonChemistry` now declares its variables in the order it reads and writes them,
  which makes a full MAGICC7 run about 7% faster with bitwise identical results. ([#249](https://github.com/lewisjared/rscm/pull/249))
- Started `Effective Radiative Forcing|F-Gases` at the first time bound from the first step
  when HalocarbonChemistry has `fgas_regions`.
  It was NaN there before.
  An initialise hook can solve its first step with `InitialValues::solve_first_step`. ([#288](https://github.com/lewisjared/rscm/pull/288))
- MAGICC models now set their first forcing and heat uptake in initialise hooks, when each member is built.
  `Effective Radiative Forcing`, each F-gas species' forcing and the agents configured in `initial_forcing`
  now have values at the first time bound, where they were NaN.
  A patched forcing or climate parameter now changes the initial forcing and heat uptake.
  Runs from the same configuration are otherwise unchanged. ([#290](https://github.com/lewisjared/rscm/pull/290))
- `rscm.fair.run_ensemble` now runs through `rscm.run_ensemble`,
  so configurations that differ only in fair-calibrate's calibrated values compile once
  and each scenario is prepared once per structure.
  An ensemble of 300 configurations and 3 scenarios ran in 1.31 s rather than 2.74 s.
  Very small ensembles are slightly slower, because each group has a fixed cost. ([#299](https://github.com/lewisjared/rscm/pull/299))

### Bug Fixes

- Prescribed four-box and hemispheric series in `model.timeseries()` carry the model's grid weights,
  as modelled series do, rather than the weights they were created with. ([#242](https://github.com/lewisjared/rscm/pull/242))
- `ClimateUDEBBuilder` now keeps the subannual forcing as given in its serialised parameters
  and derives its unset regional pattern and internal efficacy when it builds.
  So a patched climate sensitivity also changes the volcanic forcing's internal efficacy. ([#293](https://github.com/lewisjared/rscm/pull/293))
- A patched TerrestrialCarbon NPP or deforestation fraction is now normalised
  as building the component normalises it. ([#295](https://github.com/lewisjared/rscm/pull/295))

### Improved Documentation

- Refreshed the README, guides, notebooks and API docs to match the current release.
  The Python API section of the docs sidebar now lists every module. ([#243](https://github.com/lewisjared/rscm/pull/243))
- Moved the MAGICC, FaIR and concepts guides and the notebooks onto `rscm.run_one`, `rscm.run_ensemble`
  and `rscm.calibrate.Runner`, with a new [MAGICC ensembles](magicc_runs.md#ensembles) section. ([#300](https://github.com/lewisjared/rscm/pull/300))


## rscm 0.9.1 (2026-11-22)

### Bug Fixes

- Built Apple Silicon wheels on a supported macOS runner, so releases publish to PyPI again.
  PyPI had stopped at 0.6.1 because the wheel job was cancelled on every release since 0.7.0. ([#241](https://github.com/lewisjared/rscm/pull/241))


## rscm 0.9.0 (2026-11-22)

### ⚠️ Breaking Changes ⚠️

- `InputState::iter` now yields `&TimeseriesItem` rather than `&&TimeseriesItem`, and `ForcingSubtotals::insert_into` is replaced by `ForcingSubtotals::write_to`. ([#222](https://github.com/lewisjared/rscm/pull/222))
- `rscm.magicc.full.from_magicc7` requires the time axis to start in 1750, MAGICC7's preindustrial reference year.
  A run starting in another year measured greenhouse gas forcing from the wrong concentrations and did not match MAGICC7. ([#224](https://github.com/lewisjared/rscm/pull/224))
- `ModelBuilder.build` now raises instead of falling back to silent defaults:

  - A builder with no time axis raises, where it used to run on 2000 to 2099.
  - A builder with no components raises.
  - `with_initial_values` and `with_initial_grid_values` raise for a name no component reads or produces, suggesting close matches.
  - `with_prescribed_variable` raises for a variable no component reads, suggesting close matches, and for a variable a component produces. Collections passed to `with_prescribed_collection` still ignore variables the model does not read.
  - `TwoLayerBuilder.from_parameters` rejects parameters that are not finite, a negative `a` or `ocean_heat_transfer`, and a feedback, efficacy or heat capacity that is not positive. In Rust, `TwoLayer::from_parameters` returns a `Result`.
  - `build_model` in `rscm.config` needs a `[time]` table with integer `start` and `end` years, rejects unknown keys in `[time]` and `[components]`, checks the climate component type, and raises if no forcing is given instead of returning NaN temperatures. Give the forcing as a constant `[inputs]` entry or pass it with the new `prescribed` argument.
  - `rscm.config.ValidationError` is now also a `ValueError`.

  ([#224](https://github.com/lewisjared/rscm/pull/224))
- Tightened checks in the core Python API that may reject code that ran before:

  - `Unit` raises `ValueError` for an unknown unit symbol, such as `Unit("Gt CO2/yer")`, which used to parse.
  - A Python component that declares a unit with an unknown symbol raises `ValueError` when added to a `ModelBuilder`. An empty unit is still allowed.
  - Indexing a `FourBoxSlice` or `HemisphericSlice` out of range raises `IndexError` rather than `ValueError`.
  - `TimeAxis`, `FourBoxSlice` and `HemisphericSlice` compare by value, so they are no longer hashable.
  - `Timeseries`, `FourBoxTimeseries` and `HemisphericTimeseries` raise `ValueError` for a unit `Unit` cannot parse,
    such as `"notaunit!!"`. An empty unit is still allowed.
  - `VariableSchema.add_variable` and `add_aggregate` raise `ValueError` for a name the schema already defines,
    where they used to replace it, and for a unit `Unit` cannot parse.
  - `ModelBuilder.with_grid_weights`, `FourBoxGrid` and `HemisphericGrid` reject negative or non-finite weights.
    `FourBoxGrid` and `HemisphericGrid` raise `ValueError` for bad weights rather than panicking.

  ([#224](https://github.com/lewisjared/rscm/pull/224))
- A MAGICC run whose ocean or land temperature change exceeds `maximum_temperature` (25 K) raises a `RuntimeError` naming the year.
  It used to cap the temperature and carry on, as MAGICC7 does, giving a plausible but invalid result. ([#228](https://github.com/lewisjared/rscm/pull/228))
- Each variable now holds a single initial value.
  The latest of `with_initial_values` and `with_initial_grid_values` for a name wins,
  where before grid values always took precedence over a uniform value. ([#230](https://github.com/lewisjared/rscm/pull/230))
- A component that returns an output it does not declare now fails the step with an error naming the component, the variable and the step.
  Previously the value was written unconverted when a timeseries of that name existed.
  Declare every output a component returns. ([#232](https://github.com/lewisjared/rscm/pull/232))
- Components now have labels, and lags name a label rather than a type name.
  `ModelBuilder.with_component` labels a component with its type name, or a Python component with its class `__name__`, and `with_component_as(label, component)` sets the label.
  Two components with one label now fail `build()`, so register a second instance of a type with `with_component_as`.
  `Lag(variable, into=[labels])` replaced `Lag(variable, consumer)`, `ModelSpec` labels each component with its key in `components`, and `rscm.fair.components` returns the components in a dict by label.
  A schema aggregate is labelled and reported with its name, so `with_lag_for(contributor, aggregate)` lags its read of one contributor. ([#233](https://github.com/lewisjared/rscm/pull/233))
- One storage rule now decides the unit and grid of every variable, with or without a `VariableSchema`.
  A variable is stored as its schema entry says, otherwise as its producer declares it.
  With a schema, results for a variable whose producer declares another unit, such as `kW/m^2` under a `W/m^2` schema, come out converted and labelled with the schema unit.
  A prescribed variable that no component produces and no schema entry lists keeps the unit and grid of the data supplied, so `model.timeseries()` reports it as supplied and each component converts it on read.
  Before, it was converted into the unit and grid of its first reader.
  A schema is now only an override: a variable it omits no longer fails `build()` with `SchemaUndefinedOutput` or `SchemaUndefinedInput`, which were removed.
  `GridTypeMismatch` now names the component, whether it reads or writes the variable, and what set the stored grid. ([#234](https://github.com/lewisjared/rscm/pull/234))
- Changed `Model.coupling()` to list a conversion for each read and write with the label of the component that applies it.
  The JSON report's `conversions` list replaced `grid_transforms` and `unit_conversions`, so two components reading one variable at different grids now give two entries.
  In Rust, `Conversion` replaced `TransformInfo` and `ConversionInfo`. ([#235](https://github.com/lewisjared/rscm/pull/235))
- `Component.solve` now converts each input from the unit of the supplied timeseries to the unit the component declares, and fails on an incompatible unit or a read onto a finer grid.
  A timeseries with no unit is taken to be in the declared unit.
  In Rust, `extract_state` takes a component's `definitions()` and returns a `Result`.
  `TransformContext`, `InputState::build_with_transforms` and `extract_state_with_transforms` were removed in favour of `extract_state`. ([#236](https://github.com/lewisjared/rscm/pull/236))
- Replaced TOML model serialisation with JSON `Record`s.
  `Model.to_toml`, `Model.from_toml` and Rust `Model::from_checkpoint` were removed, and `Model` no longer implements `Serialize` or `Deserialize`.
  Checkpoints saved by earlier versions cannot be read.
  A record of another format is an error, and one from another rscm version restores with a warning. ([#237](https://github.com/lewisjared/rscm/pull/237))
- Removed the Rust `Model` constructors (`Model::new` and the `with_*` variants), so models are only built with `ModelBuilder`.
  Removed `Model::read_transforms`, `write_transforms`, `required_transformations`, `unit_conversions` and `variable_sources`, with `RequiredTransformation`, `UnitConversionInfo`, `GraphEdge` and the `grid_transform` module.
  `Model::plan()` and `coupling()` report the same decisions.
  Removed `inputs`, `outputs`, `input_names` and `output_names` from the `Component` trait and the Python `input_names()` and `output_names()` methods. Use `definitions()` and each definition's role.
  `as_dot()` no longer includes a `NullComponent` root node. ([#238](https://github.com/lewisjared/rscm/pull/238))
- `ClimateUDEB` now rejects land fractions that give invalid grid weights with an error, and the MAGICC fertilisation method rejects a non-finite value. ([#240](https://github.com/lewisjared/rscm/pull/240))

### Features

- `from_magicc7` now reproduces every member of MAGICC7's AR6 probabilistic ensemble within a relative 1e-9.
  To get there:

  - It supports fixed factors for prescribed aerosol, albedo and cloud forcing (`rf_<agent>_apply=2`).
  - It applies the `rf_fgassum_scale` and `rf_mhalosum_scale` halocarbon forcing scales.
  - `TerrestrialCarbon` normalises its carbon flow fractions and pre-industrial respiration as MAGICC7 does.
  - `OceanCarbonParameters` takes the defaults of its `method` when deserialised.
  - LAMCALC, the volcanic forcing pattern and the cloud albedo weights round as MAGICC7 does.

  `from_magicc7` takes `bugs`, the MAGICC7 release whose known bugs to reproduce or the names of the bugs.
  It defaults to `"7.5.3"`.
  `bugs=()` fixes the LAMCALC, NH3 deposition and Antarctic discharge bugs listed in `full.MAGICC7_BUGS`.

  ([#216](https://github.com/lewisjared/rscm/pull/216))
- Added `rscm.validation`, which collects every problem in a run's inputs and configuration
  and raises them together as one `InputValidationError` before the run.
  Each problem kind maps to a `sysexits.h` exit code, available as `error.exit_code`. ([#218](https://github.com/lewisjared/rscm/pull/218))
- Added `Component::solve_into` for Rust components, which writes outputs into a buffer the model reuses instead of returning an `OutputState` map each step.
  The `ComponentIO` derive generates `Outputs::write_to` for it, and `solve` now defaults to solving into a fresh initial state.
  FaIR and MAGICC components use it, which makes MAGICC runs about 20% faster and FaIR runs about three times faster. ([#222](https://github.com/lewisjared/rscm/pull/222))
- Added reproducible calibration runs and failure reporting to `rscm.calibrate`:

  - The `EnsembleSampler` run methods and `PointEstimator.optimise` take a `seed` keyword.
  - The `EnsembleSampler` run methods take an `n_walkers` keyword, which defaults to the number of `WalkerInit.explicit` rows.
  - Failed model evaluations are counted in `n_failed_evaluations` and `first_failure` on `Chain` and `OptimisationResult`, with a `RuntimeWarning`.
  - `Chain.to_dataframe` and `Target.from_dataframe` are in the type stubs, and `HAS_PANDAS` is removed.

  ([#224](https://github.com/lewisjared/rscm/pull/224))
- Added unit conveniences:

  - `Timeseries`, `FourBoxTimeseries` and `HemisphericTimeseries` gain `convert_to(unit)`, returning a copy in another compatible unit.
  - In Python, `with_initial_values` and `with_initial_grid_values` accept a `(value, unit)` pair, converted into the unit the model stores the variable in.
    Rust has `with_initial_values_in_units` and `with_initial_grid_values_in_units` for the same.

  ([#230](https://github.com/lewisjared/rscm/pull/230))
- Added `rscm.core.ThreadPool`, which keeps one set of threads across calls.
  `build_models`, `run_models` and `rscm.spec.run_all` take it as `pool`, and `n_threads` still works.

  Added `rscm.core.run_builders`, which builds and runs models as an iterable yields their builders.
  `rscm.spec.run_all` uses it and accepts any iterable of setups,
  so a generator of setups overlaps setting up later models with running earlier ones.
  `rscm.fair.run_ensemble` sets up each member while earlier ones run, on one pool for all scenarios.

  Added `rscm_core::model::Pool` and `rscm_core::model::run_each`,
  which stream many model runs onto a reused pool in Rust. ([#231](https://github.com/lewisjared/rscm/pull/231))
- Added `Model::plan()` in Rust, which returns how each component reads and writes every variable, in execution order. ([#235](https://github.com/lewisjared/rscm/pull/235))
- Added `Record`, holding a model's builder, stored timeseries and component states at one step.
  `Model.checkpoint()` and `Model.output()` return one, and `Model.restore(record)` continues the run from it exactly.
  Added `Model.branch(record, prescribed=..., parameters=...)`, which continues from a record with new future prescribed data or replacement components by label. ([#237](https://github.com/lewisjared/rscm/pull/237))
- `Model.restore` and `Model.branch` now check each saved component state against its component's parameters,
  and fail naming the component's label when it does not fit.
  A branch that reorders FaIR `GasCycle` species, or changes a species, driver, box, band, layer, region or ocean substep count, fails instead of running with the wrong state.
  Rust components implement the new `Component::check_state` to opt in. ([#239](https://github.com/lewisjared/rscm/pull/239))

### Improvements

- Models now resolve how each component reads its inputs once, when they are built.
  This makes MAGICC runs about 12% faster and FaIR runs about 17% faster. ([#221](https://github.com/lewisjared/rscm/pull/221))
- `import rscm` now gives access to its submodules, so `rscm.core.TimeAxis` works without `import rscm.core`.
  Submodules still load only on first use.
  `rscm.__version__` falls back to the extension version when the package metadata is missing. ([#224](https://github.com/lewisjared/rscm/pull/224))
- MAGICC's permafrost component skips repeated `exp` and `powf` calls, which makes it about 40% faster with unchanged results. ([#225](https://github.com/lewisjared/rscm/pull/225))
- Sped up copying component parameters in `ComponentSpec`, so building a MAGICC model spends about 4 ms less in Python. ([#226](https://github.com/lewisjared/rscm/pull/226))
- Sped up building a MAGICC model by about 5 ms of Python time, by passing the monthly volcanic forcing to `ClimateUDEB` as a shared read-only array.
  `ClimateUDEB`'s `subannual_forcing` gained a `scale` parameter and applied `efficacy` over `internal_efficacy` with or without a regional pattern.
  `rscm.magicc.prescribed.volcanic_substeps` now returns the unscaled values as a numpy array along with these scalars. ([#227](https://github.com/lewisjared/rscm/pull/227))
- Python components ran about 13% faster when models were run in parallel,
  because each pool thread now keeps one Python thread state instead of creating one for every solve. ([#231](https://github.com/lewisjared/rscm/pull/231))

### Bug Fixes

- Added input validation to `rscm.fair`.
  `setup_model`, `components`, `run_ensemble`, `read_calibration` and `from_fair` raise one `rscm.validation.InputValidationError` listing every problem before a model is built.
  It covers unknown keys, non-finite parameters and inputs, fewer than two ocean layers, missing species, input lengths and FaIR options that `from_fair` cannot reproduce.

  Fixed several differences from FaIR:

  - `run_ensemble` inverted concentrations to emissions over the wrong steps.
  - `run_ensemble` failed when CO2 was concentration-driven.
  - `from_fair` returned views of FaIR's arrays and ignored `properties_df`.
  - ERFari, ERFaci and the minor linear forcings did not skip a NaN term as FaIR does.
  - The energy balance started from zero forcing, which changed the second temperature when the first prescribed forcing was nonzero.

  ([#219](https://github.com/lewisjared/rscm/pull/219))
- `from_magicc7` now checks its configuration and inputs before it builds a model,
  and raises every problem together as one `rscm.validation.InputValidationError`.

  - An unknown configuration name is rejected with the closest known name, rather than ignored.
  - A MAGICC7 switch for a feature RSCM lacks is rejected when its value would change the run.
    `rscm.magicc.checks` classifies every MAGICC7 name RSCM does not read as ignorable or unsupported.
  - Non-finite emissions, concentrations and prescribed forcing are rejected,
    as are negative concentrations, non-positive sensitivities, depths and lifetimes,
    all-zero regional patterns and input files that end before the years they must cover.

  It also fixes these differences from MAGICC7:

  - `OceanCarbon` keeps the whole flux history by default, as MAGICC7 does,
    so runs past 2250 no longer drift.
  - After 2014 the F-gas forcing pattern splits between the hemispheres like 2014,
    so it no longer turns global when fossil CO2 emissions reach zero.
  - Nitrate forcing is zero rather than NaN without anthropogenic NOx and NH3.
  - Runs start from the concentration files' values in their first year, as MAGICC7 does.
  - `slr_expansion_scaling` and `file_slr_thexp_params` set thermal expansion.
  - The CH4, N2O and halocarbon lifetime, feedback and meridional flux parameters reach their components.
  - IPCCTAR forcing reads the CH4 and N2O radiative efficiencies.
  - Feedback start years and harmonisation years outside the run move onto its first or last year.

  ([#220](https://github.com/lewisjared/rscm/pull/220))
- Fixed MAGICC edge cases that gave wrong results or unhelpful errors.

  - NaN in the climate state now stays NaN, where the temperature cap and other bounds used to turn it into a plausible value such as 25 K.
  - `from_magicc7` rejects parameters of the wrong type, non-finite parameters, switches other than 0 or 1, a zero `core_delq2xco2` and zero initial CO2, CH4 or N2O concentrations, naming the parameter.
    Strings such as `pf_apply="0"` used to switch processes on.
  - `from_magicc7` rejects a bad `bugs` argument and runs outside the years the forcing files support, stating the supported start and end years.
  - `from_magicc7` rejects SOx, BC or OC emissions that cannot extend the aerosol forcing files, such as constant emissions, naming the emissions.
  - `setup_model` reports non-finite inputs, inputs no component reads, inputs with the wrong number of columns and a missing `components` or `initial_values`.
  - A time axis must be on whole years.
  - A pandas input must have an index equal to the time axis values, where it used to be read in order.
  - `from_magicc7` rejects initial CO2, CH4 and N2O concentrations below the range the OLBL forcing formulae are fitted to,
    180 ppm, 340 ppb and 200 ppb, which used to warm past 25 K.
    With IPCCTAR forcing it rejects only CO2, CH4 and N2O that are not positive.
  - A run whose CO2, CH4 or N2O concentration falls to zero or below raises an error naming the gas and year,
    where it used to continue with NaN.
  - A run ending before 2015 takes the volcanic forcing pattern up to its last year, as MAGICC7 does.
    It used to differ from MAGICC7 by up to 0.01 K.

  ([#224](https://github.com/lewisjared/rscm/pull/224))
- Fixed the example `LinearConcentration` component,
  which failed on its first step because it read its inputs with the removed `current` accessor. ([#224](https://github.com/lewisjared/rscm/pull/224))
- Common mistakes in the core Python API raise `ValueError`, `IndexError` or `TypeError` instead of a `PanicException`, which escaped `except Exception`:

  - `TimeAxis.from_values` and `TimeAxis.from_bounds` reject fewer than 2 points and unsorted, duplicate, NaN or infinite times, naming the first bad index.
  - `Timeseries.set` raises `IndexError` out of range, and `Timeseries.at_time(nan)` raises `ValueError`.
  - Linear interpolation of a single-step `Timeseries` holds its one value instead of panicking.
  - Window `interpolate(nan)` raises `ValueError` rather than returning the first value.
  - Passing a `Component` class to `ModelBuilder.with_component` or `PythonComponent` says to pass an instance.

  `TimeAxis`, `Timeseries`, `FourBoxTimeseries` and `HemisphericTimeseries` accept any array-like of reals, such as `np.arange(2000, 2010)` or a list, and name the shape of an array with the wrong dimensions.
  `TimeAxis.at`, `TimeAxis.at_bounds`, `Timeseries.at`, `Timeseries.set` and slice indexing count negative indices from the end.
  `FourBoxSlice` and `HemisphericSlice` iterate.
  A `KeyboardInterrupt` or `SystemExit` raised in a Python component's `solve` reaches the caller unchanged, rather than as a `RuntimeError`.
  `TimeAxis`, `Model`, `ModelBuilder`, `VariableDefinition`, `RustComponent` and `PythonComponent` have concise reprs.
  Calling a component's `solve` directly with a collection that lacks an input raises `KeyError` naming the input,
  instead of a `PanicException`.
  `ModelBuilder.with_grid_weights` with NaN weights raises `ValueError` instead of panicking.
  `TimeAxis`, `Timeseries`, `InterpolationStrategy` and `Model` can be pickled and copied with `copy.deepcopy`.
  A `Model` goes through a `Record`, so its components must serialise to JSON.
  `Timeseries.interpolation_strategy` returns the strategy a timeseries was made with.

  ([#224](https://github.com/lewisjared/rscm/pull/224))
- Fixed several edge cases in `rscm.calibrate`:

  - `Bound` sampling hung when the bounds held no probability mass. `Bound` now samples by inverse CDF and raises `ValueError` for such bounds.
  - Ctrl-C and `SystemExit` raised inside a model were swallowed. They now stop sampling and point estimation and propagate.
  - `EnsembleSampler` and `PointEstimator` passed parameter values to the model by position. They now map them by name and raise `ValueError` if the runner's `parameter_names` do not match the `ParameterSet`.
  - `resume_from_checkpoint` accepted a checkpoint with different parameter names or thinning.
  - Ragged `WalkerInit.explicit` positions panicked. `WalkerInit.ball` accepted a non-positive radius and its docs called the radius a standard deviation.
  - NaN priors, observations, reference periods and stretch parameters passed validation.
  - `Target.from_dataframe` failed for a DataFrame without a `variable` column and with index levels, sorted the variables, and accepted NaN variables and datetime times.
  - `thin=0`, `thin` greater than `n_iterations`, `optimise` with `n_samples=0` and `create_simple_callback(0)` now raise `ValueError`.
  - `ParameterSet.add` silently accepted a duplicate name, and `set_reference_period` accepted a start after the end.
  - `Chain.merge` with itself failed.
  - `Chain.r_hat`, `ess` and `autocorr_time` returned an empty dict without explanation on a short chain. They now warn.
  - `Chain` methods that take `discard` raised `OverflowError` for a negative value. They now raise `ValueError`.
  - `LogNormal(mean=..., std_dev=...)` with a tiny or huge `std_dev` relative to `mean` produced a degenerate sigma, and `Bound` around it panicked. Small ratios are now converted accurately, and a ratio that still gives a zero or infinite sigma raises `ValueError`.

  ([#224](https://github.com/lewisjared/rscm/pull/224))
- `rscm.fair` validation now rejects more inputs that FaIR cannot run, naming each one:

  - Time axes with fewer than two bounds, non-finite or decreasing bounds, or uneven steps.
    An uneven axis used to give wrong cumulative emissions.
    `from_fair` checks FaIR's timebounds before building a time axis.
  - Repeated species names, and a second species of a type FaIR allows once, such as `co2`, `cfc-11` or `ari`.
  - Greenhouse gas `partition_fraction` values that are negative or do not sum to 1 within 0.001,
    and a `molecular_weight` that is not finite or not positive.
  - A negative `unperturbed_lifetime`, a CO2 `baseline_concentration` or `forcing_reference_concentration`
    that is not positive, and a negative one for CH4 or N2O.
  - An `aci_shape` or prescribed aerosol emissions or concentrations that leave the aerosol-cloud logarithm
    undefined, naming the first year.
    Inputs of a species' other input modes are not checked, as the run calculates that driver.
  - Strings where numbers belong, and arrays where a parameter takes one number.
  - Input variables no species takes, suggesting the closest name.
  - An ensemble with no configurations or no scenarios.
  - Ensemble configurations with other species, species order or layers, naming the differences.

  `from_fair` with an unknown `config` or `scenario` now lists the available ones.
  `run_ensemble` raises `TypeError` when `configs` or `scenarios` is not a mapping from each name to its
  configuration or inputs.

  ([#224](https://github.com/lewisjared/rscm/pull/224))
- Fixed model building and configuration edge cases:

  - Prescribing a variable twice, or after a collection holding it, now replaces the earlier data instead of panicking.
  - `TimeseriesCollection.add_timeseries` raises `ValueError` for a duplicate name instead of panicking, and accepts four-box and hemispheric timeseries.
  - `TimeseriesCollection` supports `collection[name]`, which raises `KeyError` with close matches, as well as `in` and `len`.
  - `ModelBuilder.build` and `build_models` warn when prescribed data has to be extrapolated to cover the time axis, naming the variable and the years.
  - Component builders' `from_parameters` errors name the component, list every missing parameter with its type, suggest close matches for unknown parameters and name the parameter with a wrong type.
  - `build_model` reads `[initial_values]` and constant `[inputs]` entries, and the shipped `configs/two-layer/defaults.toml` loads without a warning and runs to finite temperatures.
  - The incompatible schema error links to the schema versioning docs.

  ([#224](https://github.com/lewisjared/rscm/pull/224))
- The `rscm._lib.magicc` type stubs now list every `ClimateUDEB` parameter, including `subannual_forcing`,
  and `ForcingAgent.efficacy_per_variable`.
  `Timeseries.with_interpolation_strategy` is typed as returning `None`,
  and a variable missing from a schema no longer suggests the Rust-only `schema.variable(...)`. ([#229](https://github.com/lewisjared/rscm/pull/229))
- With a schema, a component whose output unit differs from the schema's now has its output converted into the schema unit as it is written.
  Before, the value was stored unconverted, so consumers read it scaled by the wrong factor and the result carried the component's unit label. ([#230](https://github.com/lewisjared/rscm/pull/230))
- A component whose outputs fail conversion, aggregation or the grid check now leaves all of that step's outputs unwritten, rather than keeping the ones written before the failure.
  A value on the wrong grid for its write aggregation now raises an error instead of panicking. ([#232](https://github.com/lewisjared/rscm/pull/232))
- Two instances of one component type no longer share unit conversions, variable sources and lags, so each reads in its own unit and lags on its own. ([#233](https://github.com/lewisjared/rscm/pull/233))
- Prescribed data on a finer grid than its first reader is now stored and aggregated for each coarser reader, instead of being dropped.
  Without a schema, a component reading a coarser grid than its producer writes now reads the aggregated value instead of failing to build.
  A read that converts both unit and grid now converts each region before aggregating, as writes do. ([#234](https://github.com/lewisjared/rscm/pull/234))
- Fixed a hemispheric read of a four-box variable, which averaged each hemisphere's boxes equally and ignored the model's grid weights. ([#236](https://github.com/lewisjared/rscm/pull/236))
- Fixed checkpointing, restoring, pickling and copying a model whose component has a NaN or infinite parameter or state, such as a FaIR aerosol-cloud driver with a NaN baseline.
  Records now write a non-finite float as the string `"NaN"`, `"inf"` or `"-inf"`, and timeseries keep infinities too.
  Records that wrote NaN timeseries values as `null` still load.
  NumPy scalars of any numeric type, and NumPy arrays, are accepted as component parameters. ([#240](https://github.com/lewisjared/rscm/pull/240))

### Improved Documentation

- Reworked the getting started guide around a short quickstart
  that runs the two-layer model from its default parameters,
  and added a common errors section.
  Made the FaIR calibrated-member example runnable from a clone of the repository,
  and said where the calibration data comes from.
  Fixed stale MAGICC and key concepts examples,
  and documented the MAGICC time axis requirement and emissions key format.
  The notebooks now skip graph rendering with a note when Graphviz is not installed. ([#224](https://github.com/lewisjared/rscm/pull/224))
- Checked the tutorials and reference pages against the current API and fixed claims the code no longer matched,
  such as unit conversion and regional aggregation applying only to Rust components,
  an output lagging its input by one step, and stale example output.
  Added the architecture decision records to the navigation,
  and removed the RustRover tips and the finished FaIR port notes. ([#229](https://github.com/lewisjared/rscm/pull/229))
- The [units tutorial](notebooks/units_tutorial.py) now says Python components get unit conversion like Rust components, and covers `convert_to` and initial values with units. ([#230](https://github.com/lewisjared/rscm/pull/230))

### Trivial/Internal Changes

- [#223](https://github.com/lewisjared/rscm/pull/223)


## rscm 0.8.0 (2026-11-08)

### ⚠️ Breaking Changes ⚠️

- Components are now linked to their producers wherever they were registered,
  so registration order no longer changes a model.
  A feedback loop must be broken with `ModelBuilder.with_lag` or `ModelBuilder.with_lag_for`,
  otherwise `build()` fails with an error that suggests which edge to lag. ([#196](https://github.com/lewisjared/rscm/pull/196))
- `build()` now fails when an input has no producer, exogenous data or initial value,
  with an error that names each missing variable and the components that read it.
  Call `ModelBuilder.with_missing_exogenous_allowed()` to build anyway, with the missing inputs filled with NaN. ([#197](https://github.com/lewisjared/rscm/pull/197))
- `ModelBuilder.build()` now converts exogenous timeseries into the unit the model stores each variable in,
  the schema's unit or otherwise the unit the components declare.
  Data in a unit with a different dimension, or a unit the parser cannot read, now fails the build
  rather than running with wrong values. ([#198](https://github.com/lewisjared/rscm/pull/198))
- `ModelBuilder.build()` now fails when an input declares a different timeseries type from its producer, or when a state variable is an average, unless `with_state_type_check(False)` is set. ([#199](https://github.com/lewisjared/rscm/pull/199))
- Replaced `Model.debug_info()` with `Model.coupling()`, which lists components in the order the runtime steps them, every edge with whether it lags, and each variable's source and timeseries type.
  Inputs read from another component are now tagged `(upstream from X)` or `(lagged from X)`, and exogenous inputs `(exogenous)` instead of `(exo)`. ([#200](https://github.com/lewisjared/rscm/pull/200))
- `interpolate(t)` on input windows now holds the first or last stored value beyond the time axis instead of extrapolating. ([#201](https://github.com/lewisjared/rscm/pull/201))
- Schema aggregates now read each contributor by its source and timeseries type.
  A point is read at the step end, as before.
  An average is read with `get()`, so an exogenous average contributor gives its value for the step
  instead of the next step's.
  `with_lag` on a contributor now lags the aggregate's read too. ([#203](https://github.com/lewisjared/rscm/pull/203))
- Removed the old input window accessors in Rust and Python:
  `at_start()`, `at_end()`, `previous()`, `at_offset()`, `last_n()`, `last_n_converted()`,
  the `*_all()` forms other than `get_all()`,
  `current_global()`, `previous_global()`, `time()`, `index()` and `all()`,
  and `current_index` on Python windows.
  Read inputs with `get()`, `interval()` and `history(n)`, and a fixed calendar year with `interpolate(t)`.
  `get()` no longer falls back to the step's start for an upstream output on the last time point.
  It panics with the variable name in Rust and raises `ValueError` in Python.
  Rust window constructors take the variable's name in place of the current time. ([#204](https://github.com/lewisjared/rscm/pull/204))
- Averages are now stored at the start of the step they cover, as input files and MAGICC7 label them.
  Prescribing an average with values a model wrote for it now gives the same results as modelling it.
  Every average a component writes, such as emissions, carbon fluxes, lifetimes,
  `Nitrogen Limitation Factor` and `Surface Temperature|Annual Mean`, moves one time point earlier
  and has no value at the last time point.
  A lag on an average now fails `build()`.
  `run_magicc` and `run_magicc_emissions` take one emission value per year, `len(years)` in all,
  instead of one per interval.
  `ClimateUDEB.initial_values` no longer returns `Surface Temperature|Annual Mean`.
  See [Points and Averages](key_concepts.md#points-and-averages). ([#205](https://github.com/lewisjared/rscm/pull/205))
- Prescribed points are now read at the step's end, as upstream outputs are,
  so `get()` returns the same value whether a point is prescribed or modelled.
  A component's own state and a lagged edge still read the step's start.
  A component that read an exogenous point with `get()` now sees the next value,
  and one that read `interval()[1]` for it can use `get()`.
  A lag holds when its variable is prescribed, so a prescribed run must declare the lags of the coupled run.
  `rscm.magicc.full.LAG` and `LAG_FOR` hold MAGICC7's lags.
  Calling `solve` on a component outside a model now needs a value at `t_next` for each point input,
  and the Rust `extract_state` takes the component's input definitions.
  See [Points and Averages](key_concepts.md#points-and-averages). ([#206](https://github.com/lewisjared/rscm/pull/206))
- `Target.get_variable` now returns a read-only `VariableTarget`,
  because edits to the copy it returned were silently lost.
  `VariableTarget` can no longer be constructed and lost `add`, `add_relative` and `with_reference_period`.
  Use `Target.add_observation`, `add_observation_relative` and `set_reference_period` instead.
  In Rust, sampler progress callbacks now return `Result<()>`, and an `Err` stops the run.
  `InputState::to_hashmap` was removed. ([#209](https://github.com/lewisjared/rscm/pull/209))
- Reworked the vocabulary of the whole API for consistency,
  following the new [glossary](https://github.com/lewisjared/rscm/blob/main/GLOSSARY.md).
  Every rename is breaking and no aliases are kept.

  - Prescribed is now the term for data supplied to a model.
    `with_exogenous_variable` and `with_exogenous_four_box_variable`
    were merged into `with_prescribed_variable`,
    which takes a `Timeseries`, `FourBoxTimeseries` or `HemisphericTimeseries`.
    `VariableSource` is now `{Prescribed, Upstream, Lagged, OwnState}`.
    `VarSource` and `VariableType` were removed,
    so `TimeseriesCollection.add_timeseries` takes only a name and a timeseries.
    `InputState.get_global` was removed.
    Declare the input as scalar and read `get_scalar_window(name).get()` for a global mean.
  - `RequirementDefinition` and `RequirementType` became `VariableDefinition` and `VariableRole`.
    `Input.to_requirement`, `Output.to_requirement` and `State.to_requirement` became `to_definition`.
  - `with_rust_component` and `with_py_component` were merged into `with_component`.
    The core component Protocol is now `RustComponent`, `CustomComponent` was removed,
    and `PythonComponent.build(c)` became `PythonComponent(c)`.
  - A variable's unit is `unit` everywhere (`Timeseries(unit=)`, `Timeseries.unit()`),
    and its grid is `grid` (`get_grid`).
    Window constructors, `TimeAxis.at` and `TimeAxis.at_bounds` take `time_index`.
  - Enum values are snake_case strings,
    for example `grid="four_box"`, `timeseries_type="average"` and `operation="sum"`.
    `grid_name()` on the grid classes returns `scalar`, `four_box` or `hemispheric`.
    `AggregateOp::Weighted` became `WeightedSum`.
    MAGICC `IRFForm` tags are `polynomial` and `exponential_sum`.
    Method names from MAGICC7 and FaIR keep their source spelling (`OLBL`, `IPCCTAR`, `leach2021`).
  - Type and enum member names keep acronyms upper case, as in `ClimateUDEB` and `RSCMError`.
    `GhgForcing`, `GhgSpecies`, `IrfForm`, `FgasRegions` and `LamcalcParams` became
    `GHGForcing`, `GHGSpecies`, `IRFForm`, `FGasRegions` and `LAMCALCParameters`,
    and `ForcingMethod::Ipcctar` and `ForcingMethod::Olbl` became `IPCCTAR` and `OLBL`.
    FaIR types lost their `Fair` prefix, and every component's parameter type ends in `Parameters`.
    Typetag names are namespaced as `fair.<Type>` and `magicc.<Type>`, so saved models must be serialised again.
    Nested MAGICC parameter records dropped the suffix:
    `DischargeCase`, `AntarcticRegion`, `AntarcticDischarge`, `GreenlandDischarge`, `Glacier`,
    `SurfaceMassBalance`, `ThermalExpansion`, `PermafrostSoil` and `PrognosticFixation`.
  - `AggregatorComponent` became `AggregateComponent`,
    and the coupling labels an aggregate's component `Aggregate:<name>` instead of `Aggregator:<name>`.
  - `GasMode`, `DriverKind` and `CloudDriverKind` were merged into `Driver`,
    and `OceanCarbonModel` became `OceanCarbonMethod`.
    MAGICC7 integer switches became named values (`efficacy_method`, `ocean_temperature_profile`).
  - Runners take a `TimeAxis` as `time_axis` instead of arrays of years or time bounds.
    `Timeseries.from_values` takes its axis as `time_axis=` instead of `time=`.
    `rscm.magicc.with_lags` publishes the MAGICC lags,
    `rscm.fair.build_components` became `rscm.fair.components`,
    and `rscm.config.build_two_layer_model` was removed in favour of `build_model`.
  - Parameter fields use full words,
    for example `erf_2xco2`, `vertical_diffusivity`, `oh_lifetime`, `npp_to_plant_fraction`
    and `include_permafrost`.
    MAGICC7 configuration keys still map to the renamed fields,
    and the MAGICC config key `climate_sensitivity` is now `ecs`.
    `HalocarbonChemistryParameters.eesc_delay` became `stratospheric_delay`,
    and the example `LinearConcentration` takes `co2_pi`.
  - `ForcingAgent.co2_efficacy` became `use_co2_internal_efficacy`.
  - `LAMCALCParameters` takes the box area fractions as a `FourBoxGrid` in `grid`,
    in place of `fgno`, `fgnl`, `fgso` and `fgsl`.
    `ClimateUDEBParameters.global_box_fractions()` and `ForcingAggregationParameters.area_fractions()`
    became `grid()`.
  - `ClimateUDEBState` fields use full words:
    `ocean_temperatures`, `land_temperatures`, `ground_temperatures`, `north_south_heat_flux`,
    `initial_polar_sinking_temperature` and `initial_mixed_layer_temperature`.
  - `GHGForcing::co2_doubling_erf` became `erf_2xco2`,
    and `AerosolIndirect::preindustrial_burden` became `burden_pi`.
    `TerrestrialCarbonParameters` methods `frac_npp_to_soil` and `frac_deforest_soil`
    became `npp_to_soil_fraction` and `deforestation_soil_fraction`.
  - The `rscm.magicc.prescribed` forcing builders take `harmonisation_target` and `harmonisation_reference_year`
    instead of `target` and `target_year`.
    `nitrate` takes `burden_pi`, `optical_thickness_pi` and `burden_to_optical_thickness_exponent`,
    and `cloud_albedo` takes `pattern_reference_year` instead of `pattern_year`.
  - Calibration uses `log_pdf`, `std_dev`, `n_iterations`, `n_parameters`, `parameters=`, `parameter_names`,
    `best_parameters`, `Optimiser`, `optimise`, `normalise=` and `centre=`.
  - `build_models` and `run_models` take `n_threads` instead of `threads`.
  - Variable names follow gcages and MAGICC7, for example `Atmospheric Concentrations|CO2`,
    `Surface Air Temperature Change`, `Emissions|CO2|Biosphere`, `Inverse Emissions|CH4`,
    `Effective Radiative Forcing|Aerosols|Direct Effect` and `Net Atmosphere to Land Flux|CO2`.
    Shared names live in the new `rscm.names` module,
    which also translates MAGICC7 names with `convert_variable_name`.
  - MAGICC `ClimateUDEB` writes `Ocean Heat Content` as a global integral in `J`,
    where it used to write a per-area value in `J/m^2`.
    This matches FaIR, whose `Ocean Heat Content Change` became `Ocean Heat Content`.
  - Emissions use the gcages units, such as `Mt CO2/yr`, `Mt SO2/yr`, `Mt NO2/yr` and `kt N2O/yr`.
    MAGICC components convert them to their own units as they read them.
  - Unit strings now read a species after a mass unit,
    so `Gt C/yr` equals `GtC/yr` and `Mt CH4/yr` is a mass of methane.
    Units of one species family convert by molecular mass ratio, and units of different species never convert.
    `Unit.normalized()` became `Unit.normalised()`,
    which returns the compact form, such as `W/m^2` and `Mt CO2/yr`.
  - `RSCMError::CircularDependency` became `RSCMError::FeedbackLoop`,
    and `RSCMError::WrongUnits` became `RSCMError::WrongUnit`.
  - `run_magicc7` now raises `ValueError` for unknown `component_parameters` and `initial_concentrations` keys,
    which it used to ignore.

  ([#210](https://github.com/lewisjared/rscm/pull/210))
- Removed the `OceanSurfacePartialPressure` component and the `rscm_components::components::ocean_carbon_cycle` module.
  Its code did not follow the Joos et al. (2001) equation it documented.
  The MAGICC `OceanCarbon` component calculates the ocean surface partial pressure of CO2. ([#212](https://github.com/lewisjared/rscm/pull/212))
- Split building a MAGICC model from running it, as in FaIR.
  `rscm.magicc.emissions_driven` and `rscm.magicc.concentration_driven` are separate models,
  each with `build_model(config, inputs, time_axis)`, which returns an unrun `Model`, and `run_model`.
  `rscm.magicc.full.from_magicc7` translates MAGICC7's parameters, input files and emissions
  into their configuration and inputs, and `concentration_driven=True` prescribes every concentration.
  The configuration is a plain dict of component parameters and initial values,
  so it can be edited before building.
  Removed `run_magicc7`, `run_magicc`, `run_magicc_emissions`, `Emissions`, `CO2Emissions` and `MAGICCResult`,
  and the MAGICC concentration baseline comparison.
  `with_lags` moved from `rscm.magicc.full` to `rscm.magicc.model`,
  and `run_components` moved there as `run_from_components`.
  See [MAGICC runs](magicc_runs.md). ([#213](https://github.com/lewisjared/rscm/pull/213))
- Removed `build_model` and `run_model` from `rscm.fair`, `rscm.magicc.emissions_driven`
  and `rscm.magicc.concentration_driven`, and `rscm.fair.run_fair`.
  Use `setup_model(...).build()` or `setup_model(...).run()`,
  or `rscm.spec.run_all` for many setups.
  Replaced `rscm.magicc.model.build` with `setup`, which returns a `ModelSetup`,
  and removed `rscm.magicc.model.run_from_components`. ([#215](https://github.com/lewisjared/rscm/pull/215))

### Features

- Added `timeseries_type`, which declares whether a variable is a point or an average.
  It defaults from the unit, so a unit per time such as `GtC / yr` is an average and anything else is a point.
  Inputs inherit their producer's type, and `ModelBuilder.with_timeseries_type` declares the type of an exogenous variable.
  `Model.timeseries_type` returns the resolved type.
  See [Points and Averages](key_concepts.md#points-and-averages). ([#199](https://github.com/lewisjared/rscm/pull/199))
- Input windows gained `get_time()`, `history(n)`, `history_len()` and `interval()`, in Rust and Python.
  `history(n)` reads `n` steps before `get()` and returns `None` before the first step.
  `interval()` gives a point's values at the start and end of the step, and raises for an average.
  `interpolate(t)` now exists on every window type and reads the stored series at any time.
  Python windows take keyword-only `times`, `source` and `timeseries_type` arguments,
  and `VariableSource` is exported from `rscm.core`. ([#201](https://github.com/lewisjared/rscm/pull/201))
- The MAGICC and FaIR `ForcingAggregation` components now write
  `Effective Radiative Forcing|Greenhouse Gases`, `|Aerosols` and `|Anthropogenic`
  with MAGICC7's definitions.
  Each forcing agent takes a required `category`
  (`greenhouse_gas`, `aerosol`, `anthropogenic` or `natural`) that picks its subtotals.
  `rscm.magicc.full` and `rscm.fair` set it for their own agents. ([#210](https://github.com/lewisjared/rscm/pull/210))
- Added the `ComponentMetadata` derive for components that build their variables from their parameters,
  so they get component pages.
  `ComponentIO` variables now accept a `description` key, shown in the component page's IO tables. ([#211](https://github.com/lewisjared/rscm/pull/211))
- Added a concentration-driven MAGICC model, `rscm.magicc.concentration_driven`,
  with land and ocean carbon following the prescribed CO2 and inverse CH4 emissions.
  It matches a MAGICC7 v7.5.3 concentration-driven SSP2-4.5 run. ([#213](https://github.com/lewisjared/rscm/pull/213))
- Added `rscm.spec`, which describes a model as data before it is built.
  A `ModelSpec` holds the components with their parameters, the lags and the initial values,
  and `bind` adds prescribed data and a time axis to give a `ModelSetup`.
  A setup lists the inputs the model needs, prints a summary and builds or runs the model,
  and `rscm.spec.diff` shows what differs between two setups.
  `rscm.fair` and both MAGICC models gained `setup_model`.
  `rscm.spec.run_all` builds and runs many setups in parallel, from any model.
  `rscm.fair.run_ensemble` runs the configurations of each scenario in parallel.
  `ModelBuilder.prescribed_inputs` lists every input no component produces and whether it is supplied.
  See [Model Specs and Setups](key_concepts.md#model-specs). ([#215](https://github.com/lewisjared/rscm/pull/215))

### Bug Fixes

- Python components whose `solve` takes a dict of inputs now get each input's `get()` value,
  with unit conversion, the point and average rules and the model's grid weights.
  Before, they got the last stored value of each series, unconverted.
  `Chain.to_dataframe` now labels walkers and iterations correctly for a chain from a single run.
  Random search now samples from the prior, so Normal and LogNormal priors work.
  Sampling now fails with the first underlying error when no initial walker has a finite log posterior.
  Exceptions raised in a progress callback now stop the run and reach the caller instead of being printed.
  The missing initial value error now names `with_initial_values`. ([#209](https://github.com/lewisjared/rscm/pull/209))

### Improved Documentation

- Guides, tutorials and examples now read inputs with `get()`, `interval()` and `history()`
  in place of `at_start()`, `at_end()` and `previous()`. ([#203](https://github.com/lewisjared/rscm/pull/203))
- Added component pages for every FaIR component and for the MAGICC
  `HalocarbonChemistry`, `OzoneForcing` and `ForcingAggregation` components.
  MAGICC pages now list their parameters.
  MAGICC and FaIR pages moved to `components/magicc-<name>.md` and `components/fair-<name>.md`. ([#211](https://github.com/lewisjared/rscm/pull/211))


## rscm 0.7.0 (2026-11-05)

### ⚠️ Breaking Changes ⚠️

- Dropped support for Python 3.11 and 3.12, following [SPEC 0](https://scientific-python.org/specs/spec-0000/).
  RSCM now requires Python 3.13 or later, numpy 2.3 or later and pandas 2.3 or later. ([#179](https://github.com/lewisjared/rscm/pull/179))

### Features

- Added the `rscm.components` entry point group.
  Installed packages that declare it have their components found by `Component.get_component()` without an import.
  See [External Modules](external_modules.md) for how to package a module outside the RSCM repository. ([#170](https://github.com/lewisjared/rscm/pull/170))
- Added `rscm.core.build_models` and `rscm.core.run_models`, which build and run many independent models in parallel on a rayon thread pool.
  Results are the same as running the models in turn, and `threads` limits the thread count.
  See [Running Many Models](key_concepts.md#running-many-models). ([#180](https://github.com/lewisjared/rscm/pull/180))
- Added `rscm.fair`, a port of FaIR v2.2.5 as RSCM components that matches FaIR to a relative tolerance of 1e-9.
  `run_fair()` runs a FaIR configuration, `run_ensemble()` runs many configurations and scenarios and returns xarray in FaIR's layout,
  and `from_fair()` converts a configured `fair.FAIR`.
  Loaders read FaIR's species and fair-calibrate calibration CSVs.
  The components use RSCM variable names, so they can be combined with MAGICC components.
  Install the `fair` extra for `from_fair()` and `run_ensemble()`.
  See [FaIR runs](fair_runs.md). ([#181](https://github.com/lewisjared/rscm/pull/181))

### Bug Fixes

- Fixed MAGICC7 parity of the derived CH4 and N2O natural emission budgets on Python 3.12 and later, where the built-in `sum` rounds differently from MAGICC7. ([#179](https://github.com/lewisjared/rscm/pull/179))

### Trivial/Internal Changes

- [#177](https://github.com/lewisjared/rscm/pull/177), [#178](https://github.com/lewisjared/rscm/pull/178), [#182](https://github.com/lewisjared/rscm/pull/182)


## rscm 0.6.1 (2026-11-04)

### ⚠️ Breaking Changes ⚠️

- `prescribed_concentrations` and `natural_emissions` in `rscm.magicc.full` now take `inputs` from `load_inputs` in place of a directory.
  `load_inputs` also reads the concentration files that exist, so `run_magicc7(..., inputs=load_inputs())` runs without reading any file.
  An `inputs` mapping passed to `run_magicc7` must now hold these concentration histories too, so build it with `load_inputs` rather than by hand. ([#165](https://github.com/lewisjared/rscm/pull/165))

### Features

- Models with Python components can now be saved and restored with `to_toml()` and `from_toml()`.
  A component is saved through `Component.to_json()` and restored with `from_json()`, so its class must be importable at module level.
  Override both methods for components holding non-JSON attributes. ([#168](https://github.com/lewisjared/rscm/pull/168))

### Improvements

- Sped up emissions-driven `run_magicc7` runs from about 508 ms to 25 ms each with bit-for-bit identical results, so a 600-member ensemble takes about 1 s on a 32-worker process pool.
  `Model.run` now releases the GIL, so models can also run in threads. ([#165](https://github.com/lewisjared/rscm/pull/165))

### Bug Fixes

- Deserialising `ClimateUDEB` now rebuilds its derived fields from the parameters, so a component restored from JSON or TOML runs instead of panicking. ([#165](https://github.com/lewisjared/rscm/pull/165))
- Python components now read inputs through the same windows as Rust components.
  `at_end()` returns the upstream output from the current step, and inputs get schema unit conversion and grid aggregation.
  An exception in a Python `solve()` now raises `RuntimeError` with the component name, timestep and traceback instead of a `PanicException`. ([#168](https://github.com/lewisjared/rscm/pull/168))

### Improved Documentation

- Made the documentation easier to read.
  The tutorials hide setup and plotting code, the MAGICC module specs share one structure,
  and component pages render their equations and lists properly.
  Also fixed broken links in the notebooks, the notebook download links and the changelog links. ([#166](https://github.com/lewisjared/rscm/pull/166))
- Removed the module numbers from the MAGICC module specs, component docs and the coupled MAGICC tutorial.
  MAGICC7 does not number its modules, so the docs now name each module instead. ([#167](https://github.com/lewisjared/rscm/pull/167))


## rscm 0.6.0 (2026-11-04)

### ⚠️ Breaking Changes ⚠️

- Upgrade calibration RNG dependencies to rand 0.10, rand_distr 0.6 and rand_chacha 0.10. Rust callers supplying custom RNGs must use the rand 0.10 traits. Seeded sampling sequences may differ from the previous rand 0.8 implementation. ([#96](https://github.com/lewisjared/rscm/pull/96))
- Migrated from unmaintained `bincode` to actively maintained `postcard` for binary serialization in `rscm-calibrate`.

  **Breaking change**: Checkpoint files (`.checkpoint` and `.chain` files) created with previous versions cannot be loaded with this version due to the serialization format change. Users must either:

  - Complete any in-progress MCMC sampling runs before upgrading
  - Discard existing checkpoint files and restart sampling

  ([#113](https://github.com/lewisjared/rscm/pull/113))
- Restructured terrestrial carbon cycle from 4 pools (plant, detritus, soil, humus) to 3 pools (plant, detritus, soil) to match MAGICC7. The `humus_pool_pi`, `humus_temp_sensitivity`, and `frac_soil_to_humus` parameters have been removed. The `enable_fertilization` and `enable_temp_feedback` boolean parameters have been replaced by `fertilization_yrstart` and `tempfeedback_yrstart` year-based controls. ([#131](https://github.com/lewisjared/rscm/pull/131))
- Rejected the unsupported legacy co2_tempfeedback_switch instead of silently using enabled feedback defaults. Configure temperature feedbacks explicitly on each component. ([#132](https://github.com/lewisjared/rscm/pull/132))
- Updated the ODE solver and nalgebra together to keep IVP vector types compatible. Rust callers using nalgebra vectors must use nalgebra 0.34, which requires Rust 1.87 or newer. ([#137](https://github.com/lewisjared/rscm/pull/137))
- Reworked MAGICC component interfaces to match MAGICC7.

  - `CO2Budget` no longer took `Emissions|CO2|Land Use`, because `Carbon Flux|Terrestrial` already included land-use emissions. It took `Emissions|CO2|CH4 Oxidation` instead.
  - `OceanCarbon` took `Surface Temperature`, fossil emissions, CH4 oxidation and the land flux instead of `Sea Surface Temperature`, so that atmospheric CO2 could evolve within the year. `pco2_pi` defaulted to the initial ocean pCO2.
  - `CH4Chemistry` replaced `ch4_pi`, `tau_oh` and the reference emissions with `feedback_start_year`, `tau_total_init` and `mixbox_size`. Its defaults changed to the MAGICC7 values.
  - `N2OChemistry` replaced `n2o_pi` with `feedback_start_year` and required `Surface Temperature` for the meridional flux feedback.
  - `CH4Chemistry`, `N2OChemistry` and `OceanCarbon` rejected non-annual timesteps.
  - `run_magicc` defaulted the climate `rf_2xco2` to the CO2-doubling ERF of the forcing configuration, about 3.9 W/m² for OLBL.

  ([#158](https://github.com/lewisjared/rscm/pull/158))
- `OzoneForcing` now follows MAGICC7's ozone module.
  It reads N2O and the previous year's fossil and AFOLU NOx, CO and NMVOC emissions
  (`Emissions|<gas>|Fossil` and `Emissions|<gas>|AFOLU`),
  measures changes from the first year of the run,
  and writes the ozone due to N2O and temperature as separate agents.
  The `eesc_reference`, `ch4_pi`, `nox_pi`, `co_pi`, `nmvoc_pi` and `temp_feedback_scale` parameters
  were removed.

  `HalocarbonChemistry` parameters follow MAGICC7's species table.
  Each species now has separate OH and stratospheric lifetimes and `molecular_mass` replaces `molecular_weight`.
  The global settings were renamed, for example `br_multiplier` to `br_vs_cl_scale`.

  `GhgForcing` now also writes `Effective Radiative Forcing|2xCO2`
  and `Effective Radiative Forcing|CH4 Oxidation Stratospheric H2O`,
  and `ClimateUDEB` writes `Equilibrium Climate Sensitivity`.
  A model built with a `VariableSchema` must declare them. ([#159](https://github.com/lewisjared/rscm/pull/159))

### Features

- Added Python regression test framework for validating MAGICC component implementations against Fortran MAGICC7 reference outputs. Tests cover concentration-driven runs, emissions-driven runs, climate sensitivity sweeps, and CO2-only forcing mode. All 9 tests are skipped pending MAGICC component implementation. ([#70](https://github.com/lewisjared/rscm/pull/70))
- Added MAGICC components: `ClimateUDEB` (four-box energy balance), `CH4Chemistry`, `N2OChemistry`, `HalocarbonChemistry`, `TerrestrialCarbon`, `OceanCarbon`, `CO2Budget`, `OzoneForcing`, `AerosolDirect`, and `AerosolIndirect`. ([#73](https://github.com/lewisjared/rscm/pull/73))
- Added TOML-based configuration layer for defining and loading model configurations.
  This includes base config classes, a component registry, parameter metadata introspection, and a model builder.

  Example configurations for the two-layer model are provided in `configs/`. ([#74](https://github.com/lewisjared/rscm/pull/74))
- Added GHG radiative forcing component (`GhgForcing`) supporting IPCCTAR (Myhre et al. 1998) and Etminan (2016) methods for CO2, CH4, and N2O forcing with rapid adjustment factors. ([#111](https://github.com/lewisjared/rscm/pull/111))
- Added LAMCALC iterative feedback parameter solver, temperature-dependent vertical diffusivity, and time-varying ECS to the ClimateUDEB component, improving MAGICC7 parity for ERF-to-temperature calculations. ([#120](https://github.com/lewisjared/rscm/pull/120))
- Aligned ocean UDEB tridiagonal solver with MAGICC v7.5.3 (AREAFACTOR_DIFFFLOW, DZ1 half-thickness, time-varying alpha_eff, area-weighted upwelling temperature). Added 10 progressive ocean regression tests comparing against MAGICC reference data, with 6 passing at 15% tolerance. ([#121](https://github.com/lewisjared/rscm/pull/121))
- Added internal efficacy computation for CO2 forcing. After LAMCALC convergence, the CO2 internal efficacy is now computed from the regional forcing pattern and coupling matrix inverse. A new `efficacy_apply` parameter (default 0, AR6 mode = 2) gates whether effective forcing is adjusted by `prescribed_efficacy / internal_efficacy`. The public `calc_internal_efficacy()` function supports computing efficacy for any agent's spatial forcing pattern.

  Changed the default `rf_regions_co2` from uniform `[1.0, 1.0, 1.0, 1.0]` to the MAGICC7 AR6 calibration values `[1.4089, 1.37045, 1.43333, 1.33257]`. This affects the LAMCALC-derived feedback parameters and equilibrium temperature pattern even when `efficacy_apply = 0`. ([#126](https://github.com/lewisjared/rscm/pull/126))
- Added regional CO2 forcing distribution (qfrac) in the climate solve loop and prescribed efficacy mode (`efficacy_apply=1`). Forcing is now distributed per-box using the CO2 regional pattern, consistent with LAMCALC calibration. ([#128](https://github.com/lewisjared/rscm/pull/128))
- Upgraded terrestrial carbon cycle to near-parity with MAGICC7 `TERRCARBON2` with three CO2 fertilization methods (logarithmic, Gifford, sigmoid with blending), time-varying turnover times, no-feedback reference pools for regrowth attribution, and mass conservation correction. The CO2-plus-temperature scenario retains maximum relative differences of 0.22% for the plant pool and 0.68% for the soil pool because processed feedback temperatures are not yet implemented. ([#131](https://github.com/lewisjared/rscm/pull/131))
- Added a shared MAGICC runner for concentration-driven and partial CO2 emissions-driven experiments with prescribed carbon sinks and residual forcing. Runs now report their input sources and validate finite outputs. ([#144](https://github.com/lewisjared/rscm/pull/144))
- Added an offline SSP245 concentration baseline report with complete annual forcing and temperature comparisons, input validation, and explicit provenance and alignment limitations. ([#145](https://github.com/lewisjared/rscm/pull/145))
- Added `rscm.magicc.run_magicc_emissions` and `Emissions` for emissions-driven runs that calculate CO2, CH4 and N2O with the coupled carbon cycle and chemistry. Temperature feeds back on the land and ocean sinks and on the CH4 and N2O lifetimes. Against MAGICC7 v7.5.3 SSP245 run emissions-driven from 1750, concentrations stay within 0.5 ppm CO2 and 3 ppb CH4, and temperature within 0.02 K. Also added `CH4OxidationBuilder`, which adds the CO2 released by oxidation of fossil CH4. ([#158](https://github.com/lewisjared/rscm/pull/158))
- Added the remaining MAGICC7 processes needed to run its default configuration from emissions.

  - Added a `Permafrost` component reproducing MAGICC7's permafrost carbon feedback.
    Setting `permafrost` on `CH4Chemistry`, `CH4Oxidation`, `OceanCarbon` and `CO2Budget`
    feeds its emissions back.
  - Added `ForcingAggregation`,
    which applies MAGICC7's efficacies and regional patterns to every forcing agent.
    An agent's `sum_of` builds it from other agents before efficacy,
    `summation` sets MAGICC7's order of addition,
    and `ForcingAggregationBuilder.internal_efficacies` reports each agent's internal efficacy.
  - `HalocarbonChemistry` with `fgas_regions` and `OzoneForcing` with `trop_regions`
    write four-box forcing spread as MAGICC7 spreads it.
  - Added `rscm.magicc.full.REWRITTEN_PARAMETERS`,
    the parameters MAGICC7 rewrites at run time and that its configuration file does not show.
  - Added `rscm.magicc.prescribed`, which calculates MAGICC7's prescribed aerosol, land-use,
    solar and volcanic forcing from its input files.
  - `ClimateUDEB` gained regional forcing, a time-varying CO2 doubling forcing
    and monthly forcing such as volcanic eruptions.
  - `HalocarbonChemistry` covers all 41 MAGICC7 species, and `OzoneForcing` follows MAGICC7's ozone module.
  - `ModelBuilder` gained `with_prescribed_variable` and `with_initial_grid_values`.
  - Added `rscm.magicc.full.run_magicc7`, which runs the full chain from emissions
    with MAGICC7's default parameters and packaged input files.
  - `TerrestrialCarbon` gained MAGICC7's nitrogen limitation of NPP through its `nitrogen` parameters.
    It reads `Nitrogen Deposition` and `Nitrogen Fixation`
    and writes the nitrogen pool, fluxes and limitation factor.
    `run_magicc7` enables it with `ncycle_apply`.
  - Added a `SeaLevelRise` component for MAGICC7's glacier and ice sheet contributions to sea level.
    `ClimateUDEB` calculates thermal expansion and the annual mean warming when `thermal_expansion` is set.
    `run_magicc7` adds both with `out_sealevel`.
  - `CO2Budget`, `OceanCarbon`, `CH4Chemistry`, `CH4Oxidation`, `N2OChemistry` and `HalocarbonChemistry`
    gained MAGICC7's switch from prescribed concentrations to emissions.
    Until `concentration_switch_year` (`fgas_switch_year` and `mhalo_switch_year` for halocarbons)
    they read `Atmospheric Concentration|<gas>|Prescribed`.
    `CH4Chemistry` then writes the inverse emissions `Emissions|CH4|Inverse`.
    `run_magicc7` prescribes concentrations up to 2015 from MAGICC7's packaged files,
    as MAGICC7 does by default.
  - `CH4Chemistry` writes its OH lifetime `Lifetime|CH4|OH`
    and the effective lifetime `Lifetime|CH4|Effective` that `CH4Oxidation` uses.
  - Added `rscm.magicc.full.natural_emissions`,
    which calculates the natural CH4 and N2O emissions that close MAGICC7's budget.
  - Added `rscm.magicc.prescribed.volcanic_pattern`,
    which derives MAGICC7's volcanic forcing pattern from the run's monthly forcing.
  - `run_magicc7` reads MAGICC7's method switches `core_co2ch4n2o_rfmethod`, `co2_fertilization_method`,
    `co2_plantboxresp_fertscale`, `co2_feedbackfactor_*` and `co2_tempfeedback_switch`.
    It rejects `co2_plantboxresp_method` other than 2, the only respiration method implemented.

  The full chain matches MAGICC7's default SSP245 run from 1750 to 2104 in its binary output,
  as do the emissions-driven runs with permafrost, nitrogen limitation or sea level rise.
  Runs that change one method switch stay within 7.1e-15 K of MAGICC7.

  ([#159](https://github.com/lewisjared/rscm/pull/159))

### Improvements

- Added `ComponentState` trait for components requiring persistent internal state across `solve()` calls, with JSON checkpoint/restore support for model serialization. ([#73](https://github.com/lewisjared/rscm/pull/73))
- Coupled ground heat reservoir into land-ocean equilibrium equations, fixing a ~6% warm bias in the ClimateUDEB ground heat test. Tightened GHG forcing regression tolerances from 0.1% to 0.001% and added phased tolerance checking (shock/convergence/final) for ocean regression tests. ([#123](https://github.com/lewisjared/rscm/pull/123))
- Align ClimateUDEB substep forcing timing with MAGICC7 convention, fixing ocean tests 08 (SST-to-SAT) and 10 (full default) and reducing ECS sweep bias from 7.5x to 0.8x. ([#124](https://github.com/lewisjared/rscm/pull/124))
- Switched the default initial ocean temperature profile to the CMIP5 multi-model mean (matching MAGICC7's `CORE_SWITCH_OCN_TEMPPROFILE=2`) with per-hemisphere profiles, and fixed the ground heat coupling to use MAGICC7's explicit formulation instead of absorbing K_LG into the coupled feedback system. Together these reduced parity failures from 11/33 to 1/33, with all ECS sweep values (1.5-4.5) and efficacy tests now passing. Maximum temperature error reduced from ~5% to ~1.2%. ([#129](https://github.com/lewisjared/rscm/pull/129))
- Added multi-model ocean carbon IRF support with `IrfForm` enum (Polynomial, ExponentialSum) and `OceanCarbonModel` enum (3D-GFDL, 2D-BERN, HILDA). Switched the default ocean carbon model from 2D-BERN to 3D-GFDL to match MAGICC7's default configuration, and fixed the temperature sensitivity parameter from 0.0423 to 0.03717879 (`OCEANCC_TEMPFEEDBACK`). ([#130](https://github.com/lewisjared/rscm/pull/130))

### Bug Fixes

- Aligned ClimateUDEB ocean solver with MAGICC7 Fortran source, fixing area factor application and inter-hemispheric heat exchange formulation. Test 07 (K_NS exchange) parity improved by 95% and test 05 (temperature-dependent diffusivity) by 77%. ([#125](https://github.com/lewisjared/rscm/pull/125))
- Reject nonannual terrestrial carbon timesteps through all solver entry points and include the mass conservation correction in the respiration diagnostic. Nonannual model intervals return a component error through the model runner. ([#132](https://github.com/lewisjared/rscm/pull/132))
- Aligned GHG forcing with its concentration boundary and initialized forcing in the MAGICC runner. Model execution now orders producers before consumers and reports component failures through Python exceptions or Rust's fallible run methods. ([#144](https://github.com/lewisjared/rscm/pull/144))
- Fixed biases in the MAGICC chemistry and carbon cycle. These were the main ones:

  - Land-use emissions were counted twice in the CO2 budget.
  - CH4 and N2O integrated from the previous year's concentration.
  - The ocean outgassed at the start of the run.
  - Carbon-cycle and chemistry feedbacks saw an unweighted mean of the four temperature boxes rather than the area-weighted mean.

  ([#158](https://github.com/lewisjared/rscm/pull/158))
- `ClimateUDEB` now matches MAGICC7 from its own forcing.

  - The first year runs the substep at its start, as MAGICC7 does.
  - Ocean diffusivity varies with the layer index rather than depth,
    so the mixed layer thickness no longer shifts it.
  - The ocean takes the ground heat flux from ground temperatures before the substep's update.
  - Each monthly substep takes the internal efficacy of the year it ends in,
    so volcanic forcing within a year uses the previous year's efficacy until the last month.

  `TerrestrialCarbon` includes the current year's land-use emissions in the cumulative emissions
  behind its turnover times, as MAGICC7 does.

  `OceanCarbon` uses the impulse response coefficients of the MAGICC7 binary,
  which carry more digits than Joos et al. (2001).
  This fixes the 2D-BERN early lifetime of 0.0032825 years to 0.032825 and its late constant term to 0.013691.
  The late response is now scaled by the early form at the switch time, as in MAGICC7.

  `Permafrost` now refreezes as MAGICC7 does.
  Each soil type refreezes at most its thawed area before the step,
  at that area's carbon density,
  and pools are clamped at zero after the thaw or refreeze but not after decomposition.
  Thaw and refreeze are split between aerobic and anaerobic soil by the previous step's aerobic fraction,
  and the emissions follow MAGICC7's order of operations,
  so `Permafrost` reproduces MAGICC7's emissions bit for bit from its temperature.

  `ClimateUDEB` and `ForcingAggregation` invert the climate feedback matrix by cofactors, as MAGICC7 does,
  so internal efficacies match it bit for bit.

  `efficacy_apply = 1` in `ClimateUDEB` and `ForcingAggregation` now divides forcing by the internal efficacy
  and ignores the prescribed efficacy, as MAGICC7 does.
  It previously multiplied by the prescribed efficacy.
  `run_magicc7` also applies `rf_efficacy_apply` to the monthly volcanic forcing.

  `GhgForcing` with the IPCCTAR method leaves the N2O overlap out of the stratospheric H2O forcing,
  and computes the CH4 and N2O overlap in MAGICC7's ppm form.
  `run_magicc7` applies no rapid adjustment with IPCCTAR, as MAGICC7 ignores `core_rfrapidadjust_*` there.

  ([#159](https://github.com/lewisjared/rscm/pull/159))

### Improved Documentation

- Added a complex coupled model example with temperature-carbon cycle feedback to the coupled model notebook. ([#77](https://github.com/lewisjared/rscm/pull/77))
- Added a [MAGICC Coupled Model](notebooks/magicc_coupled_model.py) tutorial.
  It assembles MAGICC7's emissions-driven chain from RSCM components,
  shows its module graph and checks it against MAGICC7 v7.5.3.
  It replaces the MAGICC configuration notebook.
  Updated the guides, tutorials and module specs to match current features,
  and added component pages for the MAGICC components. ([#163](https://github.com/lewisjared/rscm/pull/163))

### Trivial/Internal Changes

- [#71](https://github.com/lewisjared/rscm/pull/71), [#72](https://github.com/lewisjared/rscm/pull/72), [#76](https://github.com/lewisjared/rscm/pull/76), [#122](https://github.com/lewisjared/rscm/pull/122), [#164](https://github.com/lewisjared/rscm/pull/164)


## rscm 0.5.0 (2026-01-26)

### ⚠️ Breaking Changes ⚠️

- Replaced ambiguous `current()` and `next()` methods on `TimeseriesWindow` with explicit `at_start()` and `at_end()` accessors that clearly communicate timestep semantics. ([#67](https://github.com/lewisjared/rscm/pull/67))

### Features

- Added VariableSchema for declaring model variables and aggregation relationships. Supports Sum, Mean, and Weighted aggregation operations with hierarchical aggregates, automatic validation, and cycle detection. Virtual aggregator components are inserted into the model graph during build. ([#66](https://github.com/lewisjared/rscm/pull/66))
- Added schema-driven grid auto-aggregation. Components can now read variables at coarser resolutions than the schema declares (e.g., reading a Scalar when the schema stores FourBox data), and write at finer resolutions. The model automatically aggregates using configurable area weights via `ModelBuilder.with_grid_weights()`. ([#68](https://github.com/lewisjared/rscm/pull/68))
- Added model calibration and uncertainty quantification framework (`rscm.calibrate`). Supports MCMC sampling via affine-invariant ensemble sampler (Goodman & Weare 2010), point estimation, convergence diagnostics (R-hat, ESS), and chain persistence. Includes Python bindings with tqdm progress bars and pandas DataFrame integration. ([#69](https://github.com/lewisjared/rscm/pull/69))

### Improvements

- Improved the `/proposal` OpenSpec command with a two-phase workflow that separates investigation from specification, requiring user approval between phases. ([#62](https://github.com/lewisjared/rscm/pull/62))
- Split CI docs into parallel jobs with path filtering for faster builds. ([#63](https://github.com/lewisjared/rscm/pull/63))

### Bug Fixes

- Fixed DOT graph output to properly escape quotes in component labels, enabling compatibility with pydot and other DOT parsers. ([#66](https://github.com/lewisjared/rscm/pull/66))

### Improved Documentation

- Added Variable Schemas tutorial covering aggregation operations (Sum, Mean, Weighted), hierarchical aggregates, NaN handling, and schema validation. ([#66](https://github.com/lewisjared/rscm/pull/66))

### Trivial/Internal Changes

- [#64](https://github.com/lewisjared/rscm/pull/64)


## rscm 0.4.1 (2026-01-17)

No significant changes.

## rscm 0.4.0 (2026-01-17)

### ⚠️ Breaking Changes ⚠️

- Renamed components to remove the trailing "Component" suffix (e.g., `TwoLayerComponent` is now `TwoLayer`, `CarbonCycleComponent` is now `CarbonCycle`). ([#61](https://github.com/lewisjared/rscm/pull/61))

### Improvements

- Added mermaid diagram rendering support in documentation. ([#61](https://github.com/lewisjared/rscm/pull/61))

### Improved Documentation

- Expanded documentation with new tutorials for spatial grids, debugging, and scenario pipelines. Added cross-references from documentation pages to the Python API. ([#61](https://github.com/lewisjared/rscm/pull/61))

## rscm 0.3.0 (2026-01-16)

### ⚠️ Breaking Changes ⚠️

- Replaced `VariableRole::InputAndOutput` with `VariableRole::State` for variables that read previous values and write new values. ([#53](https://github.com/lewisjared/rscm/pull/53))
- Reorganised workspace structure with all Rust crates now under `crates/` directory and improved Python module organisation with dedicated submodules for spatial and state types.
  The public API of the Python package was reorganised. ([#55](https://github.com/lewisjared/rscm/pull/55))

### Features

- Added grid-based timeseries infrastructure for spatially-resolved climate modeling.

  This release introduces support for regional climate data through a flexible grid system:

  - **Grid Types**: Implemented `ScalarGrid` (single global value), `FourBoxGrid` (MAGICC standard with Northern/Southern Ocean/Land regions), and `HemisphericGrid` (Northern/Southern hemispheres)
  - **GridTimeseries**: Generic timeseries type `GridTimeseries<T, G>` with compile-time grid knowledge, supporting interpolation, aggregation, and transformations between grid types
  - **Type-Safe Access**: Region enums (`FourBoxRegion`, `HemisphericRegion`, `ScalarRegion`) provide compile-time safety for regional data access
  - **State System Integration**: Added `StateValue` enum and grid-aware methods (`get_latest_value()`, `get_global()`, `get_region()`) to `InputState` for seamless scalar/grid handling
  - **Python Bindings**: Exposed all grid types to Python with PyO3 wrappers, including region constants and grid operations
  - **Example Component**: Included `FourBoxOceanHeatUptakeComponent` demonstrating scalar-to-grid disaggregation patterns

  The implementation maintains full backwards compatibility with existing scalar timeseries code. Components can continue using scalar values while new components can leverage regional resolution where appropriate. Grid transformations are explicit and type-checked to prevent silent data loss.

  ([#48](https://github.com/lewisjared/rscm/pull/48))
- Added `ComponentIO` derive macro for type-safe component development with struct-level `#[inputs(...)]`, `#[outputs(...)]`, and `#[states(...)]` attributes.

  The macro generates typed input/output structs with compile-time field validation, eliminating stringly-typed component APIs. Components can now access inputs through `TimeseriesWindow` for zero-cost timeseries access and return typed output structs. ([#53](https://github.com/lewisjared/rscm/pull/53))
- Components can now return spatially-resolved grid outputs (FourBox and Hemispheric) natively, enabling regional values to flow between components without aggregation to scalars.
  The `OutputState` type now supports `StateValue` variants for grids, and the ComponentIO macro automatically wraps grid outputs in the appropriate variant. ([#56](https://github.com/lewisjared/rscm/pull/56))
- Added automatic component documentation generation.
   The new `rscm-doc-gen` tool extracts metadata from `ComponentIO` macro attributes and generates documentation pages for each component, including inputs, outputs, states, and mathematical formulations. ([#59](https://github.com/lewisjared/rscm/pull/59))

### Improvements

- Added spatial grid support (`GridType::Scalar`, `GridType::FourBox`, `GridType::Hemispheric`) to component requirements with compile-time grid validation and automatic grid transformation in the model coupler. ([#53](https://github.com/lewisjared/rscm/pull/53))
- Updated legacy components to use the new ComponentIO derive macro. ([#58](https://github.com/lewisjared/rscm/pull/58))

### Trivial/Internal Changes

- [#58](https://github.com/lewisjared/rscm/pull/58)

## rscm 0.2.3 (2026-01-14)

No significant changes.

## rscm 0.2.2 (2026-01-14)

No significant changes.

## rscm 0.2.1 (2026-01-14)

No significant changes.

## rscm 0.2.0 (2026-01-14)

### ⚠️ Breaking Changes ⚠️

- Refactored `InputState` to include references to `TimeSeries` instead of scalar values.
  This is requires a change to the `Component` interface. ([#17](https://github.com/lewisjared/rscm/pull/17))

### Features

- Add Ocean Surface Partial Pressure (OSPP) component to the `rscm-components` crate. ([#10](https://github.com/lewisjared/rscm/pull/10))
- Added automated release workflow for publishing packages to crates.io and PyPI with cross-platform wheel builds. ([#47](https://github.com/lewisjared/rscm/pull/47))

### Bug Fixes

- Fixed CI failure on Python 3.13 by upgrading dependencies (pandas 2.2.2 -> 2.3.3 which includes Python 3.13 wheels). ([#39](https://github.com/lewisjared/rscm/pull/39))

### Improved Documentation

- Add the basic framework for a `mkdocs`-based documentation site in the `docs/` directory. ([#18](https://github.com/lewisjared/rscm/pull/18))
- Added MAGICC module documentation ([#46](https://github.com/lewisjared/rscm/pull/46))

### Trivial/Internal Changes

- [#39](https://github.com/lewisjared/rscm/pull/39)

## rscm 0.1.0 (2024-09-24)

### Improvements

- Add changelog management to the release process ([#9](https://github.com/lewisjared/rscm/pull/9))
