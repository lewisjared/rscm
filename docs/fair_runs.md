# FaIR runs

`rscm.fair` is a port of [FaIR](https://github.com/OMS-NetZero/FAIR) v2.2.5 built from RSCM components.
It reproduces FaIR's default methods to a relative tolerance of 1e-9:

- Meinshausen et al. (2020) greenhouse gas forcing.
- The Leach et al. (2021) or Thornhill et al. (2021) CH4 lifetime.
- The n-layer energy balance model, run deterministically.

Variables use RSCM names (see `rscm.fair.naming`) and keep FaIR's units.
FaIR's emissions are on timepoints, one per step.
Its concentrations, forcing and temperatures are on timebounds, one more than the steps.
`rscm.run_one`, `rscm.run_ensemble` and `rscm.fair.run_ensemble` take a time axis
with a step starting at each timebound,
`TimeAxis.from_values(timebounds)`.

## Components

`component_specs` gives the components of a configuration by name, in the order they are added to a model,
and `components` builds them.
Each `LinearForcing` is named by its species, such as `LinearForcing[Ozone]`.

| Component            | FaIR step                                                    |
| -------------------- | ------------------------------------------------------------ |
| `CH4Lifetime`        | CH4 lifetime scaling (Thornhill 2021 only)                   |
| `GasCycle`           | Gas boxes, concentrations, airborne and cumulative emissions |
| `EESC`               | Equivalent effective stratospheric chlorine                  |
| `GHGForcing`         | Meinshausen 2020 greenhouse gas forcing                      |
| `LinearForcing`      | Aerosol-radiation, ozone, contrails, LAPSI, H2O and land use |
| `AerosolCloud`       | Aerosol-cloud interactions                                   |
| `ForcingAggregation` | Total and efficacy-adjusted forcing                          |
| `EnergyBalance`      | Layer temperatures, TOA imbalance and ocean heat content     |

A configuration is a plain dict with FaIR's options, climate configs and one entry per species.
`rscm.fair.config` documents its keys.
`naming.prescribed_variable` names the input of each species.
Prescribed forcing is an input such as `Prescribed Effective Radiative Forcing|Solar`.
`ForcingAggregation` adds its temperature feedback and writes `Effective Radiative Forcing|Solar`.
It also writes the greenhouse gas, aerosol and anthropogenic ERF with MAGICC7's definitions,
from each agent's `category`
(see [forcing aggregation](modules/module_07b_rf_aggregation.md#reported-subtotals)).

## Running a calibrated member

FaIR's parameters come from [fair-calibrate](https://github.com/chrisroadmap/fair-calibrate),
which publishes a species CSV and a posterior of calibrated members on Zenodo.
The RSCM repository keeps the species CSV and three members of the v1.6.1 posterior
([Zenodo record 23208444](https://zenodo.org/records/23208444))
in `tests/regression/data/fair/calibration`,
and FaIR's run of each over the CMIP7 history in `tests/regression/data/fair`.
These files are not part of the `rscm` package,
so this example runs from the root of a clone of the repository.
Download the full posterior from Zenodo to run other members.

`read_calibration` reads the species CSV and the posterior CSV, as FaIR's `override_defaults` does,
and returns one configuration per member.
Emissions come from the timepoints file, and prescribed concentrations and forcing from the timebounds file.
`rscm.fair.adapter` is FaIR's adapter, and `rscm.run_one` runs one configuration through it.

```python
import pandas as pd

import rscm
from rscm.core import TimeAxis
from rscm.fair import adapter, naming, read_calibration

data = "tests/regression/data/fair"
configs = read_calibration(
    f"{data}/calibration/species_configs_properties.csv",
    f"{data}/calibration/calibrated_constrained_parameters.csv",
)
config = configs[1939]

timepoints = pd.read_csv(f"{data}/calibrated_1939_timepoints.csv.gz", index_col=0)
timebounds = pd.read_csv(f"{data}/calibrated_1939_timebounds.csv.gz", index_col=0)

inputs = {}
for entry in config["species"]:
    variable = naming.prescribed_variable(entry)
    if variable is not None:
        name, unit = variable
        mode = entry["input_mode"]
        frame = timepoints if mode == "emissions" else timebounds
        inputs[name] = (frame[f"{mode}|{entry['name']}"].to_numpy(), unit)

time_axis = TimeAxis.from_values(timebounds.index.to_numpy(dtype=float))
structure = {"config": config, "time_axis": time_axis}
model = rscm.run_one(adapter, structure, inputs, time_axis)
temperature = model.timeseries().get_timeseries_by_name("Surface Air Temperature Change")
print(f"{temperature.values()[-1]:.2f} K in 2024")
```

```text
1.13 K in 2024
```

This matches FaIR's `temperature|0` column in the same file to within 1e-14 K.
`structure` holds the configuration and the time axis.
It must hold `time_axis`, although `run_one` takes the time axis as an argument too.

fair-calibrate scales prescribed forcing by its `forcing_scale` outside FaIR.
The forcing in these files is already scaled.
Set `"scale_prescribed_forcing": True` in the structure to apply the scale to unscaled forcing,
such as fair-calibrate's own input files.
The inputs stay unscaled.
`ForcingAggregation` multiplies each prescribed agent's input by the agent's `scale`,
so members that differ only in `forcing_scale` share one scenario.

## Ensembles

`rscm.fair.run_ensemble` runs every configuration on every scenario
and returns an `xarray.Dataset` in FaIR's layout,
with `timebounds`, `timepoints`, `scenario`, `config`, `specie` and `layer` dimensions:

```python
from rscm.fair import run_ensemble

result = run_ensemble(configs, {"historical": inputs}, time_axis)
result.temperature.sel(layer=0, scenario="historical")
```

Configurations that differ only in fair-calibrate's columns share one model,
compiled once and run through `rscm.run_ensemble` on `n_threads` threads, or one per core.
The dataset's attrs record the `rscm_version` and the `adapter`, `"rscm.fair.adapter"`.
It needs xarray, from the `fair` extra (`pip install 'rscm[fair]'`).

`rscm.run_ensemble` runs the rows of fair-calibrate's posterior CSV instead, for results in another layout.
It compiles one model from the structure's configuration and patches each member's columns in:

```python
table = pd.read_csv(f"{data}/calibration/calibrated_constrained_parameters.csv", index_col=0)
result = rscm.run_ensemble(
    adapter,
    structure,
    {"historical": inputs},
    table,
    ["Surface Air Temperature Change", "Effective Radiative Forcing"],
    time_axis,
)
result.to_xarray().sel(scenario="historical", variable="Surface Air Temperature Change")
```

`to_xarray()` returns a `DataArray` with `scenario`, `member`, `variable` and `time` dimensions,
with the table's index as the members and a `unit` coordinate on `variable`.
A member that fails holds NaN, and `result.errors` names its scenario, member and error.
`result.rscm_version` and `result.adapter` record what produced the run,
here `"rscm.fair.adapter"`, and the `DataArray` carries both as attrs.
`rscm.run_one(adapter, structure, inputs, time_axis, parameters=table.loc[1939].to_dict())`
runs one row and returns its model.

### Posterior members from one template

`rscm.fair.adapter` compiles one configuration and makes each posterior member from a patch,
so members share one template and one prepared scenario:

```python
import pandas as pd

from rscm.core import PrescribedLayout
from rscm.fair import adapter
from rscm.spec import collection

spec = adapter.spec(
    {"config": config, "time_axis": time_axis, "scale_prescribed_forcing": True}
)
prescribed = collection(adapter.inputs(spec, inputs))
template = spec.compile(time_axis, PrescribedLayout.of(prescribed))
scenario = template.prepare(prescribed)
table = pd.read_csv(f"{data}/calibration/calibrated_constrained_parameters.csv", index_col=0)
models = [template.instantiate(scenario, p) for p in adapter.patches(spec, template, table)]
```

`adapter.parameters` names each calibration column as fair-calibrate's CSV does,
such as `ocean_heat_capacity[0]` or `aci_shape[Sulfur]`.
Each sets every field and initial value the configuration copies it into.
A member runs bitwise like `rscm.run_one` with its own configuration as the structure.
A zero `erfari_radiative_efficiency` or `aci_shape` leaves its species out of the forcing,
so `patches` raises if a member's is zero where the spec's is not, or the other way round.
Such a member needs its own spec, and `rscm.run_one` and `rscm.run_ensemble` raise naming it.
`rscm.fair.run_ensemble` takes each member's configuration and gives each zero pattern its own spec,
so it runs such members alongside the others.

## Converting from FaIR

`from_fair` takes a configured `fair.FAIR` and returns the configuration, inputs and time axis
of one of its configs and scenarios:

<!-- docs-test: skip (needs a configured fair.FAIR object that the page never builds) -->
```python
from rscm.fair import from_fair

config, inputs, time_axis = from_fair(f, config="member", scenario="ssp245")
model = rscm.run_one(adapter, {"config": config, "time_axis": time_axis}, inputs, time_axis)
```

## Inspecting a model before building

`adapter.spec` returns the model as data:
the components with their parameters, FaIR's lags and the initial values.

```python
spec = adapter.spec({"config": config, "time_axis": time_axis})
print(spec.describe())
spec.components["EnergyBalance"].parameters
spec.builder(time_axis).prescribed_inputs()  # inputs no component produces
```

`spec.diff(other)` shows what changes between two specs,
such as the species parameters that switch when a gas becomes concentration-driven.

## Other climate components

`components(config, energy_balance=False)` returns the components by label and leaves out `EnergyBalance`,
so another component can write `Surface Air Temperature Change` from `Effective Radiative Forcing`.
The regression tests couple FaIR's gas cycle and forcing with MAGICC's `ClimateUDEB` this way.
`initial_values` takes the same flag.
It leaves out the first total and prescribed forcing,
which `ForcingAggregation` and `EnergyBalance` set in their initialise hooks.
`with_lags(builder, config)` adds FaIR's feedback lags to a `ModelBuilder` of these components.
Add each with `builder.with_component_as(label, component)`,
because the linear forcings share a type and the lags name the labels.

## Validation

`adapter.spec`, `adapter.inputs`, `components`, `run_ensemble`, `read_calibration` and `from_fair`
check the configuration and inputs before building a model.
They collect every problem and raise one `rscm.validation.InputValidationError`,
whose issues each name a kind and a location:
a configuration key such as `climate.ocean_heat_capacity`,
a species parameter such as `HFC-23.forcing_reference_concentration`,
or an input variable.
`rscm.fair.validation.validate(config, inputs, time_axis)` runs the same checks on their own.

They reject:

- Unknown configuration keys and calibration columns (`unknown-key`).
- Fewer than two ocean layers, non-positive heat capacities or mismatched layer lengths.
- NaN or infinite climate parameters, and species parameters that a calculation reads,
  such as the CH4 lifetime sensitivity of each precursor
  or the `forcing_scale` of prescribed forcing when `scale_prescribed_forcing` sets it as the agent's `scale`.
  Terms a calculation skips, such as a zero coefficient, are not checked.
- Species a calculation needs but the configuration lacks (`missing`):
  calculated CO2 without CO2 FFI and CO2 AFOLU in emissions mode,
  land use without CO2 AFOLU, calculated EESC without CFC-11,
  and Meinshausen 2020 forcing without CO2, CH4 and N2O.
- Missing inputs, inputs of the wrong length and a time axis with fewer than two bounds.
- NaN or infinite inputs, apart from emissions at the last bound, which no step reads.
- Options RSCM lacks (`unsupported`), listed under the differences below.

`error.exit_code` follows `sysexits.h`, so a script can `sys.exit(error.exit_code)`:

| Kind | Exit code |
| --- | --- |
| `non-finite`, `out-of-range`, `shape` | 65 (`EX_DATAERR`) |
| `missing`, `unknown-key` | 78 (`EX_CONFIG`) |
| `unsupported` | 69 (`EX_UNAVAILABLE`) |

The error takes the exit code of its first issue.

## Differences from FaIR

- Only the Meinshausen 2020 greenhouse gas method is implemented.
  `leach2021`, `etminan2016` and `myhre1998` are rejected as unsupported.
- Greenhouse gases with prescribed forcing are rejected as unsupported.
  FaIR 2.2.5 overwrites it with the forcing of the unset concentration, which is NaN,
  so it drops out of the total.
- Like FaIR's `np.nansum`, ERFari, ERFaci, the minor linear forcings and the total skip a NaN term.
  Ozone forcing is a plain sum, as in FaIR, so a NaN term makes it NaN.
  Validation rejects NaN parameters and inputs before the run, so this only matters
  for terms a calculation drops, such as a species without a coefficient.
- FaIR calculates EESC after the aerosol forcing, so calculated EESC never reaches ERFari or ERFaci.
  `rscm.fair` leaves it out of those drivers to match. Prescribed EESC does reach them.
- `from_fair` reads species properties from `properties_df`, as FaIR runs from it,
  and copies FaIR's arrays.
  It rejects as unsupported what RSCM cannot reproduce:
    - A stochastic config.
    - `temperature_prescribed`.
    - A `ghg_forcing_offset` other than FaIR's default.
    - An initial state other than FaIR's default, such as a nonzero temperature,
      cumulative emissions, gas partitions, forcing or a concentration away from the baseline.
      An uninitialised (NaN) initial state is rejected as non-finite.
    - A FAIR that has already run.
      FaIR overwrites its gas partitions with their final state,
      and adds any temperature feedback to prescribed forcing in place.
- `run_ensemble` starts cumulative emissions from 0, the only initial value `from_fair` accepts.
- Restarts from a previous run are not supported.

## Parity tests

`tests/regression/test_fair.py` compares every output with FaIR reference runs:
the energy balance alone, emissions-driven, concentration-driven and 5-yearly SSP runs,
an SSP run with prescribed EESC and temperature feedback on the prescribed forcing,
and three fair-calibrate v1.6.1 posterior members over the CMIP7 history.
`scripts/fair/generate_fixtures.py` writes the reference runs:

```bash
uv run --no-project --with fair==2.2.5 --with numpy==2.4.2 \
    python -I scripts/fair/generate_fixtures.py
```

The script disables NumPy's AVX-512 `exp`.
It differs from the C library's by an ulp,
which CO2's 1e9-year gas box turns into a relative difference
that reaches 4.8e-7 over 2500-year runs.
