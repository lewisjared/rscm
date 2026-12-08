# Pandas and xarray

`rscm.interop` converts timeseries to and from pandas and xarray.
Every model's results and every kind of prescribed data go through the same conversion,
so the code below works for MAGICC, FaIR, the two-layer model and models you build yourself.

| Function                         | From                             | To                                       |
| -------------------------------- | -------------------------------- | ---------------------------------------- |
| `to_dataframe(timeseries)`       | a collection or a dict of series | a wide `pandas.DataFrame`                |
| `from_dataframe(df)`             | a wide DataFrame                 | a `TimeseriesCollection`                 |
| `to_xarray(timeseries)`          | a collection or a dict of series | an `xarray.Dataset`                      |
| `from_xarray(ds)`                | a Dataset                        | a `TimeseriesCollection`                 |
| `to_inputs(data, time_axis)`     | a DataFrame or a collection      | `(values, unit)` inputs of an adapter    |
| `from_inputs(inputs, time_axis)` | `(values, unit)` inputs          | a `TimeseriesCollection`                 |

`TimeseriesCollection` has the first four as methods:
`collection.to_dataframe()`, `collection.to_xarray()`,
`TimeseriesCollection.from_dataframe(df)` and `TimeseriesCollection.from_xarray(ds)`.

xarray is optional. Install it with the `xarray` extra, `pip install rscm[xarray]`.

The examples below use the `model` of a MAGICC run.
This one runs on a linear ramp of emissions, as in [MAGICC runs](magicc_runs.md):

```python
import numpy as np

import rscm
from rscm.core import TimeAxis
from rscm.magicc import full, magicc7

years = np.arange(1750.0, 2101.0)
time_axis = TimeAxis.from_values(years)
ramp = np.linspace(0.1, 1.0, len(years))
emissions = {
    f"{species}|{sector}": ramp
    for species in full.SECTORAL_EMISSIONS
    for sector in ("Fossil", "Biosphere")
}
emissions |= {species: np.zeros(len(years)) for species in full.halocarbon_species()}
structure = {"time_axis": time_axis}
structure["natural_emissions"] = magicc7.natural_emissions(structure, emissions)
model = rscm.run_one(magicc7, structure, emissions, time_axis)
```

## Results as a DataFrame

```python
results = model.timeseries().to_dataframe()
results.loc["Atmospheric Concentrations|CO2"]
```

The DataFrame has a row for each variable and region and a column for each step start, in decimal years.
Its index levels are `variable`, `unit` and `region`, the IAMC layout that scmdata and pandas-indexing read.
A scalar variable has the region `World`.
A grid variable has a row per region, labelled by its grid's `region_names()`,
which follow MAGICC7's output labels:

- Scalar: `World`.
- Four-box: `World|Northern Hemisphere|Ocean`, `World|Northern Hemisphere|Land`,
  `World|Southern Hemisphere|Ocean` and `World|Southern Hemisphere|Land`.
- Hemispheric: `World|Northern Hemisphere` and `World|Southern Hemisphere`.

`rscm.interop.REGIONS` holds these labels in grid order, read from the grids.
Modelled values a run has not reached yet are NaN.

## Global means of grid variables

`to_dataframe(global_mean=True)` adds a `World` row to each grid variable:
the mean over its regions, weighted by the grid weights.

```python
results = model.timeseries().to_dataframe(global_mean=True)
results.loc[("Surface Air Temperature Change", "K", "World")]
```

A grid series computes the same mean on its own with `global_mean()`,
and `grid.weights()` gives the weights it uses.
A model's grid series carry the model's grid weights,
so a MAGICC run's four-box series are weighted by `rscm.magicc.prescribed.area_fractions()`.

```python
temperature = model.timeseries()["Surface Air Temperature Change"]
temperature.global_mean().values()
temperature.grid.weights()
```

## Results as an xarray Dataset

```python
ds = model.timeseries().to_xarray(global_mean=True)
ds["Surface Air Temperature Change"].sel(region="World")
```

The Dataset holds the same values as the DataFrame.
Each variable is a data variable on the `time` and `region` dimensions,
NaN in the regions of other grids.
Its attributes hold its `unit`, its `grid`, its `interpolation_strategy` and,
for a grid variable, its `grid_weights`.
A `time_bounds` coordinate holds the time axis when every series shares one.
Otherwise each variable keeps its own in a `time_bounds` attribute.
A variable named `time`, `region`, `bound` or `time_bounds` clashes with the coordinates,
so `to_xarray` raises `ValueError` for one.

## Reading data back

`from_dataframe` and `from_xarray` return a `TimeseriesCollection`.
A variable is read on the finest grid it has every region of,
so the `World` rows that `global_mean=True` adds are ignored.

```python
from rscm.interop import from_dataframe

collection = from_dataframe(results)
```

The DataFrame's `attrs` and the Dataset's attributes keep the time axis, interpolation strategies
and grid weights, so converting to pandas or xarray and back gives the same timeseries.
This holds for series on different time axes too: each is read back on its own axis.
A file such as a CSV keeps none of them.
Pass them when reading one, or the last step is as long as the one before,
interpolation is linear and grids have their default weights:

<!-- docs-test: skip (reads a results.csv file that the reader supplies) -->
```python
import pandas as pd

from rscm.core import GridType, InterpolationStrategy
from rscm.magicc.prescribed import area_fractions

df = pd.read_csv("results.csv", index_col=["variable", "unit", "region"])
collection = from_dataframe(
    df,
    time_axis=time_axis,
    interpolation_strategy={"Emissions|CO2": InterpolationStrategy.Previous},
    grid_weights={GridType.FourBox: area_fractions()},
)
```

`variable`, `unit` and `region` may be columns rather than index levels.
Any other index level, such as `scenario` or `model`, must hold one value,
so select one scenario before converting.
`from_dataframe` raises `ValueError` for a variable with two units,
a region on no grid or a grid with regions missing.
Long data, with one row per time, becomes wide with
`long.pivot_table(index=["variable", "unit", "region"], columns="time", values="value")`.

## Scenarios as prescribed data

A `ModelBuilder` takes the collection as prescribed data,
interpolating each series onto the model's time axis with its strategy:

<!-- docs-test: skip (reads a scenario.csv file that the reader supplies) -->
```python
scenario = pd.read_csv("scenario.csv", index_col=["variable", "unit", "region"])
prescribed = from_dataframe(
    scenario, interpolation_strategy=InterpolationStrategy.Previous
)
model = (
    ModelBuilder()
    .with_time_axis(time_axis)
    .with_component(component)
    .with_prescribed_collection(prescribed)
    .build()
)
```

`rscm.fair.adapter.inputs` takes `(values, unit)` pairs on the model's time axis instead,
and so do `rscm.run_one` and `rscm.run_ensemble` for each FaIR scenario.
`to_inputs` interpolates each series onto `time_axis` and returns them in that form:

<!-- docs-test: skip (needs FaIR inputs and a config that the page never builds) -->
```python
import rscm
from rscm.fair import adapter
from rscm.interop import from_inputs, to_inputs

inputs = inputs | to_inputs(scenario, time_axis)
structure = {"config": config, "time_axis": time_axis}
model = rscm.run_one(adapter, structure, inputs, time_axis)
```

`from_inputs(inputs, time_axis)` goes the other way,
so `from_inputs(inputs, time_axis).to_dataframe()` shows the inputs
that `full.translate_inputs` or `from_fair` translated.
The inputs carry only values and units.
`from_inputs` takes `interpolation_strategy` and `grid_weights` as `from_dataframe` does,
and otherwise reads every series as linear on its grid's default weights.
The `inputs` of `rscm.fair.adapter` and `rscm.magicc.magicc7`
build their prescribed series with `from_inputs` too.
FaIR's are `Previous`, so pass `interpolation_strategy=InterpolationStrategy.Previous`
to see FaIR inputs as `from_fair` does.
MAGICC's are linear, with `rscm.magicc.prescribed.area_fractions()` as four-box weights.
`to_inputs` keeps each series' unit, so the DataFrame must use the units the model's components declare.
`magicc7.inputs` and `full.translate_inputs` take their emissions keyed by species and sector,
such as `CO2|Fossil`,
so a scenario of MAGICC emissions goes to `rscm.run_one` as it is rather than through `to_inputs`.

## Calibration targets

`Target.from_dataframe` reads observations, not timeseries,
so it takes a long layout rather than the wide layout of `to_dataframe`.
It has a row per observation, with `time`, `value` and `uncertainty` columns
and a `variable` column or `variable=` argument.
It reads no unit or region, so select one region and convert to the model's units first.
Stack a wide DataFrame into the long layout.
A `relative_error` needs a nonzero value, so drop the NaN and zero values first:

```python
from rscm.calibrate import Target

observed = model.timeseries().to_dataframe()
obs_df = (
    observed.xs("World", level="region")
    .droplevel("unit")
    .stack()
    .loc[lambda values: values.notna() & (values != 0)]
    .rename("value")
    .reset_index()
)
target = Target.from_dataframe(obs_df, relative_error=0.05)
```
