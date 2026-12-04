"""
Core classes and functions for Rust Simple Climate Models (RSCMs).

This module re-exports the core types from the Rust extension module,
providing the fundamental building blocks for constructing and running
climate models.

**Model building**

- [ModelBuilder][] assembles a climate model from components.
- [PrescribedInput][] is an input no component produces,
  as `ModelBuilder.prescribed_inputs` lists them.
- [Model][] is a coupled set of components solved on a common time axis.
- [Record][] is a model's spec and state at one step, to restore or branch a model from.
- [build_models][] and [run_models][] build and run many models in parallel.
- [Template][] is a model compiled once by `ModelBuilder.compile`.
  [Template.prepare][rscm.core.Template.prepare] converts prescribed data
  into a [Scenario][],
  and [Template.instantiate][rscm.core.Template.instantiate] makes a member from it
  with a [Patch][] of replacement components and initial values.
  [PrescribedLayout][] is the variables, units and grids a template's data must have.
- [ParameterSpace][] is the [Parameter][]s a template's members can vary,
  each with its [ParameterKind][] and the component fields and initial values it sets.
  [ParameterSpace.patch][rscm.core.ParameterSpace.patch]
  makes one member's [Patch][] from values by name,
  and [ParameterSpace.patches][rscm.core.ParameterSpace.patches]
  makes one per row of a table.
  [ParameterSpace.patch_table][rscm.core.ParameterSpace.patch_table]
  makes a [PatchTable][] instead, whose members are patched only as they run.
- [run_ensemble][rscm.core.run_ensemble] runs every scenario and patch of a template
  in parallel into an [EnsembleOutput][] of the named outputs.
- [ThreadPool][] keeps one set of threads for many of those calls.
- [Cancellation][] stops a [run_ensemble][rscm.core.run_ensemble] call
  from another thread.

**Time series**

- [TimeAxis][] holds the ordered time bounds a model or timeseries is defined on.
- [Timeseries][] holds time-indexed data with interpolation support.
- [FourBoxTimeseries][] and [HemisphericTimeseries][] are its grid variants.
- [TimeseriesCollection][] holds multiple named timeseries.
  [rscm.interop][] converts it to and from pandas and xarray.
- [InterpolationStrategy][] controls how values are interpolated between time points.

**Components**

- [PythonComponent][] wraps a Python component for `ModelBuilder.with_component`.
- [VariableDefinition][] specifies one of a component's inputs or outputs.
- [VariableRole][] is Input, Output or State.
- [GridType][] is Scalar, FourBox or Hemispheric.
- [TimeseriesType][] is Point or Average.

**Spatial grids**

- [FourBoxGrid][], [FourBoxRegion][] and [FourBoxSlice][] describe the MAGICC
  four-box grid: Northern Ocean, Northern Land, Southern Ocean, Southern Land.
- [HemisphericGrid][], [HemisphericRegion][] and [HemisphericSlice][] describe the
  Northern and Southern hemispheres.
- [ScalarGrid][] and [ScalarRegion][] describe a single global value (the default).

**State values**

- [StateValue][] wraps the scalar or grid values a component returns.
- [TimeseriesWindow][] gives current and historical values within `solve()`.
- [FourBoxTimeseriesWindow][] and [HemisphericTimeseriesWindow][] are its grid variants.
- [VariableSource][] is where a window's values come from,
  which decides what `get()` reads.

**Variable schema**

- [VariableSchema][] declares model variables and aggregation relationships,
  so derived values (sums, means, weighted sums) are computed automatically.

**Units**

- [Unit][] is a physical unit with parsing, normalisation and conversion.

Examples
--------
Building a simple model:

>>> from rscm.core import ModelBuilder, TimeAxis, Timeseries
>>> import numpy as np
>>> model = (
...     ModelBuilder()
...     .with_time_axis(TimeAxis.from_values(np.arange(2000, 2101)))
...     .with_component(my_component)
...     .with_prescribed_variable("Emissions|CO2", emissions_ts)
... ).build()
>>> model.run()
>>> results = model.timeseries()

See Also
--------
rscm.component : Base class for Python components
"""

from rscm._lib.core import (
    Cancellation,
    EnsembleOutput,
    FourBoxTimeseries,
    GridType,
    HemisphericTimeseries,
    InterpolationStrategy,
    Model,
    ModelBuilder,
    Parameter,
    ParameterKind,
    ParameterSpace,
    Patch,
    PatchTable,
    PrescribedInput,
    PrescribedLayout,
    PythonComponent,
    Record,
    Scenario,
    Template,
    ThreadPool,
    TimeAxis,
    Timeseries,
    TimeseriesCollection,
    TimeseriesType,
    Unit,
    VariableDefinition,
    VariableRole,
    VariableSchema,
    build_models,
    run_ensemble,
    run_models,
)
from rscm._lib.core.spatial import (
    FourBoxGrid,
    FourBoxRegion,
    HemisphericGrid,
    HemisphericRegion,
    ScalarGrid,
    ScalarRegion,
)
from rscm._lib.core.state import (
    FourBoxSlice,
    FourBoxTimeseriesWindow,
    HemisphericSlice,
    HemisphericTimeseriesWindow,
    StateValue,
    TimeseriesWindow,
    VariableSource,
)

__all__ = [
    # Core types
    "Cancellation",
    "EnsembleOutput",
    "FourBoxGrid",
    "FourBoxRegion",
    "FourBoxSlice",
    "FourBoxTimeseries",
    "FourBoxTimeseriesWindow",
    "GridType",
    "HemisphericGrid",
    "HemisphericRegion",
    "HemisphericSlice",
    "HemisphericTimeseries",
    "HemisphericTimeseriesWindow",
    "InterpolationStrategy",
    "Model",
    "ModelBuilder",
    "Parameter",
    "ParameterKind",
    "ParameterSpace",
    "Patch",
    "PatchTable",
    "PrescribedInput",
    "PrescribedLayout",
    "PythonComponent",
    "Record",
    "ScalarGrid",
    "ScalarRegion",
    "Scenario",
    "StateValue",
    "Template",
    "ThreadPool",
    "TimeAxis",
    "Timeseries",
    "TimeseriesCollection",
    "TimeseriesType",
    "TimeseriesWindow",
    "Unit",
    "VariableDefinition",
    "VariableRole",
    "VariableSchema",
    "VariableSource",
    "build_models",
    "run_ensemble",
    "run_models",
]
