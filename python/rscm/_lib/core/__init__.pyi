from collections.abc import Iterator, Mapping, Sequence
from enum import Enum, auto
from typing import TYPE_CHECKING, Literal, Protocol, Self, TypeVar, final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .spatial import FourBoxGrid, HemisphericGrid
from .state import StateValue

if TYPE_CHECKING:
    import pandas as pd
    import xarray as xr

    from rscm.component import Component

T = TypeVar("T")

# RSCM uses 64bit floats throughout
Arr = NDArray[np.float64]
F = np.float64 | float

# Note: __all__ is defined by PyO3 at runtime, not in the stub
# The runtime __all__ includes all exported classes from this module

@final
class TimeAxis:
    """
    Steps a model is solved on, in decimal years.

    Each value is the start of a step, and each step covers the half-open
    interval up to the next bound.
    """

    @staticmethod
    def from_values(values: ArrayLike) -> TimeAxis:
        """Create from step start times. The last step is as long as the one before.

        Raises
        ------
        ValueError
            If there are fewer than 2 values,
            or they are not finite and strictly increasing.
        """
    @staticmethod
    def from_bounds(bounds: ArrayLike) -> TimeAxis:
        """Create from step bounds, one more than the number of steps.

        Raises
        ------
        ValueError
            If there are fewer than 2 bounds,
            or they are not finite and strictly increasing.
        """
    def values(self) -> Arr:
        """Return the start time of each step."""
    def bounds(self) -> Arr:
        """Return the bounds of the steps."""
    def __len__(self) -> int: ...
    def __eq__(self, other: object, /) -> bool: ...
    def at(self, time_index: int) -> F | None:
        """Return the start time of the step at `time_index`, or None out of range.

        A negative index counts from the end.
        """
    def at_bounds(self, time_index: int) -> tuple[F, F] | None:
        """Return the start and end of the step at `time_index`, or None out of range.

        A negative index counts from the end.
        """

@final
class InterpolationStrategy(Enum):
    """How a timeseries is interpolated between its time points."""

    Linear = auto()
    Next = auto()
    Previous = auto()

@final
class Timeseries:
    """Scalar (1D) timeseries with interpolation support."""

    def __init__(
        self,
        values: ArrayLike,
        time_axis: TimeAxis,
        unit: str,
        interpolation_strategy: InterpolationStrategy,
    ) -> None:
        """Create a timeseries of `values` on `time_axis`.

        Raises
        ------
        ValueError
            If `unit` is not empty and is not a unit `Unit` parses,
            or `values` does not match `time_axis`.
        """
    @staticmethod
    def from_values(
        values: ArrayLike, time_axis: TimeAxis, unit: str = ""
    ) -> Timeseries:
        """Create a linearly interpolated timeseries of `values` on `time_axis`.

        Raises
        ------
        ValueError
            If `unit` is not empty and is not a unit `Unit` parses,
            or `values` does not match `time_axis`.
        """
    def interpolate_into(self, time_axis: TimeAxis) -> Timeseries:
        """Return a copy on `time_axis`, interpolated with the series' strategy."""
    def with_interpolation_strategy(
        self, interpolation_strategy: InterpolationStrategy
    ) -> None: ...
    def __len__(self) -> int: ...
    def set(self, time_index: int, value: float) -> None:
        """Set the value at `time_index`, counting a negative index from the end.

        Raises
        ------
        IndexError
            If `time_index` is out of range.
        """
    def values(self) -> Arr: ...
    @property
    def latest(self) -> int: ...
    @property
    def unit(self) -> str: ...
    @property
    def time_axis(self) -> TimeAxis: ...
    def convert_to(self, unit: str) -> Timeseries:
        """
        Return a copy of the series in `unit`.

        Raises `ValueError` if `unit` is not compatible with the series' unit.
        """
    @property
    def interpolation_strategy(self) -> InterpolationStrategy: ...
    def latest_value(self) -> F | None: ...
    def at(self, time_index: int) -> F | None:
        """Return the value at `time_index`, or None out of range.

        A negative index counts from the end.
        """
    def at_time(self, time: F) -> F:
        """
        Interpolates a value for a given time using the current interpolation strategy.

        Parameters
        ----------
        time
            Time to interpolate (or potentially extrapolate)

        Raises
        ------
        ValueError
            If `time` is NaN.
        RuntimeError
            Something went wrong during the interpolation.

            See the exception message for more information.

        Returns
        -------
        Interpolated value

        """

@final
class FourBoxTimeseries:
    """Four-box grid timeseries with 4 regional values per step."""

    def __init__(
        self,
        values: ArrayLike,
        time_axis: TimeAxis,
        unit: str,
        interpolation_strategy: InterpolationStrategy,
        *,
        grid: FourBoxGrid | None = None,
    ) -> None:
        """Create from values with shape (n_times, 4) in grid order.

        The order is NH ocean, NH land, SH ocean, SH land.
        `grid` sets the weights, by default those of `FourBoxGrid()`.
        """

    def __len__(self) -> int: ...
    def values(self) -> NDArray[np.float64]:
        """Get all values as a 2D array with shape (n_times, 4)."""
    @property
    def latest(self) -> int: ...
    @property
    def unit(self) -> str: ...
    @property
    def time_axis(self) -> TimeAxis: ...
    def convert_to(self, unit: str) -> FourBoxTimeseries:
        """
        Return a copy of the series in `unit`.

        Raises `ValueError` if `unit` is not compatible with the series' unit.
        """
    @property
    def interpolation_strategy(self) -> InterpolationStrategy: ...
    @property
    def grid(self) -> FourBoxGrid:
        """The grid, with the weights that `global_mean` uses.

        A model's series carry the model's grid weights.
        """
    def global_mean(self) -> Timeseries:
        """Return the mean over the regions at each step, weighted by the grid."""
    def interpolate_into(self, time_axis: TimeAxis) -> FourBoxTimeseries:
        """Return a copy on `time_axis`, interpolated with the series' strategy."""

@final
class HemisphericTimeseries:
    """Hemispheric grid timeseries with 2 regional values per step."""

    def __init__(
        self,
        values: ArrayLike,
        time_axis: TimeAxis,
        unit: str,
        interpolation_strategy: InterpolationStrategy,
        *,
        grid: HemisphericGrid | None = None,
    ) -> None:
        """Create from values with shape (n_times, 2) in grid order.

        The order is northern, southern.
        `grid` sets the weights, by default those of `HemisphericGrid()`.
        """

    def __len__(self) -> int: ...
    def values(self) -> NDArray[np.float64]:
        """Get all values as a 2D array with shape (n_times, 2)."""
    @property
    def latest(self) -> int: ...
    @property
    def unit(self) -> str: ...
    @property
    def time_axis(self) -> TimeAxis: ...
    def convert_to(self, unit: str) -> HemisphericTimeseries:
        """
        Return a copy of the series in `unit`.

        Raises `ValueError` if `unit` is not compatible with the series' unit.
        """
    @property
    def interpolation_strategy(self) -> InterpolationStrategy: ...
    @property
    def grid(self) -> HemisphericGrid:
        """The grid, with the weights that `global_mean` uses.

        A model's series carry the model's grid weights.
        """
    def global_mean(self) -> Timeseries:
        """Return the mean over the regions at each step, weighted by the grid."""
    def interpolate_into(self, time_axis: TimeAxis) -> HemisphericTimeseries:
        """Return a copy on `time_axis`, interpolated with the series' strategy."""

@final
class TimeseriesCollection:
    def __init__(self) -> None: ...
    def add_timeseries(
        self,
        name: str,
        timeseries: Timeseries | FourBoxTimeseries | HemisphericTimeseries,
    ) -> None:
        """Add a timeseries on any grid, raising ValueError if the name is taken."""
    def __getitem__(
        self, name: str
    ) -> Timeseries | FourBoxTimeseries | HemisphericTimeseries:
        """Get a timeseries on any grid, raising KeyError with close matches."""
    def __contains__(self, name: str) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]:
        """Iterate over the names of the timeseries on every grid."""
    def to_dataframe(self, *, global_mean: bool = False) -> pd.DataFrame:
        """Return a wide DataFrame of every series, see `rscm.interop.to_dataframe`."""
    def to_xarray(self, *, global_mean: bool = False) -> xr.Dataset:
        """Return an xarray Dataset of every series, see `rscm.interop.to_xarray`."""
    @staticmethod
    def from_dataframe(
        df: pd.DataFrame,
        *,
        time_axis: TimeAxis | None = None,
        interpolation_strategy: InterpolationStrategy
        | Mapping[str, InterpolationStrategy]
        | None = None,
        grid_weights: Mapping[GridType, Sequence[float]] | None = None,
    ) -> TimeseriesCollection:
        """Read a wide DataFrame, see `rscm.interop.from_dataframe`."""
    @staticmethod
    def from_xarray(
        ds: xr.Dataset,
        *,
        time_axis: TimeAxis | None = None,
        interpolation_strategy: InterpolationStrategy
        | Mapping[str, InterpolationStrategy]
        | None = None,
        grid_weights: Mapping[GridType, Sequence[float]] | None = None,
    ) -> TimeseriesCollection:
        """Read an xarray Dataset, see `rscm.interop.from_xarray`."""
    def get_timeseries_by_name(self, name: str) -> Timeseries | None:
        """
        Get a scalar timeseries from the collection by name.

        Any modifications to the returned timeseries will not be reflected
        in the collection as this function returns a cloned timeseries.

        Parameters
        ----------
        name
            Name of the timeseries to query

        Returns
        -------
        A clone of the timeseries or None if the collection doesn't contain
        a timeseries by that name.

        Raises
        ------
        TypeError
            If the timeseries is on another grid.
        """
    def get_four_box_timeseries_by_name(self, name: str) -> FourBoxTimeseries | None:
        """
        Get a four-box grid timeseries from the collection by name.

        Parameters
        ----------
        name
            Name of the timeseries to query

        Returns
        -------
        A clone of the timeseries or None if the collection doesn't contain
        a timeseries by that name.

        Raises
        ------
        TypeError
            If the timeseries is on another grid.
        """
    def get_hemispheric_timeseries_by_name(
        self, name: str
    ) -> HemisphericTimeseries | None:
        """
        Get a hemispheric grid timeseries from the collection by name.

        Parameters
        ----------
        name
            Name of the timeseries to query

        Returns
        -------
        A clone of the timeseries or None if the collection doesn't contain
        a timeseries by that name.

        Raises
        ------
        TypeError
            If the timeseries is on another grid.
        """
    def names(self) -> list[str]: ...
    def timeseries(self) -> list[Timeseries]:
        """
        Get a list of scalar timeseries stored in the collection.

        These are clones of the original timeseries,
        so they can be modified without affecting the original.

        Note: This only returns scalar timeseries.
        Iterate over the collection or use `to_dataframe` for every grid.

        Returns
        -------
        List of scalar timeseries
        """

@final
class VariableRole(Enum):
    """How a component uses a variable."""

    Input = auto()
    Output = auto()
    State = auto()

@final
class GridType(Enum):
    """The spatial layout of a variable's values."""

    Scalar = auto()
    FourBox = auto()
    Hemispheric = auto()

@final
class TimeseriesType(Enum):
    """Whether a variable holds at an instant (point) or over a step (average)."""

    Point = auto()
    Average = auto()

@final
class VariableDefinition:
    """A variable a component reads or writes.

    It carries a unit, a grid and a timeseries type.
    """

    name: str
    unit: str
    role: VariableRole
    grid: GridType
    timeseries_type: TimeseriesType | None

    def __init__(
        self,
        name: str,
        unit: str,
        role: VariableRole,
        grid: GridType = GridType.Scalar,
        timeseries_type: TimeseriesType | None = None,
    ): ...
    def __repr__(self) -> str: ...

@final
class PrescribedInput:
    """An input that no component or schema aggregate produces.

    The model must be given prescribed data or an initial value for it.
    """

    definition: VariableDefinition
    """The variable as its first consumer, by label, declares it."""
    consumers: list[str]
    """The labels of the components that read it, sorted."""
    supplied: bool
    """Whether prescribed data or an initial value supplies it."""

class RustComponent(Protocol):
    """A component defined in Rust, built by a component builder."""

    def definitions(self) -> list[VariableDefinition]: ...
    def solve(
        self, t_current: float, t_next: float, collection: TimeseriesCollection
    ) -> dict[str, StateValue]:
        """Solve one step on its own, reading every input from `collection`.

        Raises
        ------
        KeyError
            If `collection` has no timeseries for an input.
        """

class ComponentBuilder(Protocol):
    """Builder that creates a RustComponent from parameters."""

    @staticmethod
    def from_parameters(parameters: dict[str, F]) -> ComponentBuilder:
        """
        Create a builder object from parameters

        Raises
        ------
        ValueError
            Naming every missing or unknown parameter, or a parameter with a bad value.

        Returns
        -------
        Builder that can create a RustComponent
        """
    def build(self) -> RustComponent:
        """
        Create a concrete component

        Returns
        -------
        RustComponent that can be solved
        or coupled with other components via a `Model`.
        """

@final
class TestComponentBuilder(ComponentBuilder): ...

@final
class PythonComponent(RustComponent):
    """
    The wrapper that lets a Rust model solve a Python component.

    `ModelBuilder.with_component` applies it to an `rscm.component.Component` instance,
    so it is rarely needed directly.
    """

    def __init__(self, component: Component) -> None:
        """Wrap a component instance.

        Raises
        ------
        TypeError
            If `component` is a class rather than an instance.
        ValueError
            If a declared unit names an unknown unit or species.
        """
    def __repr__(self) -> str: ...

@final
class SchemaVariableDefinition:
    """Definition of a single variable in the schema."""

    name: str
    unit: str
    grid: GridType

    def __init__(
        self,
        name: str,
        unit: str,
        grid: GridType | None = None,
    ) -> None: ...

@final
class AggregateDefinition:
    """Definition of an aggregate variable."""

    name: str
    unit: str
    grid: GridType
    contributors: list[str]

    @property
    def operation_type(self) -> str:
        """Get the operation type as a string ("sum", "mean" or "weighted_sum")."""

    @property
    def weights(self) -> list[float] | None:
        """Get the weights of a weighted sum, or None for sum and mean."""

@final
class VariableSchema:
    """
    Complete variable schema for a model.

    The schema declares all variables (regular and aggregates) for a model.
    Components declare which variables they read/write, and the
    ModelBuilder validates consistency.

    Examples
    --------
    >>> schema = VariableSchema()
    >>> schema.add_variable("Emissions|CO2|Fossil", "Mt CO2/yr")
    >>> schema.add_variable("Emissions|CO2|Biosphere", "Mt CO2/yr")
    >>> schema.add_aggregate(
    ...     "Emissions|CO2",
    ...     "Mt CO2/yr",
    ...     "sum",
    ...     ["Emissions|CO2|Fossil", "Emissions|CO2|Biosphere"],
    ... )
    >>> schema.validate()
    """

    variables: dict[str, SchemaVariableDefinition]
    aggregates: dict[str, AggregateDefinition]

    def __init__(self) -> None: ...
    def add_variable(self, name: str, unit: str, grid: GridType | None = None) -> None:
        """Add a variable to the schema.

        Raises
        ------
        ValueError
            If the schema already defines `name`, or `unit` is not empty
            and is not a unit `Unit` parses.
        """

    def add_aggregate(
        self,
        name: str,
        unit: str,
        operation: str,
        contributors: list[str],
        weights: list[float] | None = None,
        grid: GridType | None = None,
    ) -> None:
        """
        Add an aggregate to the schema.

        Parameters
        ----------
        name
            Variable identifier for the aggregate result
        unit
            Physical unit (must match contributors)
        operation
            Operation type: "sum", "mean" or "weighted_sum"
        contributors
            Names of variables that contribute to this aggregate
        weights
            Weights for the weighted sum (required if operation="weighted_sum")
        grid
            Grid of the aggregate's values (defaults to scalar)

        Raises
        ------
        ValueError
            If operation is "weighted_sum" but weights not provided,
            if operation is not one of "sum", "mean" or "weighted_sum",
            if the schema already defines `name`,
            or if `unit` is not empty and is not a unit `Unit` parses.
        """

    def contains(self, name: str) -> bool:
        """Check if a name exists in the schema (as variable or aggregate)."""

    def validate(self) -> None:
        """
        Validate the schema for consistency.

        Performs the following checks:

        - All aggregate contributors exist in the schema
        - Unit consistency between contributors and their aggregates
        - Grid consistency between contributors and their aggregates
        - Weighted aggregate weight counts match contributor counts
        - No circular dependencies between aggregates

        Raises
        ------
        ValueError
            If validation fails.
        """

@final
class ModelBuilder:
    """Builder for a model"""

    def __init__(self) -> None: ...
    def __repr__(self) -> str: ...
    def with_time_axis(self, time_axis: TimeAxis) -> Self:
        """Set the time axis the model is solved on. `build` fails without one."""
    def with_component(
        self, component: RustComponent | PythonComponent | Component
    ) -> Self:
        """
        Add a component, labelled with its type name.

        Takes a Rust component, a `PythonComponent`
        or an `rscm.component.Component` instance, which it wraps.
        A Python component is labelled with its class `__name__`.
        `build` fails if two components share a label.
        """
    def with_component_as(
        self, label: str, component: RustComponent | PythonComponent | Component
    ) -> Self:
        """
        Add a component under a label.

        Lags, the coupling report and errors name the component by its label,
        so two instances of one type can couple independently.
        """
    def with_initial_values(
        self, initial_values: Mapping[str, F | tuple[F, str]]
    ) -> Self:
        """
        Set initial values for state variables, which are required at build time.

        A bare value is in the unit the model stores the variable in.
        A `(value, unit)` pair is converted into that unit.
        `build` fails for a name the model has no variable for,
        or for a unit incompatible with the stored one.
        """
    def with_initial_grid_values(
        self, initial_values: Mapping[str, list[F] | tuple[list[F], str]]
    ) -> Self:
        """
        Add initial values for grid variables, one per region in grid order.

        Units work as for `with_initial_values`.
        Each name holds one initial value, so the latest call for a name wins.
        `build` fails for a name the model has no variable for.
        """
    def with_prescribed_variable(
        self,
        name: str,
        timeseries: Timeseries | FourBoxTimeseries | HemisphericTimeseries,
    ) -> Self:
        """
        Supply prescribed data for a variable on any grid, replacing earlier data.

        `build` fails if no component reads the variable,
        or if a component produces it.
        """
    def with_prescribed_collection(self, timeseries: TimeseriesCollection) -> Self:
        """
        Supply prescribed data from a collection, replacing earlier data.

        Unneeded timeseries are ignored.
        """
    def with_lag(self, variable: str) -> Self:
        """
        Lag every edge from a variable.

        Each consumer then reads the previous step's value.

        The lag holds whether the variable is produced by a component or prescribed.
        Building fails if no component reads or produces the variable.
        """
    def with_lag_for(self, variable: str, consumer: str) -> Self:
        """
        Lag the edge from a variable into one component.

        ``consumer`` is the component's label, such as ``"OceanCarbon"``,
        or the name of a schema aggregate.
        Other consumers of the variable still read this step's value.
        Building fails if no component with that label reads the variable as an input.
        """
    def with_timeseries_type(
        self, variable: str, timeseries_type: TimeseriesType
    ) -> Self:
        """
        Declare whether a prescribed variable is a point or an average.

        Use it when the unit default is wrong.
        Building fails if a component produces the variable with another type.
        """
    def with_state_type_check(self, enabled: bool) -> Self:
        """
        Turn the check that every state variable is a point on or off.

        The check is on by default.
        """
    def with_missing_prescribed_allowed(self) -> Self:
        """
        Allow inputs that nothing supplies.

        By default, building fails if an input has no producer,
        prescribed data or initial value.
        With this flag, such an input is filled with NaN instead.
        """
    def with_schema(self, schema: VariableSchema) -> Self:
        """
        Add a variable schema to the model for storage and aggregation.

        Each entry sets the unit and grid its variable is stored in,
        and each aggregate adds a component that computes it.
        A variable without an entry is stored as its producer declares it,
        or as its prescribed data is.

        Parameters
        ----------
        schema
            The variable schema to use for validation and aggregation

        Returns
        -------
        Self for method chaining
        """
    def with_grid_weights(self, grid: GridType, weights: list[float]) -> Self:
        """
        Set custom weights for a grid.

        These weights override the default grid weights used when:

        - Creating timeseries for grid-based variables
        - Performing automatic grid transformations (aggregation)

        Parameters
        ----------
        grid
            The grid to set weights for (four-box or hemispheric)
        weights
            The weights for each region, which must sum to 1.0.
            Four-box order is NorthernOcean, NorthernLand, SouthernOcean, SouthernLand.
            Hemispheric order is Northern, Southern.

        Returns
        -------
        Self for method chaining

        Raises
        ------
        ValueError
            If grid is Scalar, weights have wrong length, or don't sum to 1.0

        Examples
        --------
        >>> builder = ModelBuilder()
        >>> builder.with_grid_weights(GridType.FourBox, [0.36, 0.14, 0.36, 0.14])
        """
    def prescribed_inputs(self) -> list[PrescribedInput]:
        """
        Every input that no component or schema aggregate produces, sorted by name.

        Each is marked with whether prescribed data or an initial value supplies it.
        `build` fails if any is not supplied.
        """
    def with_prescribed_layout(self, layout: PrescribedLayout) -> Self:
        """
        Compile against a layout in place of the prescribed data's.

        `Template.prepare` then fails for data that does not match it.
        """
    def compile(self) -> Template:
        """
        Plan the model once, for `Template.instantiate` to make many members from.

        Does everything `build` does except store prescribed data,
        of which it uses only the layout.

        Raises
        ------
        ValueError
            If the provided information is inconsistent or incomplete.
        """
    def build(self) -> Model:
        """
        Build a concrete model from the provided information.

        Warns with a `UserWarning` for prescribed data that has to be extrapolated
        to cover the time axis.

        Raises
        ------
        ValueError
            If the provided information is inconsistent or incomplete,
            such as a missing time axis or initial value,
            or a name that matches no variable.

        Returns
        -------
        Concrete model that can be solved
        """

@final
class Unit:
    """A physical unit with parsing, normalisation, and conversion support.

    This class provides comprehensive support for working with physical units
    in climate models. It handles parsing of unit strings with flexible syntax,
    dimensional analysis, and conversion factor calculation.

    Parsing
    -------
    The parser accepts several equivalent notations:

    - Exponents: `m^2`, `m**2`, `m2`
    - Division: `W/m^2`, `W m^-2`, `W per m^2`
    - Multiplication: `kg m`, `kg*m`
    - Whitespace: `W/m^2` == `W / m ^ 2`
    - Species after a mass unit: `Mt CH4/yr`, `Gt C/yr`,
      or fused for carbon: `GtC/yr`, `MtCO2/yr`

    Units of one species family convert by molecular mass ratio,
    as in `Gt C` to `Mt CO2`.
    Units of different species never convert.

    Examples
    --------
    >>> from rscm._lib.core import Unit
    >>>
    >>> # Parse and compare units
    >>> u1 = Unit("W/m^2")
    >>> u2 = Unit("W / m ^ 2")
    >>> assert u1 == u2  # Same normalised form
    >>>
    >>> # Convert between compatible units
    >>> gtc = Unit("GtC/yr")
    >>> mtco2 = Unit("MtCO2/yr")
    >>> factor = gtc.conversion_factor(mtco2)  # ~3666.67
    """

    def __init__(self, unit_str: str) -> None:
        """Create a new Unit from a unit string.

        Parameters
        ----------
        unit_str
            The unit string to parse.

        Raises
        ------
        ValueError
            If the unit string cannot be parsed, including an unknown species token.
        """

    @property
    def original(self) -> str:
        """Return the original input string used to create this unit."""

    def normalised(self) -> str:
        """Return the normalised string representation of this unit.

        The form is compact, as in `W/m^2`.
        Carbon is fused to its mass unit (`GtC/yr`),
        and every other species is spaced (`Mt CO2/yr`).
        """

    def is_dimensionless(self) -> bool:
        """Check if this unit is dimensionless."""

    def is_compatible(self, other: Unit) -> bool:
        """Check if this unit can be converted to another unit.

        Units are compatible if they have the same dimension
        and count species of the same family.
        """

    def conversion_factor(self, target: Unit) -> float:
        """Calculate the conversion factor from this unit to another unit.

        Raises
        ------
        ValueError
            If the units have incompatible dimensions or count different species.
        """

    def convert(self, value: float, target: Unit) -> float:
        """Convert a value from this unit to another unit.

        Raises
        ------
        ValueError
            If the units have incompatible dimensions or count different species.
        """

    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...
    def __eq__(self, other: Unit, /) -> bool: ...  # type: ignore[override]
    def __hash__(self) -> int: ...

@final
class Model:
    """
    A coupled set of components that are solved on a common time axis.

    These components are solved over the steps defined by the ['time_axis'].
    Components may pass state between themselves.
    Each component may require information from other components to be
    solved (modelled) or predefined data (prescribed).

    For example, a component to calculate the
    Effective Radiative Forcing(ERF) of CO_2 may require
    CO_2 concentrations as input state and provide CO_2 ERF.
    The component is agnostic about where/how that state is defined.
    If the model has no components which provide CO_2 concentrations,
    then a CO_2 concentration timeseries must be prescribed.
    If the model also contains a carbon cycle component which produced
    CO_2 concentrations, then the ERF component will be solved after
    the carbon cycle model.
    """

    def current_time(self) -> F: ...
    def current_time_bounds(self) -> tuple[F, F]: ...
    def step(self) -> None:
        """Advance one interval, raising RuntimeError on execution failure.

        After a failure, rebuild the model before retrying; component state
        may have changed even though the time index has not advanced.
        """
    def run(self) -> None:
        """Run to completion, raising RuntimeError on execution failure.

        Rebuild the model before retrying a failed run.
        """
    def as_dot(self) -> str: ...
    def finished(self) -> bool: ...
    def timeseries_type(self, variable: str) -> TimeseriesType | None:
        """Whether a variable is a point or an average, or None if it is absent."""
    def coupling(self, format: Literal["rich", "plain", "json"] = "rich") -> str:
        """
        Report the model's coupling.

        Lists components in the order the runtime steps them,
        every edge between them with whether it lags,
        each variable's unit, grid, source and timeseries type,
        and the unit and grid conversions of each read and write,
        with the label of the component that applies them.

        Parameters
        ----------
        format
            Output format: "rich" (coloured terminal, default), "plain" (no colours),
            or "json" (structured JSON).
        """
    def timeseries(self) -> TimeseriesCollection:
        """
        Get the timeseries associated with the model.

        These timeseries will have the same time axis as the model.
        Any modelled values that have not yet been solved for will be NaN.

        Returns
        -------
        Clone of the timeseries held by the model
        """

    def checkpoint(self) -> Record:
        """
        Record the model at its current step, to resume or branch from later.

        `Model.restore` continues the run from the record.
        Pickling and `copy.deepcopy` go through a record too.

        Raises
        ------
        ValueError
            If a component cannot be serialised.
        """
    def output(self) -> Record:
        """Record the model, as `checkpoint` does, to read results after `run`."""
    @staticmethod
    def restore(record: Record) -> Model:
        """
        Rebuild a model from a record and load its values and component states.

        Warns if another rscm version wrote the record.

        Raises
        ------
        ValueError
            If the rebuilt model stores a different set of variables,
            or any in another unit, grid or timeseries type,
            or a saved component state does not fit its component's parameters.
        """
    @staticmethod
    def branch(
        record: Record,
        *,
        prescribed: Mapping[str, Timeseries | FourBoxTimeseries | HemisphericTimeseries]
        | None = None,
        parameters: Mapping[str, RustComponent | PythonComponent | Component]
        | None = None,
    ) -> Model:
        """
        Rebuild a model from a record with new prescribed data or component parameters.

        Values up to the record's step stay as saved,
        so new prescribed data takes effect after it.
        The time axis cannot change.

        Parameters
        ----------
        record
            The record to branch from.
        prescribed
            Prescribed data replacing the record's, by variable name.
        parameters
            Components replacing those with the same label, each of the same type.
            Each takes over the saved internal state of the one it replaces,
            so branching fails if the new parameters change that state's layout,
            such as reordering or changing the number of species, layers or boxes.

        Raises
        ------
        ValueError
            If a label is unknown, a component has another type,
            the new components change what the model stores,
            or a saved state does not fit its new parameters.
        """
    def reset(self, scenario: Scenario, patch: Patch | None = None) -> None:
        """
        Return to the first step as if instantiated from a scenario with a patch.

        Reuses the model's storage, so it costs less than `Template.instantiate`.
        The scenario must come from the template that made the model,
        through `Template.instantiate`, `Template.restore` or `Template.branch`.

        Raises
        ------
        ValueError
            As `Template.instantiate` does, leaving the model unchanged,
            including for a scenario another template prepared.
            A failing initialise hook instead leaves the model at its first step
            with the patch applied and the hooks partly run.
        """

@final
class Record:
    """
    A model's spec and state at one step: a checkpoint, or the output of a finished run.

    It holds the model's builder, the step index, every stored timeseries
    and each component's internal state, and serialises as JSON.
    """

    @property
    def format(self) -> int:
        """The layout version of the record."""
    @property
    def rscm(self) -> str:
        """The rscm version that wrote the record."""
    @property
    def time_index(self) -> int:
        """The index of the next step to solve."""
    def timeseries(self) -> TimeseriesCollection:
        """Every stored timeseries."""
    def to_json(self) -> str:
        """
        Serialise the record as JSON.
        """
    @staticmethod
    def from_json(json: str) -> Record:
        """
        Read a record from JSON.

        Raises
        ------
        ValueError
            If the record has another format than this rscm reads.
        """

@final
class PrescribedLayout:
    """The name, unit and grid of each prescribed variable of a template's data."""

    @staticmethod
    def of(collection: TimeseriesCollection) -> PrescribedLayout:
        """Return the layout of the data in a collection."""
    def __len__(self) -> int: ...
    def __contains__(self, name: str) -> bool: ...
    def __eq__(self, other: object) -> bool: ...
    def __repr__(self) -> str: ...

@final
class Template:
    """
    A model planned once, to instantiate many members from.

    Made by `ModelBuilder.compile`.
    Every member shares its graph, storage layout and step plan.
    """

    def __repr__(self) -> str: ...
    @property
    def layout(self) -> PrescribedLayout:
        """The layout prescribed data must match."""
    @property
    def variables(self) -> list[str]:
        """The name of each variable a member stores, prescribed ones included."""
    @property
    def time_axis(self) -> TimeAxis: ...
    def prepare(self, prescribed: TimeseriesCollection) -> Scenario:
        """
        Convert prescribed data once, for any number of members.

        Warns with a `UserWarning` for data that has to be extrapolated
        to cover the time axis.

        Raises
        ------
        ValueError
            If the data does not have exactly the template's layout,
            naming each variable that differs,
            or a unit cannot be converted into the stored one.
        """
    def instantiate(self, scenario: Scenario, patch: Patch | None = None) -> Model:
        """
        Make an unrun model from a scenario, with a patch applied.

        The model runs its own `copy.deepcopy` of each Python component.

        Raises
        ------
        ValueError
            If another template prepared the scenario,
            an initial value names an unknown variable,
            a replacement component has another type, other definitions
            or initialises other variables,
            or a Python component cannot be copied.
        """
    def restore(self, record: Record) -> Model:
        """
        Make a model from a record of a member of this template, without compiling.

        Loads every saved value and component state, as `Model.restore` does.
        Warns if another rscm version wrote the record.

        Raises
        ------
        ValueError
            If the record's components, time axis, lags, schema, grid weights
            or prescribed layout differ from the template's, naming the difference,
            or as `Model.restore` does.
        """
    def branch(self, scenario: Scenario, patch: Patch | None, record: Record) -> Model:
        """
        Make a model from a record with a new scenario and a patch over its components.

        Values up to the record's step and the component states stay as saved,
        so the scenario and patch take effect after it.

        Raises
        ------
        ValueError
            As `restore` does, except the scenario may have another layout
            than the record's prescribed data,
            or as `instantiate` does for the scenario and patch.
        """

@final
class Scenario:
    """Prescribed data converted for one template, made by `Template.prepare`."""

    def __repr__(self) -> str: ...
    @property
    def warnings(self) -> list[str]:
        """Warnings from preparing the data, such as extrapolated data."""

@final
class Patch:
    """
    What one member changes from its template.

    Each component replaces the one with the same label,
    and must have its type and exactly its definitions.
    Initial values are in the unit the template stores each variable in.
    Grid values are one per region, in grid order.
    """

    def __init__(
        self,
        components: Mapping[str, RustComponent | PythonComponent | Component]
        | None = None,
        initial_values: Mapping[str, F] | None = None,
        initial_grid_values: Mapping[str, list[F]] | None = None,
    ) -> None: ...
    def is_empty(self) -> bool: ...

@final
class PatchTable:
    """
    Members of an ensemble as rows of parameter values, patched only as each runs.

    `run_ensemble` makes each member's patch on its worker and drops it after the run,
    so an ensemble never holds every member's components at once.
    Indexing makes one member's patch.
    """

    @property
    def names(self) -> list[str]:
        """The parameter names, one per column of values."""
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> Patch: ...
    def __iter__(self) -> PatchTableIterator: ...
    def __repr__(self) -> str: ...

@final
class PatchTableIterator:
    """Each member's patch of a `PatchTable`, made as it is reached."""

    def __iter__(self) -> PatchTableIterator: ...
    def __next__(self) -> Patch: ...

@final
class ParameterKind(Enum):
    """
    What changing a parameter changes, which decides whether a patch can apply it.

    A Value parameter sets component fields or initial values,
    which a `Patch` sets per member.
    A Scenario parameter chooses prescribed data, so it needs its own scenario.
    A Structure parameter chooses components or couplings, so it needs its own template.
    """

    Value = auto()
    Scenario = auto()
    Structure = auto()

@final
class Parameter:
    """
    One named parameter and what it sets in a template's members.

    Parameters
    ----------
    name
        The parameter's name.
    kind
        What changing the parameter changes.
    default
        The parameter's value when a member does not set it.
    targets
        Each ``(component, pointer)`` field the parameter sets:
        a component label and an RFC 6901 pointer into its serialised form,
        as ``Record.to_json`` shows it.
    initial_values
        Each variable whose initial value the parameter sets in every region,
        in the unit the template's builder gives that initial value in,
        or the stored unit if it gives none.
    """

    def __init__(
        self,
        name: str,
        kind: ParameterKind,
        default: F,
        targets: Sequence[tuple[str, str]] = (),
        initial_values: Sequence[str] = (),
    ) -> None: ...
    def __eq__(self, other: object) -> bool: ...
    def __repr__(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def kind(self) -> ParameterKind: ...
    @property
    def default(self) -> F: ...
    @property
    def targets(self) -> list[tuple[str, str]]:
        """Each ``(component, pointer)`` field the parameter sets."""
    @property
    def initial_values(self) -> list[str]:
        """Each variable whose initial value the parameter sets."""

@final
class ParameterSpace:
    """
    The parameters a template's members can vary, by name.

    Parameters
    ----------
    parameters
        The parameters, a later one replacing an earlier one of the same name.
    """

    def __init__(self, parameters: Sequence[Parameter] = ()) -> None: ...
    def with_parameter(self, parameter: Parameter) -> Self:
        """Add a parameter, replacing any earlier one of the same name."""
    def get(self, name: str) -> Parameter | None: ...
    def names(self) -> list[str]:
        """Each parameter's name, in the order added."""
    def __len__(self) -> int: ...
    def __contains__(self, name: str) -> bool: ...
    def __iter__(self) -> Iterator[Parameter]: ...
    def __repr__(self) -> str: ...
    def patch(self, template: Template, values: Mapping[str, F]) -> Patch:
        """
        Make one member's patch, setting each parameter in ``values``.

        Each component a parameter targets is rebuilt from its serialised form,
        so a constructor's checks of its parameters do not run.

        Parameters
        ----------
        template
            The template whose components and initial values the patch changes.
        values
            Each parameter's value, by name.
            A parameter left out keeps the template's value, not its default.

        Returns
        -------
        :
            A patch for `Template.instantiate`.

        Raises
        ------
        ValueError
            Naming the parameter, for an unknown name,
            a kind other than `ParameterKind.Value`, a parameter with no targets,
            a pointer that does not resolve or holds no number,
            a value that is not an integer for an integer field,
            a Python component,
            or an initial value of a variable the template does not have.
        """
    def patches(
        self,
        template: Template,
        table: Mapping[str, ArrayLike] | pd.DataFrame,
    ) -> list[Patch]:
        """
        Make one patch per member, from a table of parameter values.

        Row ``i`` of every column gives member ``i``.
        The patches are built in parallel with the GIL released.

        Parameters
        ----------
        template
            The template whose components and initial values the patches change.
        table
            A mapping from parameter name to a 1-D column of values,
            such as a dict of arrays or a `pandas.DataFrame`.

        Returns
        -------
        :
            One patch per row, empty for an empty table.

        Raises
        ------
        ValueError
            If a column is not 1-D, the columns differ in length,
            or a row fails as `patch` does, naming the row.
        """
    def patch_table(
        self,
        template: Template,
        table: Mapping[str, ArrayLike] | pd.DataFrame,
    ) -> PatchTable:
        """
        Take a table of parameter values as members patched only as each runs.

        Every row is checked as `patches` checks it,
        building each patch and dropping it,
        so `run_ensemble` holds one patch per worker rather than one per member.

        Raises
        ------
        ValueError
            As `patches` does.
        """

@final
class EnsembleOutput:
    """
    The named outputs of every member of an ensemble.

    [run_ensemble][rscm.core.run_ensemble] makes it.
    A grid output holds its global mean.
    """

    def __repr__(self) -> str: ...
    @property
    def values(self) -> NDArray[np.float64]:
        """
        Values with axes (scenario, member, variable, time).

        A failed member's values are NaN.
        """
    @property
    def outputs(self) -> list[str]: ...
    @property
    def units(self) -> list[str]:
        """The unit each output is stored in."""
    @property
    def time(self) -> NDArray[np.float64]: ...
    @property
    def errors(self) -> list[tuple[int, int, str]]:
        """Each failed member as ``(scenario, member, message)``, in that order."""

@final
class Cancellation:
    """
    A flag that stops a [run_ensemble][rscm.core.run_ensemble] call.

    Setting it from any thread stops the call between steps.
    Ctrl-C stops a call on the main thread without one.
    Signals reach only the main thread,
    so a call on another thread needs this to be stopped.
    """

    def __init__(self) -> None:
        """Make a flag that is not set."""
    def cancel(self) -> None:
        """Stop every run given this flag at its next step."""
    @property
    def cancelled(self) -> bool:
        """Whether `cancel` has been called."""

@final
class ThreadPool:
    """
    A thread pool for building and running models, built once and reused across calls.

    Pass it as ``pool`` to [build_models][], [run_models][]
    and [run_ensemble][rscm.core.run_ensemble]
    to avoid starting new threads on every call.
    """

    def __init__(self, n_threads: int | None = None) -> None:
        """
        Start a pool.

        Parameters
        ----------
        n_threads
            Number of threads, or None for rayon's shared pool with one thread per core.

        Raises
        ------
        ValueError
            If ``n_threads`` is 0.
        """
    @property
    def n_threads(self) -> int:
        """Number of threads the pool runs work on."""

def build_models(
    builders: list[ModelBuilder],
    *,
    n_threads: int | None = None,
    pool: ThreadPool | None = None,
) -> list[Model]:
    """
    Build every builder in parallel, in input order.

    Parameters
    ----------
    builders
        Builders to build. Each is left unchanged and can be built again.
    n_threads
        Number of threads, or None for one per core.
    pool
        Pool to run on instead of ``n_threads``.

    Raises
    ------
    ValueError
        If a builder fails, naming the first that did,
        or if both ``n_threads`` and ``pool`` are given.
    """

def run_models(
    models: list[Model],
    *,
    n_threads: int | None = None,
    pool: ThreadPool | None = None,
) -> None:
    """
    Run every model to completion in parallel.

    Each model runs independently, so the results are the same as running them in turn.
    Python components hold the GIL while they solve, so they run one at a time.

    Parameters
    ----------
    models
        Models to run. A model may appear only once.
    n_threads
        Number of threads, or None for one per core.
    pool
        Pool to run on instead of ``n_threads``.

    Raises
    ------
    RuntimeError
        If a model fails, naming the first that did.
        The other models still run to completion.
        Rebuild the failed ones before retrying.
    ValueError
        If both ``n_threads`` and ``pool`` are given.
    """

def run_ensemble(
    template: Template,
    scenarios: Sequence[Scenario],
    patches: Sequence[Patch] | PatchTable,
    outputs: Sequence[str],
    *,
    n_threads: int | None = None,
    pool: ThreadPool | None = None,
    share_history: bool = False,
    cancel: Cancellation | None = None,
) -> EnsembleOutput:
    """
    Run every pair of scenarios and patches of a template in parallel.

    Each member is instantiated, run and reduced to the named outputs
    on a worker thread with the GIL released.
    The results match `Template.instantiate` then `Model.run` bitwise.
    A member that fails leaves NaN values and an entry in `EnsembleOutput.errors`,
    and does not stop the others.

    Parameters
    ----------
    template
        Template to instantiate every member from.
    scenarios
        Scenarios the template prepared, the first axis of the values.
    patches
        Patches to apply in each scenario, the second axis of the values,
        or a `PatchTable` whose members are patched as each runs.
    outputs
        Names of the variables to keep, the third axis of the values.
    n_threads
        Number of threads, or None for one per core.
    pool
        Pool to run on instead of ``n_threads``.
    share_history
        Run the steps every scenario's prescribed data agrees on once per member,
        then continue each scenario from them.
        The results are the same, bitwise, unless a component reads prescribed data
        more than a step ahead, its initialise hook reads data past those steps,
        or its state holds a non-finite float that its serialisation does not keep.
    cancel
        Flag that stops the run once set.

    Raises
    ------
    ValueError
        Before running anything, if no output is named,
        the template does not store an output, naming each with suggestions,
        another template prepared a scenario,
        or both ``n_threads`` and ``pool`` are given.
    RuntimeError
        If ``cancel`` was set.
    """
