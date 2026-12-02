"""
Describe a model as data before building it.

A [ModelSpec][rscm.spec.ModelSpec] holds a model's components with their parameters,
its lags, initial values and grid weights.
[compile][rscm.spec.ModelSpec.compile] makes a template from it,
[describe][rscm.spec.ModelSpec.describe] summarises it
and [diff][rscm.spec.ModelSpec.diff] lists what differs from another spec.

An [Adapter][rscm.spec.Adapter] gives a model's spec and each scenario's inputs,
such as [rscm.magicc.magicc7][] or [rscm.fair.adapter][].
A new model can write its spec by hand:

>>> from rscm.two_layer import TwoLayerBuilder
>>> spec = ModelSpec(
...     components={"TwoLayer": ComponentSpec(TwoLayerBuilder, parameters)},
...     initial_values={
...         "Surface Air Temperature Change": 0.0,
...         "Ocean Temperature|Layer 2": 0.0,
...     },
... )
>>> print(spec.describe())
>>> data = collection({"Effective Radiative Forcing": forcing})
>>> template = spec.compile(time_axis, PrescribedLayout.of(data))
>>> model = template.instantiate(template.prepare(data))
>>> model.run()
"""

from __future__ import annotations

import copy
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from rscm.core import (
    FourBoxTimeseries,
    HemisphericTimeseries,
    ModelBuilder,
    Timeseries,
    TimeseriesCollection,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from rscm.core import (
        GridType,
        ParameterSpace,
        Patch,
        PatchTable,
        PrescribedLayout,
        Template,
        TimeAxis,
        VariableSchema,
    )

    Prescribed = Timeseries | FourBoxTimeseries | HemisphericTimeseries

__all__ = [
    "Adapter",
    "ComponentSpec",
    "Lag",
    "ModelSpec",
    "collection",
]


_ATOMIC = frozenset({bool, int, float, str, type(None)})


def _copy(value: Any) -> Any:
    """Deep copy ``value``, faster than `copy.deepcopy` on lists of numbers."""
    if type(value) is dict:
        return {k: v if type(v) in _ATOMIC else _copy(v) for k, v in value.items()}
    if type(value) is list:
        return [v if type(v) in _ATOMIC else _copy(v) for v in value]
    # Specs share read-only arrays that own their data, treating them as immutable.
    if (
        isinstance(value, np.ndarray)
        and not value.flags.writeable
        and value.base is None
        and not value.dtype.hasobject
    ):
        return value
    return copy.deepcopy(value)


@dataclass(frozen=True)
class ComponentSpec:
    """A component as its builder and the parameters it is built from."""

    builder: Any
    """A component builder such as `ClimateUDEBBuilder`, or a Python component class."""
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # A copy, so later edits to the caller's configuration leave the spec unchanged.
        object.__setattr__(self, "parameters", _copy(dict(self.parameters)))

    def configure(self) -> Any:
        """Return the builder configured with the parameters, before building."""
        return self.builder.from_parameters(dict(self.parameters))

    def build(self) -> Any:
        """Build the component.

        A builder with `from_parameters` is given the parameters as a dict.
        Any other class is called with them as keyword arguments.
        """
        if hasattr(self.builder, "from_parameters"):
            return self.configure().build()
        return self.builder(**self.parameters)


@dataclass(frozen=True)
class Lag:
    """A lag on ``variable`` into the components labelled in ``into``.

    A label is a component's key in
    [ModelSpec.components][rscm.spec.ModelSpec.components],
    or the name of a schema aggregate.
    An empty ``into`` lags every consumer.
    """

    variable: str
    into: Sequence[str] = ()

    def __post_init__(self) -> None:
        if isinstance(self.into, str):
            msg = f"Lag into must be a sequence of labels, not {self.into!r}"
            raise TypeError(msg)
        object.__setattr__(self, "into", tuple(self.into))

    def add_to(self, builder: ModelBuilder) -> None:
        """Add the lag to a model builder."""
        if not self.into:
            builder.with_lag(self.variable)
        for label in self.into:
            builder.with_lag_for(self.variable, label)

    def __str__(self) -> str:
        return f"{self.variable} -> {', '.join(self.into) or 'every consumer'}"


@dataclass(frozen=True)
class ModelSpec:
    """The components, lags and initial state of a model, before it has inputs."""

    components: Mapping[str, ComponentSpec]
    """Each component by label, in the order they are added to the model.

    Lags, the coupling report and errors name a component by its label.
    """
    lags: Sequence[Lag] = ()
    initial_values: Mapping[str, float] = field(default_factory=dict)
    initial_grid_values: Mapping[str, Sequence[float]] = field(default_factory=dict)
    grid_weights: Mapping[GridType, Sequence[float]] = field(default_factory=dict)
    schema: VariableSchema | None = None
    name: str = "Model"

    def __post_init__(self) -> None:
        def lists(values: Mapping[Any, Sequence[float]]) -> dict[Any, list[float]]:
            return {key: list(v) for key, v in values.items()}

        object.__setattr__(self, "components", dict(self.components))
        object.__setattr__(self, "lags", tuple(self.lags))
        object.__setattr__(self, "initial_values", dict(self.initial_values))
        object.__setattr__(self, "initial_grid_values", lists(self.initial_grid_values))
        object.__setattr__(self, "grid_weights", lists(self.grid_weights))

    def builder(self, time_axis: TimeAxis) -> ModelBuilder:
        """Return a model builder holding everything in the spec but prescribed data."""
        builder = ModelBuilder().with_time_axis(time_axis)
        if self.schema is not None:
            builder.with_schema(self.schema)
        for grid, weights in self.grid_weights.items():
            builder.with_grid_weights(grid, list(weights))
        for label, component in self.components.items():
            builder.with_component_as(label, component.build())
        for lag in self.lags:
            lag.add_to(builder)
        builder.with_initial_values(dict(self.initial_values))
        builder.with_initial_grid_values(
            {name: list(values) for name, values in self.initial_grid_values.items()}
        )
        return builder

    def compile(self, time_axis: TimeAxis, layout: PrescribedLayout) -> Template:
        """Compile the model once, for prescribed data with ``layout``.

        [Template.prepare][rscm.core.Template.prepare] converts each scenario's data,
        and [Template.instantiate][rscm.core.Template.instantiate]
        makes a member from it.
        """
        return self.builder(time_axis).with_prescribed_layout(layout).compile()

    def describe(self) -> str:
        """Summarise the components, lags and initial state."""
        lines = [
            self.name,
            f"  components ({len(self.components)}, in the order added)",
        ]
        lines += _table(
            (name, f"{len(c.parameters)} parameters")
            for name, c in self.components.items()
        )
        lines.append(f"  lags ({len(self.lags)})")
        lines += [f"    {lag}" for lag in self.lags]
        lines.append(
            f"  initial values: {len(self.initial_values)} scalar, "
            f"{len(self.initial_grid_values)} gridded"
        )
        return "\n".join(lines)

    def diff(self, other: ModelSpec, *, limit: int = 6) -> str:
        """Describe what differs from this spec to ``other``.

        Lists changes to the components and their parameters,
        initial values, grid weights, schema variables and lags.
        At most ``limit`` parameter changes are shown for each component.
        """
        lines = [f"{self.name} -> {other.name}"]
        lines += _diff_components(self.components, other.components, limit)
        lines += _diff_state(self, other)
        la, lb = set(self.lags), set(other.lags)
        lines += [f"  - lag {lag}" for lag in sorted(la - lb, key=str)]
        lines += [f"  + lag {lag}" for lag in sorted(lb - la, key=str)]
        if len(lines) == 1:
            lines.append("  identical")
        return "\n".join(lines)


def collection(prescribed: Mapping[str, Prescribed]) -> TimeseriesCollection:
    """Return an adapter's prescribed series as a collection.

    Pass it to `PrescribedLayout.of` to compile a spec,
    and to [Template.prepare][rscm.core.Template.prepare].
    """
    out = TimeseriesCollection()
    for name, series in prescribed.items():
        out.add_timeseries(name, series)
    return out


class Adapter(Protocol):
    """A model's translation into a spec, each scenario's inputs and its parameters.

    One spec compiles to a template that serves every scenario,
    and members differ by patches the parameter space makes.
    A module of functions, such as [rscm.magicc.magicc7][], can be an adapter.
    """

    def spec(self, structure: Mapping[str, Any]) -> ModelSpec:
        """Return the spec ``structure`` describes, which no scenario changes.

        ``structure`` can hold each Structure parameter's value under its name.
        """
        ...

    def inputs(self, spec: ModelSpec, scenario: Any) -> Mapping[str, Prescribed]:
        """Return a scenario's prescribed data for a model of ``spec``."""
        ...

    def parameters(self, spec: ModelSpec) -> ParameterSpace:
        """Return the parameters members of ``spec`` can vary."""
        ...

    def patches(
        self, spec: ModelSpec, template: Template, table: Any
    ) -> Sequence[Patch] | PatchTable:
        """Return one patch per row of a table of members' values, by column name.

        A `PatchTable` patches each member only as it runs, for large ensembles.

        ``table`` is a mapping from column name to one value per member,
        or a `pandas.DataFrame`, as the adapter takes it.

        Raises `ValueError` naming the column for one the adapter does not take,
        and naming the member for a value that needs its own spec.
        """
        ...


def _table(rows: Any) -> list[str]:
    rows = list(rows)
    width = max((len(name) for name, _ in rows), default=0)
    return [f"    {name:<{width}}  {value}" for name, value in rows]


_IDENTITY_KEYS = ("name", "variable", "concentration")


def _flatten(value: Any, prefix: str) -> dict[str, Any]:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            out |= _flatten(item, f"{prefix}.{key}" if prefix else str(key))
        return out
    if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        out = {}
        for key, item in zip(_identities(value), value):
            out |= _flatten(item, f"{prefix}[{key}]")
        return out
    return {prefix: value}


def _identities(items: list[dict[str, Any]]) -> list[str]:
    """Name each item by its identity, shortened to its last segment if unambiguous."""
    full = [
        str(next((item[k] for k in _IDENTITY_KEYS if item.get(k)), index))
        for index, item in enumerate(items)
    ]
    short = [key.split("|")[-1] for key in full]
    keys = short if len(set(short)) == len(short) else full
    counts = Counter(keys)
    return [
        key if counts[key] == 1 else f"{key}#{index}" for index, key in enumerate(keys)
    ]


def _builder_name(builder: Any) -> str:
    return getattr(builder, "__name__", repr(builder))


def _count_changes(a: Mapping[str, Any], b: Mapping[str, Any]) -> str:
    counts = {
        "changed": sum(_differ(a[k], b[k]) for k in a.keys() & b.keys()),
        "added": len(b.keys() - a.keys()),
        "removed": len(a.keys() - b.keys()),
    }
    return ", ".join(f"{n} {kind}" for kind, n in counts.items() if n)


def _schema_names(schema: VariableSchema | None) -> set[str]:
    if schema is None:
        return set()
    return set(schema.variables) | set(schema.aggregates)


def _differ(a: Any, b: Any) -> bool:
    return not np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


def _changed(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if a is b:
            return False
        try:
            return _differ(a, b)
        except TypeError:  # equal_nan needs a numeric dtype
            return not np.array_equal(np.asarray(a), np.asarray(b))
    return bool(a != b)


def _show(value: Any) -> str:
    if isinstance(value, float) and math.isinf(value):
        return "inf" if value > 0 else "-inf"
    sized = isinstance(value, list) or (isinstance(value, np.ndarray) and value.ndim)
    if sized and len(value) > 4:  # noqa: PLR2004
        return f"<{len(value)} values>"
    return repr(value)


def _diff_components(
    ca: Mapping[str, ComponentSpec], cb: Mapping[str, ComponentSpec], limit: int
) -> list[str]:
    lines = [f"  - component {name}" for name in ca if name not in cb]
    lines += [f"  + component {name}" for name in cb if name not in ca]
    for name in (n for n in ca if n in cb):
        if ca[name].builder is not cb[name].builder:
            lines.append(
                f"  ~ {name}: {_builder_name(ca[name].builder)} -> "
                f"{_builder_name(cb[name].builder)}"
            )
        pa = _flatten(dict(ca[name].parameters), "")
        pb = _flatten(dict(cb[name].parameters), "")
        keys = pa.keys() | pb.keys()
        changed = sorted(k for k in keys if _changed(pa.get(k), pb.get(k)))
        lines += [
            f"  ~ {name}.{k}: {_show(pa.get(k))} -> {_show(pb.get(k))}"
            for k in changed[:limit]
        ]
        if len(changed) > limit:
            lines.append(f"  ~ {name}: {len(changed) - limit} more parameters")
    return lines


def _diff_state(a: ModelSpec, b: ModelSpec) -> list[str]:
    lines = []
    for label, ia, ib in (
        ("initial values", a.initial_values, b.initial_values),
        ("initial grid values", a.initial_grid_values, b.initial_grid_values),
    ):
        shown = _count_changes(ia, ib)
        if shown:
            lines.append(f"  ~ {label}: {shown}")
    wa, wb = a.grid_weights, b.grid_weights
    for grid in sorted(wa.keys() | wb.keys(), key=str):
        if grid not in wa or grid not in wb or _differ(wa[grid], wb[grid]):
            before, after = _show(wa.get(grid)), _show(wb.get(grid))
            lines.append(f"  ~ {grid.name} weights: {before} -> {after}")
    sa, sb = _schema_names(a.schema), _schema_names(b.schema)
    if sa != sb:
        shown = _count_changes(dict.fromkeys(sa), dict.fromkeys(sb))
        lines.append(f"  ~ schema variables: {shown}")
    return lines
