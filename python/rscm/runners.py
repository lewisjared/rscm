"""Run an adapter's model over a table of members and a set of scenarios.

[run_ensemble][rscm.runners.run_ensemble] runs a fixed ensemble:
it groups members by the values that choose the spec,
compiles once per group, prepares each scenario once per group
and runs every member on one thread pool.

>>> result = rscm.run_ensemble(
...     magicc7, structure, {"ssp245": emissions}, table, outputs, time_axis
... )
>>> result.to_xarray().sel(variable="Surface Air Temperature Change")

[compile_scenarios][rscm.runners.compile_scenarios]
and [member_patches][rscm.runners.member_patches] are its stages,
for runners that drive a template themselves.
[run_one][rscm.runners.run_one] runs one member through the same stages
and returns the model to inspect.
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np

import rscm
from rscm.core import Cancellation, ParameterKind, Patch, PrescribedLayout, ThreadPool
from rscm.core import run_ensemble as _run_ensemble
from rscm.interop import _xarray
from rscm.spec import collection

if TYPE_CHECKING:
    from collections.abc import Hashable, Sequence

    import pandas as pd
    import xarray as xr
    from numpy.typing import NDArray

    from rscm.core import (
        EnsembleOutput,
        Model,
        ParameterSpace,
        PatchTable,
        Scenario,
        Template,
        TimeAxis,
    )
    from rscm.spec import Adapter, ModelSpec

    Table = Mapping[str, Any] | pd.DataFrame

__all__ = [
    "Compiled",
    "EnsembleResult",
    "compile_scenarios",
    "member_patches",
    "run_ensemble",
    "run_one",
]


@dataclass(frozen=True)
class Compiled:
    """A spec compiled once, with each scenario prepared for its template."""

    spec: ModelSpec
    template: Template
    scenarios: dict[str, Scenario]


def compile_scenarios(
    adapter: Adapter,
    structure: Mapping[str, Any],
    scenarios: Mapping[str, Any],
    time_axis: TimeAxis,
) -> Compiled:
    """Build the spec of ``structure``, compile it and prepare every scenario.

    The template takes the first scenario's layout,
    so every scenario must give the same prescribed variables.

    Raises
    ------
    ValueError
        If there is no scenario,
        or a scenario's data differs from the first one's layout, naming it.
    """
    if not scenarios:
        msg = "run_ensemble needs at least one scenario"
        raise ValueError(msg)
    spec = adapter.spec(structure)
    collections = {
        name: collection(adapter.inputs(spec, data)) for name, data in scenarios.items()
    }
    first = next(iter(collections.values()))
    template = spec.compile(time_axis, PrescribedLayout.of(first))
    prepared = {}
    for name, data in collections.items():
        try:
            prepared[name] = template.prepare(data)
        except ValueError as error:
            msg = f"scenario {name!r}: {error}"
            raise ValueError(msg) from error
    return Compiled(spec, template, prepared)


def member_patches(
    adapter: Adapter, spec: ModelSpec, template: Template, table: Table
) -> Sequence[Patch] | PatchTable:
    """Return one patch per row of ``table`` from the adapter's `patches`.

    A table whose columns set nothing gives an empty patch per row.

    Raises
    ------
    ValueError
        As the adapter's `patches` does,
        or if it returns another number of patches than the table has rows.
    """
    n = _rows(table)
    patches = adapter.patches(spec, template, table)
    if not patches and n:
        return [Patch() for _ in range(n)]
    if len(patches) != n:
        msg = f"the adapter made {len(patches)} patches for {n} members"
        raise ValueError(msg)
    return patches


@dataclass(frozen=True)
class EnsembleResult:
    """The named outputs of every member in every scenario of an ensemble."""

    values: NDArray[np.float64]
    """Values with axes (scenario, member, variable, time), NaN for a failed member."""
    scenarios: list[str]
    members: list[Hashable]
    """Each member's label: the table's index, or 0 to n - 1 for a mapping."""
    outputs: list[str]
    units: list[str]
    """The unit each output is stored in."""
    time: NDArray[np.float64]
    errors: list[tuple[str, Hashable, str]]
    """Each failed member as ``(scenario, member, message)``, by label."""
    groups: int
    """How many specs were compiled, one per distinct set of Structure values."""
    rscm_version: str
    """The version of rscm that ran the ensemble."""
    adapter: str
    """The adapter's import path, such as ``rscm.magicc.magicc7``."""

    @property
    def attrs(self) -> dict[str, str]:
        """The provenance every export carries: ``rscm_version`` and ``adapter``."""
        return {"rscm_version": self.rscm_version, "adapter": self.adapter}

    def to_xarray(self) -> xr.DataArray:
        """Return the values as a `DataArray`, with a ``unit`` coordinate.

        The dims are ``scenario``, ``member``, ``variable`` and ``time``,
        and ``unit`` is on ``variable``.
        Its attrs are the result's `attrs`.

        Raises `ImportError` if xarray is not installed.
        """
        xr = _xarray()
        return xr.DataArray(
            self.values,
            dims=("scenario", "member", "variable", "time"),
            coords={
                "scenario": self.scenarios,
                "member": self.members,
                "variable": self.outputs,
                "unit": ("variable", self.units),
                "time": self.time,
            },
            attrs=self.attrs,
        )


def run_ensemble(  # noqa: PLR0913
    adapter: Adapter,
    structure: Mapping[str, Any],
    scenarios: Mapping[str, Any],
    members: Table,
    outputs: Sequence[str],
    time_axis: TimeAxis,
    *,
    n_threads: int | None = None,
    share_history: bool = False,
) -> EnsembleResult:
    """Run every member of a table in every scenario, on one thread pool.

    Members are grouped by the columns that choose the spec:
    the Structure parameters of ``adapter.parameters`` and columns of text.
    Each group's values are merged into ``structure`` by column name,
    and the group's spec is compiled once for every scenario.
    Every column but the Structure parameters goes to ``adapter.patches``,
    which rejects one the adapter does not take.

    Parameters
    ----------
    adapter
        The model's adapter.
    structure
        The keyword arguments of ``adapter.spec`` that no member changes.
    scenarios
        Each scenario's data, as ``adapter.inputs`` takes it, by name.
    members
        A mapping from column name to one value per member, or a `pandas.DataFrame`.
    outputs
        The variables to keep.
        A group whose structure does not store one, such as a group without permafrost,
        gets NaN for it with no error.
    time_axis
        The time axis every model runs on.
    n_threads
        Number of threads, or None for one per core.
    share_history
        Run the steps every scenario's data agrees on once per member,
        as [rscm.core.run_ensemble][] does.

    Raises
    ------
    ValueError
        Before running anything, if the table has no rows or columns differ in length,
        a column is a Scenario parameter, naming it,
        or as ``adapter.spec``, ``adapter.patches``
        and [rscm.core.run_ensemble][] raise.
    """
    n = _rows(members)
    if not n:
        msg = "run_ensemble needs at least one member"
        raise ValueError(msg)
    space = adapter.parameters(adapter.spec(structure))
    chooses = _structure_columns(space, members)
    groups: dict[tuple[Any, ...], list[int]] = {}
    for i, key in enumerate(zip(*(_column(members, c) for c in chooses))):
        groups.setdefault(key, []).append(i)
    if not chooses:
        groups = {(): list(range(n))}
    structural = {c for c in chooses if space.get(c) is not None}
    rest = [c for c in _names(members) if c not in structural]

    names = list(scenarios)
    # None runs on the shared default pool rather than starting threads for this call.
    pool = None if n_threads is None else ThreadPool(n_threads)
    prepared = []
    for key, rows in groups.items():
        compiled = compile_scenarios(
            adapter, {**structure, **dict(zip(chooses, key))}, scenarios, time_axis
        )
        if rest:
            table = _take(members, rest, rows if len(groups) > 1 else None)
            patches = member_patches(adapter, compiled.spec, compiled.template, table)
        else:
            patches = [Patch() for _ in rows]
        prepared.append((rows, compiled, patches))

    # A group whose structure lacks an output gets NaN for it.
    # An output no group stores goes to every group, so the run names it.
    stored = [set(compiled.template.variables) for _, compiled, _ in prepared]
    anywhere = set().union(*stored)
    wanted = [
        [i for i, o in enumerate(outputs) if o in have or o not in anywhere]
        for have in stored
    ]

    def run(
        group: tuple[list[int], Compiled, Sequence[Patch] | PatchTable],
        columns: list[int],
    ) -> tuple[list[int], list[int], EnsembleOutput]:
        rows, compiled, patches = group
        # A group storing none of the outputs still runs, so its members' errors show.
        kept = [outputs[i] for i in columns]
        if outputs and not kept:
            kept = compiled.template.variables[:1]
        out = _run_ensemble(
            compiled.template,
            [compiled.scenarios[name] for name in names],
            patches,
            kept,
            pool=pool,
            share_history=share_history,
            cancel=cancel,
        )
        return rows, columns, out

    # Ctrl-C reaches only this thread, so it stops the groups through `cancel`.
    cancel = Cancellation()
    # Every group's runs share the pool, so one group's tail does not leave it idle.
    with ThreadPoolExecutor(len(prepared)) as executor:
        try:
            runs = list(executor.map(run, prepared, wanted))
        except BaseException:
            cancel.cancel()
            raise

    time = runs[0][2].time
    values = np.full((len(names), n, len(outputs), len(time)), np.nan)
    units: dict[str, str] = {}
    labels = _labels(members, n)
    errors = []
    for rows, columns, out in runs:
        kept = len(columns)
        values[:, np.asarray(rows)[:, None], columns] = out.values[:, :, :kept]
        units.update(zip(out.outputs[:kept], out.units[:kept]))
        errors += [(s, rows[m], msg) for s, m, msg in out.errors]
    return EnsembleResult(
        values=values,
        scenarios=names,
        members=labels,
        outputs=list(outputs),
        units=[units[o] for o in outputs],
        time=time,
        errors=[(names[s], labels[m], msg) for s, m, msg in sorted(errors)],
        groups=len(runs),
        rscm_version=rscm.__version__,
        adapter=_adapter_name(adapter),
    )


def run_one(
    adapter: Adapter,
    structure: Mapping[str, Any],
    inputs: Any,
    time_axis: TimeAxis,
    *,
    parameters: Mapping[str, Any] | None = None,
) -> Model:
    """Run one member and return the model.

    ``parameters`` is one row of the table `run_ensemble` takes, by column name.
    Its columns that choose the spec are merged into ``structure``,
    and the others go to ``adapter.patches``.

    Raises
    ------
    ValueError
        Naming a Scenario parameter, or as ``adapter.spec`` and ``adapter.patches`` do.
    """
    import pandas as pd  # noqa: PLC0415

    table = {name: [value] for name, value in (parameters or {}).items()}
    structural: list[str] = []
    if table:
        space = adapter.parameters(adapter.spec(structure))
        chooses = _structure_columns(space, table)
        structure = {**structure, **{name: table[name][0] for name in chooses}}
        structural = [name for name in chooses if name in space]
    spec, template, scenario, _ = _compile_one(adapter, structure, inputs, time_axis)
    rest = [name for name in table if name not in structural]
    patch = Patch()
    if rest:
        frame = pd.DataFrame(_take(table, rest, None))
        (patch,) = member_patches(adapter, spec, template, frame)
    model = template.instantiate(scenario, patch)
    model.run()
    return model


def _compile_one(
    adapter: Adapter, structure: Mapping[str, Any], inputs: Any, time_axis: TimeAxis
) -> tuple[ModelSpec, Template, Scenario, ParameterSpace]:
    """Compile the spec of ``structure`` and prepare one scenario's inputs."""
    compiled = compile_scenarios(adapter, structure, {"scenario": inputs}, time_axis)
    return (
        compiled.spec,
        compiled.template,
        compiled.scenarios["scenario"],
        adapter.parameters(compiled.spec),
    )


def _adapter_name(adapter: Adapter) -> str:
    """Return the import path of an adapter's module, or of its class."""
    if isinstance(adapter, ModuleType):
        return adapter.__name__
    kind = type(adapter)
    return f"{kind.__module__}.{kind.__qualname__}"


def _structure_columns(space: ParameterSpace, table: Table) -> list[str]:
    chooses = []
    for name in _names(table):
        parameter = space.get(name)
        if parameter is not None and parameter.kind == ParameterKind.Scenario:
            msg = (
                f"{name!r} is a Scenario parameter, so pass its data as a scenario"
                " rather than a column of members"
            )
            raise ValueError(msg)
        column = _column(table, name)
        if (parameter is not None and parameter.kind == ParameterKind.Structure) or (
            parameter is None and all(isinstance(v, str) for v in column)
        ):
            chooses.append(name)
    return chooses


def _names(table: Table) -> list[str]:
    frame: Any = table
    return [str(c) for c in (frame.columns if hasattr(frame, "columns") else table)]


def _column(table: Table, name: str) -> list[Any]:
    column: Any = table[name]
    return column.tolist() if hasattr(column, "tolist") else list(column)


def _rows(table: Table) -> int:
    frame: Any = table
    if hasattr(frame, "columns"):
        return len(frame.index)
    lengths = {len(table[name]) for name in _names(table)}
    if len(lengths) > 1:
        msg = f"the table's columns differ in length: {sorted(lengths)}"
        raise ValueError(msg)
    return lengths.pop() if lengths else 0


def _labels(table: Table, n: int) -> list[Hashable]:
    frame: Any = table
    return list(frame.index) if hasattr(frame, "columns") else list(range(n))


def _take(table: Table, names: list[str], rows: list[int] | None) -> Table:
    """Return the table's ``names`` columns, keeping only ``rows`` if given."""
    frame: Any = table
    if hasattr(frame, "columns"):
        out = frame[names]
        return out if rows is None else out.iloc[rows]
    if rows is None:
        return {name: table[name] for name in names}
    out_rows: dict[str, Any] = {}
    for name in names:
        column: Any = table[name]
        out_rows[name] = (
            column[rows]
            if isinstance(column, np.ndarray)
            else [column[i] for i in rows]
        )
    return out_rows
