"""A spec run through the template stages, as the runners stage it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import rscm
from rscm.core import PrescribedLayout, TimeseriesCollection
from rscm.fair import adapter
from rscm.magicc import magicc7

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike

    from rscm.core import Model, Patch, TimeAxis
    from rscm.spec import ModelSpec, Prescribed


def collection(prescribed: Mapping[str, Prescribed]) -> TimeseriesCollection:
    out = TimeseriesCollection()
    for name, series in prescribed.items():
        out.add_timeseries(name, series)
    return out


def instantiate(
    spec: ModelSpec,
    prescribed: Mapping[str, Prescribed],
    time_axis: TimeAxis,
    patch: Patch | None = None,
) -> Model:
    """Compile ``spec``, prepare ``prescribed`` and return the unrun member."""
    data = collection(prescribed)
    template = spec.compile(time_axis, PrescribedLayout.of(data))
    return template.instantiate(template.prepare(data), patch)


def run(
    spec: ModelSpec,
    prescribed: Mapping[str, Prescribed],
    time_axis: TimeAxis,
    patch: Patch | None = None,
) -> Model:
    """Instantiate a member as `instantiate` does, run it and return it."""
    model = instantiate(spec, prescribed, time_axis, patch)
    model.run()
    return model


def run_fair(
    config: Mapping[str, Any],
    inputs: Mapping[str, Any],
    time_axis: TimeAxis,
    *,
    scale_prescribed_forcing: bool = False,
) -> Model:
    """Run a FaIR configuration on its inputs through the FaIR adapter."""
    structure = {
        "config": config,
        "time_axis": time_axis,
        "scale_prescribed_forcing": scale_prescribed_forcing,
    }
    return rscm.run_one(adapter, structure, inputs, time_axis)


def magicc7_structure(
    time_axis: TimeAxis, emissions: Mapping[str, ArrayLike], **options: Any
) -> dict[str, Any]:
    """The MAGICC7 adapter's structure of ``options``, with the natural emissions."""
    structure = {"time_axis": time_axis, **options}
    natural = magicc7.natural_emissions(structure, emissions)
    return {**structure, "natural_emissions": natural}
