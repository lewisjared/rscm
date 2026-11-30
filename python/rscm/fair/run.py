"""Set up FaIR configurations as RSCM models."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from rscm import names
from rscm.core import InterpolationStrategy
from rscm.fair import naming
from rscm.fair.config import (
    FairConfig,
    _component_specs,
    initial_values,
    lags,
)
from rscm.fair.validation import validate
from rscm.interop import from_inputs
from rscm.spec import ModelSetup, ModelSpec

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike, NDArray

    from rscm.core import TimeAxis
    from rscm.spec import Prescribed


def _on_timebounds(
    name: str, values: ArrayLike, n_timebounds: int
) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    timepoints = name.startswith(f"{names.EMISSIONS}|")
    if timepoints and array.shape == (n_timebounds - 1,):
        # No step starts at the last bound, so its value is never read.
        return np.append(array, array[-1])
    if array.shape != (n_timebounds,):
        expected = f"({n_timebounds - 1},) timepoints or " if timepoints else ""
        msg = (
            f"{name} has shape {array.shape}, "
            f"expected {expected}({n_timebounds},) timebounds"
        )
        raise ValueError(msg)
    return array


def prescribed_forcing_scales(config: FairConfig) -> dict[str, float]:
    """Return the `forcing_scale` of each prescribed forcing variable."""
    return {
        naming.prescribed_forcing(s): float(s["forcing_scale"])
        for s in config["species"]
        if s["input_mode"] == "forcing"
    }


def setup_model(
    config: FairConfig,
    inputs: Mapping[str, tuple[ArrayLike, str]],
    time_axis: TimeAxis,
    *,
    scale_prescribed_forcing: bool = False,
) -> ModelSetup:
    """Return the setup of a FaIR configuration, ready to inspect and build.

    `inputs` maps each prescribed variable to its values and unit.
    Emissions are FaIR timepoint values, one per step.
    Prescribed concentrations and forcing are FaIR timebound values.
    `time_axis` has a step starting at each FaIR timebound,
    `TimeAxis.from_values(timebounds)`.

    FaIR ignores `forcing_scale` for prescribed forcing.
    `scale_prescribed_forcing` applies it to the unscaled inputs in ForcingAggregation,
    as fair-calibrate does outside FaIR.
    Raises an `InputValidationError` before building anything
    if the configuration or inputs are invalid, see `rscm.fair.validation`.
    Emissions so negative that a CO2, CH4 or N2O concentration reaches zero
    give NaN forcing, as in FaIR, and only show in the run.
    """
    validate(
        config, inputs, time_axis, scale_prescribed_forcing=scale_prescribed_forcing
    )
    return _setup_model(
        config, inputs, time_axis, scale_prescribed_forcing=scale_prescribed_forcing
    )


def _setup_model(
    config: FairConfig,
    inputs: Mapping[str, tuple[ArrayLike, str]],
    time_axis: TimeAxis,
    *,
    scale_prescribed_forcing: bool,
) -> ModelSetup:
    """`setup_model` for a configuration and inputs that are already validated."""
    spec = model_spec(config, scale_prescribed_forcing=scale_prescribed_forcing)
    return spec.bind(prescribe(inputs, time_axis), time_axis)


def model_spec(config: FairConfig, *, scale_prescribed_forcing: bool) -> ModelSpec:
    """Return the spec of a validated configuration, see `setup_model`."""
    return ModelSpec(
        components=_component_specs(
            config,
            energy_balance=True,
            scale_prescribed_forcing=scale_prescribed_forcing,
        ),
        lags=lags(config),
        initial_values=initial_values(config),
        name="FaIR",
    )


def prescribe(
    inputs: Mapping[str, tuple[ArrayLike, str]], time_axis: TimeAxis
) -> dict[str, Prescribed]:
    """Return validated inputs as series on the timebounds, see `setup_model`."""
    n_timebounds = len(time_axis)
    prescribed = {
        name: (_on_timebounds(name, values, n_timebounds), unit)
        for name, (values, unit) in inputs.items()
    }
    series = from_inputs(
        prescribed, time_axis, interpolation_strategy=InterpolationStrategy.Previous
    )
    return {name: series[name] for name in series}
