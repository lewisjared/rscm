"""
Time the cost per step of a Python component as the run grows longer.

The component reads one scalar input and one state variable on annual steps.
A flat cost per step means building its input windows does not depend on the step index.
Build the extension with `uv run maturin develop --release` first,
then run with `uv run --no-sync`.
"""

import argparse
import time

import numpy as np

from rscm.component import Component, Input, State
from rscm.core import InterpolationStrategy, ModelBuilder, TimeAxis, Timeseries


class Accumulator(Component):
    """Adds its emissions to a stock each step."""

    emissions = Input("Emissions|CO2", unit="GtC/yr")
    stock = State("Carbon Stock", unit="GtC")

    def solve(self, t_current, t_next, inputs):
        """Add this step's emissions to the stock."""
        return self.Outputs(stock=inputs.stock.get() + inputs.emissions.get())


def per_step(steps: int, repeats: int) -> float:
    """Return the best time per step, in seconds, of a run with ``steps`` steps."""
    axis = TimeAxis.from_values(np.arange(1750.0, 1750.0 + steps + 1))
    emissions = Timeseries(
        np.ones(steps + 1), axis, "GtC/yr", InterpolationStrategy.Previous
    )
    best = float("inf")
    for _ in range(repeats):
        model = (
            ModelBuilder()
            .with_time_axis(axis)
            .with_component(Accumulator())
            .with_prescribed_variable("Emissions|CO2", emissions)
            .with_initial_values({"Carbon Stock": 0.0})
            .build()
        )
        start = time.perf_counter()
        model.run()
        best = min(best, time.perf_counter() - start)
    return best / steps


def main() -> None:
    """Print the time per step for each run length."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps", type=int, action="append", help="steps per run, repeatable"
    )
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    for steps in args.steps or [100, 1000, 5000]:
        print(
            f"{steps:>6} steps: {per_step(steps, args.repeats) * 1e6:7.1f} µs per step"
        )


if __name__ == "__main__":
    main()
