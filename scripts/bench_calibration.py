"""
Time an MCMC calibration of emissions-driven MAGICC7 through `rscm.calibrate`.

The sampler fits a synthetic warming record from a reference member,
varying a handful of climate response parameters.
Build the extension with `uv run maturin develop --release` first,
then run with `uv run --no-sync`.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

# This is repository tooling, not an installed public API.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from regression import full_run

import rscm
from rscm.calibrate import (
    EnsembleSampler,
    GaussianLikelihood,
    ParameterSet,
    Runner,
    Target,
    Uniform,
    WalkerInit,
)
from rscm.magicc import full, magicc7
from rscm.names import Convention

OUTPUT = "Surface Air Temperature Change"
PRIORS = {
    "core_climatesensitivity": (1.5, 6.0),
    "core_feedback_qsensitivity": (-0.2, 0.2),
    "core_heatxchange_landocean": (0.5, 2.0),
    "core_rlo": (0.5, 2.0),
    "core_verticaldiffusivity": (0.8, 3.0),
}
TRUTH = {
    "core_climatesensitivity": 3.0,
    "core_feedback_qsensitivity": 0.0,
    "core_heatxchange_landocean": 1.0,
    "core_rlo": 1.3,
    "core_verticaldiffusivity": 2.0,
}


def staging() -> tuple:
    """Return the structure, inputs and time axis of the default SSP245 run."""
    run = full_run.load_default()
    emissions = full_run.magicc7_emissions(run)
    kwargs = {
        "time_axis": run.time_axis,
        "parameters": run.parameters,
        "input_files": full.load_inputs(),
        "convention": Convention.MAGICC7,
    }
    structure = {
        **kwargs,
        "natural_emissions": magicc7.natural_emissions(kwargs, emissions),
    }
    return structure, emissions, run.time_axis


def make_target() -> Target:
    """Return annual observations of the truth member from 1850 to 2020."""
    structure, emissions, time_axis = staging()
    members = {name: [value] for name, value in TRUTH.items()}
    result = rscm.run_ensemble(
        magicc7, structure, {"ssp245": emissions}, members, [OUTPUT], time_axis
    )
    truth = result.to_xarray().sel(scenario="ssp245", variable=OUTPUT).isel(member=0)
    target = Target()
    for year in range(1850, 2021):
        value = float(truth.sel(time=float(year)))
        target.add_observation(OUTPUT, float(year), value, 0.1)
    return target


def main() -> None:
    """Run the sampler once for each thread count."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--threads", type=int, action="append", help="threads, repeatable"
    )
    parser.add_argument("--walkers", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()

    priors = ParameterSet()
    for name, (low, high) in PRIORS.items():
        priors.add(name, Uniform(low, high))
    target = make_target()
    for threads in args.threads or [os.cpu_count() or 1]:
        start = time.perf_counter()
        runner = Runner(
            magicc7,
            *staging(),
            parameters=list(PRIORS),
            outputs=[OUTPUT],
            n_threads=threads,
        )
        setup = time.perf_counter() - start
        sampler = EnsembleSampler(priors, runner, GaussianLikelihood(), target)
        start = time.perf_counter()
        cpu = time.process_time()
        chain = sampler.run(
            n_iterations=args.iterations,
            init=WalkerInit.from_prior(),
            n_walkers=args.walkers,
            thin=1,
            seed=0,
        )
        elapsed = time.perf_counter() - start
        cpu = time.process_time() - cpu
        evaluations = args.walkers * (args.iterations + 1)
        print(
            f"{threads} threads: setup {setup:.2f} s, "
            f"{evaluations} evaluations in {elapsed:.2f} s "
            f"({evaluations / elapsed:.0f} evaluations/s, "
            f"{cpu / evaluations * 1e3:.1f} CPU ms per evaluation), "
            f"mean log prob {np.mean(chain.flat_log_probs()[-args.walkers :]):.1f}"
        )


if __name__ == "__main__":
    main()
