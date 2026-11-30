"""
Time an emissions-driven MAGICC7 ensemble through `rscm.run_ensemble`.

Each member draws its climate sensitivity uniformly from 2 K to 5 K,
or with ``--ar6`` is a member of the AR6 drawnset on ssp245.
A `run_ensemble` time covers the whole call: spec, compile, patches and runs.
``--process-pool`` times the baseline of one `setup_model` per member on a process pool,
where pool start-up, input loading and a warm-up run per worker are reported as setup.
Build the extension with `uv run maturin develop --release` first,
then run with `uv run --no-sync`.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

# This is repository tooling, not an installed public API.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from regression import full_run

import rscm
from rscm.magicc import emissions_driven, full, magicc7
from rscm.names import Convention

DRAWNSET = Path(
    os.environ.get(
        "MAGICC_AR6_CONFIG",
        Path.home()
        / ".local/share/magicc/magicc-ar6-0fd0f62-f023edb-drawnset"
        / "0fd0f62-derived-metrics-id-f023edb-drawnset.json",
    )
)
OUTPUTS = ["Surface Air Temperature Change", "Effective Radiative Forcing"]

_time_axis: Any = None
_emissions: Any = None
_inputs: Any = None
_parameters: Any = None


def ar6_members() -> list[dict[str, Any]]:
    """Return each drawnset member's MAGICC7 parameters, on the default run's years."""
    with DRAWNSET.open() as f:
        raw = sorted(json.load(f)["configurations"], key=lambda c: c["paraset_id"])
    return [
        {
            k.lower(): v
            for k, v in c["nml_allcfgs"].items()
            if k.lower() not in ("startyear", "endyear")
        }
        for c in raw
    ]


def members(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Return each member's MAGICC7 parameters."""
    if args.ar6:
        return ar6_members()[: args.runs]
    ecs = np.random.default_rng(args.seed).uniform(2, 5, args.runs)
    return [{"core_climatesensitivity": float(v)} for v in ecs]


def _init() -> None:
    global _time_axis, _emissions, _inputs, _parameters
    run = full_run.load_default()
    _time_axis, _emissions, _inputs, _parameters = (
        run.time_axis,
        full_run.magicc7_emissions(run),
        full.load_inputs(),
        run.parameters,
    )


def _run(member: dict[str, Any]) -> None:
    config, inputs = full.from_magicc7(
        _time_axis,
        _emissions,
        parameters={**_parameters, **member},
        input_files=_inputs,
        convention=Convention.MAGICC7,
    )
    emissions_driven.setup_model(config, inputs, _time_axis).run()


def process_pool(table: list[dict[str, Any]], workers: int) -> None:
    """Time one `setup_model` per member on a pool of ``workers`` processes."""
    start = time.perf_counter()
    with ProcessPoolExecutor(workers, initializer=_init) as pool:
        list(pool.map(_run, table[:workers]))
        ready = time.perf_counter()
        list(pool.map(_run, table, chunksize=4))
        elapsed = time.perf_counter() - ready
    print(
        f"process pool, {workers} workers: {len(table)} members in {elapsed:.2f} s "
        f"({len(table) / elapsed:.0f} members/s), setup {ready - start:.2f} s"
    )


def ensemble(table: list[dict[str, Any]], threads: int) -> None:
    """Time one `rscm.run_ensemble` call on ``threads`` threads."""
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
    columns = {key: [m[key] for m in table] for key in table[0]}
    start = time.perf_counter()
    result = rscm.run_ensemble(
        magicc7,
        structure,
        {"ssp245": emissions},
        columns,
        OUTPUTS,
        run.time_axis,
        n_threads=threads,
    )
    elapsed = time.perf_counter() - start
    print(
        f"run_ensemble, {threads} threads: {len(table)} members in {elapsed:.2f} s "
        f"({len(table) / elapsed:.0f} members/s), {result.groups} group(s), "
        f"{len(result.errors)} errors"
    )


def main() -> None:
    """Run the ensemble once for each thread or worker count."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--threads", type=int, action="append", help="threads, repeatable"
    )
    parser.add_argument(
        "--process-pool",
        type=int,
        action="append",
        metavar="WORKERS",
        help="time the process-pool baseline with this many workers, repeatable",
    )
    parser.add_argument("--ar6", action="store_true", help="run the AR6 drawnset")
    parser.add_argument("--runs", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.ar6 and not DRAWNSET.exists():
        parser.error(f"the AR6 drawnset is not at {DRAWNSET}")

    table = members(args)
    for threads in args.threads or ([] if args.process_pool else [os.cpu_count() or 1]):
        ensemble(table, threads)
    for workers in args.process_pool or []:
        process_pool(table, workers)


if __name__ == "__main__":
    main()
