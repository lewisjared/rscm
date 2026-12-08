<!--- --8<-- [start:description] -->
# Rust Simple Climate Model (RSCM)

RSCM is a framework for building reduced-complexity climate models in Rust and Python.
Models are assembled from components that are coupled through named variables,
and solved on a common time axis.
It is also a testbed for modularising MAGICC and reimplementing it in Rust.

## Design goals

* Fast
* Easy to extend
* Understandable by non-Rust developers
* Can be driven from Python

## What ships

* A two-layer energy balance model (`rscm.two_layer`).
* Example components for a one-box carbon cycle, CO2 forcing and four-box ocean heat uptake
  (`rscm.components`).
* MAGICC7 components (`rscm.magicc`) for:
  * CH4, N2O and halocarbon chemistry.
  * The terrestrial carbon cycle with nitrogen limitation, ocean carbon, CO2 budget and permafrost.
  * GHG, ozone and aerosol forcing, and forcing aggregation with efficacies.
  * The upwelling-diffusion climate and sea level rise.
* Emissions-driven and concentration-driven MAGICC models (`rscm.magicc.emissions_driven`,
  `rscm.magicc.concentration_driven`),
  with the `rscm.magicc.magicc7` adapter to translate MAGICC7's configuration.
  They match MAGICC7 v7.5.3 on its SSP245 runs and on its AR6 probabilistic ensemble.
  The test suite checks 28 of the 600 members, and checking the rest needs the MAGICC7 binary.
* A port of FaIR v2.2.5 (`rscm.fair`), with ensemble runs and conversion from a configured `fair.FAIR`.
* Model specs (`rscm.spec`) to inspect and compare models, and runners that compile a model once
  and run many members in parallel (`rscm.run_one`, `rscm.run_ensemble`, `rscm.calibrate.Runner`).
* Run records (`Model.checkpoint`, `Model.restore`, `Model.branch`) to resume a run or branch from it.
* Input validation (`rscm.validation`) that reports every problem in a run's inputs before it starts.
* TOML model configuration (`rscm.config`) and shared variable names (`rscm.names`).
* MCMC calibration and point estimation (`rscm.calibrate`).

<!--- --8<-- [end:description] -->
## Quickstart

```bash
pip install rscm
```

The [quickstart](https://rscm.readthedocs.io/en/latest/getting_started/#quickstart-a-temperature-projection)
runs the two-layer model under a forcing ramp and plots its warming in about 20 lines.
The [documentation](https://rscm.readthedocs.io/en/latest/) covers the MAGICC and FaIR models,
coupling components and writing your own.

## Development

<!--- --8<-- [start:getting-started-dev] -->

This project comprises a Rust workspace in `crates/` and a Python package (`rscm`)
which includes a Python extension module to provide access to the Rust library.

### Dependencies

The following dependencies are required to build the project:

* Rust
* [uv](https://github.com/astral-sh/uv) (Python package management)

After these dependencies have been installed the local Python environment can be initialised using:

```bash
make virtual-environment
```

Rust is a compiled language,
so the Python extension module must be recompiled after any changes to the Rust code.
This can be done using:

```bash
make build-dev
```

### Tests

Rust unit tests are embedded alongside the implementation files.
The `rscm` crate holds the Python bindings, so it is excluded when running the Rust tests directly:

```bash
cargo test --workspace --exclude rscm
```

`make test` rebuilds the extension and runs both the Python and Rust test suites.

### Documentation

A mkdocs-based documentation site is in the `docs/` directory.
These docs provide an overview of the whole project
and provide reference documentation for the Python interface with some example notebooks.

These docs can be built using:

```bash
make docs
```

The documentation for the Rust codebase can be built using:

```bash
make docs-rust
```
<!--- --8<-- [end:getting-started-dev] -->
