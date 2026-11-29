<!---
Navigation specification

See https://oprypin.github.io/mkdocs-literate-nav/
-->
* [RSCM](index.md)
* [Getting Started](getting_started.md)
* [Key Concepts](key_concepts.md)
* [Tutorials](tutorials.md)
  * [Coupled Models](notebooks/coupled_model.py)
  * [Grid Variables](notebooks/grid_variables.py)
  * [Variable Schemas](notebooks/variable_schema.py)
  * [State Serialisation](notebooks/state_serialisation.py)
  * [Debugging and Inspection](notebooks/debugging_inspection.py)
  * [Scenario Pipeline](notebooks/scenario_pipeline.py)
  * [Calibration](notebooks/calibration_tutorial.py)
  * [MAGICC Coupled Model](notebooks/magicc_coupled_model.py)
* Reference
  * [MAGICC Runs](magicc_runs.md)
  * [FaIR Runs](fair_runs.md)
  * [MAGICC Modules](modules/README.md)
  * [ClimateUDEB Time Conventions](modules/time_conventions.md)
  * [Configuration Layer](model_configuration.md)
  * [Spatial Grids](grids.md)
  * [Pandas and xarray](interop.md)
  * [Physical Units](notebooks/units_tutorial.py)
  * [Python API](api/rscm/)
* [Components](components/index.md)
  * components/*.md
* Development
  * [Developer Guide](developers/index.md)
  * [Python Components](notebooks/component_python.py)
  * [Rust Components](notebooks/component_rust.md)
  * [External Modules](external_modules.md)
  * [Documenting Components](developers/documenting_components.md)
  * [Naming Conventions](developers/naming_conventions.md)
  * [Troubleshooting](developers/troubleshooting.md)
  * Architecture Decisions
    * [Builder Owns Step Coupling](adr/0001-builder-owns-step-coupling.md)
    * [Point and Average Variables](adr/0002-point-and-average-variables.md)
    * [Initialise Hooks](adr/0003-initialise-hooks.md)
* [Changelog](changelog.md)
