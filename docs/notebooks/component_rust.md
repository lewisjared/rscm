# Components in Rust

This guide shows how to implement climate model components in Rust
with the `ComponentIO` derive macro.

## Overview

Components are the building blocks of RSCM models.
Each component:

- Declares its inputs, outputs and state variables with the `ComponentIO` derive macro.
- Implements the `Component` trait with `definitions()` and `solve()` methods.
- Couples with other components in a model.

## Related Resources

- [Components in Python](component_python.py): Creating components in Python
- [Coupled Models](coupled_model.py): Combining multiple components
- [Key Concepts](../key_concepts.md): Core RSCM architecture
- [Documenting Components](../developers/documenting_components.md): How component pages are generated
- [Python API](../api/rscm/index.md): Complete API documentation

## Creating a Component

This section walks through `CO2ERF`, which computes CO2 forcing from concentration.
The full source is `crates/rscm-components/src/components/co2_erf.rs`.

A component module starts with these imports:

```rust
use rscm_core::component::{
    Component, GridType, InputState, OutputState, ScalarWindow, VariableDefinition, VariableRole,
};
use rscm_core::errors::RSCMResult;
use rscm_core::state::StateValue;
use rscm_core::timeseries::{FloatValue, Time};
use rscm_core::ComponentIO;
use serde::{Deserialize, Serialize};
```

The code `ComponentIO` generates refers to `GridType`, `VariableRole`, `ScalarWindow`, `StateValue`
and the other types above by their short names.
Import them in the module that derives `ComponentIO`, even where your own code does not use them.

The parameters are a plain serialisable struct.
`#[rscm_core::params]`, placed above the serde derive, lets its float fields hold NaN and infinities,
which a record writes as `"NaN"`, `"inf"` and `"-inf"`.
Put it on every parameter and state struct with a float field.
The component struct derives `ComponentIO` and declares its inputs and outputs with struct-level attributes:

```rust
#[rscm_core::params]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CO2ERFParameters {
    /// 2xCO2 effective radiative forcing, from doubling the pre-industrial CO2 concentration
    /// unit: W/m^2
    pub erf_2xco2: FloatValue,
    /// Pre-industrial atmospheric CO2 concentration
    /// unit: ppm
    pub co2_pi: FloatValue,
}

/// CO2 effective radiative forcing component
///
/// The forcing is
///
/// $$ ERF = \frac{ERF_{2xCO2}}{\log(2)} \cdot \log\left(1 + \frac{C - C_0}{C_0}\right) $$
#[derive(Debug, Clone, Serialize, Deserialize, ComponentIO)]
#[component(tags = ["forcing", "co2", "simple", "stable"], category = "Radiative Forcing")]
#[inputs(
    concentration { name = "Atmospheric Concentrations|CO2", unit = "ppm", description = "Atmospheric CO2 concentration" },
)]
#[outputs(
    erf { name = "Effective Radiative Forcing|CO2", unit = "W/m^2", description = "Effective radiative forcing of CO2" },
)]
pub struct CO2ERF {
    parameters: CO2ERFParameters,
}

impl CO2ERF {
    pub fn from_parameters(parameters: CO2ERFParameters) -> Self {
        Self { parameters }
    }

    /// Core physics calculation, extracted for testability
    pub fn calculate_erf(&self, concentration: FloatValue) -> FloatValue {
        self.parameters.erf_2xco2 / 2.0_f64.ln()
            * (1.0 + (concentration - self.parameters.co2_pi) / self.parameters.co2_pi).ln()
    }
}
```

The `Component` impl returns the generated definitions and implements `solve`,
which reads the typed inputs and returns the typed outputs:

```rust
#[typetag::serde]
impl Component for CO2ERF {
    fn definitions(&self) -> Vec<VariableDefinition> {
        Self::generated_definitions()
    }

    fn solve(
        &self,
        _t_current: Time,
        _t_next: Time,
        input_state: &InputState,
    ) -> RSCMResult<OutputState> {
        let inputs = CO2ERFInputs::from_input_state(input_state);

        let concentration = inputs.concentration.get();
        let erf = self.calculate_erf(concentration);

        Ok(CO2ERFOutputs { erf }.into())
    }
}
```

Every component needs these imports and the same `definitions()` body.
The later listings on this page leave them out.

### Attributes

| Attribute                                      | Purpose                                                 |
| ---------------------------------------------- | ------------------------------------------------------- |
| `#[inputs(field { name, unit, grid }, ...)]`   | Variables read from other components or prescribed data |
| `#[outputs(field { name, unit, grid }, ...)]`  | Variables written each step                             |
| `#[states(field { name, unit, grid }, ...)]`   | Variables read at the start and written at the end      |
| `#[component(tags = [...], category = "...")]` | Optional metadata for the generated component docs      |

Each variable also takes these optional keys:

- `grid`: `"scalar"` (the default), `"four_box"` or `"hemispheric"`.
- `timeseries_type`: `"point"` or `"average"`, overriding the type inferred from the unit.
- `description`: documents the variable on the generated component page.

## What the Macro Generates

For a struct `CO2ERF`, the `ComponentIO` macro generates the following.

### Input Struct

```rust
pub struct CO2ERFInputs<'a> {
    pub concentration: ScalarWindow<'a>,
}

impl<'a> CO2ERFInputs<'a> {
    pub fn from_input_state(input_state: &'a InputState<'_>) -> Self { ... }
}
```

`from_input_state` panics if a declared variable is missing from the input state.
Inside a model every declared variable is present.
An input with no producer, prescribed data or initial value fails `build()`,
unless `with_missing_prescribed_allowed` fills it with NaN.

### Output Struct

```rust
pub struct CO2ERFOutputs {
    pub erf: FloatValue,
}

impl CO2ERFOutputs {
    pub fn write_to(self, out: &mut OutputWriter) { ... }
}

impl From<CO2ERFOutputs> for OutputState { ... }
```

### Associated Functions

```rust
impl CO2ERF {
    pub fn generated_definitions() -> Vec<VariableDefinition> { ... }
    pub fn component_metadata() -> ComponentMetadata { ... }
}
```

## Input Access Patterns

A scalar input is a `ScalarWindow`.
It reads scalar data directly and aggregates four-box or hemispheric data to a global value.

| Method           | Description                                                           |
| ---------------- | --------------------------------------------------------------------- |
| `get()`          | The value this component should use for the step                      |
| `interval()`     | A point's values at the start and end of the step, as an `RSCMResult` |
| `history(n)`     | The value `n` steps before `get()`, or `None`                         |
| `history_len()`  | Number of values `history` can read                                   |
| `get_time()`     | Time of the value `get()` returns                                     |
| `interpolate(t)` | Value at time `t`, such as a fixed reference year, as an `RSCMResult` |

For a point, `get()` reads index N+1, the step's end, whether the input is prescribed or upstream,
and index N for lagged inputs and own state.
Prefer `get()` unless the physics needs both ends of the step.
See [Step Semantics](../key_concepts.md#step-semantics) for the details.

## State Variables

For variables that are both read and written each step, use `#[states(...)]`.
`CarbonCycle` reads emissions and temperature and carries three states:

```rust
#[derive(Debug, Clone, Serialize, Deserialize, ComponentIO)]
#[inputs(
    emissions { name = "Emissions|CO2", unit = "GtC/yr" },
    temperature { name = "Surface Air Temperature Change", unit = "K" },
)]
#[states(
    concentration { name = "Atmospheric Concentrations|CO2", unit = "ppm" },
    cumulative_emissions { name = "Cumulative Emissions|CO2", unit = "GtC" },
    cumulative_uptake { name = "Cumulative Carbon Uptake|Land", unit = "GtC" },
)]
pub struct CarbonCycle {
    parameters: CarbonCycleParameters,
    solver_options: SolverOptions,
}
```

State variables appear in both the `Inputs` and `Outputs` structs.
This lets `solve` read the value at the start of the step and write the new value.
State variables need an initial value, set with `ModelBuilder::with_initial_values`.

### Internal State

Some components carry history that is not a model variable, such as ocean layer temperatures.
Define a state type that implements `ComponentState`:

```rust
use rscm_core::component::ComponentState;
use std::any::Any;

#[rscm_core::params]
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct LaggedState {
    pub history: Vec<FloatValue>,
}

#[typetag::serde]
impl ComponentState for LaggedState {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
```

Then override `create_initial_state` and `solve_with_state` on the `Component` trait.
`solve_with_state` downcasts the state to the concrete type:

```rust
#[derive(Debug, Serialize, Deserialize, ComponentIO)]
#[inputs(
    forcing { name = "Effective Radiative Forcing", unit = "W/m^2" },
)]
#[outputs(
    lagged { name = "Lagged Forcing", unit = "W/m^2" },
)]
pub struct Lagged {
    pub window: usize,
}

impl Lagged {
    fn solve_impl(
        &self,
        input_state: &InputState,
        state: &mut LaggedState,
    ) -> RSCMResult<OutputState> {
        let inputs = LaggedInputs::from_input_state(input_state);
        state.history.push(inputs.forcing.get());
        let start = state.history.len().saturating_sub(self.window);
        let recent = &state.history[start..];
        let lagged = recent.iter().sum::<FloatValue>() / recent.len() as FloatValue;
        Ok(LaggedOutputs { lagged }.into())
    }
}

#[typetag::serde]
impl Component for Lagged {
    // definitions() as in CO2ERF

    fn solve(
        &self,
        _t_current: Time,
        _t_next: Time,
        input_state: &InputState,
    ) -> RSCMResult<OutputState> {
        self.solve_impl(input_state, &mut LaggedState::default())
    }

    fn create_initial_state(&self) -> Box<dyn ComponentState> {
        Box::new(LaggedState::default())
    }

    fn solve_with_state(
        &self,
        _t_current: Time,
        _t_next: Time,
        input_state: &InputState,
        internal_state: &mut dyn ComponentState,
    ) -> RSCMResult<OutputState> {
        let state = internal_state
            .as_any_mut()
            .downcast_mut::<LaggedState>()
            .expect("Lagged: expected LaggedState");
        self.solve_impl(input_state, state)
    }
}
```

The model keeps one state per component and passes it to `solve_with_state`.
The state is saved in the model's record, so a model restored from `Model::checkpoint` resumes from it.
`solve` is only used when the component is solved on its own, so it starts from a fresh state.
See `OceanCarbon` in `crates/rscm-magicc/src/carbon/ocean.rs` for a full example.

## Setting Initial Values

A component whose initial values follow from its parameters can set them itself.
List the variables in `initialised_variables` and set them in `initialise`,
which runs whenever a model is built or a template member is instantiated:

```rust
fn initialised_variables(&self) -> Vec<String> {
    vec!["Atmospheric Burden|CH4|Natural".into()]
}

fn initialise(&self, values: &mut InitialValues) -> RSCMResult<()> {
    if let Some(concentration) = values.get("Atmospheric Concentrations|CH4")? {
        values.set("Atmospheric Burden|CH4|Natural", self.burden(concentration))?;
    }
    Ok(())
}
```

- A listed state needs no configured initial value.
- A configured or prescribed value wins over the hook, which then reads the configured value back.
- Hooks run in step plan order, and reading a value a later hook sets is an error.

See `CH4Oxidation` in `crates/rscm-magicc/src/chemistry/ch4_oxidation.rs`
and [ADR 0003](../adr/0003-initialise-hooks.md) for the rules.

## Writing Outputs Directly

`solve` returns an `OutputState`, a map keyed by `String` that is built every step.
A component in a hot path can override `solve_into` instead,
which writes each output into a buffer the model reuses.
`OutputWriter` and `ComponentState` are in `rscm_core::component`:

```rust
#[typetag::serde]
impl Component for CO2ERF {
    // definitions() as before

    fn solve_into(
        &self,
        _t_current: Time,
        _t_next: Time,
        input_state: &InputState,
        _internal_state: &mut dyn ComponentState,
        out: &mut OutputWriter,
    ) -> RSCMResult<()> {
        let inputs = CO2ERFInputs::from_input_state(input_state);
        let erf = self.calculate_erf(inputs.concentration.get());
        CO2ERFOutputs { erf }.write_to(out);
        Ok(())
    }
}
```

- `solve` defaults to solving into a fresh initial state,
  so a component that overrides `solve_into` can leave it out.
- A stateful component that overrides `solve_into` also overrides `solve_with_state`:

  ```rust
  OutputBuffer::collect(&self.definitions(), |out| {
      self.solve_into(t_current, t_next, input_state, internal_state, out)
  })
  ```
- `out.set(name, value)` writes an output by name.
  Writing outputs in declaration order skips the search for each name.
- Reading inputs in declaration order also skips the search, as `from_input_state` does.

See `HalocarbonChemistry` in `crates/rscm-magicc/src/chemistry/halocarbon.rs` for a component that writes by name.

## ODE-Based Components

Components defined by differential equations implement the `IVP` (initial value problem) trait
and solve with `IVPBuilder`.
`calculate_dy_dt` reads inputs from the input state and the current solution from `y`:

```rust
use ode_solvers::Vector1;
use rscm_core::errors::RSCMError;
use rscm_core::ivp::{get_last_step, IVPBuilder, IVP};
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize, ComponentIO)]
#[inputs(
    forcing { name = "Effective Radiative Forcing", unit = "W/m^2" },
)]
#[states(
    temperature { name = "Surface Air Temperature Change", unit = "K" },
)]
pub struct OneBox {
    pub heat_capacity: FloatValue,
    pub feedback: FloatValue,
}

impl IVP<Time, Vector1<FloatValue>> for OneBox {
    fn calculate_dy_dt(
        &self,
        _t: Time,
        input_state: &InputState,
        y: &Vector1<FloatValue>,
        dy_dt: &mut Vector1<FloatValue>,
    ) {
        let forcing = OneBoxInputs::from_input_state(input_state).forcing.get();
        dy_dt[0] = (forcing - self.feedback * y[0]) / self.heat_capacity;
    }
}

#[typetag::serde]
impl Component for OneBox {
    // definitions() as in CO2ERF

    fn solve(
        &self,
        t_current: Time,
        t_next: Time,
        input_state: &InputState,
    ) -> RSCMResult<OutputState> {
        let inputs = OneBoxInputs::from_input_state(input_state);
        let y0 = Vector1::new(inputs.temperature.get());

        let mut solver = IVPBuilder::new(Arc::new(self.clone()), input_state, y0)
            .to_rk4(t_current, t_next, 0.1);
        solver
            .integrate()
            .map_err(|e| RSCMError::Error(format!("OneBox integration failed: {e}")))?;
        let y = get_last_step(solver.results(), t_next);

        Ok(OneBoxOutputs { temperature: y[0] }.into())
    }
}
```

The component must be `Clone`, because `IVPBuilder` takes it in an `Arc`.
Add `ode_solvers` to the crate's dependencies for the vector types.
`CarbonCycle` in `crates/rscm-components/src/components/carbon_cycle.rs` is a three-variable example.

## Grid-Based Variables

RSCM supports spatially-resolved variables:

- **Four-box**: Northern Ocean, Northern Land, Southern Ocean, Southern Land
- **Hemispheric**: Northern, Southern

Set `grid` in the declaration, and return the matching slice type from `solve`.
`FourBoxSlice::from_array` takes the regions in the order
Northern Ocean, Northern Land, Southern Ocean, Southern Land:

```rust
use rscm_core::state::FourBoxSlice;

#[derive(Debug, Clone, Serialize, Deserialize, ComponentIO)]
#[inputs(
    erf { name = "Effective Radiative Forcing", unit = "W/m^2" },
)]
#[outputs(
    heat_uptake { name = "Heat Uptake", unit = "W/m^2", grid = "four_box" },
)]
pub struct FourBoxOceanHeatUptake {
    pub parameters: FourBoxOceanHeatUptakeParameters,
}

// In solve():
let outputs = FourBoxOceanHeatUptakeOutputs {
    heat_uptake: FourBoxSlice::from_array([
        erf * self.parameters.northern_ocean_ratio,
        erf * self.parameters.northern_land_ratio,
        erf * self.parameters.southern_ocean_ratio,
        erf * self.parameters.southern_land_ratio,
    ]),
};
```

The full component is `crates/rscm-components/src/components/four_box_ocean_heat_uptake.rs`.

### Grid Mapping

| Grid                 | Input Type                              | Output Type        |
| -------------------- | --------------------------------------- | ------------------ |
| `"scalar"` (default) | `ScalarWindow<'a>`                      | `FloatValue`       |
| `"four_box"`         | `GridTimeseriesWindow<'a, FourBoxGrid>` | `FourBoxSlice`     |
| `"hemispheric"`      | `HemisphericWindow<'a>`                 | `HemisphericSlice` |

A four-box input also needs `FourBoxGrid` (from `rscm_core::spatial`) and `GridTimeseriesWindow` in scope.
A hemispheric input needs `HemisphericWindow`.
Grid windows take a region, for example `get(FourBoxRegion::NorthernOcean)`.
They also provide `get_all()`, and `history(n)` and `interval()` return every region.

## Error Handling

`solve` returns `RSCMResult<OutputState>`.
Return an `RSCMError` rather than panicking when inputs or configuration are invalid:

```rust
use rscm_core::errors::RSCMError;

if t_next - t_current != 1.0 {
    return Err(RSCMError::Error(format!(
        "CO2ERF requires annual steps, got {}",
        t_next - t_current
    )));
}
```

The model stops and adds the component name and step to the error.
From Python it is raised as a `RuntimeError`.

From Rust, `Model::run` and `Model::step` panic on a component error.
Use `try_run` or `try_step` to get the `RSCMResult` instead:

```rust
let mut model = ModelBuilder::new()
    .with_component(Arc::new(component))
    .with_time_axis(time_axis)
    .build()?;
model.try_run()?;
```

The time index does not advance past a failed step,
but components that already ran may have updated their state.
Rebuild the model before retrying.

## Exposing to Python

Python builders call `from_parameters(parameters)` on the component,
which deserialises the parameters from a dict.
Generate a builder with the `create_component_builder!` macro:

```rust
use rscm_core::create_component_builder;

create_component_builder!(CO2ERFBuilder, CO2ERF, CO2ERFParameters);
```

This generates a Python-callable `CO2ERFBuilder` class with `from_parameters()` and `build()` methods.

Register the builder in the crate's Python module, for example `crates/rscm-components/src/python/mod.rs`:

```rust
m.add_class::<CO2ERFBuilder>()?;
```

Add the class to the matching stub file, for example `python/rscm/_lib/components.pyi`:

```python
class CO2ERFBuilder(ComponentBuilder): ...
```

Run `make validate-pyi` to check the stubs match the compiled module.

## Example Usage

See these files for complete component implementations:

- `crates/rscm-components/src/components/co2_erf.rs`: Simple scalar component
- `crates/rscm-components/src/components/carbon_cycle.rs`: IVP-based component with state variables
- `crates/rscm-components/src/components/four_box_ocean_heat_uptake.rs`: Grid-based outputs
- `crates/rscm-magicc/src/`: MAGICC components, including internal state and fallible construction

## Testing Components

Extract core physics into separate methods for unit testing:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calculate_erf_at_2x_co2() {
        let params = CO2ERFParameters {
            erf_2xco2: 3.7,
            co2_pi: 278.0,
        };
        let component = CO2ERF::from_parameters(params.clone());
        let erf = component.calculate_erf(params.co2_pi * 2.0);
        assert!((erf - params.erf_2xco2).abs() < 1e-10);
    }
}
```

`co2_erf.rs` has more tests, including one for the generated definitions.
Integration tests can use `ModelBuilder` to check component behaviour in context.
See `crates/rscm-core/src/example_components.rs` for patterns.
