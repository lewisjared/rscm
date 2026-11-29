---
status: accepted
---

# Components set their own initial values

A component can set the initial values of its own variables in an initialise hook,
which `Template::instantiate` and `Model::reset` run for every member once the patch and the scenario are in place.
Several initial values depend on a component's parameters,
such as CH4Oxidation's natural burden or ClimateUDEB's state from the initial forcing.
Computing them in Python while setting up each member tied the spec to the scenario
and missed a patched parameter.
The hook keeps them in step with the member's components and needs no Python.

```rust
fn initialised_variables(&self) -> Vec<String>; // default: none
fn initialise(&self, values: &mut InitialValues) -> RSCMResult<()>; // default: does nothing
```

## What a hook reads

`values.get(name)` and `values.get_grid(name)` return a variable's value at the first time bound,
or `None` when it has none.
A hook reads only variables its component declares, in the declared unit, as `solve` does.
The value is the first that applies of:

1. a configured initial value, from the builder or the patch,
2. the first step of prescribed data,
3. the value an earlier hook wrote.

A hook reads the first time bound whether or not the edge lags.

`values.solve_first_step()` solves the component's first step as the model would and returns its outputs.
It solves every component before this one in the step plan, whose hooks have all run,
then this one, on a copy of storage.
Lagged inputs read their initial values, as in the model's first step.

## What a hook writes

`values.set(name, value)` and `values.set_grid(name, values)` write the value at the first time bound,
in the declared unit and grid.
A hook writes only the states and outputs its component lists in `initialised_variables`.
A configured or prescribed value wins over the hook, so the write is skipped and the hook reads the configured value.
This lets a user pin any value the hook would set.

A listed state needs no configured initial value.
Instantiating fails if it has none after every hook has run.

## Ordering

Hooks run once each, in step plan order.
Every producer comes before the consumers it does not lag,
so a hook that reads a same-step input sees what the producer's hook wrote.

A lagged edge orders nothing ([ADR 0001](0001-builder-owns-step-coupling.md)),
so a hook may run before the hook of a producer it reads with a lag.
Instantiating fails when a hook reads a variable that a later hook lists and nothing configures,
naming both components.
A read therefore never sees a value that a later hook would change.
Reads made inside `solve_first_step` count as the hook's reads.

## The cases this covers

| Case | Hook | How |
| --- | --- | --- |
| Reading other initial values | CH4Oxidation | Reads the CH4 concentration and its configured burdens, then sets the natural burden to the CH4 the others leave. |
| Reading an earlier hook's result | ClimateUDEB | Reads ForcingAggregation's total, which it reads in the same step, so ForcingAggregation runs first. |
| Reading prescribed data | Any | `get` on a prescribed input returns its first step. |
| Solving the first step | HalocarbonChemistry | Calls `solve_first_step`, after Permafrost and CH4Chemistry, and writes the F-gas forcing as its initial value, as MAGICC7 starts that agent from it. |
| Scalar and grid values | ForcingAggregation | `set` for the total, `set_grid` for the four-box efficacy-adjusted forcing. |

## Considered Options

- **Order hooks by every edge, lagged ones included.**
  Rejected because MAGICC's feedbacks make that graph cyclic.
  Temperature feeds chemistry with a lag, and chemistry feeds forcing and temperature within the step.
- **Iterate hooks until the values stop changing.**
  Rejected because it hides a read of an unset value instead of reporting it, and it costs every member.
- **Let a hook overwrite configured values.**
  Rejected because pinning a value, as tests and MAGICC configurations do with CH4 burdens, would stop working.
- **Hooks declare what they read.**
  Rejected because the reads are checked as they happen, and a declaration could drift from the code.
- **Keep computing initial values in the runner.**
  Rejected for the reasons above, and because every runner would repeat it.

## Consequences

- `ModelBuilder::build` goes through `Template::instantiate`, so a built model runs hooks too.
- A member's builder does not record hook writes.
  Restoring a record skips the hooks, because the record holds every value they would set.
  Branching runs them before loading the record, so the record's values up to the branch point win.
- Hooks run per member, so they must be cheap.
  `solve_first_step` costs part of one step.
- A hook reads and writes only on the declared grid of a variable stored on that grid,
  and fails with a message otherwise.
- `solve_first_step` is added with the F-gas case. CH4Oxidation needs only reads and writes.

## Amendment 2026-11-29: prescribed series

A hook may read the full prescribed series of an input its component declares.
`values.prescribed(name)` and `values.prescribed_four_box(name)` return a window over the series,
in the declared unit, which reads any time as `solve` does.
They fail for an input that a component produces, because its later values are not yet written.
Prescribed data is in place before any hook runs, so these reads order nothing.

MAGICC's nitrate pattern needs this.
`NitrateCloudForcing` sets it from its parameters and its prescribed emissions and optical thicknesses
up to `nitrate.efficacy_pattern_year`.
It writes the pattern to `Normalised Effective Radiative Forcing|Aerosols|Direct Effect|NO3`,
a four-box output held for the run,
and `ForcingAggregation`'s nitrate agent reads that as its `pattern_variable`.
So a hook still writes only its own component's variables, and no hook writes another's parameters.
