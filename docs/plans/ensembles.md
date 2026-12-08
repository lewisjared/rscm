# Run every ensemble through one staged interface

> **Status**: delivered. This is the design as it was proposed, kept as history.
> The [documentation](https://rscm.readthedocs.io/en/latest/) describes the API as built.

## Outcome

Every model runs through the same four stages, split by what invalidates their work:
the model's structure, a scenario, a member's parameter values, and the run.
MAGICC, FaIR and any mixed Python and Rust model implement only the low-level stages.
Three runners sit on top and call those stages in the same way for every model:

- A single run, for inspecting one model.
- A fixed ensemble, such as AR6, with every member known up front.
- Calibration, where an MCMC sampler proposes new parameter values between batches.

Work that holds across a run happens once, and may be slow and in Python.
Work that changes per member is a parameter patch applied in Rust, with no Python and no rebuild.
A member that breaks an invariant takes an explicit slower path rather than silently paying for it.

This replaces the current entry points, listed under [Removed entry points](#removed-entry-points).
[The modeller's guide](ensembles-guide.md) explains the same design with examples, for model users.

## Why

Today each model's setup runs in Python for every member, and redoes the scenario work each time.

| Entry point | Per member, in Python | Parallel |
| --- | --- | --- |
| `full.from_magicc7`, `emissions_driven.setup_model`, `ModelSetup.run` | everything | no |
| `rscm.spec.run_all` | each setup | build and run only, prep holds the GIL |
| `rscm.fair.run_ensemble` | `_setup_model` per configuration and scenario | as `run_all` |
| `Model.branch` | component replacement, then a full rebuild | no |
| Python `ModelRunner` | the factory call | no, the factory sits behind a mutex |
| `DefaultModelRunner` | none | yes, but only from Rust |

Measured on an AR6 MAGICC member, release build:

- Python setup takes about 8 ms, the Rust build 2.3 ms and the run about 20 ms.
- Python setup caps threads at about 110 members/s, so a 16-process pool (about 400/s) wins.
- All 126 translated inputs are the same for every AR6 member.
  Only 9 component configurations and 3 initial values differ.

So most per-member work is scenario work that does not need repeating,
and the rest is a few parameter values that Rust could apply directly.

## Stages and their invariants

| Stage | Done once per | Produces | Invalidated by | May use Python |
| --- | --- | --- | --- | --- |
| Compile | model structure | template | a structure parameter, the time axis | yes |
| Prepare | template and scenario | scenario | a scenario parameter, new inputs | yes |
| Patch | member | patch | a value parameter | only for Python components |
| Run | member | outputs | | only for Python components |

- **Compile** turns the structural configuration into a template:
  the components, their definitions, the coupling plan, the schema, storage layout, units and lags.
  It is the expensive part of today's Rust build (planning and unit parsing are over half of it).
- **Prepare** validates a scenario once and puts its prescribed data on the time axis,
  with any scenario constants derived from it.
  Every member shares the result read-only.
- **Patch** maps one member's parameter values onto component parameters and initial values.
  Instantiating the template with a scenario and a patch clones the storage, applies the patch,
  runs each component's initialise hook and returns a model ready to run.
- **Run** steps the model and reduces it, on the worker thread, to the outputs the runner asked for.

### Parameter kinds

Each model declares the kind of every parameter it accepts, which fixes the stage it invalidates.

- **Value**: changes a component parameter or initial value only, such as climate sensitivity.
  It is the fast path.
- **Scenario**: changes prepared prescribed data, such as FaIR's `forcing_scale` on prescribed forcing.
- **Structure**: changes the components or their definitions,
  such as MAGICC7 switch years that decide which halocarbons are concentration driven.

Runners hold the invariants their use needs:

- A fixed ensemble groups members by their structure and scenario parameters,
  compiling and preparing once per group, and reports how many groups it made.
- Calibration holds structure and scenario fixed for the whole chain.
  Sampling a scenario or structure parameter is an error unless the caller opts into the slow path,
  which re-prepares or recompiles per member.

Instantiating checks that a patch leaves every component's definitions unchanged,
so a mis-declared parameter fails loudly instead of corrupting storage.

## Low-level interface

Each model provides an adapter.
The core owns everything else: instantiate, initialise, run, reduce and scheduling.

```python
class Adapter(Protocol):
    def spec(self, structure: Mapping[str, Any]) -> ModelSpec: ...
    def inputs(self, spec: ModelSpec, scenario: Any) -> Mapping[str, Prescribed]: ...
    def parameters(self, spec: ModelSpec) -> ParameterSpace: ...
```

The core compiles the spec into a template and prepares the inputs into a scenario,
so an adapter never touches a template, a builder or Rust storage.

- `Template`, `Scenario` and `Patch` are Rust objects.
  Python sees them as opaque handles, so the fast path never converts them back.
- `ParameterSpace` lists each parameter's name, kind, default and mapping.
  A mapping is either a table entry (component label, field, optional scale and offset)
  that Rust applies, or a model-specific Rust translator for parameters that need computing.
  A Python callable is the fallback, for models still prototyping, and costs the GIL per member.
- `ParameterSpace.patches(table)` builds every member's patch from a table of values in one call,
  so a fixed ensemble crosses into Rust once.
- The same `Adapter` works for a model written partly in Python.
  A Python component's patch builds a fresh instance per member, as `rscm.spec` already does,
  so members never share a mutable Python object.
  That part of the run holds the GIL, which free-threaded Python removes.

### Initialise hooks

Initial values that depend on parameters move from Python setup into the components, in Rust.
Today these are:

- ClimateUDEB's initial state, from the first total forcing.
- The first F-gas forcing (`_first_fgas_forcing`), a halocarbon solve at the first time bound.
- The split of the CH4 burden between sources.
- The initial forcing that ForcingAggregation computes.
- FaIR's starting forcing totals and energy balance state.

A hook reads the component's parameters and the prepared scenario at the first time bound,
and writes the initial values it owns.
The hooks run in instantiate, in the order of the coupling plan.

## ModelSpec and ModelSetup

`ModelSpec` stays and becomes the input to compile.
`ModelSetup` goes, because it is the per-member Python build that the stages remove.

| Today | Proposed |
| --- | --- |
| `ModelSpec` components, lags, schema, grid weights | compiled into the template |
| `ModelSpec` component parameters and initial values | the template's defaults, which a patch overrides |
| `ModelSpec.bind(prescribed, time_axis)` | the time axis goes to compile, the prescribed data to prepare |
| `ModelSetup` | a member: template, scenario and patch |
| `ModelSetup.builder()`, `build()`, `run()` | instantiate and run, in Rust |
| `ModelSetup.describe()`, `rscm.spec.diff` | the same on a template or a member |

- A model written straight as a `ModelSpec`, with Python or Rust components, needs no adapter of its own.
  The core compiles it, takes prescribed data as it is, and treats no parameter as variable
  until a `ParameterSpace` says so.
- A spec passed to compile must not depend on a scenario or on derived initial values.
  MAGICC's `setup` breaks this today.
  It builds the nitrate pattern and initial forcing from the prescribed data,
  and ClimateUDEB's initial values from the total forcing.
  Those move to prepare and to the initialise hooks.

## Spec, template and model

A spec declares and a template has resolved.
Neither `ModelSpec` nor the `ModelBuilder` it fills says how components are hooked together.
The builder derives that wiring at build time, under [ADR 0001](../adr/0001-builder-owns-step-coupling.md),
and deriving it is the 2.3 ms build that every member repeats today.

| | `ModelSpec` / `ModelBuilder` | `Template` | `Model` |
| --- | --- | --- | --- |
| Holds | components, parameters, lags, initial values, schema, grid weights | the spec, component graph, step plan, empty storage, default components | the wiring, values, patched components, states, current step |
| Decides coupling | no | yes, once | inherits it |
| Mutable | no | no, shared across threads | yes, one per member |
| Serialised | as a record's builder | never, re-derived from its spec | as a `Record` |

## Types

Each stage is a function that returns an immutable value, written as a method on its input.
Only the `Model` a runner steps is mutable.
There is no stateful ensemble object, because it would hide which invariant holds and could not be shared.

```python
spec: ModelSpec = magicc7.spec(structure)
template: Template = spec.compile(time_axis)
scenario: Scenario = template.prepare(magicc7.inputs(spec, emissions))
patches: PatchSet = magicc7.parameters(spec).patches(ar6_table)
model: Model = template.instantiate(scenario, patches[0])
model.run()
record: Record = model.checkpoint()
```

```rust
impl ModelBuilder { fn compile(&self) -> RSCMResult<Template> }
impl Template {
    fn prepare(&self, prescribed: TimeseriesCollection) -> RSCMResult<Scenario>
    fn instantiate(&self, scenario: &Scenario, patch: &Patch, start: Option<&Record>)
        -> RSCMResult<Model>
}
fn run_ensemble(template: &Template, scenarios: &[Scenario], patches: &[Patch],
                outputs: &Outputs, pool: &Pool) -> RSCMResult<EnsembleOutput>
```

## Cheap members

Instantiating, restoring and cloning must cost far less than a run, so members allocate only what they own:

- The template, scenario and unpatched components are shared by `Arc`, never copied.
  This needs prescribed data held apart from modelled storage, which today share one `TimeseriesCollection`.
- A member allocates storage for modelled variables, component states, and the components its patch changes.
  Modelled storage should be one allocation laid out by the template.
- A runner may reuse one `Model` per worker, resetting it to a new scenario and patch in place,
  so a running ensemble allocates nothing per member.
- Restoring from a record into a matching template copies values into that storage, with no compile.

Slice 1 measures instantiate against the current build, and counts allocations per member.

## Saving and reloading

`Record` keeps its format: the builder, every stored value, each component's state and the next step.
A member's record writes its patched builder, so checkpointing is unchanged and a record stays self-contained.
Templates and scenarios are never serialised as compiled objects, so loading keeps one construction path.

- `Model.restore(record)` compiles the record's builder from scratch, as now.
- `template.instantiate(scenario, patch, start=record)` skips compiling when the record's structure
  matches the template's, and errors naming the difference otherwise.
- `branch` becomes instantiate from a record with a new scenario or patch.

A later option, outside the slices: when every scenario shares its prescribed history,
run the history once per member, checkpoint, and branch into each scenario.
History is about three quarters of a 1750 to 2100 run,
so five scenarios would cost about 2.2 runs instead of 5.
It needs a bitwise parity test of branched against full runs.

## Runners

All three are model-agnostic and live in rscm-core, with Python wrappers.

```python
model = rscm.run_one(adapter, structure, inputs, time_axis, parameters=...)

result = rscm.run_ensemble(
    adapter, structure, {"ssp245": inputs, ...}, time_axis,
    members=parameter_table, outputs=[...], n_threads=32,
)

runner = rscm.calibrate.Runner(
    adapter, structure, inputs, time_axis, parameters=[...], outputs=[...],
)
sampler = EnsembleSampler(runner, ...)
```

- `run_one` goes through the same stages and returns the full model for inspection.
  It replaces `from_magicc7`, `setup_model` and `ModelSetup.run`,
  so single runs exercise the same code as ensembles.
- `run_ensemble` runs every scenario and member on one Rust pool, with the GIL released.
  It writes the requested outputs into a dense array (scenario, member, variable, time)
  and never makes a Python object per member.
  FaIR's xarray layout and a MAGICC-style table are formatters over that array.
  Outputs must be named: 100k AR6 members with every variable would need about 100 GB.
- `calibrate.Runner` implements `ModelRunner` in Rust over a template, a scenario and a parameter space.
  `run_batch` patches and runs in parallel, which the Python factory runner cannot do.

## Removed entry points

This is a breaking release.

- `rscm.magicc.full.from_magicc7`, `emissions_driven.setup_model` and `concentration_driven.setup_model`
  become the MAGICC adapter.
  MAGICC7 parameter translation moves out of `full.py` into `rscm.magicc.magicc7`, in Python,
  which builds every member's patch from a table in one pass.
  Scenario translation stays with the adapter's `inputs`.
- `rscm.fair.setup_model` and `rscm.fair.run_ensemble` become the FaIR adapter and a formatter.
- `rscm.spec.run_all`, `run_builders` and the public `ModelSetup.run` go,
  replaced by `run_ensemble` and `run_one`.
  `ModelSetup` goes, and `ModelSpec` stays as the input to compile.
- The Python `ModelRunner` factory and `DefaultModelRunner` become `calibrate.Runner`.
- `scripts/bench_ensemble.py` runs through `run_ensemble`.

`Model.checkpoint`, `restore` and `branch` stay, because restarting a run is a separate concern.
`branch` can later rebuild from a template instead of the builder snapshot.

## Settled decisions

- **MAGICC7 parameters are translated in Python**, in `rscm.magicc.magicc7` rather than in `full.py`.
  Only translations that profiling shows are slow move to Rust.
- **`ModelSpec` is extended, `ModelSetup` is replaced**, as above.
- **Names.** Adapter, spec, template, scenario, parameter space, patch, member and runner
  are defined in the [glossary](https://github.com/lewisjared/rscm/blob/main/GLOSSARY.md).
  `ParameterSpace` describes the parameters a model accepts, unlike `ParameterSet`, a calibration prior.
  `Scenario` is prescribed data prepared on a template's time axis, not scenario data in general.

## Open decisions

- **Slow path policy.** Error by default with a list of the offending parameters, or group automatically.
  The plan groups automatically for fixed ensembles and errors for calibration.
- **Output format.** A dense array plus formatters, or a record per member for small ensembles.

## Slices

Each slice is a PR with its own parity test, bitwise against today's path.

0. **Modeller's guide.** Agree [the guide](ensembles-guide.md) and add its terms to the glossary.
1. **Template and instantiate.** Compile a `ModelBuilder` once and instantiate it with a patch
   of component parameters, checking that definitions are unchanged.
   Measure the build saving on MAGICC and FaIR.
2. **Initialise hooks.** Move the MAGICC and FaIR parameter-dependent initial values into components.
3. **Adapters.** MAGICC and FaIR adapters with declared parameter kinds,
   splitting `from_magicc7` and FaIR setup into compile, prepare and parameters.
4. **`run_ensemble`.** Pool scheduling over scenarios and members, dense output, formatters,
   and AR6 throughput as the done condition.
5. **`calibrate.Runner`.** Parallel `run_batch` over a template,
   used by `EnsembleSampler` and `PointEstimator`.
6. **`run_one` and removal.** Move docs, notebooks and tests to the runners and delete the old entry points.

## Expected gain

Instantiating a template should take well under a millisecond,
against about 10 ms of Python setup and build today.
That takes CPU per AR6 member from about 30 ms to about 20 ms, all in Rust.
Against a process pool on the same cores that is about 1.5x per core,
with one shared copy of each scenario and no process start-up.
Against threads today, which Python setup caps at about 110 members/s, it removes the cap.
These are estimates, and slice 1 measures the first part of them.
