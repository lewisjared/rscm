# Running models and ensembles: a guide for modellers

> **Status**: delivered. This is the design as it was proposed, kept as history.
> The [documentation](https://rscm.readthedocs.io/en/latest/) describes the API as built.

This guide describes the proposed way to run any RSCM model, from one run to an AR6 ensemble or a calibration.
The design and its slices are in [the ensemble plan](ensembles.md).
The terms are defined in the [glossary](https://github.com/lewisjared/rscm/blob/main/GLOSSARY.md).
The code below shows the intended shape rather than a final API.

## The idea

Running a reduced-complexity model answers four questions,
and each one changes far less often than the one after it:

1. **Which model?** The components, how they are configured and which variables they exchange.
   This is fixed for a whole study.
2. **Which world?** The scenario: emissions, concentrations or forcing prescribed over the run.
   A study has a handful of these.
3. **Which parameter values?** Climate sensitivity, carbon cycle feedbacks, aerosol strengths.
   An ensemble has hundreds or thousands of these, and a calibration proposes new ones every iteration.
4. **What happened?** The run itself, stepping the model through time.

Today RSCM answers all four questions again for every member.
Translating the MAGICC7 configuration, checking and converting the emissions,
and working out how the components connect are repeated even when only climate sensitivity changes.
That repeated work is about a third of each AR6 member's time, and it runs in Python,
so it cannot use more than one core at once.

The new approach answers each question once, at the level where it changes, and keeps the answer:

| Step | Question | You get | Made | Cost |
| --- | --- | --- | --- | --- |
| Describe | which model | `ModelSpec` | once per study | negligible |
| Compile | which model | `Template` | once per spec | a few milliseconds |
| Prepare | which world | `Scenario` | once per scenario | milliseconds, can use Python |
| Patch | which values | `Patch` | once per member | microseconds |
| Instantiate and run | what happened | `Model` | once per member | the run itself |

Everything but the `Model` is immutable.
A template, a scenario or a patch never changes after it is made,
so one copy is shared by every member and every thread without locks or copying.
The `Model` is the only thing that changes, and each member has its own.

## A first run

```python
import numpy as np
from rscm.core import TimeAxis
from rscm.magicc import magicc7

time_axis = TimeAxis.from_values(np.arange(1750.0, 2101.0))

spec = magicc7.spec(config)                      # which model
template = spec.compile(time_axis)               # wire it up, once
scenario = template.prepare(magicc7.inputs(spec, emissions))  # which world
patch = magicc7.parameters(spec).patch({"core_climatesensitivity": 3.0})  # which values

model = template.instantiate(scenario, patch)
model.run()
temperature = model.timeseries()["Surface Air Temperature Change"].global_mean().values()
```

For a single run, `rscm.run_one(magicc7, config, emissions, time_axis)` does all of this in one call.
The steps are still there underneath, and the rest of this guide explains each of them.

## Describe: `ModelSpec`

A spec is a description of a model.
It lists each component with its configuration, the variables that lag a step,
the starting values, and the regional grid weights.
It is plain Python data: you can print it, compare two of them, and save it to a file.

A spec says which components there are, but not how they connect.
Each component declares the variables it reads and writes,
and RSCM works out the connections when it compiles the spec.
That keeps the spec short and stops it disagreeing with the components.

You rarely write a MAGICC or FaIR spec by hand.
Each model has an adapter that builds one from the configuration modellers already use:

```python
spec = magicc7.spec(magicc7_config)     # from MAGICC7 namelist parameters
spec = fair.spec(fair_config)           # from a FaIR configuration
```

A model you assemble yourself, such as a two-layer model with a Python carbon cycle,
is a `ModelSpec` written directly, as in the [coupled model tutorial](../notebooks/coupled_model.py).

A spec depends only on the model, never on a scenario.
This is what lets one compiled template serve every scenario.

## Compile: `Template`

```python
template = spec.compile(time_axis)
```

Compiling turns the description into a model that is wired up but has no data.
It decides which component produces each variable, the order components run in each step,
where every variable is stored, and the unit conversions between components.
It also checks the model as a whole,
so a missing input, a variable written by two components or a unit mismatch fails here,
before any scenario or ensemble member exists.

Compiling takes about 2.3 ms for MAGICC.
That is small for one run, but it is about a tenth of each member's time if every member repeats it.
Compiling once removes it from every member.

A template is tied to its time axis.
A different time axis is a different template.

## Prepare: `Scenario`

```python
inputs = magicc7.inputs(spec, emissions)
scenario = template.prepare(inputs)
```

Preparing a scenario checks the prescribed data once and puts it onto the template's time axis.
The adapter's `inputs` step translates from the modeller's form, such as MAGICC7 units and gas names
or an `ScmRun` of emissions, into RSCM's variable names and units.
`prepare` then checks every prescribed variable the template needs is present, finite and on the right steps.

This step may be slow and may run in Python, because it happens once per scenario.
An AR6 ensemble of 600 members on 8 scenarios prepares 8 times rather than 4800.

A scenario belongs to the template that prepared it.
Using it with another template is an error, because the variables or time axis may differ.

## Patch: parameters and `Patch`

A patch is the set of parameter values that make one member different from another.
The adapter describes which parameters a model accepts as a `ParameterSpace`:

```python
space = magicc7.parameters(spec)
patch = space.patch({"core_climatesensitivity": 3.2, "rf_soxi_dir_wm2": -0.35})
patches = space.patches(ar6_table)   # one patch per row of a table
```

The parameter space knows, for each name, which component field or starting value it sets,
its unit and its default.
Making a patch turns names and values into those fields.
It does no physics and allocates very little, so it is fast enough to do per member, inside Rust.

### Three kinds of parameter

Not every parameter can be patched.
Each parameter has a kind, which says how much of the work it undoes:

- **Value** parameters change a number a component uses while it runs,
  such as climate sensitivity or an aerosol forcing efficiency.
  They are patched, which is the fast path.
  Almost every calibrated parameter is a value parameter.
- **Scenario** parameters change the prescribed data,
  such as FaIR's `forcing_scale` applied to prescribed forcing.
  A new value needs the scenario prepared again.
- **Structure** parameters change the model itself,
  such as a MAGICC7 switch year that decides from when a gas is emissions driven,
  like `fgas_switchfromconc2emis_year`.
  A new value needs a new spec and a new compile.

The kind belongs to the model, so you do not have to remember it.
The runners use it to decide how often to compile and prepare:

- A fixed ensemble whose members differ in a structure parameter is grouped automatically,
  with one compile per group.
  The runner reports how many groups it made, so an accidental slow path is visible.
- A calibration that samples a scenario or structure parameter is an error by default,
  naming the parameter, because it would recompile on every proposal.

## Instantiate and run: `Model`

```python
model = template.instantiate(scenario, patch)
model.run()
```

Instantiating makes a member: it takes the template's wiring,
gives the member its own storage for the variables it computes,
points at the scenario's prescribed data without copying it, applies the patch,
and sets each component's starting state from the patched parameters.

Some starting values depend on parameters,
such as MAGICC's initial ocean temperature profile, which depends on climate sensitivity.
Each component computes these itself as the member is made,
so a patch never has to carry them and they cannot drift out of step with the parameters.

The `Model` is the only mutable object.
`step()` advances it one step, `run()` to the end, and its timeseries hold everything it computed.

### Kept cheap

Making a member should cost far less than running it, which sets some rules for the implementation:

- The template, scenario and unchanged components are shared by reference, never copied.
- A member allocates only what it owns: storage for computed variables, component states,
  and the components its patch changes.
- A runner may reuse one `Model` per thread, resetting it to a new scenario and patch in place,
  so a long ensemble allocates nothing per member once it is running.

## Runners

You do not usually call instantiate yourself.
A runner does it on every core for you and collects only the outputs you ask for.
Every runner takes the same adapter, so MAGICC, FaIR and your own models run the same way.

### A fixed ensemble

```python
from rscm import run_ensemble

result = run_ensemble(
    magicc7,
    config=ar6_config,
    scenarios={"ssp126": ssp126, "ssp245": ssp245, "ssp585": ssp585},
    parameters=ar6_table,          # 600 rows
    outputs=["Surface Air Temperature Change", "Effective Radiative Forcing"],
    time_axis=time_axis,
)
result.to_xarray()      # scenario × member × variable × time
result.to_scmrun()      # for openscm-runner and pyam
```

The runner compiles once per group of members that share their structure parameters,
and prepares each scenario once per group and per value of any scenario parameter.
With only value parameters, as in AR6, that is one compile and one prepare per scenario.
It then makes a patch per row and runs every scenario and member pair in Rust across all cores.
Each member is reduced to the requested outputs on its worker thread and then dropped.
The result still grows with members times outputs,
but no member's full model state is kept once it has run.

### A calibration

```python
from rscm.calibrate import EnsembleSampler, Runner

runner = Runner(magicc7, config=config, scenario=historical, time_axis=time_axis,
                outputs=["Surface Air Temperature Change"])
sampler = EnsembleSampler(prior, runner, likelihood, target)
chain = sampler.run(n_iterations=5000)
```

A calibration holds the model and the scenario fixed for the whole chain,
so it compiles and prepares once.
Each batch of proposals from the sampler becomes a batch of patches,
run in parallel in Rust, with no Python per proposal.

### openscm-runner

openscm-runner's interface maps onto the same steps.
Its climate model configurations are the parameter table,
its scenarios are prepared once each, and its output variables are the runner's outputs.
An RSCM adapter for openscm-runner is a thin wrapper around `run_ensemble`,
with no process pool, because the parallelism is already in Rust.

## Saving and reloading

A model saves its state with `checkpoint()`, which returns a `Record`,
and `Record.to_json()` writes it to a file.
A record holds the spec the model came from, every value computed so far,
each component's internal state and the next step to run.
It does not depend on any template or scenario object, so it can be loaded anywhere:

```python
record = model.checkpoint()
model = Model.restore(record)   # compiles the record's spec, then loads its values
```

Templates and scenarios are not saved, because they are quick to rebuild from a spec and a scenario.
When you already have the matching template, restoring from it skips the compile:

```python
model = template.instantiate(scenario, patch, start=record)
```

This also replaces branching.
Starting from a record with a different scenario or patch runs the rest of the period with new inputs.
Every value up to the record's step comes from the record, prescribed values included,
so the new scenario's data is only used from that step on:

```python
historical_record = model.checkpoint()   # after running to 2015
futures = {
    name: template.instantiate(prepared, patch, start=historical_record)
    for name, prepared in scenarios.items()
}
```

Every SSP shares its history to 2015,
so an ensemble could run the history once per member and branch into each scenario.
That is not planned yet, and needs a check that the branched runs match full runs exactly.

## Models with Python components

A component written in Python works in every step above.
It is compiled, patched and run like a Rust component.
It holds Python's global interpreter lock while it solves, so it limits how much a runner gains from threads.
On free-threaded Python (3.14t) that limit goes away.

## What changes for you

- `setup_model(config, inputs, time_axis)` becomes the adapter's `spec`, `inputs` and `parameters`.
  `run_one` keeps a single run to one call.
- `ModelSetup` goes. Inspecting a member with `describe()` or comparing two with `diff()` works on
  templates and members instead.
- `run_all`, `rscm.fair.run_ensemble` and Python model factories for calibration are replaced
  by `run_ensemble` and `calibrate.Runner`.
- `Model.branch` becomes instantiate from a record.
- `checkpoint`, `restore` and the record format stay as they are.

## Terms

| Term | Meaning |
| --- | --- |
| Adapter | What a model provides: a spec from its configuration, scenario inputs and a parameter space |
| Spec | A description of a model's components and configuration, as plain data |
| Template | A compiled spec: wired up, checked, with no data, shared by every member |
| Scenario | Prescribed data checked and placed on a template's time axis, not scenario data in general |
| Parameter space | The parameters a model accepts, each with its kind, unit and default |
| Patch | One member's parameter values, ready to apply to a template |
| Member | A template, a scenario and a patch, made into a `Model` |
| Runner | Something that makes and runs many members, such as `run_ensemble` |
