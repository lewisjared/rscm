//! Initialise hooks: components setting their own initial values when a member is instantiated.

use crate::component::{Component, InputState, OutputState, VariableDefinition};
use crate::errors::{RSCMError, RSCMResult};
use crate::interpolate::strategies::{
    InterpolationStrategy, LinearSplineStrategy, PreviousStrategy,
};
use crate::model::{InitialValues, Model, ModelBuilder, Patch};
use crate::state::StateValue;
use crate::timeseries::{FloatValue, Time, TimeAxis};
use crate::timeseries_collection::TimeseriesCollection;
use numpy::ndarray::Array;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

/// Holds `Pool` at `factor` times the level, less `Spare`, from the first time bound.
/// Without a factor its hook does nothing.
#[derive(Debug, Serialize, Deserialize)]
struct Seed {
    factor: Option<FloatValue>,
    level_unit: String,
}

#[typetag::serde]
impl Component for Seed {
    fn definitions(&self) -> Vec<VariableDefinition> {
        vec![
            VariableDefinition::scalar_input("Level", &self.level_unit),
            VariableDefinition::scalar_state("Pool", "Mt"),
            VariableDefinition::scalar_state("Spare", "Mt"),
        ]
    }

    fn initialised_variables(&self) -> Vec<String> {
        vec!["Pool".into(), "Spare".into()]
    }

    fn initialise(&self, values: &mut InitialValues) -> RSCMResult<()> {
        let Some(factor) = self.factor else {
            return Ok(());
        };
        let level = values.get("Level")?.expect("level is configured");
        values.set("Spare", 0.0)?;
        let spare = values.get("Spare")?.unwrap();
        values.set("Pool", factor * level - spare)
    }

    fn solve(&self, _: Time, _: Time, input_state: &InputState) -> RSCMResult<OutputState> {
        Ok(["Pool", "Spare"]
            .map(|name| {
                let value = input_state.get_scalar_window(name).get();
                (name.to_string(), StateValue::Scalar(value))
            })
            .into())
    }
}

/// Raises `Level` by one each step, reading `Pool` so it runs after [`Seed`].
#[derive(Debug, Serialize, Deserialize)]
struct Grow {
    lists: bool,
    sets: Option<FloatValue>,
}

#[typetag::serde]
impl Component for Grow {
    fn definitions(&self) -> Vec<VariableDefinition> {
        vec![
            VariableDefinition::scalar_input("Pool", "Mt"),
            VariableDefinition::scalar_state("Level", "ppb"),
        ]
    }

    fn initialised_variables(&self) -> Vec<String> {
        if self.lists {
            vec!["Level".into()]
        } else {
            Vec::new()
        }
    }

    fn initialise(&self, values: &mut InitialValues) -> RSCMResult<()> {
        match self.sets {
            Some(level) => values.set("Level", level),
            None => Ok(()),
        }
    }

    fn solve(&self, _: Time, _: Time, input_state: &InputState) -> RSCMResult<OutputState> {
        let level = input_state.get_scalar_window("Level").get() + 1.0;
        Ok(HashMap::from([("Level".into(), StateValue::Scalar(level))]))
    }
}

fn seed(factor: FloatValue) -> Arc<Seed> {
    Arc::new(Seed {
        factor: Some(factor),
        level_unit: "ppb".into(),
    })
}

fn builder(seed: Arc<Seed>, grow: Grow, initial: &[(&str, FloatValue)]) -> ModelBuilder {
    let mut builder = ModelBuilder::new();
    builder
        .with_time_axis(Arc::new(TimeAxis::from_values(Array::range(
            2000.0, 2005.0, 1.0,
        ))))
        .with_component_as("Seed", seed)
        .with_component_as("Grow", Arc::new(grow))
        .with_lag("Level")
        .with_initial_values(
            initial
                .iter()
                .map(|(name, value)| (name.to_string(), *value))
                .collect(),
        );
    builder
}

fn no_hook() -> Grow {
    Grow {
        lists: false,
        sets: None,
    }
}

fn first(model: &Model, name: &str) -> FloatValue {
    model
        .timeseries()
        .get_data(name)
        .and_then(|data| data.as_scalar())
        .and_then(|ts| ts.at_scalar(0))
        .unwrap()
}

fn instantiate(builder: &ModelBuilder, patch: &Patch) -> RSCMResult<Model> {
    let template = builder.compile()?;
    let scenario = template.prepare(TimeseriesCollection::new())?;
    template.instantiate(&scenario, patch)
}

#[test]
fn hook_sets_states_from_other_initial_values() {
    let model = builder(seed(2.0), no_hook(), &[("Level", 3.0)])
        .build()
        .unwrap();
    assert_eq!(first(&model, "Pool"), 6.0);
    assert_eq!(first(&model, "Spare"), 0.0);
}

#[test]
fn hook_follows_a_patched_component_and_initial_value() {
    let builder = builder(seed(2.0), no_hook(), &[("Level", 3.0)]);
    let mut patch = Patch::new();
    patch
        .with_component("Seed", seed(5.0))
        .with_initial_value("Level", 4.0);
    let model = instantiate(&builder, &patch).unwrap();
    assert_eq!(first(&model, "Pool"), 20.0);
}

#[test]
fn configured_values_win_over_the_hook() {
    let spare = builder(seed(2.0), no_hook(), &[("Level", 3.0), ("Spare", 1.0)]);
    let model = spare.build().unwrap();
    assert_eq!(first(&model, "Spare"), 1.0);
    assert_eq!(first(&model, "Pool"), 5.0);

    let mut patch = Patch::new();
    patch.with_initial_value("Pool", 7.0);
    let model = instantiate(&spare, &patch).unwrap();
    assert_eq!(first(&model, "Pool"), 7.0);
}

#[test]
fn hook_reads_in_the_declared_unit() {
    let seed = Arc::new(Seed {
        factor: Some(2.0),
        level_unit: "ppm".into(),
    });
    let model = builder(seed, no_hook(), &[("Level", 3000.0)])
        .build()
        .unwrap();
    assert!((first(&model, "Pool") - 6.0).abs() < 1e-12);
}

#[test]
fn reading_a_value_a_later_hook_sets_fails() {
    let grow = Grow {
        lists: true,
        sets: Some(3.0),
    };
    let err = builder(seed(2.0), grow, &[]).build().unwrap_err();
    assert!(
        err.to_string()
            .contains("Seed reads 'Level' before Grow initialises it"),
        "{err}"
    );
}

#[test]
fn a_configured_value_may_be_read_before_its_hook() {
    let grow = Grow {
        lists: true,
        sets: Some(10.0),
    };
    let model = builder(seed(2.0), grow, &[("Level", 3.0)]).build().unwrap();
    assert_eq!(first(&model, "Level"), 3.0);
    assert_eq!(first(&model, "Pool"), 6.0);
}

#[test]
fn a_listed_state_the_hook_leaves_unset_fails() {
    let idle = Arc::new(Seed {
        factor: None,
        level_unit: "ppb".into(),
    });
    let err = builder(idle, no_hook(), &[("Level", 3.0)])
        .build()
        .unwrap_err();
    assert!(
        matches!(&err, RSCMError::MissingInitialValue { variable, component }
            if variable == "Pool" && component == "Seed"),
        "{err}"
    );
}

#[test]
fn setting_an_unlisted_variable_fails() {
    let grow = Grow {
        lists: false,
        sets: Some(3.0),
    };
    let err = builder(seed(2.0), grow, &[("Level", 3.0)])
        .build()
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("Grow sets 'Level', which it does not list"),
        "{err}"
    );
}

#[test]
fn reset_runs_the_hooks_for_the_new_patch() {
    let template = builder(seed(2.0), no_hook(), &[("Level", 3.0)])
        .compile()
        .unwrap();
    let scenario = template.prepare(TimeseriesCollection::new()).unwrap();
    let mut model = template.instantiate(&scenario, &Patch::new()).unwrap();
    model.run();

    let mut patch = Patch::new();
    patch
        .with_component("Seed", seed(5.0))
        .with_initial_value("Level", 4.0);
    model.reset(&scenario, &patch).unwrap();
    assert_eq!(first(&model, "Pool"), 20.0);

    model.reset(&scenario, &Patch::new()).unwrap();
    assert_eq!(first(&model, "Pool"), 6.0);
}

#[test]
fn restored_and_branched_models_keep_the_records_first_values() {
    let template = builder(seed(2.0), no_hook(), &[("Level", 3.0)])
        .compile()
        .unwrap();
    let scenario = template.prepare(TimeseriesCollection::new()).unwrap();
    let mut model = template.instantiate(&scenario, &Patch::new()).unwrap();
    model.step();
    let mut record = model.checkpoint().unwrap();
    record
        .values
        .get_data_mut("Pool")
        .and_then(|data| data.as_scalar_mut())
        .unwrap()
        .set(0, crate::spatial::ScalarRegion::Global, 99.0);

    let (restored, _) = template.restore(&record).unwrap();
    assert_eq!(first(&restored, "Pool"), 99.0);

    let mut patch = Patch::new();
    patch.with_component("Seed", seed(7.0));
    let (branched, _) = template.branch(&scenario, &patch, &record).unwrap();
    assert_eq!(first(&branched, "Pool"), 99.0);
}

#[test]
fn a_replacement_that_initialises_other_variables_fails() {
    let grow = Grow {
        lists: true,
        sets: Some(3.0),
    };
    let builder = builder(seed(2.0), grow, &[("Pool", 1.0)]);
    let mut patch = Patch::new();
    patch.with_component("Grow", Arc::new(no_hook()));
    let err = instantiate(&builder, &patch).unwrap_err().to_string();
    assert_eq!(
        err,
        "Component 'Grow' cannot be replaced by one that initialises other variables, \
         it initialises none, the template's Level"
    );
}

#[test]
fn a_reset_whose_hook_fails_leaves_a_consistent_first_step() {
    let template = builder(seed(2.0), no_hook(), &[("Level", 3.0)])
        .compile()
        .unwrap();
    let scenario = template.prepare(TimeseriesCollection::new()).unwrap();
    let mut model = template.instantiate(&scenario, &Patch::new()).unwrap();
    model.run();

    let idle = Arc::new(Seed {
        factor: None,
        level_unit: "ppb".into(),
    });
    let mut patch = Patch::new();
    patch.with_component("Seed", idle);
    let err = model.reset(&scenario, &patch).unwrap_err();
    assert!(
        matches!(&err, RSCMError::MissingInitialValue { variable, .. } if variable == "Pool"),
        "{err}"
    );
    assert_eq!(model.time_index(), 0);
    let json = model.checkpoint().unwrap().to_json().unwrap();
    assert!(json.contains(r#""factor":null"#), "{json}");

    model.reset(&scenario, &Patch::new()).unwrap();
    model.run();
    let mut fresh = template.instantiate(&scenario, &Patch::new()).unwrap();
    fresh.run();
    assert_eq!(
        model.checkpoint().unwrap().to_json().unwrap(),
        fresh.checkpoint().unwrap().to_json().unwrap()
    );
}

/// Sets `Peak` from its prescribed input `Level` at `at`, or as the first step reads it without.
/// With `pool` it reads `Pool`, which `Seed` produces.
#[derive(Debug, Serialize, Deserialize)]
struct Peak {
    at: Option<Time>,
    pool: bool,
}

#[typetag::serde]
impl Component for Peak {
    fn definitions(&self) -> Vec<VariableDefinition> {
        let mut definitions = vec![
            VariableDefinition::scalar_input("Level", "ppm"),
            VariableDefinition::scalar_output("Peak", "ppm"),
        ];
        if self.pool {
            definitions.push(VariableDefinition::scalar_input("Pool", "Mt"));
        }
        definitions
    }

    fn initialised_variables(&self) -> Vec<String> {
        vec!["Peak".into()]
    }

    fn initialise(&self, values: &mut InitialValues) -> RSCMResult<()> {
        let series = values.prescribed(if self.pool { "Pool" } else { "Level" })?;
        let peak = match self.at {
            Some(t) => series.interpolate(t)?,
            None => series.get(),
        };
        values.set("Peak", peak)
    }

    fn solve(&self, _: Time, _: Time, input_state: &InputState) -> RSCMResult<OutputState> {
        let level = input_state.get_scalar_window("Level").get();
        Ok(HashMap::from([("Peak".into(), StateValue::Scalar(level))]))
    }
}

fn level(strategy: InterpolationStrategy) -> crate::timeseries::Timeseries<FloatValue> {
    crate::timeseries::Timeseries::new(
        Array::range(1000.0, 6000.0, 1000.0).insert_axis(numpy::ndarray::Axis(1)),
        Arc::new(TimeAxis::from_values(Array::range(2000.0, 2005.0, 1.0))),
        crate::spatial::ScalarGrid,
        "ppb".to_string(),
        strategy,
    )
}

fn peak(peak: Peak) -> ModelBuilder {
    let level = level(LinearSplineStrategy::new(true).into());
    let pool = peak.pool;
    let mut builder = ModelBuilder::new();
    builder
        .with_time_axis(Arc::new(TimeAxis::from_values(Array::range(
            2000.0, 2005.0, 1.0,
        ))))
        .with_component_as("Peak", Arc::new(peak))
        .with_prescribed_variable("Level", level);
    if pool {
        builder.with_component_as("Seed", seed(2.0));
    }
    builder
}

#[test]
fn hook_reads_a_prescribed_series_in_the_declared_unit() {
    let model = peak(Peak {
        at: Some(2003.0),
        pool: false,
    })
    .build()
    .unwrap();
    assert!((first(&model, "Peak") - 4.0).abs() < 1e-12);
}

#[test]
fn a_prescribed_series_reads_the_first_step_as_its_type_does() {
    let read = |timeseries_type| {
        let mut builder = peak(Peak {
            at: None,
            pool: false,
        });
        builder.with_timeseries_type("Level", timeseries_type);
        first(&builder.build().unwrap(), "Peak")
    };
    assert!((read(crate::component::TimeseriesType::Point) - 2.0).abs() < 1e-12);
    assert!((read(crate::component::TimeseriesType::Average) - 1.0).abs() < 1e-12);
}

#[test]
fn reading_the_series_of_a_produced_input_fails() {
    let err = peak(Peak {
        at: Some(2003.0),
        pool: true,
    })
    .build()
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("Peak reads the series of 'Pool', which is not a prescribed input"),
        "{err}"
    );
}

#[test]
fn reset_after_restore_takes_the_scenarios_interpolation() {
    let template = peak(Peak {
        at: Some(2002.5),
        pool: false,
    })
    .compile()
    .unwrap();
    let scenario = |strategy: InterpolationStrategy| {
        let mut data = TimeseriesCollection::new();
        data.add_timeseries("Level".to_string(), level(strategy));
        template.prepare(data).unwrap()
    };
    let linear = scenario(LinearSplineStrategy::new(true).into());
    let previous = scenario(PreviousStrategy::new(true).into());
    let mut model = template.instantiate(&linear, &Patch::new()).unwrap();
    model.step();
    let (mut restored, _) = template.restore(&model.checkpoint().unwrap()).unwrap();

    restored.reset(&previous, &Patch::new()).unwrap();
    let mut fresh = template.instantiate(&previous, &Patch::new()).unwrap();
    assert_eq!(first(&restored, "Peak"), first(&fresh, "Peak"));
    restored.run();
    fresh.run();
    assert_eq!(
        restored.checkpoint().unwrap().to_json().unwrap(),
        fresh.checkpoint().unwrap().to_json().unwrap()
    );
}

/// A member one step in, whose idle [`Seed`] relies on `Pool` and `Spare` from its patch.
fn idle_member() -> (crate::model::Template, crate::model::Scenario, Model) {
    let template = builder(seed(2.0), no_hook(), &[("Level", 3.0)])
        .compile()
        .unwrap();
    let scenario = template.prepare(TimeseriesCollection::new()).unwrap();
    let idle = Arc::new(Seed {
        factor: None,
        level_unit: "ppb".into(),
    });
    let mut patch = Patch::new();
    patch
        .with_component("Seed", idle)
        .with_initial_value("Pool", 5.0)
        .with_initial_value("Spare", 1.0);
    let mut model = template.instantiate(&scenario, &patch).unwrap();
    model.step();
    (template, scenario, model)
}

#[test]
fn branching_keeps_the_records_initial_values() {
    let (template, scenario, model) = idle_member();
    let (branched, _) = template
        .branch(&scenario, &Patch::new(), &model.checkpoint().unwrap())
        .unwrap();
    assert_eq!(first(&branched, "Pool"), 5.0);
}

#[test]
fn a_restored_model_keeps_the_records_initial_values() {
    let (template, _, model) = idle_member();
    let mut record = model.checkpoint().unwrap();
    Arc::make_mut(&mut record.builder)
        .with_initial_values_in_units(HashMap::from([("Level".into(), (0.003, "ppm".into()))]));
    let (restored, _) = template.restore(&record).unwrap();
    assert!(restored.builder.has_initial_value("Pool"));
    assert!(restored.builder.has_initial_value("Spare"));
    let level = restored
        .builder
        .initial_values()
        .find(|(name, _)| *name == "Level");
    assert_eq!(level.unwrap().1.unit.as_deref(), Some("ppm"));
    Model::branch(&restored.checkpoint().unwrap(), Default::default()).unwrap();
}

/// How a [`Link`] sets its output's initial value.
#[derive(Debug, Serialize, Deserialize)]
enum LinkHook {
    None,
    FirstStep,
    Value(FloatValue),
}

/// Writes the sum of its inputs plus `add` to `output`.
#[derive(Debug, Serialize, Deserialize)]
struct Link {
    inputs: Vec<String>,
    output: String,
    add: FloatValue,
    hook: LinkHook,
}

fn link(inputs: &[&str], output: &str, add: FloatValue, hook: LinkHook) -> Arc<Link> {
    Arc::new(Link {
        inputs: inputs.iter().map(|name| name.to_string()).collect(),
        output: output.into(),
        add,
        hook,
    })
}

#[typetag::serde]
impl Component for Link {
    fn definitions(&self) -> Vec<VariableDefinition> {
        let mut definitions: Vec<_> = self
            .inputs
            .iter()
            .map(|name| VariableDefinition::scalar_input(name, "Mt"))
            .collect();
        definitions.push(VariableDefinition::scalar_output(&self.output, "Mt"));
        definitions
    }

    fn initialised_variables(&self) -> Vec<String> {
        match self.hook {
            LinkHook::None => Vec::new(),
            _ => vec![self.output.clone()],
        }
    }

    fn initialise(&self, values: &mut InitialValues) -> RSCMResult<()> {
        let value = match self.hook {
            LinkHook::None => return Ok(()),
            LinkHook::Value(value) => value,
            LinkHook::FirstStep => values.solve_first_step()?[&self.output].to_scalar(),
        };
        values.set(&self.output, value)
    }

    fn solve(&self, _: Time, _: Time, input_state: &InputState) -> RSCMResult<OutputState> {
        let sum: FloatValue = self
            .inputs
            .iter()
            .map(|name| input_state.get_scalar_window(name).get())
            .sum();
        Ok(HashMap::from([(
            self.output.clone(),
            StateValue::Scalar(sum + self.add),
        )]))
    }
}

/// `A` adds one to the prescribed `X`, `B` doubles that and `C` adds ten, initialised by `hook`.
/// With `late`, `A` also reads `Late` with a lag, which a fourth component `D` sets in its hook.
fn chain(hook: LinkHook, late: bool) -> ModelBuilder {
    let x = crate::timeseries::Timeseries::new(
        Array::range(3.0, 8.0, 1.0).insert_axis(numpy::ndarray::Axis(1)),
        Arc::new(TimeAxis::from_values(Array::range(2000.0, 2005.0, 1.0))),
        crate::spatial::ScalarGrid,
        "Mt".to_string(),
        LinearSplineStrategy::new(true).into(),
    );
    let mut builder = ModelBuilder::new();
    builder
        .with_time_axis(Arc::new(TimeAxis::from_values(Array::range(
            2000.0, 2005.0, 1.0,
        ))))
        .with_component_as("B", link(&["Y", "Y"], "Z", 0.0, LinkHook::None))
        .with_component_as("C", link(&["Z"], "W", 10.0, hook))
        .with_prescribed_variable("X", x);
    if late {
        builder
            .with_component_as("A", link(&["X", "Late"], "Y", 1.0, LinkHook::None))
            .with_component_as("D", link(&["W"], "Late", 0.0, LinkHook::Value(1.0)))
            .with_lag("Late");
    } else {
        builder.with_component_as("A", link(&["X"], "Y", 1.0, LinkHook::None));
    }
    builder
}

fn series(model: &Model, name: &str) -> Vec<FloatValue> {
    let ts = model
        .timeseries()
        .get_data(name)
        .and_then(|data| data.as_scalar())
        .unwrap();
    (0..5).map(|i| ts.at_scalar(i).unwrap()).collect()
}

#[test]
fn a_hook_solving_its_first_step_sees_the_components_before_it() {
    let model = chain(LinkHook::FirstStep, false).build().unwrap();
    assert_eq!(first(&model, "W"), 20.0);

    let mut run = chain(LinkHook::None, false).build().unwrap();
    run.step();
    assert_eq!(series(&run, "W")[1], first(&model, "W"));
}

#[test]
fn solving_the_first_step_leaves_the_members_storage_alone() {
    let hooked = chain(LinkHook::FirstStep, false).build().unwrap();
    let plain = chain(LinkHook::None, false).build().unwrap();
    for item in plain.timeseries().iter() {
        let (with, without) = (series(&hooked, &item.name), series(&plain, &item.name));
        let skip = usize::from(item.name == "W");
        assert_eq!(
            format!("{:?}", &with[skip..]),
            format!("{:?}", &without[skip..]),
            "{}",
            item.name
        );
    }
}

#[test]
fn a_solved_component_reading_a_later_hooks_value_fails() {
    let mut builder = chain(LinkHook::FirstStep, true);
    let err = builder.build().unwrap_err().to_string();
    assert!(
        err.contains("C solves its first step, where A reads 'Late' before D initialises it"),
        "{err}"
    );

    builder.with_initial_values(HashMap::from([("Late".to_string(), 2.0)]));
    let model = builder.build().unwrap();
    assert_eq!(first(&model, "W"), 24.0);
}

/// Writes how many times this instance has solved to `Y`, so each member needs its own copy.
#[derive(Debug, Default, Serialize, Deserialize)]
struct Counter {
    #[serde(skip)]
    calls: std::sync::atomic::AtomicUsize,
}

#[typetag::serde]
impl Component for Counter {
    fn definitions(&self) -> Vec<VariableDefinition> {
        vec![
            VariableDefinition::scalar_input("X", "Mt"),
            VariableDefinition::scalar_output("Y", "Mt"),
        ]
    }

    fn solve(&self, _: Time, _: Time, _: &InputState) -> RSCMResult<OutputState> {
        let calls = self
            .calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        Ok(HashMap::from([(
            "Y".into(),
            StateValue::Scalar(calls as FloatValue),
        )]))
    }

    fn member_instance(&self) -> RSCMResult<Option<Arc<dyn Component>>> {
        let calls = self.calls.load(std::sync::atomic::Ordering::Relaxed);
        Ok(Some(Arc::new(Counter {
            calls: calls.into(),
        })))
    }
}

#[test]
fn solving_the_first_step_leaves_the_members_components_alone() {
    let first_step = |hook| {
        let mut builder = ModelBuilder::new();
        builder
            .with_time_axis(Arc::new(TimeAxis::from_values(Array::range(
                2000.0, 2005.0, 1.0,
            ))))
            .with_component_as("A", Arc::new(Counter::default()))
            .with_component_as("C", link(&["Y"], "W", 10.0, hook))
            .with_initial_values(HashMap::from([("X".to_string(), 0.0)]));
        let mut model = instantiate(&builder, &Patch::new()).unwrap();
        model.step();
        series(&model, "Y")[1]
    };
    assert_eq!(first_step(LinkHook::FirstStep), 1.0);
    assert_eq!(first_step(LinkHook::None), 1.0);
}
