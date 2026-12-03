//! Templates: compile once, prepare a scenario, instantiate patched members.

use crate::component::{
    downcast_state, Component, ComponentState, InputState, OutputState, VariableDefinition,
    VariableRole,
};
use crate::errors::RSCMResult;
use crate::interpolate::strategies::{InterpolationStrategy, PreviousStrategy};
use crate::model::{
    run_members, template, Branch, EnsembleOptions, Members, Model, ModelBuilder, Patch, Pool,
    Record,
};
use crate::spatial::ScalarGrid;
use crate::state::{FourBoxSlice, StateValue};
use crate::timeseries::{FloatValue, Time, TimeAxis, Timeseries};
use crate::timeseries_collection::{TimeseriesCollection, TimeseriesData};
use numpy::ndarray::{Array, Array1, Axis};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Debug, Serialize, Deserialize)]
struct PileCalls(usize);

#[typetag::serde]
impl ComponentState for PileCalls {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Adds `rate` times the emissions and its call count to its stock each step.
#[derive(Debug, Serialize, Deserialize)]
struct Pile {
    rate: FloatValue,
    unit: String,
}

#[typetag::serde]
impl Component for Pile {
    fn definitions(&self) -> Vec<VariableDefinition> {
        vec![
            VariableDefinition::scalar_input("Emissions", "GtC / yr"),
            VariableDefinition::new("Stock", &self.unit, VariableRole::State),
        ]
    }

    fn create_initial_state(&self) -> Box<dyn ComponentState> {
        Box::new(PileCalls(0))
    }

    fn check_state(&self, state: &dyn ComponentState) -> RSCMResult<()> {
        downcast_state::<PileCalls>(state).map(|_| ())
    }

    fn solve(&self, _: Time, _: Time, _: &InputState) -> RSCMResult<OutputState> {
        unreachable!("solved with state")
    }

    fn solve_with_state(
        &self,
        _: Time,
        _: Time,
        input_state: &InputState,
        internal_state: &mut dyn ComponentState,
    ) -> RSCMResult<OutputState> {
        let calls = internal_state
            .as_any_mut()
            .downcast_mut::<PileCalls>()
            .unwrap();
        calls.0 += 1;
        let stock = input_state.get_scalar_window("Stock").get()
            + self.rate * input_state.get_scalar_window("Emissions").get()
            + calls.0 as FloatValue;
        Ok(HashMap::from([("Stock".into(), StateValue::Scalar(stock))]))
    }
}

/// Warms each box of a four-box state by `gain` times the stock.
#[derive(Debug, Serialize, Deserialize)]
struct Warm {
    gain: FloatValue,
}

#[typetag::serde]
impl Component for Warm {
    fn definitions(&self) -> Vec<VariableDefinition> {
        vec![
            VariableDefinition::scalar_input("Stock", "GtC"),
            VariableDefinition::four_box_state("Heat", "K"),
        ]
    }

    fn solve(&self, _: Time, _: Time, input_state: &InputState) -> RSCMResult<OutputState> {
        let stock = input_state.get_scalar_window("Stock").get();
        let heat = input_state.get_four_box_window("Heat").get_all();
        let next: [FloatValue; 4] = std::array::from_fn(|i| heat[i] + self.gain * stock);
        Ok(HashMap::from([(
            "Heat".into(),
            StateValue::FourBox(FourBoxSlice::from_array(next)),
        )]))
    }
}

fn time_axis() -> Arc<TimeAxis> {
    Arc::new(TimeAxis::from_values(Array::range(2000.0, 2010.0, 1.0)))
}

fn emissions(unit: &str) -> Timeseries<FloatValue> {
    let values: Vec<FloatValue> = (0..10).map(|i| i as FloatValue * 0.5).collect();
    Timeseries::new(
        Array1::from(values).insert_axis(Axis(1)),
        time_axis(),
        ScalarGrid,
        unit.to_string(),
        InterpolationStrategy::from(PreviousStrategy::new(true)),
    )
}

fn scenario_data(unit: &str) -> TimeseriesCollection {
    let mut collection = TimeseriesCollection::new();
    collection.add_timeseries("Emissions".into(), emissions(unit));
    collection
}

fn builder(rate: FloatValue, stock: FloatValue, heat: Vec<FloatValue>) -> ModelBuilder {
    let mut builder = ModelBuilder::new();
    builder
        .with_time_axis(time_axis())
        .with_component_as(
            "Fast",
            Arc::new(Pile {
                rate,
                unit: "GtC".into(),
            }),
        )
        .with_component(Arc::new(Warm { gain: 0.25 }))
        .with_prescribed_collection(scenario_data("GtC / yr"))
        .with_initial_values(HashMap::from([("Stock".to_string(), stock)]))
        .with_initial_grid_values(HashMap::from([("Heat".to_string(), heat)]));
    builder
}

fn base() -> ModelBuilder {
    builder(2.0, 1.0, vec![0.0; 4])
}

/// The bits of every stored value, by variable.
fn bits(model: &Model) -> Vec<(String, Vec<u64>)> {
    model
        .timeseries()
        .iter()
        .map(|item| {
            let values = match &item.data {
                TimeseriesData::Scalar(ts) => ts.values().to_owned(),
                TimeseriesData::FourBox(ts) => ts.values().to_owned(),
                TimeseriesData::Hemispheric(ts) => ts.values().to_owned(),
            };
            (
                item.name.clone(),
                values.iter().map(|v| v.to_bits()).collect(),
            )
        })
        .collect()
}

fn run(mut model: Model) -> Vec<(String, Vec<u64>)> {
    model.run();
    bits(&model)
}

#[test]
fn members_match_their_patched_builders_bitwise() {
    let template = base().compile().unwrap();
    let scenario = template.prepare(scenario_data("GtC / yr")).unwrap();

    let mut faster = Patch::new();
    faster
        .with_component(
            "Fast",
            Arc::new(Pile {
                rate: 3.0,
                unit: "GtC".into(),
            }),
        )
        .with_initial_value("Stock", 5.0);
    let mut warmer = Patch::new();
    warmer.with_initial_grid_values("Heat", vec![1.0, 2.0, 3.0, 4.0]);

    let built_faster = run(builder(3.0, 5.0, vec![0.0; 4]).build().unwrap());
    let built_warmer = run(builder(2.0, 1.0, vec![1.0, 2.0, 3.0, 4.0]).build().unwrap());
    assert_ne!(built_faster, built_warmer);
    assert_eq!(
        run(template.instantiate(&scenario, &faster).unwrap()),
        built_faster
    );
    assert_eq!(
        run(template.instantiate(&scenario, &warmer).unwrap()),
        built_warmer
    );
    assert_eq!(
        run(template.instantiate(&scenario, &Patch::new()).unwrap()),
        run(base().build().unwrap())
    );
}

#[test]
fn a_replacement_with_other_definitions_errors() {
    let template = base().compile().unwrap();
    let scenario = template.prepare(scenario_data("GtC / yr")).unwrap();
    let mut patch = Patch::new();
    patch.with_component(
        "Fast",
        Arc::new(Pile {
            rate: 2.0,
            unit: "MtC".into(),
        }),
    );
    let err = template
        .instantiate(&scenario, &patch)
        .unwrap_err()
        .to_string();
    assert!(err.contains("'Fast'") && err.contains("'Stock'"), "{err}");
}

#[test]
fn a_replacement_of_another_type_errors() {
    let template = base().compile().unwrap();
    let scenario = template.prepare(scenario_data("GtC / yr")).unwrap();
    let mut patch = Patch::new();
    patch.with_component("Fast", Arc::new(Warm { gain: 1.0 }));
    let err = template
        .instantiate(&scenario, &patch)
        .unwrap_err()
        .to_string();
    assert!(err.contains("'Fast'"), "{err}");
}

#[test]
fn a_patched_initial_value_for_an_unknown_variable_errors() {
    let template = base().compile().unwrap();
    let scenario = template.prepare(scenario_data("GtC / yr")).unwrap();
    let mut patch = Patch::new();
    patch.with_initial_value("Stok", 1.0);
    let err = template
        .instantiate(&scenario, &patch)
        .unwrap_err()
        .to_string();
    assert!(err.contains("Stok") && err.contains("Stock"), "{err}");
}

#[test]
fn a_patched_initial_value_of_the_wrong_grid_errors_on_a_prescribed_slot() {
    let template = base().compile().unwrap();
    let scenario = template.prepare(scenario_data("GtC / yr")).unwrap();
    let mut patch = Patch::new();
    patch.with_initial_grid_values("Emissions", vec![1.0, 2.0]);
    let err = template
        .instantiate(&scenario, &patch)
        .unwrap_err()
        .to_string();
    assert!(err.contains("Emissions"), "{err}");
}

#[test]
fn a_scenario_missing_a_variable_errors_at_prepare() {
    let template = base().compile().unwrap();
    let err = template
        .prepare(TimeseriesCollection::new())
        .unwrap_err()
        .to_string();
    assert!(err.contains("'Emissions' is missing"), "{err}");
}

#[test]
fn a_scenario_in_another_unit_errors_at_prepare() {
    let template = base().compile().unwrap();
    let err = template
        .prepare(scenario_data("MtC / yr"))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("'Emissions'") && err.contains("MtC / yr"),
        "{err}"
    );
}

#[test]
fn a_scenario_from_another_template_errors_at_instantiate() {
    let template = base().compile().unwrap();
    let other = base().compile().unwrap();
    let scenario = other.prepare(scenario_data("GtC / yr")).unwrap();
    let err = template
        .instantiate(&scenario, &Patch::new())
        .unwrap_err()
        .to_string();
    assert!(err.contains("another template"), "{err}");
}

#[test]
fn a_declared_layout_compiles_without_data() {
    let mut layout = crate::model::PrescribedLayout::new();
    layout.with_variable("Emissions", "GtC / yr", crate::component::GridType::Scalar);
    let mut without_data = base();
    without_data.prescribed_variables = TimeseriesCollection::new();
    without_data.with_prescribed_layout(layout);

    let template = without_data.compile().unwrap();
    let scenario = template.prepare(scenario_data("GtC / yr")).unwrap();
    assert_eq!(
        run(template.instantiate(&scenario, &Patch::new()).unwrap()),
        run(base().build().unwrap())
    );
}

#[test]
fn a_member_checkpoint_restores_and_runs_on_bitwise() {
    let template = base().compile().unwrap();
    let scenario = template.prepare(scenario_data("GtC / yr")).unwrap();
    let mut patch = Patch::new();
    patch
        .with_component(
            "Fast",
            Arc::new(Pile {
                rate: 3.0,
                unit: "GtC".into(),
            }),
        )
        .with_initial_grid_values("Heat", vec![1.0, 2.0, 3.0, 4.0]);

    let through = run(template.instantiate(&scenario, &patch).unwrap());

    let mut member = template.instantiate(&scenario, &patch).unwrap();
    for _ in 0..4 {
        member.step();
    }
    let json = member.checkpoint().unwrap().to_json().unwrap();
    let record = Record::from_json(&json).unwrap();
    let mut restored = Model::restore(&record).unwrap();
    assert_eq!(restored.time_index(), 4);
    restored.run();
    assert_eq!(bits(&restored), through);
}

/// Emissions twice those of [`scenario_data`].
fn doubled_scenario_data() -> TimeseriesCollection {
    let mut doubled = emissions("GtC / yr");
    for index in 0..doubled.len() {
        let value = doubled.at_scalar(index).unwrap();
        doubled.set(index, crate::spatial::ScalarRegion::Global, 2.0 * value);
    }
    let mut collection = TimeseriesCollection::new();
    collection.add_timeseries("Emissions".into(), doubled);
    collection
}

#[test]
fn a_reset_member_matches_a_fresh_one_bitwise() {
    let template = base().compile().unwrap();
    let first = template.prepare(scenario_data("GtC / yr")).unwrap();
    let second = template.prepare(doubled_scenario_data()).unwrap();
    let mut faster = Patch::new();
    faster
        .with_component(
            "Fast",
            Arc::new(Pile {
                rate: 3.0,
                unit: "GtC".into(),
            }),
        )
        .with_initial_value("Stock", 5.0);
    let mut warmer = Patch::new();
    warmer.with_initial_grid_values("Heat", vec![1.0, 2.0, 3.0, 4.0]);

    let mut fresh = template.instantiate(&second, &warmer).unwrap();
    fresh.run();
    let mut member = template.instantiate(&first, &faster).unwrap();
    member.run();
    assert_ne!(bits(&member), bits(&fresh));

    member.reset(&second, &warmer).unwrap();
    assert_eq!(member.time_index(), 0);
    member.run();
    assert_eq!(bits(&member), bits(&fresh));
    assert_eq!(
        member.checkpoint().unwrap().to_json().unwrap(),
        fresh.checkpoint().unwrap().to_json().unwrap()
    );

    member.reset(&first, &Patch::new()).unwrap();
    assert_eq!(run(member), run(base().build().unwrap()));
}

#[test]
fn a_reset_to_another_templates_scenario_errors_and_changes_nothing() {
    let template = base().compile().unwrap();
    let other = base().compile().unwrap();
    let scenario = template.prepare(scenario_data("GtC / yr")).unwrap();
    let foreign = other.prepare(scenario_data("GtC / yr")).unwrap();
    let mut member = template.instantiate(&scenario, &Patch::new()).unwrap();
    for _ in 0..3 {
        member.step();
    }
    let before = bits(&member);

    let err = member.reset(&foreign, &Patch::new()).unwrap_err();
    assert!(err.to_string().contains("another template"), "{err}");
    assert_eq!(member.time_index(), 3);
    assert_eq!(bits(&member), before);
}

/// A member of `template` patched to a faster rate and warmer start, stepped four times.
fn member_record(template: &crate::model::Template) -> Record {
    let scenario = template.prepare(scenario_data("GtC / yr")).unwrap();
    let mut patch = Patch::new();
    patch
        .with_component(
            "Fast",
            Arc::new(Pile {
                rate: 3.0,
                unit: "GtC".into(),
            }),
        )
        .with_initial_grid_values("Heat", vec![1.0, 2.0, 3.0, 4.0]);
    let mut member = template.instantiate(&scenario, &patch).unwrap();
    for _ in 0..4 {
        member.step();
    }
    Record::from_json(&member.checkpoint().unwrap().to_json().unwrap()).unwrap()
}

#[test]
fn restoring_into_a_template_equals_model_restore_bitwise_without_compiling() {
    let template = base().compile().unwrap();
    let record = member_record(&template);

    let compiles = template::compiles();
    let (restored, warnings) = template.restore(&record).unwrap();
    assert_eq!(template::compiles(), compiles);
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(restored.time_index(), 4);

    assert_eq!(run(restored), run(Model::restore(&record).unwrap()));
}

#[test]
fn branching_through_a_template_equals_model_branch_bitwise() {
    let template = base().compile().unwrap();
    let record = member_record(&template);
    let mut doubled = TimeseriesCollection::new();
    let values: Vec<FloatValue> = (0..10).map(|i| i as FloatValue).collect();
    doubled.add_timeseries(
        "Emissions".into(),
        Timeseries::new(
            Array1::from(values).insert_axis(Axis(1)),
            time_axis(),
            ScalarGrid,
            "GtC / yr".to_string(),
            InterpolationStrategy::from(PreviousStrategy::new(true)),
        ),
    );
    let scenario = template.prepare(doubled.clone()).unwrap();

    let (branched, _) = template.branch(&scenario, &Patch::new(), &record).unwrap();
    let expected = Model::branch(
        &record,
        Branch {
            prescribed: doubled,
            ..Branch::default()
        },
    )
    .unwrap();

    let branched = run(branched);
    assert_eq!(branched, run(expected));
    assert_ne!(branched, run(Model::restore(&record).unwrap()));
}

#[test]
fn a_record_with_another_label_fails_restore_naming_it() {
    let template = base().compile().unwrap();
    let mut other = ModelBuilder::new();
    other
        .with_time_axis(time_axis())
        .with_component_as(
            "Slow",
            Arc::new(Pile {
                rate: 2.0,
                unit: "GtC".into(),
            }),
        )
        .with_component(Arc::new(Warm { gain: 0.25 }))
        .with_prescribed_collection(scenario_data("GtC / yr"))
        .with_initial_values(HashMap::from([("Stock".to_string(), 1.0)]))
        .with_initial_grid_values(HashMap::from([("Heat".to_string(), vec![0.0; 4])]));
    let record = other.build().unwrap().checkpoint().unwrap();

    let err = template.restore(&record).unwrap_err().to_string();
    assert!(
        err.starts_with("The record does not match the template: its components are labelled Slow"),
        "{err}"
    );
}

#[test]
fn a_record_with_another_definition_fails_restore_naming_it() {
    let template = base().compile().unwrap();
    let mut other = base();
    other
        .replace_component(
            "Fast",
            Arc::new(Pile {
                rate: 2.0,
                unit: "MtC".into(),
            }),
        )
        .unwrap();
    let record = other.build().unwrap().checkpoint().unwrap();

    let err = template.restore(&record).unwrap_err().to_string();
    assert_eq!(
        err,
        "The record does not match the template: \
         component 'Fast' differs, its definition of 'Stock' differs"
    );
}

#[test]
fn a_record_with_another_prescribed_layout_fails_restore_naming_the_variable() {
    let template = base().compile().unwrap();
    let mut other = base();
    other.with_prescribed_collection(scenario_data("MtC / yr"));
    let record = other.build().unwrap().checkpoint().unwrap();

    let err = template.restore(&record).unwrap_err().to_string();
    assert!(
        err.contains("its prescribed data differs") && err.contains("'Emissions' is in 'MtC / yr'"),
        "{err}"
    );
}

#[test]
fn a_record_with_other_lags_fails_restore_and_branch_naming_them() {
    let mut lagged = base();
    lagged.with_lag_for("Stock", "Warm");
    let template = lagged.compile().unwrap();
    let record = member_record(&base().compile().unwrap());

    let expected = "The record does not match the template: \
                    its lags are none, the template's 'Stock' for 'Warm'";
    let err = template.restore(&record).unwrap_err().to_string();
    assert_eq!(err, expected);
    let scenario = template.prepare(scenario_data("GtC / yr")).unwrap();
    let err = template
        .branch(&scenario, &Patch::new(), &record)
        .unwrap_err()
        .to_string();
    assert_eq!(err, expected);
}

#[test]
fn a_record_with_another_schema_or_grid_weights_fails_restore_naming_it() {
    let template = base().compile().unwrap();

    let mut schema = base();
    schema.with_schema(crate::schema::VariableSchema::new().variable("Stock", "GtC"));
    let record = member_record(&schema.compile().unwrap());
    let err = template.restore(&record).unwrap_err().to_string();
    assert!(err.ends_with("its schema's 'Stock' differs"), "{err}");

    let mut weighted = base();
    weighted.with_grid_weights(
        crate::component::GridType::FourBox,
        vec![0.4, 0.3, 0.2, 0.1],
    );
    let record = member_record(&weighted.compile().unwrap());
    let err = template.restore(&record).unwrap_err().to_string();
    assert!(
        err.ends_with("its weights for the four_box grid differ"),
        "{err}"
    );
}

/// Counts its own solves, so members that share one instance see each other's steps.
#[derive(Debug, Default, Serialize, Deserialize)]
struct Tally {
    private: bool,
    #[serde(skip)]
    calls: std::sync::atomic::AtomicUsize,
}

#[typetag::serde]
impl Component for Tally {
    fn definitions(&self) -> Vec<VariableDefinition> {
        vec![
            VariableDefinition::scalar_input("Emissions", "GtC / yr"),
            VariableDefinition::scalar_output("Count", "1"),
        ]
    }

    fn solve(&self, _: Time, _: Time, _: &InputState) -> RSCMResult<OutputState> {
        let calls = self
            .calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        Ok(HashMap::from([(
            "Count".into(),
            StateValue::Scalar(calls as FloatValue),
        )]))
    }

    fn member_instance(&self) -> RSCMResult<Option<Arc<dyn Component>>> {
        let calls = self.calls.load(std::sync::atomic::Ordering::Relaxed);
        Ok(self.private.then(|| {
            Arc::new(Tally {
                private: true,
                calls: calls.into(),
            }) as Arc<dyn Component>
        }))
    }
}

#[test]
fn a_replacement_that_needs_its_own_instance_gets_one_per_member() {
    let mut builder = ModelBuilder::new();
    builder
        .with_time_axis(time_axis())
        .with_component(Arc::new(Tally::default()))
        .with_prescribed_collection(scenario_data("GtC / yr"));
    let template = builder.compile().unwrap();
    let scenario = template.prepare(scenario_data("GtC / yr")).unwrap();
    let mut patch = Patch::new();
    patch.with_component(
        "Tally",
        Arc::new(Tally {
            private: true,
            ..Tally::default()
        }),
    );

    let first = run(template.instantiate(&scenario, &patch).unwrap());
    let second = run(template.instantiate(&scenario, &patch).unwrap());
    assert_eq!(first, second);
}

#[test]
fn sharing_history_continues_a_private_instance_as_it_is() {
    let mut builder = ModelBuilder::new();
    builder
        .with_time_axis(time_axis())
        .with_component(Arc::new(Tally {
            private: true,
            ..Tally::default()
        }))
        .with_prescribed_collection(scenario_data("GtC / yr"));
    let template = builder.compile().unwrap();
    let scenario = template.prepare(scenario_data("GtC / yr")).unwrap();
    let scenarios = [scenario.clone(), scenario];
    let patches = [Patch::new()];
    let run = |share_history| {
        let options = EnsembleOptions {
            share_history,
            ..Default::default()
        };
        let output = run_members(
            &template,
            &scenarios,
            Members::Patches(&patches),
            &["Count".to_string()],
            &Pool::new(Some(2)).unwrap(),
            options,
        )
        .unwrap();
        output
            .values
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };

    assert_eq!(run(true), run(false));
}
