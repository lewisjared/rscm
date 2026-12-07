//! Ensembles: every scenario and patch of a template, run on a pool into a dense array.

use crate::component::{Component, InputState, OutputState, VariableDefinition};
use crate::errors::{RSCMError, RSCMResult};
use crate::interpolate::strategies::{InterpolationStrategy, PreviousStrategy};
use crate::model::{
    run_ensemble, run_members, Cancel, EnsembleOptions, Members, ModelBuilder, Parameter,
    ParameterKind, ParameterSpace, Patch, Pool, Scenario, Template,
};
use crate::spatial::ScalarGrid;
use crate::state::{FourBoxSlice, StateValue};
use crate::timeseries::{FloatValue, Time, TimeAxis, Timeseries};
use crate::timeseries_collection::{TimeseriesCollection, TimeseriesData};
use numpy::ndarray::{Array, Array1, Axis};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

/// Adds `rate` times the emissions to its stock each step, failing for a negative rate.
#[derive(Debug, Serialize, Deserialize)]
struct StockGrowth {
    rate: FloatValue,
}

#[typetag::serde]
impl Component for StockGrowth {
    fn definitions(&self) -> Vec<VariableDefinition> {
        vec![
            VariableDefinition::scalar_input("Emissions", "GtC / yr"),
            VariableDefinition::scalar_state("Stock", "GtC"),
        ]
    }

    fn solve(&self, _: Time, _: Time, input_state: &InputState) -> RSCMResult<OutputState> {
        if self.rate < 0.0 {
            return Err(RSCMError::Error("negative rate".into()));
        }
        let stock = input_state.get_scalar_window("Stock").get()
            + self.rate * input_state.get_scalar_window("Emissions").get();
        Ok(HashMap::from([("Stock".into(), StateValue::Scalar(stock))]))
    }
}

/// Warms each box of a four-box state by its own share of `gain` times the stock.
#[derive(Debug, Serialize, Deserialize)]
struct BoxWarming {
    gain: FloatValue,
}

#[typetag::serde]
impl Component for BoxWarming {
    fn definitions(&self) -> Vec<VariableDefinition> {
        vec![
            VariableDefinition::scalar_input("Stock", "GtC"),
            VariableDefinition::four_box_state("Heat", "K"),
        ]
    }

    fn solve(&self, _: Time, _: Time, input_state: &InputState) -> RSCMResult<OutputState> {
        let stock = input_state.get_scalar_window("Stock").get();
        let heat = input_state.get_four_box_window("Heat").get_all();
        let next: [FloatValue; 4] =
            std::array::from_fn(|i| heat[i] + self.gain * stock / (i as FloatValue + 1.3));
        Ok(HashMap::from([(
            "Heat".into(),
            StateValue::FourBox(FourBoxSlice::from_array(next)),
        )]))
    }
}

fn time_axis() -> Arc<TimeAxis> {
    Arc::new(TimeAxis::from_values(Array::range(2000.0, 2010.0, 1.0)))
}

fn scenario_data(scale: FloatValue) -> TimeseriesCollection {
    diverging_data(scale, 0)
}

/// Emissions of `0.5` per step up to step `from`, and of `scale` per step after.
fn diverging_data(scale: FloatValue, from: usize) -> TimeseriesCollection {
    let values: Vec<FloatValue> = (0..10)
        .map(|i| i as FloatValue * if i < from { 0.5 } else { scale })
        .collect();
    let emissions = Timeseries::new(
        Array1::from(values).insert_axis(Axis(1)),
        time_axis(),
        ScalarGrid,
        "GtC / yr".to_string(),
        InterpolationStrategy::from(PreviousStrategy::new(true)),
    );
    let mut collection = TimeseriesCollection::new();
    collection.add_timeseries("Emissions".into(), emissions);
    collection
}

fn template() -> Template {
    let mut builder = ModelBuilder::new();
    builder
        .with_time_axis(time_axis())
        .with_component(Arc::new(StockGrowth { rate: 1.0 }))
        .with_component(Arc::new(BoxWarming { gain: 0.1 }))
        .with_prescribed_collection(scenario_data(0.5))
        .with_initial_values(HashMap::from([("Stock".to_string(), 1.0)]))
        .with_initial_grid_values(HashMap::from([("Heat".to_string(), vec![0.0; 4])]));
    builder.compile().unwrap()
}

fn grow(rate: FloatValue) -> Patch {
    let mut patch = Patch::new();
    patch
        .with_component("StockGrowth", Arc::new(StockGrowth { rate }))
        .with_initial_value("Stock", rate * 3.7);
    patch
}

fn scenarios(template: &Template) -> Vec<Scenario> {
    [0.5, 1.7]
        .into_iter()
        .map(|scale| template.prepare(scenario_data(scale)).unwrap())
        .collect()
}

fn patches() -> Vec<Patch> {
    [0.3, 1.1, 2.9, 0.07, 5.3].into_iter().map(grow).collect()
}

fn outputs() -> Vec<String> {
    vec!["Heat".to_string(), "Stock".to_string()]
}

fn bits(values: impl IntoIterator<Item = FloatValue>) -> Vec<u64> {
    values.into_iter().map(FloatValue::to_bits).collect()
}

/// The outputs of one member made and run in turn, a grid output's global mean taken as users take it.
fn sequential(template: &Template, scenario: &Scenario, patch: &Patch) -> Vec<u64> {
    let mut model = template.instantiate(scenario, patch).unwrap();
    model.try_run().unwrap();
    let collection = model.timeseries();
    let mut values = Vec::new();
    for name in outputs() {
        let column = match collection.get_data(&name).unwrap() {
            TimeseriesData::Scalar(ts) => ts.values().column(0).to_vec(),
            TimeseriesData::FourBox(ts) => ts.aggregate_global().values().column(0).to_vec(),
            TimeseriesData::Hemispheric(ts) => ts.aggregate_global().values().column(0).to_vec(),
        };
        values.extend(column);
    }
    bits(values)
}

#[test]
fn ensemble_values_match_the_instantiate_loop_bitwise() {
    let template = template();
    let scenarios = scenarios(&template);
    let patches = patches();
    let output = run_ensemble(
        &template,
        &scenarios,
        &patches,
        &outputs(),
        &Pool::new(Some(3)).unwrap(),
    )
    .unwrap();

    assert_eq!(output.values.shape(), &[2, 5, 2, 10]);
    assert_eq!(output.units, vec!["K", "GtC"]);
    assert_eq!(output.time, time_axis().values().to_owned());
    assert!(output.errors.is_empty());
    for (s, scenario) in scenarios.iter().enumerate() {
        for (m, patch) in patches.iter().enumerate() {
            let member = output.values.slice(numpy::ndarray::s![s, m, .., ..]);
            assert_eq!(
                bits(member.iter().copied()),
                sequential(&template, scenario, patch),
                "scenario {s}, member {m}"
            );
        }
    }
}

#[test]
fn ensemble_values_do_not_depend_on_the_thread_count() {
    let template = template();
    let scenarios = scenarios(&template);
    let patches = patches();
    let run = |n_threads| {
        let pool = Pool::new(Some(n_threads)).unwrap();
        let output = run_ensemble(&template, &scenarios, &patches, &outputs(), &pool).unwrap();
        bits(output.values.iter().copied())
    };
    assert_eq!(run(1), run(4));
}

#[test]
fn an_unknown_output_fails_before_any_member_runs() {
    let template = template();
    let scenarios = scenarios(&template);
    // A member would fail at run time, so an error here comes from checking the outputs.
    let patches = vec![grow(-1.0)];
    let outputs = vec!["Heat".to_string(), "Stok".to_string()];
    let err = run_ensemble(&template, &scenarios, &patches, &outputs, &Pool::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("'Stok'"), "{err}");
    assert!(err.contains("'Stock'"), "{err}");
    assert!(!err.contains("'Heat'"), "{err}");
}

#[test]
fn a_scenario_from_another_template_fails() {
    let template = template();
    let other = self::template();
    let scenarios = scenarios(&other);
    let err = run_ensemble(
        &template,
        &scenarios,
        &patches(),
        &outputs(),
        &Pool::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("another template"), "{err}");
}

#[test]
fn a_failed_member_leaves_the_others_set() {
    let template = template();
    let scenarios = scenarios(&template);
    let patches = vec![grow(0.3), grow(-1.0), grow(2.9)];
    let output = run_ensemble(
        &template,
        &scenarios[..1],
        &patches,
        &outputs(),
        &Pool::new(Some(2)).unwrap(),
    )
    .unwrap();

    assert_eq!(output.errors.len(), 1);
    let failed = &output.errors[0];
    assert_eq!((failed.scenario, failed.member), (0, 1));
    assert!(failed.error.to_string().contains("negative rate"));
    let member = |m: usize| output.values.slice(numpy::ndarray::s![0, m, .., ..]);
    assert!(member(1).iter().all(|v| v.is_nan()));
    for m in [0, 2] {
        assert_eq!(
            bits(member(m).iter().copied()),
            sequential(&template, &scenarios[0], &patches[m])
        );
    }
}

#[test]
fn an_ensemble_run_until_matches_a_full_run_up_to_its_end() {
    let template = template();
    let scenarios = scenarios(&template);
    let patches = patches();
    let pool = Pool::new(Some(2)).unwrap();
    let full = run_ensemble(&template, &scenarios, &patches, &outputs(), &pool).unwrap();
    let until = run_members(
        &template,
        &scenarios,
        Members::Patches(&patches),
        &outputs(),
        &pool,
        EnsembleOptions {
            end: Some(2004.0),
            ..Default::default()
        },
    )
    .unwrap();

    assert!(until.errors.is_empty());
    let kept = numpy::ndarray::s![.., .., .., ..5];
    assert_eq!(
        bits(until.values.slice(kept).iter().copied()),
        bits(full.values.slice(kept).iter().copied())
    );
    let after = until.values.slice(numpy::ndarray::s![.., .., .., 5..]);
    assert!(after.iter().all(|v| v.is_nan()));
}

fn rate_space() -> ParameterSpace {
    let mut space = ParameterSpace::new();
    space.with_parameter(
        Parameter::new("rate", ParameterKind::Value, 1.0).with_target("StockGrowth", "/rate"),
    );
    space
}

#[test]
fn a_table_of_members_runs_as_their_patches_do() {
    let template = template();
    let scenarios = scenarios(&template);
    let rates = [0.3, 1.1, 2.9];
    let patcher = template.patcher(&rate_space(), &["rate"]).unwrap();
    let patches: Vec<Patch> = rates
        .iter()
        .map(|&r| patcher.patch(&[r]).unwrap())
        .collect();
    let values = Array1::from(rates.to_vec()).insert_axis(Axis(1));
    let pool = Pool::new(Some(2)).unwrap();
    let table = Members::Table {
        patcher: &patcher,
        values: values.view(),
    };
    let lazy = run_members(
        &template,
        &scenarios,
        table,
        &outputs(),
        &pool,
        EnsembleOptions::default(),
    )
    .unwrap();
    let eager = run_ensemble(&template, &scenarios, &patches, &outputs(), &pool).unwrap();
    assert!(lazy.errors.is_empty());
    assert_eq!(
        bits(lazy.values.iter().copied()),
        bits(eager.values.iter().copied())
    );
}

#[test]
fn a_table_of_members_needs_its_own_template() {
    let template = template();
    let other = self::template();
    let patcher = other.patcher(&rate_space(), &["rate"]).unwrap();
    let values = Array1::from(vec![1.0]).insert_axis(Axis(1));
    let table = Members::Table {
        patcher: &patcher,
        values: values.view(),
    };
    let err = run_members(
        &template,
        &scenarios(&template),
        table,
        &outputs(),
        &Pool::default(),
        EnsembleOptions::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("another template"), "{err}");
}

fn share_history() -> EnsembleOptions<'static> {
    EnsembleOptions {
        share_history: true,
        ..Default::default()
    }
}

fn diverging_scenarios(template: &Template, scales: &[FloatValue]) -> Vec<Scenario> {
    scales
        .iter()
        .map(|&scale| template.prepare(diverging_data(scale, 6)).unwrap())
        .collect()
}

#[test]
fn sharing_history_matches_running_each_member_bitwise() {
    let template = template();
    let scenarios = diverging_scenarios(&template, &[0.5, 1.7, 0.2]);
    let patches = patches();
    let output = run_members(
        &template,
        &scenarios,
        Members::Patches(&patches),
        &outputs(),
        &Pool::new(Some(3)).unwrap(),
        share_history(),
    )
    .unwrap();

    assert!(output.errors.is_empty());
    for (s, scenario) in scenarios.iter().enumerate() {
        for (m, patch) in patches.iter().enumerate() {
            let member = output.values.slice(numpy::ndarray::s![s, m, .., ..]);
            assert_eq!(
                bits(member.iter().copied()),
                sequential(&template, scenario, patch),
                "scenario {s}, member {m}"
            );
        }
    }
}

#[test]
fn sharing_history_of_a_table_up_to_an_end_matches_running_each_member() {
    let template = template();
    let scenarios = diverging_scenarios(&template, &[0.5, 1.7, 0.2]);
    let patcher = template.patcher(&rate_space(), &["rate"]).unwrap();
    let values = Array1::from(vec![0.3, 1.1, 2.9]).insert_axis(Axis(1));
    let table = Members::Table {
        patcher: &patcher,
        values: values.view(),
    };
    let pool = Pool::new(Some(2)).unwrap();
    let run = |share_history, end| {
        let options = EnsembleOptions {
            end,
            share_history,
            cancel: None,
        };
        run_members(&template, &scenarios, table, &outputs(), &pool, options).unwrap()
    };

    for end in [None, Some(2004.0), Some(2007.0)] {
        let shared = run(true, end);
        assert!(shared.errors.is_empty());
        assert_eq!(
            bits(shared.values.iter().copied()),
            bits(run(false, end).values.iter().copied()),
            "end {end:?}"
        );
    }
}

#[test]
fn sharing_history_fails_every_scenario_of_a_member_failing_in_the_shared_steps() {
    let template = template();
    let scenarios = diverging_scenarios(&template, &[0.5, 1.7]);
    let patches = vec![grow(0.3), grow(-1.0)];
    let output = run_members(
        &template,
        &scenarios,
        Members::Patches(&patches),
        &outputs(),
        &Pool::new(Some(2)).unwrap(),
        share_history(),
    )
    .unwrap();

    let failed: Vec<(usize, usize)> = output
        .errors
        .iter()
        .map(|e| (e.scenario, e.member))
        .collect();
    assert_eq!(failed, vec![(0, 1), (1, 1)]);
    for error in &output.errors {
        assert!(error.error.to_string().contains("negative rate"));
    }
    for s in 0..2 {
        let failed = output.values.slice(numpy::ndarray::s![s, 1, .., ..]);
        assert!(failed.iter().all(|v| v.is_nan()));
        let member = output.values.slice(numpy::ndarray::s![s, 0, .., ..]);
        assert_eq!(
            bits(member.iter().copied()),
            sequential(&template, &scenarios[s], &patches[0])
        );
    }
}

#[test]
fn a_cancelled_ensemble_fails_every_member() {
    let template = template();
    // Scenarios that agree on their first steps, so sharing history runs them once.
    let scenarios = diverging_scenarios(&template, &[1.0, 2.0]);
    let patches = patches();
    let cancel = Cancel::default();
    cancel.cancel();
    for share_history in [false, true] {
        let output = run_members(
            &template,
            &scenarios,
            Members::Patches(&patches),
            &outputs(),
            &Pool::new(Some(2)).unwrap(),
            EnsembleOptions {
                share_history,
                cancel: Some(&cancel),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(output.errors.len(), scenarios.len() * patches.len());
        assert!(output
            .errors
            .iter()
            .all(|e| matches!(e.error, RSCMError::Cancelled)));
    }
}
