//! Parallel build and run tests.

use super::aggregate_execution::FailingForcing;
use super::basic::get_emissions;
use crate::errors::RSCMError;
use crate::example_components::{TestComponent, TestComponentParameters};
use crate::model::{build_models, run_models, Cancel, Model, ModelBuilder, Pool};
use crate::schema::VariableSchema;
use crate::timeseries::{FloatValue, TimeAxis};
use numpy::array;
use numpy::ndarray::Array;
use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

fn builder(conversion_factor: FloatValue) -> ModelBuilder {
    let mut builder = ModelBuilder::new();
    builder
        .with_time_axis(TimeAxis::from_values(Array::range(2020.0, 2030.0, 1.0)))
        .with_component(Arc::new(TestComponent::from_parameters(
            TestComponentParameters { conversion_factor },
        )))
        .with_prescribed_variable("Emissions|CO2", get_emissions());
    builder
}

fn concentration_bits(model: &Model) -> Vec<u64> {
    model
        .timeseries()
        .get_data("Atmospheric Concentrations|CO2")
        .and_then(|data| data.as_scalar())
        .unwrap()
        .values()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn parallel_runs_match_serial_runs() {
    let builders: Vec<_> = (1..=16).map(|i| builder(0.1 * i as FloatValue)).collect();
    let mut models: Vec<Model> = build_models(&builders)
        .into_iter()
        .map(Result::unwrap)
        .collect();
    assert!(run_models(&mut models, None).iter().all(Result::is_ok));

    for (builder, model) in builders.iter().zip(&models) {
        let mut serial = builder.build().unwrap();
        serial.run();
        assert!(model.finished());
        assert_eq!(concentration_bits(model), concentration_bits(&serial));
    }
}

#[test]
fn a_failed_run_leaves_the_others_finished() {
    let mut failing = ModelBuilder::new();
    failing
        .with_time_axis(TimeAxis::from_values(array![2020.0, 2021.0]))
        .with_component(Arc::new(FailingForcing));
    let mut models = [
        builder(0.5).build().unwrap(),
        failing.build().unwrap(),
        builder(0.5).build().unwrap(),
    ];
    let mut refs: Vec<&mut Model> = models.iter_mut().collect();

    let results = run_models(&mut refs, None);

    assert!(results[0].is_ok() && results[2].is_ok());
    assert!(results[1]
        .as_ref()
        .unwrap_err()
        .to_string()
        .contains("forcing unavailable"));
    assert!(models[0].finished() && models[2].finished());
}

#[test]
fn build_errors_keep_their_position() {
    let mut wrong_units = builder(0.5);
    wrong_units.with_schema(
        VariableSchema::new()
            .variable("Emissions|CO2", "GtC / yr")
            .variable("Atmospheric Concentrations|CO2", "GtC"),
    );
    let builders = [builder(0.5), wrong_units];

    let results = build_models(&builders);

    assert!(results[0].is_ok());
    assert!(results[1].is_err());
}

#[test]
fn a_pool_is_reused_across_calls() {
    let pool = Pool::new(Some(3)).unwrap();
    let thread_ids = |pool: &Pool| {
        pool.install(|| {
            (0..64)
                .into_par_iter()
                .map(|_| {
                    thread::sleep(Duration::from_millis(1));
                    thread::current().id()
                })
                .collect::<Vec<_>>()
        })
    };
    // Thread ids are never reused, so a rebuilt pool would add new ones.
    let ids: HashSet<_> = thread_ids(&pool)
        .into_iter()
        .chain(thread_ids(&pool.clone()))
        .collect();

    assert!(ids.len() <= 3);
    assert_eq!(pool.n_threads(), 3);
    assert_eq!(pool.install(rayon::current_num_threads), 3);
}

#[test]
fn a_pool_needs_at_least_one_thread() {
    assert!(Pool::new(Some(0))
        .unwrap_err()
        .to_string()
        .contains("at least 1"));
}

#[test]
fn a_cancelled_run_stops_every_model_before_its_next_step() {
    let mut models = [builder(0.5).build().unwrap(), builder(0.7).build().unwrap()];
    let cancel = Cancel::default();
    cancel.cancel();

    let results = run_models(&mut models, Some(&cancel));

    assert!(results
        .iter()
        .all(|r| matches!(r, Err(RSCMError::Cancelled))));
    assert!(models.iter().all(|m| m.current_time() == 2020.0));
}

#[test]
fn a_stopped_model_carries_on_to_the_same_values() {
    let mut stopped = builder(0.5).build().unwrap();
    let mut steps = 0;
    let result = stopped.try_run_or_stop(None, || {
        steps += 1;
        steps > 4
    });
    assert!(matches!(result, Err(RSCMError::Cancelled)));
    assert_eq!(stopped.current_time(), 2024.0);

    stopped.try_run().unwrap();
    let mut whole = builder(0.5).build().unwrap();
    whole.run();
    assert_eq!(concentration_bits(&stopped), concentration_bits(&whole));
}
