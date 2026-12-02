//! Patching template components through a parameter space.

use crate::component::{Component, InputState, OutputState, VariableDefinition, VariableRole};
use crate::errors::RSCMResult;
use crate::interpolate::strategies::{InterpolationStrategy, PreviousStrategy};
use crate::model::{
    Model, ModelBuilder, Parameter, ParameterKind, ParameterSpace, Patch, Template,
};
use crate::spatial::ScalarGrid;
use crate::state::StateValue;
use crate::timeseries::{FloatValue, Time, TimeAxis, Timeseries};
use crate::timeseries_collection::{TimeseriesCollection, TimeseriesData};
use numpy::ndarray::{Array, Array1, Axis};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct Rates {
    #[serde(with = "crate::non_finite")]
    gain: FloatValue,
    #[serde(with = "crate::non_finite")]
    offset: FloatValue,
}

/// Adds `gain` times the emissions plus `offset` to its stock each step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Accrue {
    rates: Rates,
    stock: String,
}

#[typetag::serde]
impl Component for Accrue {
    fn definitions(&self) -> Vec<VariableDefinition> {
        vec![
            VariableDefinition::scalar_input("Emissions", "GtC / yr"),
            VariableDefinition::new(&self.stock, "GtC", VariableRole::State),
        ]
    }

    fn solve(&self, _: Time, _: Time, input_state: &InputState) -> RSCMResult<OutputState> {
        let stock = input_state.get_scalar_window(&self.stock).get()
            + self.rates.gain * input_state.get_scalar_window("Emissions").get()
            + self.rates.offset;
        Ok(HashMap::from([(
            self.stock.clone(),
            StateValue::Scalar(stock),
        )]))
    }
}

fn accrue(stock: &str, gain: FloatValue, offset: FloatValue) -> Arc<Accrue> {
    Arc::new(Accrue {
        rates: Rates { gain, offset },
        stock: stock.into(),
    })
}

fn time_axis() -> Arc<TimeAxis> {
    Arc::new(TimeAxis::from_values(Array::range(2000.0, 2010.0, 1.0)))
}

fn scenario_data() -> TimeseriesCollection {
    let values: Vec<FloatValue> = (0..10).map(|i| i as FloatValue * 0.5).collect();
    let mut collection = TimeseriesCollection::new();
    collection.add_timeseries(
        "Emissions".into(),
        Timeseries::new(
            Array1::from(values).insert_axis(Axis(1)),
            time_axis(),
            ScalarGrid,
            "GtC / yr".to_string(),
            InterpolationStrategy::from(PreviousStrategy::new(true)),
        ),
    );
    collection
}

fn builder(fast: Arc<Accrue>, slow: Arc<Accrue>) -> ModelBuilder {
    let mut builder = ModelBuilder::new();
    builder
        .with_time_axis(time_axis())
        .with_component_as("Fast", fast)
        .with_component_as("Slow", slow)
        .with_prescribed_collection(scenario_data())
        .with_initial_values(HashMap::from([
            ("Fast Stock".to_string(), 0.0),
            ("Slow Stock".to_string(), 0.0),
        ]));
    builder
}

fn template() -> Template {
    builder(
        accrue("Fast Stock", 2.0, 0.0),
        accrue("Slow Stock", 0.5, 0.0),
    )
    .compile()
    .unwrap()
}

fn space() -> ParameterSpace {
    let mut space = ParameterSpace::new();
    space
        .with_parameter(
            Parameter::new("gain", ParameterKind::Value, 2.0).with_target("Fast", "/rates/gain"),
        )
        .with_parameter(
            Parameter::new("offset", ParameterKind::Value, 0.0)
                .with_target("Fast", "/rates/offset")
                .with_target("Slow", "/rates/offset"),
        )
        .with_parameter(
            Parameter::new("scenario", ParameterKind::Scenario, 0.0)
                .with_target("Fast", "/rates/gain"),
        )
        .with_parameter(
            Parameter::new("label", ParameterKind::Value, 0.0).with_target("Fast", "/stock"),
        )
        .with_parameter(
            Parameter::new("missing", ParameterKind::Value, 0.0).with_target("Fast", "/rates/rate"),
        )
        .with_parameter(
            Parameter::new("stranger", ParameterKind::Value, 0.0)
                .with_target("Nobody", "/rates/gain"),
        )
        .with_parameter(
            Parameter::new("start", ParameterKind::Value, 0.0)
                .with_initial_value("Fast Stock")
                .with_target("Fast", "/rates/offset"),
        )
        .with_parameter(
            Parameter::new("nowhere", ParameterKind::Value, 0.0).with_initial_value("Fast Stok"),
        );
    space
}

fn bits(mut model: Model) -> Vec<(String, Vec<u64>)> {
    model.run();
    model
        .timeseries()
        .iter()
        .map(|item| {
            let TimeseriesData::Scalar(ts) = &item.data else {
                unreachable!("every variable is scalar")
            };
            let values = ts.values().iter().map(|v| v.to_bits()).collect();
            (item.name.clone(), values)
        })
        .collect()
}

fn error(values: &[(&str, FloatValue)]) -> String {
    template().patch(&space(), values).unwrap_err().to_string()
}

#[test]
fn parameters_patch_members_as_if_built_with_the_values() {
    let template = template();
    let scenario = template.prepare(scenario_data()).unwrap();
    let patch = template
        .patch(&space(), &[("gain", 3.0), ("offset", 0.25)])
        .unwrap();

    let built = builder(
        accrue("Fast Stock", 3.0, 0.25),
        accrue("Slow Stock", 0.5, 0.25),
    )
    .build()
    .unwrap();
    let unpatched = template.instantiate(&scenario, &Patch::new()).unwrap();
    let expected = bits(built);
    assert_ne!(bits(unpatched), expected);
    assert_eq!(
        bits(template.instantiate(&scenario, &patch).unwrap()),
        expected
    );
}

#[test]
fn no_values_make_an_empty_patch() {
    assert!(template().patch(&space(), &[]).unwrap().is_empty());
}

#[test]
fn non_finite_values_reach_the_component() {
    let template = template();
    let scenario = template.prepare(scenario_data()).unwrap();
    let patch = template
        .patch(&space(), &[("gain", FloatValue::NAN)])
        .unwrap();
    let mut model = template.instantiate(&scenario, &patch).unwrap();
    model.run();
    let stock = model.timeseries().get_data("Fast Stock").unwrap();
    let TimeseriesData::Scalar(ts) = stock else {
        unreachable!()
    };
    assert!(ts.values()[[2, 0]].is_nan());
}

#[test]
fn an_unknown_parameter_errors_with_close_names() {
    let err = error(&[("gains", 1.0)]);
    assert!(err.contains("'gains'") && err.contains("gain"), "{err}");
}

#[test]
fn a_parameter_given_twice_errors() {
    let err = error(&[("gain", 1.0), ("gain", 2.0)]);
    assert!(
        err.contains("'gain'") && err.contains("more than once"),
        "{err}"
    );
}

#[test]
fn a_parameter_of_another_kind_errors() {
    let err = error(&[("scenario", 1.0)]);
    assert!(
        err.contains("'scenario'") && err.contains("Scenario"),
        "{err}"
    );
}

#[test]
fn a_pointer_that_does_not_resolve_errors() {
    let err = error(&[("missing", 1.0)]);
    assert!(
        err.contains("'missing'") && err.contains("/rates/rate") && err.contains("not resolve"),
        "{err}"
    );
}

#[test]
fn a_non_numeric_target_errors() {
    let err = error(&[("label", 1.0)]);
    assert!(
        err.contains("'label'") && err.contains("/stock") && err.contains("not a number"),
        "{err}"
    );
}

#[test]
fn an_unknown_component_errors() {
    let err = error(&[("stranger", 1.0)]);
    assert!(
        err.contains("'Nobody'") && err.contains("Fast, Slow"),
        "{err}"
    );
}

#[test]
fn a_parameter_with_no_targets_errors() {
    let mut space = space();
    space.with_parameter(Parameter::new("idle", ParameterKind::Value, 0.0));
    let err = template().patch(&space, &[("idle", 1.0)]).unwrap_err();
    assert_eq!(
        err.to_string(),
        "Parameter 'idle' has no targets, so a patch cannot set it"
    );
}

#[test]
fn initial_values_patch_members_as_a_hand_built_patch_does() {
    let template = template();
    let scenario = template.prepare(scenario_data()).unwrap();
    let patch = template.patch(&space(), &[("start", 1.5)]).unwrap();

    let mut expected = Patch::new();
    expected
        .with_initial_value("Fast Stock", 1.5)
        .with_component("Fast", accrue("Fast Stock", 2.0, 1.5));
    let expected = bits(template.instantiate(&scenario, &expected).unwrap());
    assert_ne!(
        bits(template.instantiate(&scenario, &Patch::new()).unwrap()),
        expected
    );
    assert_eq!(
        bits(template.instantiate(&scenario, &patch).unwrap()),
        expected
    );
}

#[test]
fn initial_values_take_the_unit_the_builder_gives() {
    let in_units = |stock: FloatValue| {
        let mut builder = builder(
            accrue("Fast Stock", 2.0, 0.0),
            accrue("Slow Stock", 0.5, 0.0),
        );
        builder.with_initial_values_in_units(HashMap::from([(
            "Fast Stock".to_string(),
            (stock, "MtC".to_string()),
        )]));
        builder
    };
    let mut space = ParameterSpace::new();
    space.with_parameter(
        Parameter::new("start", ParameterKind::Value, 0.0).with_initial_value("Fast Stock"),
    );
    let template = in_units(0.0).compile().unwrap();
    let scenario = template.prepare(scenario_data()).unwrap();
    let patch = template.patch(&space, &[("start", 1500.0)]).unwrap();
    assert_eq!(
        bits(template.instantiate(&scenario, &patch).unwrap()),
        bits(in_units(1500.0).build().unwrap())
    );
}

#[test]
fn an_initial_value_of_an_unknown_variable_errors() {
    let err = error(&[("nowhere", 1.0)]);
    assert!(
        err.contains("'nowhere'")
            && err.contains("'Fast Stok'")
            && err.contains("not a model variable")
            && err.contains("Fast Stock"),
        "{err}"
    );
}

#[test]
fn a_parameter_space_round_trips_through_json() {
    let space = space();
    let json = serde_json::to_string(&space).unwrap();
    assert_eq!(
        serde_json::from_str::<ParameterSpace>(&json).unwrap(),
        space
    );
}

#[test]
fn a_patcher_patches_as_template_patch_does() {
    let template = template();
    let scenario = template.prepare(scenario_data()).unwrap();
    let patcher = template.patcher(&space(), &["offset", "gain"]).unwrap();
    assert_eq!(patcher.names(), ["offset", "gain"]);
    for (gain, offset) in [(3.0, 0.25), (0.7, -1.5)] {
        let reused = patcher.patch(&[offset, gain]).unwrap();
        let direct = template
            .patch(&space(), &[("gain", gain), ("offset", offset)])
            .unwrap();
        assert_eq!(
            bits(template.instantiate(&scenario, &reused).unwrap()),
            bits(template.instantiate(&scenario, &direct).unwrap())
        );
    }
}

#[test]
fn a_patcher_checks_its_names_once_and_its_values_per_patch() {
    let template = template();
    let err = template
        .patcher(&space(), &["gain", "missing"])
        .unwrap_err()
        .to_string();
    assert!(err.contains("'/rates/rate'"), "{err}");

    let patcher = template.patcher(&space(), &["gain"]).unwrap();
    let err = patcher.patch(&[1.0, 2.0]).unwrap_err().to_string();
    assert!(err.contains("Expected 1 parameter values, got 2"), "{err}");
}
