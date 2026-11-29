//! A patched two-layer member runs bitwise as one built with the parameter's value.

use std::collections::HashMap;
use std::sync::Arc;

use numpy::ndarray::{Array, Array1, Axis};
use rscm_core::interpolate::strategies::{InterpolationStrategy, LinearSplineStrategy};
use rscm_core::model::{Model, ModelBuilder, Parameter, ParameterKind, ParameterSpace};
use rscm_core::spatial::ScalarGrid;
use rscm_core::timeseries::{FloatValue, TimeAxis, Timeseries};
use rscm_core::timeseries_collection::{TimeseriesCollection, TimeseriesData};
use rscm_two_layer::{TwoLayer, TwoLayerParameters};

fn parameters(lambda0: FloatValue) -> TwoLayerParameters {
    TwoLayerParameters {
        lambda0,
        a: 0.0,
        deep_ocean_efficacy: 1.2,
        ocean_heat_transfer: 0.7,
        heat_capacity_surface: 8.0,
        heat_capacity_deep: 100.0,
    }
}

fn time_axis() -> Arc<TimeAxis> {
    Arc::new(TimeAxis::from_values(Array::range(1850.0, 1900.0, 1.0)))
}

fn erf() -> TimeseriesCollection {
    let values: Vec<FloatValue> = (0..50).map(|i| 0.05 * i as FloatValue).collect();
    let mut collection = TimeseriesCollection::new();
    collection.add_timeseries(
        "Effective Radiative Forcing".into(),
        Timeseries::new(
            Array1::from(values).insert_axis(Axis(1)),
            time_axis(),
            ScalarGrid,
            "W/m^2".to_string(),
            InterpolationStrategy::from(LinearSplineStrategy::new(true)),
        ),
    );
    collection
}

fn builder(lambda0: FloatValue) -> ModelBuilder {
    let mut builder = ModelBuilder::new();
    builder
        .with_time_axis(time_axis())
        .with_component(Arc::new(
            TwoLayer::from_parameters(parameters(lambda0)).unwrap(),
        ))
        .with_prescribed_collection(erf())
        .with_initial_values(HashMap::from([
            ("Surface Air Temperature Change".to_string(), 0.0),
            ("Ocean Temperature|Layer 2".to_string(), 0.0),
        ]));
    builder
}

fn bits(mut model: Model) -> Vec<(String, Vec<u64>)> {
    model.run();
    model
        .timeseries()
        .iter()
        .map(|item| {
            let TimeseriesData::Scalar(ts) = &item.data else {
                unreachable!("the two-layer model is scalar")
            };
            let values = ts.values().iter().map(|v| v.to_bits()).collect();
            (item.name.clone(), values)
        })
        .collect()
}

#[test]
fn patching_lambda0_matches_building_with_it_bitwise() {
    let template = builder(1.0).compile().unwrap();
    let scenario = template.prepare(erf()).unwrap();
    let mut space = ParameterSpace::new();
    space.with_parameter(
        Parameter::new("lambda0", ParameterKind::Value, 1.0)
            .with_target("TwoLayer", "/parameters/lambda0"),
    );

    let patch = template.patch(&space, &[("lambda0", 1.4)]).unwrap();
    let patched = bits(template.instantiate(&scenario, &patch).unwrap());

    assert_ne!(patched, bits(builder(1.0).build().unwrap()));
    assert_eq!(patched, bits(builder(1.4).build().unwrap()));
}
