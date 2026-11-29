//! One parameter patches ClimateUDEB's and ForcingAggregation's equilibrium climate sensitivity.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use numpy::ndarray::Array;
use rscm_core::component::{Component, GridType};
use rscm_core::model::{ModelBuilder, Parameter, ParameterKind, ParameterSpace, PrescribedLayout};
use rscm_core::names::{
    EQUILIBRIUM_CLIMATE_SENSITIVITY, ERF_2XCO2, SURFACE_AIR_TEMPERATURE_CHANGE,
};
use rscm_core::timeseries::{FloatValue, TimeAxis};
use rscm_magicc::climate::ClimateUDEB;
use rscm_magicc::forcing::ForcingAggregation;
use rscm_magicc::parameters::{
    ClimateUDEBParameters, EfficacyClimate, ForcingAggregationParameters,
};
use serde_json::Value;

fn climate(ecs: FloatValue) -> ClimateUDEB {
    ClimateUDEB::from_parameters(ClimateUDEBParameters {
        ecs,
        ..Default::default()
    })
    .unwrap()
}

fn aggregation(ecs: FloatValue) -> ForcingAggregation {
    ForcingAggregation::from_parameters(ForcingAggregationParameters {
        climate: Some(EfficacyClimate {
            ecs,
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap()
}

fn serialised(component: &dyn Component) -> Value {
    serde_json::to_value(component).unwrap()
}

#[test]
fn patching_ecs_matches_rebuilding_both_components() {
    let mut layout = PrescribedLayout::new();
    layout.with_variable(ERF_2XCO2, "W/m^2", GridType::Scalar);
    let mut builder = ModelBuilder::new();
    builder
        .with_time_axis(Arc::new(TimeAxis::from_values(Array::range(
            1850.0, 1860.0, 1.0,
        ))))
        .with_component(Arc::new(climate(3.0)))
        .with_component(Arc::new(aggregation(3.0)))
        .with_lag(EQUILIBRIUM_CLIMATE_SENSITIVITY)
        .with_prescribed_layout(layout)
        .with_initial_grid_values(HashMap::from([(
            SURFACE_AIR_TEMPERATURE_CHANGE.to_string(),
            vec![0.0; 4],
        )]));
    let template = builder.compile().unwrap();
    let mut space = ParameterSpace::new();
    space.with_parameter(
        Parameter::new("ecs", ParameterKind::Value, 3.0)
            .with_target("ClimateUDEB", "/parameters/ecs")
            .with_target("ForcingAggregation", "/parameters/climate/ecs"),
    );

    let patch = template.patch(&space, &[("ecs", 4.5)]).unwrap();
    let patched = |label: &str| serialised(patch.component(label).unwrap().as_ref());
    assert_eq!(patched("ClimateUDEB"), serialised(&climate(4.5)));
    assert_eq!(patched("ForcingAggregation"), serialised(&aggregation(4.5)));
    assert_ne!(patched("ClimateUDEB"), serialised(&climate(3.0)));

    let repeats = 1000;
    let start = Instant::now();
    for _ in 0..repeats {
        template.patch(&space, &[("ecs", 4.5)]).unwrap();
    }
    eprintln!(
        "Template::patch of ecs: {:?} per call",
        start.elapsed() / repeats
    );
}
