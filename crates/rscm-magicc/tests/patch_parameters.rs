//! One parameter patches ClimateUDEB's and ForcingAggregation's equilibrium climate sensitivity,
//! with what ClimateUDEB derives from it, and an integral value patches N2OChemistry's
//! integer stratospheric delay.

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
use rscm_magicc::chemistry::N2OChemistry;
use rscm_magicc::climate::ClimateUDEB;
use rscm_magicc::forcing::ForcingAggregation;
use rscm_magicc::parameters::{
    ClimateUDEBParameters, EfficacyClimate, ForcingAggregationParameters, N2OChemistryParameters,
    SubannualForcing,
};
use serde_json::Value;

fn climate(ecs: FloatValue) -> ClimateUDEB {
    ClimateUDEB::from_parameters(ClimateUDEBParameters {
        ecs,
        ..Default::default()
    })
    .unwrap()
}

/// Climate with volcanic-like forcing whose pattern and internal efficacy it derives.
fn volcanic_climate(ecs: FloatValue) -> ClimateUDEB {
    ClimateUDEB::from_parameters(ClimateUDEBParameters {
        ecs,
        subannual_forcing: Some(SubannualForcing {
            start: 1850.0,
            values: vec![[-1.0, -0.5, -2.0, -0.3]; 120],
            scale: 1.0,
            regional_pattern: None,
            regional_pattern_years: Some([1850.0, 1859.0]),
            efficacy: 1.0,
            internal_efficacy: None,
            initial_erf_2xco2: 3.71,
        }),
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

#[test]
fn patching_ecs_derives_the_subannual_internal_efficacy_again() {
    let mut builder = ModelBuilder::new();
    builder
        .with_time_axis(Arc::new(TimeAxis::from_values(Array::range(
            1850.0, 1860.0, 1.0,
        ))))
        .with_component(Arc::new(volcanic_climate(3.0)))
        .with_missing_prescribed_allowed()
        .with_initial_grid_values(HashMap::from([(
            SURFACE_AIR_TEMPERATURE_CHANGE.to_string(),
            vec![0.0; 4],
        )]));
    let template = builder.compile().unwrap();
    let mut space = ParameterSpace::new();
    space.with_parameter(
        Parameter::new("ecs", ParameterKind::Value, 3.0)
            .with_target("ClimateUDEB", "/parameters/ecs"),
    );

    let patch = template.patch(&space, &[("ecs", 4.5)]).unwrap();
    let patched = serialised(patch.component("ClimateUDEB").unwrap().as_ref());
    assert_eq!(patched, serialised(&volcanic_climate(4.5)));
    let derived = |climate: &ClimateUDEB| climate.subannual_forcing().unwrap().internal_efficacy;
    let rebuilt: ClimateUDEB = serde_json::from_value(patched).unwrap();
    assert_eq!(derived(&rebuilt), derived(&volcanic_climate(4.5)));
    assert_ne!(derived(&rebuilt), derived(&volcanic_climate(3.0)));
}

fn n2o_template() -> rscm_core::model::Template {
    let mut builder = ModelBuilder::new();
    builder
        .with_time_axis(Arc::new(TimeAxis::from_values(Array::range(
            1850.0, 1860.0, 1.0,
        ))))
        .with_component(Arc::new(N2OChemistry::new()))
        .with_missing_prescribed_allowed()
        .with_initial_values(HashMap::from([(
            "Atmospheric Concentrations|N2O".to_string(),
            270.0,
        )]));
    builder.compile().unwrap()
}

fn delay_space() -> ParameterSpace {
    let mut space = ParameterSpace::new();
    space.with_parameter(
        Parameter::new("delay", ParameterKind::Value, 1.0)
            .with_target("N2OChemistry", "/parameters/stratospheric_delay"),
    );
    space
}

#[test]
fn an_integral_value_patches_an_integer_field() {
    let patch = n2o_template()
        .patch(&delay_space(), &[("delay", 3.0)])
        .unwrap();
    let expected = N2OChemistry::from_parameters(N2OChemistryParameters {
        stratospheric_delay: 3,
        ..Default::default()
    });
    let patched = patch.component("N2OChemistry").unwrap();
    assert_eq!(serialised(patched.as_ref()), serialised(&expected));
}

#[test]
fn a_fractional_value_for_an_integer_field_errors() {
    let err = n2o_template()
        .patch(&delay_space(), &[("delay", 2.5)])
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("'delay'") && err.contains("an integer, not 2.5"),
        "{err}"
    );
}
