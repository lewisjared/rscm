//! A member's NitrateCloudForcing sets its own nitrate pattern from the prescribed scenario,
//! so a patched parameter changes it with no step outside the template.

use std::sync::Arc;

use numpy::ndarray::{Array, Array2};
use rscm_core::component::{Component, GridType, VariableRole};
use rscm_core::interpolate::strategies::{InterpolationStrategy, LinearSplineStrategy};
use rscm_core::model::{ModelBuilder, Parameter, ParameterKind, ParameterSpace, Patch};
use rscm_core::names::NORMALISED_ERF_AEROSOLS_DIRECT_EFFECT_NO3;
use rscm_core::spatial::{FourBoxGrid, ScalarGrid};
use rscm_core::timeseries::{FloatValue, GridTimeseries, Time, TimeAxis, Timeseries};
use rscm_core::timeseries_collection::TimeseriesCollection;
use rscm_magicc::forcing::{Drivers, NitrateCloudForcing};
use rscm_magicc::parameters::{
    CloudAlbedoParameters, CloudSpecies, ForcingTarget, NitrateCloudForcingParameters,
    NitrateParameters,
};

const FIRST: Time = 2000.0;
const LAST: Time = 2010.0;
const PATTERN_YEAR: Time = 2005.0;

fn emissions(name: &str, t: Time) -> FloatValue {
    let base = if name.contains("Biosphere") { 1.0 } else { 2.0 };
    let slope = if name.contains("NH3") { 0.3 } else { 0.1 };
    base + slope * (t - FIRST)
}

fn optical_thickness(name: &str, t: Time) -> [FloatValue; 4] {
    let base = if name.contains("Natural") || name.contains("Sea Salt") {
        0.5
    } else {
        1.0 + 0.05 * (t - FIRST)
    };
    [base, base * 1.5, base * 0.5, base]
}

fn parameters(lambda_so2: FloatValue) -> NitrateCloudForcingParameters {
    let target = |target| {
        Some(ForcingTarget {
            target,
            reference_year: 2008.0,
        })
    };
    NitrateCloudForcingParameters {
        nitrate: NitrateParameters {
            lambda_so2,
            efficacy_pattern_year: Some(PATTERN_YEAR),
            harmonisation: target(-0.05),
            ..Default::default()
        },
        cloud_albedo: CloudAlbedoParameters {
            switch_years: CloudSpecies {
                nitrate: 2004.0,
                bc: 2005.0,
                oc: 2005.0,
                sox: 2005.0,
                sea_salt: 2005.0,
            },
            pattern_year: 2003.0,
            harmonisation: target(-0.8),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn component(lambda_so2: FloatValue) -> NitrateCloudForcing {
    NitrateCloudForcing::from_parameters(parameters(lambda_so2)).unwrap()
}

fn scenario(component: &NitrateCloudForcing, axis: &Arc<TimeAxis>) -> TimeseriesCollection {
    let years: Vec<Time> = axis.values().to_vec();
    let linear = || InterpolationStrategy::from(LinearSplineStrategy::new(true));
    let mut collection = TimeseriesCollection::new();
    for d in component.definitions() {
        if d.role != VariableRole::Input {
            continue;
        }
        let rows: Vec<[FloatValue; 4]> = years
            .iter()
            .map(|&t| match d.grid {
                GridType::FourBox => optical_thickness(&d.name, t),
                _ => [emissions(&d.name, t); 4],
            })
            .collect();
        if d.grid == GridType::FourBox {
            let values = Array2::from_shape_fn((rows.len(), 4), |(i, j)| rows[i][j]);
            let series = GridTimeseries::new(
                values,
                axis.clone(),
                FourBoxGrid::magicc_standard(),
                d.unit.clone(),
                linear(),
            );
            collection.set_data(d.name.clone(), series);
        } else {
            let values = Array2::from_shape_fn((rows.len(), 1), |(i, _)| rows[i][0]);
            let series =
                Timeseries::new(values, axis.clone(), ScalarGrid, d.unit.clone(), linear());
            collection.set_data(d.name.clone(), series);
        }
    }
    collection
}

fn expected_pattern(component: &NitrateCloudForcing) -> [FloatValue; 4] {
    let emissions = |name: &str, t: Time| Ok(emissions(name, t));
    let optical_thickness = |name: &str, t: Time| Ok(optical_thickness(name, t));
    let drivers = Drivers {
        emissions: &emissions,
        optical_thickness: &optical_thickness,
        first: FIRST,
        last: LAST,
    };
    component.nitrate_pattern(&drivers, PATTERN_YEAR).unwrap()
}

#[test]
fn a_patched_parameter_changes_the_nitrate_pattern() {
    let axis = Arc::new(TimeAxis::from_values(Array::range(FIRST, LAST + 1.0, 1.0)));
    let template = {
        let mut builder = ModelBuilder::new();
        builder
            .with_time_axis(axis.clone())
            .with_component(Arc::new(component(1.6)))
            .with_prescribed_collection(scenario(&component(1.6), &axis));
        builder.compile().unwrap()
    };
    let scenario = template.prepare(scenario(&component(1.6), &axis)).unwrap();
    let mut space = ParameterSpace::new();
    space.with_parameter(
        Parameter::new("lambda_so2", ParameterKind::Value, 1.6)
            .with_target("NitrateCloudForcing", "/parameters/nitrate/lambda_so2"),
    );

    let pattern = |patch: &Patch| {
        let mut model = template.instantiate(&scenario, patch).unwrap();
        let first = boxes(&model, 0);
        model.run();
        assert_eq!(boxes(&model, axis.len() - 1), first);
        first
    };
    let configured = pattern(&Patch::new());
    let patched = pattern(&template.patch(&space, &[("lambda_so2", 3.2)]).unwrap());
    assert_eq!(configured, expected_pattern(&component(1.6)));
    assert_eq!(patched, expected_pattern(&component(3.2)));
    assert_ne!(patched, configured);
}

fn boxes(model: &rscm_core::model::Model, index: usize) -> [FloatValue; 4] {
    let values = model
        .timeseries()
        .get_data(NORMALISED_ERF_AEROSOLS_DIRECT_EFFECT_NO3)
        .and_then(|data| data.as_four_box())
        .and_then(|ts| ts.at_time_index(index))
        .unwrap();
    [values[0], values[1], values[2], values[3]]
}
