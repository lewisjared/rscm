//! Physical constants from FaIR's `constants.py` and `earth_params.py`.

use rscm_core::component::{InputState, VariableDefinition};
use rscm_core::names::{EFFICACY_ADJUSTED_ERF, ERF, SURFACE_AIR_TEMPERATURE_CHANGE};
use rscm_core::timeseries::FloatValue;

/// Radius of the Earth (m).
pub const EARTH_RADIUS: FloatValue = 6_371_000.0;

/// Length of a tropical year (s).
pub const SECONDS_PER_YEAR: FloatValue = 60.0 * 60.0 * 24.0 * 365.24219;

pub(crate) fn surface_temperature() -> String {
    SURFACE_AIR_TEMPERATURE_CHANGE.to_string()
}

pub(crate) fn temperature_unit() -> String {
    "K".to_string()
}

pub(crate) fn forcing_unit() -> String {
    "W/m^2".to_string()
}

pub(crate) fn total_forcing() -> String {
    ERF.to_string()
}

pub(crate) fn efficacy_adjusted_forcing() -> String {
    EFFICACY_ADJUSTED_ERF.to_string()
}

pub(crate) fn one() -> FloatValue {
    1.0
}

/// Surface temperature input, one input per driver, then the forcing output.
pub(crate) fn driver_definitions<'a>(
    temperature: &str,
    drivers: impl Iterator<Item = (&'a str, &'a str)>,
    forcing: &str,
) -> Vec<VariableDefinition> {
    let mut definitions = vec![VariableDefinition::scalar_input(
        temperature,
        &temperature_unit(),
    )];
    definitions.extend(drivers.map(|(v, u)| VariableDefinition::scalar_input(v, u)));
    definitions.push(VariableDefinition::scalar_output(forcing, &forcing_unit()));
    definitions
}

/// Value the model hands this component for the step.
pub(crate) fn get(input_state: &InputState, name: &str) -> FloatValue {
    input_state.get_scalar_window(name).get()
}

/// The first value of each variable of a model of `component` alone,
/// on constant `inputs` of name, unit and value and with `initial` values configured.
#[cfg(test)]
pub(crate) fn first_values(
    component: impl rscm_core::component::Component + 'static,
    inputs: &[(&str, String, FloatValue)],
    initial: &[(String, FloatValue)],
) -> impl Fn(&str) -> FloatValue {
    use rscm_core::interpolate::strategies::{InterpolationStrategy, PreviousStrategy};
    use rscm_core::model::{ModelBuilder, Patch};
    use rscm_core::spatial::ScalarGrid;
    use rscm_core::timeseries::{TimeAxis, Timeseries};
    use rscm_core::timeseries_collection::TimeseriesCollection;
    use std::sync::Arc;

    let axis = Arc::new(TimeAxis::from_values(ndarray::array![2000.0, 2001.0]));
    let mut collection = TimeseriesCollection::new();
    for (name, unit, value) in inputs {
        collection.add_timeseries(
            name.to_string(),
            Timeseries::new(
                ndarray::Array2::from_elem((2, 1), *value),
                axis.clone(),
                ScalarGrid,
                unit.clone(),
                InterpolationStrategy::from(PreviousStrategy::new(true)),
            ),
        );
    }
    let mut builder = ModelBuilder::new();
    builder
        .with_time_axis(axis)
        .with_component_as("component", Arc::new(component))
        .with_prescribed_collection(collection.clone())
        .with_initial_values(initial.iter().cloned().collect());
    let template = builder.compile().unwrap();
    let scenario = template.prepare(collection).unwrap();
    let model = template.instantiate(&scenario, &Patch::new()).unwrap();
    move |name: &str| {
        model
            .timeseries()
            .get_data(name)
            .and_then(|data| data.as_scalar())
            .and_then(|ts| ts.at_scalar(0))
            .unwrap()
    }
}
