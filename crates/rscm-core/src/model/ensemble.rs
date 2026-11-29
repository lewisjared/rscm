//! Run every scenario and patch of one [`Template`] on a [`Pool`], keeping only the named outputs.
//!
//! Each member is instantiated, run and reduced to its outputs on a pool worker, then dropped there,
//! so an ensemble's memory grows with members times outputs, never with full model states.

use ndarray::{Array1, Array4, ArrayView1};
use rayon::prelude::*;

use crate::errors::{close_matches, RSCMError, RSCMResult};
use crate::timeseries::{FloatValue, Time};
use crate::timeseries_collection::TimeseriesData;

use super::parallel::Pool;
use super::template::{Patch, Scenario, Template};

/// Why one member of an ensemble failed, by its scenario and patch index.
#[derive(Debug)]
pub struct MemberError {
    pub scenario: usize,
    pub member: usize,
    pub error: RSCMError,
}

/// The named outputs of every member of an ensemble.
#[derive(Debug)]
pub struct EnsembleOutput {
    /// Axes are (scenario, member, variable, time), with a grid variable's global mean.
    /// A failed member's values are NaN.
    pub values: Array4<FloatValue>,
    pub outputs: Vec<String>,
    /// The unit each output is stored in.
    pub units: Vec<String>,
    pub time: Array1<Time>,
    /// Each failed member, ordered by scenario then member.
    pub errors: Vec<MemberError>,
}

/// Run every pair of `scenarios` and `patches` from `template` on `pool`.
///
/// Fails before running anything for no outputs, an output the template does not store,
/// naming each with suggestions, or a scenario another template prepared.
/// A member that fails to instantiate or run is recorded in [`EnsembleOutput::errors`]
/// and does not stop the others.
pub fn run_ensemble(
    template: &Template,
    scenarios: &[Scenario],
    patches: &[Patch],
    outputs: &[String],
    pool: &Pool,
) -> RSCMResult<EnsembleOutput> {
    if outputs.is_empty() {
        return Err(RSCMError::Error(
            "run_ensemble needs at least one output".to_string(),
        ));
    }
    let stored: Vec<(&str, &str)> = template.stored_variables().collect();
    let mut slots = Vec::with_capacity(outputs.len());
    let mut units = Vec::with_capacity(outputs.len());
    let mut unknown = Vec::new();
    for output in outputs {
        match stored.iter().position(|(name, _)| name == output) {
            Some(slot) => {
                slots.push(slot);
                units.push(stored[slot].1.to_string());
            }
            None => unknown.push(output.as_str()),
        }
    }
    if !unknown.is_empty() {
        let names: Vec<&str> = stored.iter().map(|(name, _)| *name).collect();
        return Err(unknown_outputs(&unknown, &names));
    }
    for scenario in scenarios {
        template.check_scenario(scenario)?;
    }

    let time = template.time_axis().values().to_owned();
    let n_time = time.len();
    let member_len = outputs.len() * n_time;
    let shape = (scenarios.len(), patches.len(), outputs.len(), n_time);
    let mut values = vec![FloatValue::NAN; shape.0 * shape.1 * member_len];
    let errors: Vec<MemberError> = pool.install(|| {
        values
            .par_chunks_mut(member_len)
            .enumerate()
            .filter_map(|(index, rows)| {
                let (scenario, member) = (index / shape.1, index % shape.1);
                let run = run_member(
                    template,
                    &scenarios[scenario],
                    &patches[member],
                    &slots,
                    rows,
                );
                run.err().map(|error| MemberError {
                    scenario,
                    member,
                    error,
                })
            })
            .collect()
    });
    let values = Array4::from_shape_vec(shape, values)
        .expect("the values hold one row per member, output and time");
    Ok(EnsembleOutput {
        values,
        outputs: outputs.to_vec(),
        units,
        time,
        errors,
    })
}

/// Instantiate and run one member, writing each output's values into its row of `rows`.
fn run_member(
    template: &Template,
    scenario: &Scenario,
    patch: &Patch,
    slots: &[usize],
    rows: &mut [FloatValue],
) -> RSCMResult<()> {
    let mut model = template.instantiate(scenario, patch)?;
    model.try_run()?;
    let items = model.timeseries().items();
    let n_time = rows.len() / slots.len();
    for (&slot, row) in slots.iter().zip(rows.chunks_mut(n_time)) {
        match &items[slot].data {
            TimeseriesData::Scalar(ts) => copy_into(row, ts.values().column(0)),
            TimeseriesData::FourBox(ts) => copy_into(row, ts.aggregate_global().values().column(0)),
            TimeseriesData::Hemispheric(ts) => {
                copy_into(row, ts.aggregate_global().values().column(0))
            }
        }
    }
    Ok(())
}

fn copy_into(row: &mut [FloatValue], values: ArrayView1<'_, FloatValue>) {
    for (target, value) in row.iter_mut().zip(values) {
        *target = *value;
    }
}

fn unknown_outputs(unknown: &[&str], stored: &[&str]) -> RSCMError {
    let described: Vec<String> = unknown
        .iter()
        .map(|name| match close_matches(name, stored).as_slice() {
            [] => format!("'{name}'"),
            suggestions => format!("'{name}' (did you mean '{}'?)", suggestions.join("', '")),
        })
        .collect();
    RSCMError::Error(format!(
        "The template does not store these outputs: {}",
        described.join(", ")
    ))
}
