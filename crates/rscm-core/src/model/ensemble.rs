//! Run every scenario and patch of one [`Template`] on a [`Pool`], keeping only the named outputs.
//!
//! Each member is instantiated, run and reduced to its outputs on a pool worker, then dropped there,
//! so an ensemble's memory grows with members times outputs, never with full model states.

use std::borrow::Cow;

use ndarray::{Array1, Array4, ArrayView1, ArrayView2};
use rayon::prelude::*;

use crate::errors::{close_matches, RSCMError, RSCMResult};
use crate::timeseries::{FloatValue, Time};
use crate::timeseries_collection::TimeseriesData;

use super::parallel::{Cancel, Pool};
use super::parameters::Patcher;
use super::runtime::Model;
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

/// The members of an ensemble, by their patches.
#[derive(Debug, Clone, Copy)]
pub enum Members<'a> {
    /// A patch per member, made beforehand.
    Patches(&'a [Patch]),
    /// A row of parameter values per member, in the patcher's order.
    /// Each member's patch is made on its worker and dropped after its run,
    /// so an ensemble does not hold every member's components at once.
    Table {
        patcher: &'a Patcher,
        values: ArrayView2<'a, FloatValue>,
    },
}

impl Members<'_> {
    pub fn len(&self) -> usize {
        match self {
            Self::Patches(patches) => patches.len(),
            Self::Table { values, .. } => values.nrows(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn patch(&self, member: usize) -> RSCMResult<Cow<'_, Patch>> {
        match self {
            Self::Patches(patches) => Ok(Cow::Borrowed(&patches[member])),
            Self::Table { patcher, values } => {
                let row = values.row(member);
                match row.as_slice() {
                    Some(row) => patcher.patch(row),
                    None => patcher.patch(&row.to_vec()),
                }
                .map(Cow::Owned)
            }
        }
    }
}

/// How [`run_members`] runs an ensemble.
#[derive(Debug, Clone, Copy, Default)]
pub struct EnsembleOptions<'a> {
    /// Stop each run once its values up to this time are computed. Values after it are NaN.
    pub end: Option<Time>,
    /// Run the steps every scenario's prescribed data agrees on once per member,
    /// then continue each scenario from them.
    ///
    /// The results are the same, bit for bit, unless a component reads prescribed data
    /// more than a step ahead or its initialise hook reads data past the shared steps.
    /// Each state is copied as a checkpoint saves it, so it must keep non-finite floats as
    /// [`crate::component::ComponentState`] describes.
    pub share_history: bool,
    /// Once set, running members stop at their next step and the rest do not start,
    /// each failing with [`RSCMError::Cancelled`].
    pub cancel: Option<&'a Cancel>,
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
    run_members(
        template,
        scenarios,
        Members::Patches(patches),
        outputs,
        pool,
        EnsembleOptions::default(),
    )
}

/// [`run_ensemble`] for `members`, as `options` sets.
///
/// A member whose patch cannot be made fails in every scenario.
/// Also fails before running anything for a patcher another template made.
pub fn run_members(
    template: &Template,
    scenarios: &[Scenario],
    members: Members<'_>,
    outputs: &[String],
    pool: &Pool,
    options: EnsembleOptions<'_>,
) -> RSCMResult<EnsembleOutput> {
    if let Members::Table { patcher, .. } = members {
        template.check_patcher(patcher)?;
    }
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
    let run = Run {
        template,
        scenarios,
        members,
        slots,
        end: options.end,
        cancel: options.cancel,
        kept: options
            .end
            .map_or(n_time, |end| time.iter().take_while(|&&t| t <= end).count()),
    };
    let member_len = outputs.len() * n_time;
    let shape = (scenarios.len(), members.len(), outputs.len(), n_time);
    let mut values = vec![FloatValue::NAN; shape.0 * shape.1 * member_len];
    let shared = if options.share_history {
        shared_steps(scenarios, n_time).min(run.kept)
    } else {
        0
    };
    let errors = pool.install(|| {
        if shared > 0 {
            run.sharing_history(shared, &mut values, member_len)
        } else {
            run.separately(&mut values, member_len)
        }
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

/// What every member of one ensemble run shares.
struct Run<'a, 'm> {
    template: &'a Template,
    scenarios: &'a [Scenario],
    members: Members<'m>,
    /// The stored slot of each output.
    slots: Vec<usize>,
    end: Option<Time>,
    cancel: Option<&'a Cancel>,
    /// How many times are computed up to `end`.
    kept: usize,
}

impl Run<'_, '_> {
    fn cancelled(&self) -> bool {
        self.cancel.is_some_and(Cancel::is_cancelled)
    }

    /// Run each member of each scenario on its own from the first step, writing its rows of `values`.
    fn separately(&self, values: &mut [FloatValue], member_len: usize) -> Vec<MemberError> {
        let n_members = self.members.len();
        values
            .par_chunks_mut(member_len)
            .enumerate()
            .filter_map(|(index, rows)| {
                let (scenario, member) = (index / n_members, index % n_members);
                if self.cancelled() {
                    return Some(MemberError {
                        scenario,
                        member,
                        error: RSCMError::Cancelled,
                    });
                }
                let run = self.members.patch(member).and_then(|patch| {
                    let model = self
                        .template
                        .instantiate(&self.scenarios[scenario], &patch)?;
                    self.finish(model, rows)
                });
                run.err().map(|error| MemberError {
                    scenario,
                    member,
                    error,
                })
            })
            .collect()
    }

    /// Run each member's first `shared` steps once, then continue every scenario from them,
    /// writing each scenario's rows of `values`.
    fn sharing_history(
        &self,
        shared: usize,
        values: &mut [FloatValue],
        member_len: usize,
    ) -> Vec<MemberError> {
        let n_members = self.members.len();
        // Each member's rows, one per scenario, from the (scenario, member) layout of `values`.
        let mut rows: Vec<Vec<&mut [FloatValue]>> = (0..n_members).map(|_| Vec::new()).collect();
        for (index, row) in values.chunks_mut(member_len).enumerate() {
            rows[index % n_members].push(row);
        }
        let mut errors: Vec<MemberError> = rows
            .into_par_iter()
            .enumerate()
            .flat_map_iter(|(member, rows)| {
                self.member_scenarios(member, shared, rows).into_iter().map(
                    move |(scenario, error)| MemberError {
                        scenario,
                        member,
                        error,
                    },
                )
            })
            .collect();
        errors.sort_by_key(|e| (e.scenario, e.member));
        errors
    }

    /// Run one member's shared steps in the first scenario, then every scenario from there,
    /// writing each scenario's `rows` and returning each scenario that failed.
    fn member_scenarios(
        &self,
        member: usize,
        shared: usize,
        rows: Vec<&mut [FloatValue]>,
    ) -> Vec<(usize, RSCMError)> {
        if self.cancelled() {
            return (0..self.scenarios.len())
                .map(|s| (s, RSCMError::Cancelled))
                .collect();
        }
        let prefix = self.members.patch(member).and_then(|patch| {
            let mut model = self.template.instantiate(&self.scenarios[0], &patch)?;
            for _ in 0..shared {
                if self.cancelled() {
                    return Err(RSCMError::Cancelled);
                }
                model.try_step()?;
            }
            let states = model.saved_states()?;
            Ok((patch, model, states))
        });
        let (patch, prefix, states) = match prefix {
            Ok(prefix) => prefix,
            Err(error) => {
                let message = error.to_string();
                let cancelled = matches!(error, RSCMError::Cancelled);
                let mut failed = vec![(0, error)];
                failed.extend((1..self.scenarios.len()).map(|s| {
                    let error = if cancelled {
                        RSCMError::Cancelled
                    } else {
                        RSCMError::Error(message.clone())
                    };
                    (s, error)
                }));
                return failed;
            }
        };
        let mut rows = rows.into_iter();
        let first_rows = rows.next().expect("a row per scenario");
        let others: Vec<(usize, &mut [FloatValue])> =
            rows.enumerate().map(|(i, r)| (i + 1, r)).collect();
        let mut failed: Vec<(usize, RSCMError)> = others
            .into_par_iter()
            .filter_map(|(index, rows)| {
                if self.cancelled() {
                    return Some((index, RSCMError::Cancelled));
                }
                self.template
                    .instantiate(&self.scenarios[index], &patch)
                    .and_then(|model| model.continue_from(&prefix, &states))
                    .and_then(|model| self.finish(model, rows))
                    .err()
                    .map(|error| (index, error))
            })
            .collect();
        // The first scenario continues the prefix itself, once the others have copied it.
        if let Err(error) = self.finish(prefix, first_rows) {
            failed.push((0, error));
        }
        failed
    }

    /// Run `model` to the end and write each output's values into its row of `rows`.
    fn finish(&self, mut model: Model, rows: &mut [FloatValue]) -> RSCMResult<()> {
        model.try_run_or_stop(self.end, || self.cancelled())?;
        let items = model.timeseries().items();
        let n_time = rows.len() / self.slots.len();
        for (&slot, row) in self.slots.iter().zip(rows.chunks_mut(n_time)) {
            // The values start as NaN, so the times after `kept` need no write.
            let row = &mut row[..self.kept];
            match &items[slot].data {
                TimeseriesData::Scalar(ts) => copy_into(row, ts.values().column(0)),
                TimeseriesData::FourBox(ts) => {
                    copy_into(row, ts.aggregate_global().values().column(0))
                }
                TimeseriesData::Hemispheric(ts) => {
                    copy_into(row, ts.aggregate_global().values().column(0))
                }
            }
        }
        Ok(())
    }
}

/// Steps before a differing value whose results may still depend on it:
/// the step reading it as its end and a component reading one step further ahead.
const READ_AHEAD: usize = 2;

/// How many steps every scenario solves alike: those [`READ_AHEAD`] before the first value
/// of prescribed data the scenarios differ in.
fn shared_steps(scenarios: &[Scenario], n_time: usize) -> usize {
    let Some((first, rest)) = scenarios.split_first() else {
        return 0;
    };
    if rest.is_empty() {
        return 0;
    }
    let differs = rest
        .iter()
        .filter_map(|scenario| first.first_difference(scenario))
        .min()
        .unwrap_or(n_time);
    differs.saturating_sub(READ_AHEAD)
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
