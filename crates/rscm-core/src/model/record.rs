//! A model's spec and state as one serialisable [`Record`], and restoring or branching from one.

use super::builder::ModelBuilder;
use super::runtime::Model;
use super::template::member_instance;
use super::types::C;
use crate::component::{Component, ComponentState, TimeseriesType};
use crate::errors::{RSCMError, RSCMResult};
use crate::timeseries_collection::TimeseriesCollection;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

/// The layout version of a [`Record`]. A record of another format cannot be read.
pub const RECORD_FORMAT: u32 = 1;

/// A model's spec and state at one step: a checkpoint mid-run, or the output of a finished run.
///
/// Restoring compiles `builder` into a template, then loads the saved values and states into a member of it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Record {
    /// The layout version, [`RECORD_FORMAT`] when written.
    pub format: u32,
    /// The rscm version that wrote the record.
    pub rscm: String,
    /// The builder the model was built from.
    pub builder: Arc<ModelBuilder>,
    /// The index of the next step to solve.
    pub time_index: usize,
    /// Every stored timeseries.
    pub values: TimeseriesCollection,
    /// Whether each stored variable is a point or an average.
    pub timeseries_types: BTreeMap<String, TimeseriesType>,
    /// Each component's internal state, keyed by label.
    pub states: BTreeMap<String, serde_json::Value>,
}

/// What a branch changes from its record.
#[derive(Debug, Clone, Default)]
pub struct Branch {
    /// Prescribed data replacing the record's from the step after the branch point.
    pub prescribed: TimeseriesCollection,
    /// Components replacing those of the same label, each of the same type.
    ///
    /// Each takes over the saved internal state of the one it replaces,
    /// so branching fails unless [`Component::check_state`] accepts that state,
    /// for example when the new parameters reorder or change the number of species, layers or boxes.
    pub parameters: BTreeMap<String, C>,
}

#[derive(Deserialize)]
struct Header {
    format: u32,
}

fn check_format(format: u32) -> RSCMResult<()> {
    if format == RECORD_FORMAT {
        Ok(())
    } else {
        Err(RSCMError::Error(format!(
            "The record has format {format}, but this rscm reads format {RECORD_FORMAT}"
        )))
    }
}

impl Record {
    /// Fail unless this rscm reads the record's format, returning a warning if another version wrote it.
    pub(super) fn check_readable(&self) -> RSCMResult<Vec<String>> {
        check_format(self.format)?;
        let version = env!("CARGO_PKG_VERSION");
        if self.rscm == version {
            return Ok(Vec::new());
        }
        Ok(vec![format!(
            "The record was written by rscm {}, this is rscm {version}, so results may differ",
            self.rscm
        )])
    }

    /// Serialise the record as JSON.
    pub fn to_json(&self) -> RSCMResult<String> {
        serde_json::to_string(self)
            .map_err(|e| RSCMError::Error(format!("Could not serialise the record: {e}")))
    }

    /// Read a record from JSON, failing if its format is not [`RECORD_FORMAT`].
    pub fn from_json(json: &str) -> RSCMResult<Self> {
        let read_error = |e| read_error("the record", e);
        let header: Header = serde_json::from_str(json).map_err(read_error)?;
        check_format(header.format)?;
        serde_json::from_str(json).map_err(read_error)
    }
}

/// An error reading `what` back from JSON.
pub(crate) fn read_error(what: &str, err: serde_json::Error) -> RSCMError {
    RSCMError::Error(format!("Could not read {what}: {err}"))
}

/// How the saved values are loaded into the rebuilt model.
#[derive(Clone, Copy)]
pub(super) enum Load {
    /// Every step is the record's.
    All,
    /// Steps up to the branch point are the record's, later ones the rebuilt model's.
    History,
}

impl Model {
    /// The record of the model at its current step, to resume or branch from later.
    pub fn checkpoint(&self) -> RSCMResult<Record> {
        let states = self.saved_states()?;
        Ok(Record {
            format: RECORD_FORMAT,
            rscm: env!("CARGO_PKG_VERSION").to_string(),
            builder: Arc::new(self.builder.snapshot()?),
            time_index: self.time_index,
            values: self.collection.clone(),
            timeseries_types: self.step_plan.timeseries_types.clone(),
            states,
        })
    }

    /// The record of a run, the same as [`Self::checkpoint`], for reading results after [`Self::run`].
    pub fn output(&self) -> RSCMResult<Record> {
        self.checkpoint()
    }

    /// Rebuild a model from a record and load its values and states, logging any warnings.
    pub fn restore(record: &Record) -> RSCMResult<Model> {
        let (model, warnings) = Self::restore_with_warnings(record)?;
        for message in warnings {
            tracing::warn!("{message}");
        }
        Ok(model)
    }

    /// Like [`Self::restore`], but returns the warnings, such as a record from another rscm version.
    ///
    /// Fails if the record's format differs, or if the rebuilt model stores a different set of variables,
    /// or any in another unit, grid or timeseries type.
    pub fn restore_with_warnings(record: &Record) -> RSCMResult<(Model, Vec<String>)> {
        record.builder.compile()?.restore(record)
    }

    /// Rebuild a model from a record with new future prescribed data or component parameters,
    /// logging any warnings.
    pub fn branch(record: &Record, branch: Branch) -> RSCMResult<Model> {
        let (model, warnings) = Self::branch_with_warnings(record, branch)?;
        for message in warnings {
            tracing::warn!("{message}");
        }
        Ok(model)
    }

    /// Like [`Self::branch`], but returns the warnings.
    ///
    /// Values up to the record's step stay as saved, so new prescribed data takes effect after it.
    /// A point variable keeps its value at the record's step and an average its values before it.
    /// Fails for prescribed data the model does not take, or as [`Self::restore_with_warnings`] does,
    /// so new parameters cannot change what is stored.
    pub fn branch_with_warnings(
        record: &Record,
        branch: Branch,
    ) -> RSCMResult<(Model, Vec<String>)> {
        let mut builder = (*record.builder).clone();
        let inputs = builder.prescribed_inputs();
        for item in branch.prescribed.iter() {
            let name = &item.name;
            let prescribed = builder.prescribed_variables.get_data(name).is_some()
                || inputs.iter().any(|input| &input.definition.name == name);
            if !prescribed {
                return Err(RSCMError::Error(format!(
                    "Cannot branch with prescribed data for '{name}', which the model does not take as prescribed"
                )));
            }
        }
        builder.with_prescribed_collection(branch.prescribed);
        for (label, component) in branch.parameters {
            builder.replace_component(&label, component.clone())?;
            let state = saved_state(&record.states, &label)?;
            check_state(&label, component.as_ref(), state.as_ref(), "branch from")?;
        }
        let template = builder.compile()?;
        let scenario = template.prepare(builder.prescribed_variables)?;
        template.branch_compiled(&scenario, record)
    }

    /// Load a record's values and states into this model, which has just been instantiated.
    pub(super) fn load_record(mut self, record: &Record, load: Load) -> RSCMResult<Model> {
        self.check_storage(record)?;
        if record.time_index >= self.timeseries_len() {
            return Err(RSCMError::Error(format!(
                "The record is at step {}, past the end of its time axis",
                record.time_index
            )));
        }
        self.load_values(record, load);
        self.load_states(&record.states)?;
        self.time_index = record.time_index;
        Ok(self)
    }

    /// Fail unless the model stores the record's variables in the same unit, grid and timeseries type.
    fn check_storage(&self, record: &Record) -> RSCMResult<()> {
        let mismatch = |name: &str, what: String| {
            Err(RSCMError::Error(format!(
                "Cannot restore the record: '{name}' {what}"
            )))
        };
        for item in record.values.iter() {
            if self.collection.get_by_name(&item.name).is_none() {
                return mismatch(
                    &item.name,
                    "is in the record but not the rebuilt model".into(),
                );
            }
        }
        for item in self.collection.iter() {
            let name = &item.name;
            let Some(saved) = record.values.get_data(name) else {
                return mismatch(name, "is in the rebuilt model but not the record".into());
            };
            let rebuilt = &item.data;
            if saved.unit() != rebuilt.unit() {
                return mismatch(
                    name,
                    format!(
                        "is stored in '{}' by the rebuilt model but '{}' in the record",
                        rebuilt.unit(),
                        saved.unit()
                    ),
                );
            }
            if saved.grid() != rebuilt.grid() {
                return mismatch(
                    name,
                    format!(
                        "is stored on the {} grid by the rebuilt model but the {} grid in the record",
                        rebuilt.grid(),
                        saved.grid()
                    ),
                );
            }
            if saved.shape() != rebuilt.shape() {
                return mismatch(
                    name,
                    format!(
                        "has values of shape {:?} (steps, regions) in the rebuilt model but {:?} in the record",
                        rebuilt.shape(),
                        saved.shape()
                    ),
                );
            }
            let rebuilt_type = self.step_plan.timeseries_types.get(name);
            let saved_type = record.timeseries_types.get(name);
            if rebuilt_type != saved_type {
                let show =
                    |t: Option<&TimeseriesType>| t.map_or("untyped".into(), |t| t.to_string());
                return mismatch(
                    name,
                    format!(
                        "is a {} in the rebuilt model but a {} in the record",
                        show(rebuilt_type),
                        show(saved_type)
                    ),
                );
            }
        }
        Ok(())
    }

    fn load_values(&mut self, record: &Record, load: Load) {
        self.load_values_from(&record.values, record.time_index, load);
    }

    /// Load `values`, which hold every variable of this model, as they are at step `time_index`.
    fn load_values_from(&mut self, values: &TimeseriesCollection, time_index: usize, load: Load) {
        for index in 0..self.collection.items().len() {
            let name = &self.collection.items()[index].name;
            let saved = values.get_data(name).expect("checked by check_storage");
            let end = match (load, self.step_plan.timeseries_types.get(name)) {
                (Load::All, _) => saved.len(),
                (Load::History, Some(TimeseriesType::Average)) => time_index,
                (Load::History, _) => time_index + 1,
            };
            self.collection.data_mut(index).copy_steps_from(saved, end);
        }
    }

    /// Each component's internal state, keyed by label.
    pub(super) fn saved_states(&self) -> RSCMResult<BTreeMap<String, serde_json::Value>> {
        self.step_plan
            .steps
            .iter()
            .map(|step| {
                let label = &step.label;
                let state =
                    serde_json::to_value(&self.component_states[&step.node]).map_err(|e| {
                        RSCMError::Error(format!("Could not serialise the state of {label}: {e}"))
                    })?;
                Ok((label.clone(), state))
            })
            .collect()
    }

    /// Continue `prefix`'s run, whose [`Self::saved_states`] are `states`, in this model,
    /// which has just been instantiated from the same template with the same patch.
    ///
    /// Takes `prefix`'s values up to its step, as a branch does, so this model's later prescribed data drives it,
    /// and a copy of each component `prefix` runs its own instance of, as that instance is now.
    pub(super) fn continue_from(
        mut self,
        prefix: &Model,
        states: &BTreeMap<String, serde_json::Value>,
    ) -> RSCMResult<Model> {
        self.load_values_from(&prefix.collection, prefix.time_index, Load::History);
        for step in &prefix.step_plan.steps {
            let current = &prefix.components[step.node];
            if Arc::ptr_eq(&self.components[step.node], current) {
                continue;
            }
            let label = &step.label;
            let instance = member_instance(label, current)?.unwrap_or_else(|| current.clone());
            Arc::make_mut(&mut self.builder).replace_component(label, instance.clone())?;
            self.components[step.node] = instance;
        }
        self.load_states(states)?;
        self.time_index = prefix.time_index;
        Ok(self)
    }

    fn load_states(&mut self, states: &BTreeMap<String, serde_json::Value>) -> RSCMResult<()> {
        if let Some(label) = states.keys().find(|label| {
            !self
                .step_plan
                .steps
                .iter()
                .any(|step| &step.label == *label)
        }) {
            return Err(RSCMError::Error(format!(
                "Cannot restore the record: it has a state for '{label}', which the rebuilt model lacks"
            )));
        }
        for step in &self.step_plan.steps {
            let label = &step.label;
            let state = saved_state(states, label)?;
            check_state(
                label,
                self.components[step.node].as_ref(),
                state.as_ref(),
                "restore",
            )?;
            self.component_states.insert(step.node, state);
        }
        Ok(())
    }
}

/// The saved internal state of the component labelled `label`.
fn saved_state(
    states: &BTreeMap<String, serde_json::Value>,
    label: &str,
) -> RSCMResult<Box<dyn ComponentState>> {
    let Some(saved) = states.get(label) else {
        return Err(RSCMError::Error(format!(
            "Cannot restore the record: it has no state for '{label}'"
        )));
    };
    serde_json::from_value(saved.clone())
        .map_err(|e| RSCMError::Error(format!("Could not read the state of {label}: {e}")))
}

fn check_state(
    label: &str,
    component: &dyn Component,
    state: &dyn ComponentState,
    action: &str,
) -> RSCMResult<()> {
    component.check_state(state).map_err(|e| {
        RSCMError::Error(format!(
            "Cannot {action} the record: the saved state of '{label}' does not fit its parameters, {e}"
        ))
    })
}
