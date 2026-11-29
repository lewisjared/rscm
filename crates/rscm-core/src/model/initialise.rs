//! Initialise hooks, which set components' initial values for each member.
//!
//! A hook reads and writes values at the first time bound through [`InitialValues`].
//! [`InitialValues::solve_first_step`] gives it the component's outputs over the first step.
//! See `docs/adr/0003-initialise-hooks.md` for what a hook may read and write, and in what order hooks run.

use std::collections::{HashMap, HashSet};

use crate::component::{GridType, TimeseriesType, VariableDefinition, VariableRole};
use crate::errors::{RSCMError, RSCMResult};
use crate::spatial::FourBoxGrid;
use crate::state::{
    GridTimeseriesWindow, OutputState, ScalarWindow, TimeseriesWindow, VariableSource,
};
use crate::timeseries::{FloatValue, Time, TimeAxis};
use crate::timeseries_collection::{TimeseriesCollection, TimeseriesData};

use super::plan::{GridConversion, Step, StepPlan, UnitConversion};
use super::runtime::{solve_component, step_component, StepBuffers};
use super::types::{CGraph, C};

/// The initial values one component's hook reads and writes, at the first time bound.
///
/// Values are in the unit and on the grid the component declares.
pub struct InitialValues<'a> {
    graph: &'a CGraph,
    plan: &'a StepPlan,
    time_axis: &'a TimeAxis,
    step: &'a Step,
    position: usize,
    initialised: &'a [String],
    collection: &'a mut TimeseriesCollection,
    configured: &'a HashSet<usize>,
    /// The step position and label of the hook that lists each slot.
    owners: &'a HashMap<usize, (usize, &'a str)>,
}

impl InitialValues<'_> {
    /// The first time bound.
    pub fn time(&self) -> Time {
        self.time_axis
            .at_bounds(0)
            .expect("a time axis has a first step")
            .0
    }

    /// The component's outputs over the first step, in their declared units and grids.
    ///
    /// Solves every component before this one in the step plan, then this one, on a copy of storage,
    /// each from a fresh state, as the model's first step does.
    /// Fails if any of them reads a variable that a later hook lists and nothing configures.
    pub fn solve_first_step(&self) -> RSCMResult<OutputState> {
        let solved = &self.plan.steps[..=self.position];
        for step in solved {
            for read in &step.reads {
                self.check_order(read.slot, &read.definition.name, &step.label)?;
            }
        }
        let mut collection = self.collection.clone();
        for step in &solved[..self.position] {
            let instance = self.instance(step)?;
            let component = instance.as_ref();
            let mut state = component.create_initial_state();
            let mut buffers = StepBuffers::new(step);
            step_component(
                step,
                &mut buffers,
                component,
                state.as_mut(),
                &mut collection,
                self.time_axis,
                0,
            )?;
        }
        let instance = self.instance(self.step)?;
        let component = instance.as_ref();
        let mut state = component.create_initial_state();
        let mut buffers = StepBuffers::new(self.step);
        solve_component(
            self.step,
            &mut buffers,
            component,
            state.as_mut(),
            &collection,
            self.time_axis,
            0,
        )?;
        Ok(buffers.outputs.into_output_state())
    }

    /// A scalar variable's value, `None` if it has none yet.
    pub fn get(&self, name: &str) -> RSCMResult<Option<FloatValue>> {
        let grid = self.declared(name)?.0.grid;
        if grid != GridType::Scalar {
            return Err(self.error(format!(
                "reads '{name}' as a scalar, but declares it on the {grid} grid"
            )));
        }
        Ok(self.get_grid(name)?.map(|v| v[0]))
    }

    /// A variable's value in each region in grid order, `None` if it has none yet.
    pub fn get_grid(&self, name: &str) -> RSCMResult<Option<Vec<FloatValue>>> {
        let (_, slot, factor) = self.declared(name)?;
        self.check_order(slot, name, &self.step.label)?;
        let values = first_values(&self.collection.items()[slot].data);
        if values.iter().any(|v| v.is_nan()) {
            return Ok(None);
        }
        Ok(Some(values.into_iter().map(|v| v * factor).collect()))
    }

    /// The prescribed series of a scalar input, to read at any time as `solve` would.
    pub fn prescribed(&self, name: &str) -> RSCMResult<ScalarWindow<'_>> {
        let (slot, factor, timeseries_type) = self.prescribed_slot(name)?;
        let item = &self.collection.items()[slot];
        let series = item.data.as_scalar().ok_or_else(|| {
            self.error(format!(
                "reads '{name}' as a scalar, but it is not stored as one"
            ))
        })?;
        Ok(ScalarWindow::Direct(
            TimeseriesWindow::with_source(
                series,
                0,
                &item.name,
                factor,
                VariableSource::Prescribed,
            )
            .with_timeseries_type(timeseries_type),
        ))
    }

    /// The prescribed series of a four-box input, to read at any time as `solve` would.
    pub fn prescribed_four_box(
        &self,
        name: &str,
    ) -> RSCMResult<GridTimeseriesWindow<'_, FourBoxGrid>> {
        let (slot, factor, timeseries_type) = self.prescribed_slot(name)?;
        let item = &self.collection.items()[slot];
        let series = item.data.as_four_box().ok_or_else(|| {
            self.error(format!(
                "reads '{name}' as four-box, but it is not stored on that grid"
            ))
        })?;
        Ok(GridTimeseriesWindow::with_source(
            series,
            0,
            &item.name,
            factor,
            VariableSource::Prescribed,
        )
        .with_timeseries_type(timeseries_type))
    }

    fn prescribed_slot(&self, name: &str) -> RSCMResult<(usize, FloatValue, TimeseriesType)> {
        let (_, slot, factor) = self.declared(name)?;
        let read = self.step.reads.iter().find(|r| {
            r.definition.name == name
                && r.definition.role == VariableRole::Input
                && r.producer.is_none()
        });
        let read = read.ok_or_else(|| {
            self.error(format!(
                "reads the series of '{name}', which is not a prescribed input"
            ))
        })?;
        Ok((slot, factor, read.timeseries_type))
    }

    /// Set a scalar variable's value, unless it is configured.
    pub fn set(&mut self, name: &str, value: FloatValue) -> RSCMResult<()> {
        self.set_grid(name, vec![value])
    }

    /// Set a variable's value in each region in grid order, unless it is configured.
    pub fn set_grid(&mut self, name: &str, values: Vec<FloatValue>) -> RSCMResult<()> {
        if !self.initialised.iter().any(|n| n == name) {
            return Err(self.error(format!(
                "sets '{name}', which it does not list in initialised_variables"
            )));
        }
        let (definition, slot, factor) = self.declared(name)?;
        let size = self.collection.items()[slot].data.grid_size();
        if values.len() != size {
            return Err(self.error(format!(
                "sets {} values for '{name}', which has {size} on the {} grid",
                values.len(),
                definition.grid
            )));
        }
        if self.configured.contains(&slot) {
            return Ok(());
        }
        let stored: Vec<FloatValue> = values.into_iter().map(|v| v / factor).collect();
        set_first(self.collection.data_mut(slot), &stored);
        Ok(())
    }

    /// A copy of `step`'s component to solve, so the member's own instance is not advanced.
    fn instance(&self, step: &Step) -> RSCMResult<C> {
        let component = &self.graph[step.node];
        let copy = component.member_instance().map_err(|e| {
            RSCMError::Error(format!("Could not copy component {}: {e}", step.label))
        })?;
        Ok(copy.unwrap_or_else(|| component.clone()))
    }

    /// Fail if `reader` reads `name` at `slot` before a later hook sets it and nothing configures it.
    fn check_order(&self, slot: usize, name: &str, reader: &str) -> RSCMResult<()> {
        if self.configured.contains(&slot) {
            return Ok(());
        }
        let Some((position, owner)) = self.owners.get(&slot) else {
            return Ok(());
        };
        if *position <= self.position {
            return Ok(());
        }
        let reads = if reader == self.step.label {
            String::new()
        } else {
            format!("solves its first step, where {reader} ")
        };
        Err(self.error(format!(
            "{reads}reads '{name}' before {owner} initialises it. \
             Configure an initial value for '{name}' or change the wiring"
        )))
    }

    /// The component's declaration of `name`, its slot, and the factor from stored to declared unit.
    fn declared(&self, name: &str) -> RSCMResult<(&VariableDefinition, usize, FloatValue)> {
        let read = self.step.reads.iter().find(|r| r.definition.name == name);
        let found = match read {
            Some(r) => Some((&r.definition, r.slot, factor(&r.unit), r.grid)),
            None => self
                .step
                .writes
                .iter()
                .find(|w| w.definition.name == name)
                .map(|w| (&w.definition, w.slot, 1.0 / factor(&w.unit), w.grid)),
        };
        let (definition, slot, factor, grid) =
            found.ok_or_else(|| self.error(format!("does not declare '{name}'")))?;
        if let Some(GridConversion { from, to }) = grid {
            return Err(self.error(format!(
                "cannot initialise '{name}', which converts from the {from} to the {to} grid"
            )));
        }
        Ok((definition, slot, factor))
    }

    fn error(&self, message: String) -> RSCMError {
        RSCMError::Error(format!("{} {message}", self.step.label))
    }
}

fn factor(unit: &Option<UnitConversion>) -> FloatValue {
    unit.as_ref().map_or(1.0, |u| u.factor)
}

fn first_values(data: &TimeseriesData) -> Vec<FloatValue> {
    match data {
        TimeseriesData::Scalar(ts) => ts.at_time_index(0),
        TimeseriesData::FourBox(ts) => ts.at_time_index(0),
        TimeseriesData::Hemispheric(ts) => ts.at_time_index(0),
    }
    .unwrap_or_default()
}

pub(super) fn set_first(data: &mut TimeseriesData, values: &[FloatValue]) {
    match data {
        TimeseriesData::Scalar(ts) => ts.set_all(0, values),
        TimeseriesData::FourBox(ts) => ts.set_all(0, values),
        TimeseriesData::Hemispheric(ts) => ts.set_all(0, values),
    }
}

/// Run every component's hook in step plan order.
///
/// `configured` holds the slots with a configured or prescribed first value.
/// Fails if a listed state still has no initial value afterwards.
pub(super) fn run_hooks(
    graph: &CGraph,
    plan: &StepPlan,
    time_axis: &TimeAxis,
    collection: &mut TimeseriesCollection,
    configured: &HashSet<usize>,
) -> RSCMResult<()> {
    let lists: Vec<Vec<String>> = plan
        .steps
        .iter()
        .map(|step| graph[step.node].initialised_variables())
        .collect();
    let mut owners = HashMap::new();
    for (position, (step, list)) in plan.steps.iter().zip(&lists).enumerate() {
        for name in list {
            let write = step
                .writes
                .iter()
                .find(|w| &w.definition.name == name)
                .ok_or_else(|| {
                    RSCMError::Error(format!(
                        "{} lists '{name}' in initialised_variables, but does not write it",
                        step.label
                    ))
                })?;
            owners.insert(write.slot, (position, step.label.as_str()));
        }
    }
    for (position, (step, list)) in plan.steps.iter().zip(&lists).enumerate() {
        let mut values = InitialValues {
            graph,
            plan,
            time_axis,
            step,
            position,
            initialised: list,
            collection,
            configured,
            owners: &owners,
        };
        graph[step.node].initialise(&mut values)?;
    }
    for (step, list) in plan.steps.iter().zip(&lists) {
        for write in &step.writes {
            let unset = || {
                first_values(&collection.items()[write.slot].data)
                    .iter()
                    .any(|v| v.is_nan())
            };
            if write.definition.role == VariableRole::State
                && list.contains(&write.definition.name)
                && unset()
            {
                return Err(RSCMError::MissingInitialValue {
                    variable: write.definition.name.clone(),
                    component: step.label.clone(),
                });
            }
        }
    }
    Ok(())
}
