//! A compiled model: planned once, then instantiated into many members.
//!
//! [`ModelBuilder::compile`] makes every structural decision into a [`Template`].
//! [`Template::prepare`] converts a scenario's prescribed data into storage once,
//! and [`Template::instantiate`] makes a [`Model`] from it with a [`Patch`] of per-member changes.

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use petgraph::graph::NodeIndex;
use serde::{Deserialize, Serialize};

use crate::component::{GridType, VariableDefinition};
use crate::errors::{close_matches, RSCMError, RSCMResult};
use crate::timeseries::{FloatValue, TimeAxis};
use crate::timeseries_collection::{TimeseriesCollection, TimeseriesData};

use super::builder::{InitialValue, ModelBuilder, RegionValues};
use super::plan::StepPlan;
use super::runtime::Model;
use super::types::{CGraph, C};

static NEXT_TEMPLATE: AtomicU64 = AtomicU64::new(0);

/// The unit and grid of one prescribed variable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrescribedVariable {
    pub unit: String,
    pub grid: GridType,
}

/// The name, unit and grid of each prescribed variable, which is all a [`Template`] needs of the data.
///
/// A variable no component produces is stored in the unit and grid of its prescribed data.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrescribedLayout {
    variables: BTreeMap<String, PrescribedVariable>,
}

impl PrescribedLayout {
    pub fn new() -> Self {
        Self::default()
    }

    /// The layout of the data in `collection`.
    pub fn of(collection: &TimeseriesCollection) -> Self {
        let variables = collection
            .iter()
            .map(|item| {
                let variable = PrescribedVariable {
                    unit: item.data.unit().to_string(),
                    grid: item.data.grid(),
                };
                (item.name.clone(), variable)
            })
            .collect();
        Self { variables }
    }

    /// Declare a variable, replacing any earlier declaration of it.
    pub fn with_variable(
        &mut self,
        name: impl Into<String>,
        unit: impl Into<String>,
        grid: GridType,
    ) -> &mut Self {
        let unit = unit.into();
        self.variables
            .insert(name.into(), PrescribedVariable { unit, grid });
        self
    }

    pub fn get(&self, name: &str) -> Option<&PrescribedVariable> {
        self.variables.get(name)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.variables.contains_key(name)
    }

    /// Each variable, sorted by name.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &PrescribedVariable)> {
        self.variables.iter().map(|(name, v)| (name.as_str(), v))
    }

    /// How `other` differs from this layout, one line per variable, empty when they match.
    fn differences(&self, other: &PrescribedLayout) -> Vec<String> {
        let mut differences = Vec::new();
        for (name, expected) in &self.variables {
            match other.variables.get(name) {
                None => differences.push(format!("'{name}' is missing")),
                Some(actual) if actual != expected => differences.push(format!(
                    "'{name}' is in '{}' on the {} grid, the template needs '{}' on the {} grid",
                    actual.unit, actual.grid, expected.unit, expected.grid
                )),
                Some(_) => {}
            }
        }
        for name in other.variables.keys() {
            if !self.variables.contains_key(name) {
                differences.push(format!("'{name}' is not in the template's layout"));
            }
        }
        differences
    }
}

/// A model planned once, to instantiate members from.
///
/// It holds everything [`ModelBuilder::build`] decides except the prescribed values,
/// so every member shares its graph, storage layout and step plan.
#[derive(Debug, Clone)]
pub struct Template {
    id: u64,
    /// The builder compiled, without its prescribed data.
    builder: Arc<ModelBuilder>,
    layout: PrescribedLayout,
    time_axis: Arc<TimeAxis>,
    graph: CGraph,
    /// The node of each component, aligned with the builder's labels.
    nodes: Vec<NodeIndex>,
    /// Empty storage with the builder's initial values, in the order the step plan's slots index.
    collection: TimeseriesCollection,
    /// Variables read from prescribed data.
    prescribed: HashSet<String>,
    step_plan: StepPlan,
}

/// Prescribed data converted for one [`Template`], to instantiate any number of members from.
#[derive(Debug, Clone)]
pub struct Scenario {
    template: u64,
    /// Each prescribed series in its storage unit and on the time axis, keyed by slot.
    series: Vec<(usize, TimeseriesData)>,
    /// The data as given, which each member's builder keeps so its record is self-contained.
    source: TimeseriesCollection,
    warnings: Vec<String>,
}

impl Scenario {
    /// Warnings from preparing the data, such as data that had to be extrapolated.
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }
}

/// What one member changes from its [`Template`].
#[derive(Debug, Clone, Default)]
pub struct Patch {
    components: BTreeMap<String, C>,
    initial_values: BTreeMap<String, RegionValues>,
}

impl Patch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Replace the component labelled `label` with one of the same type and definitions.
    pub fn with_component(&mut self, label: impl Into<String>, component: C) -> &mut Self {
        self.components.insert(label.into(), component);
        self
    }

    /// Set a variable's initial value in every region, in the unit the template stores it in.
    pub fn with_initial_value(&mut self, name: impl Into<String>, value: FloatValue) -> &mut Self {
        self.initial_values
            .insert(name.into(), RegionValues::Uniform(value));
        self
    }

    /// Set a grid variable's initial value, one per region in grid order, in its stored unit.
    pub fn with_initial_grid_values(
        &mut self,
        name: impl Into<String>,
        values: Vec<FloatValue>,
    ) -> &mut Self {
        self.initial_values
            .insert(name.into(), RegionValues::PerRegion(values));
        self
    }

    pub fn is_empty(&self) -> bool {
        self.components.is_empty() && self.initial_values.is_empty()
    }
}

impl Template {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        builder: ModelBuilder,
        layout: PrescribedLayout,
        time_axis: Arc<TimeAxis>,
        graph: CGraph,
        nodes: Vec<NodeIndex>,
        collection: TimeseriesCollection,
        prescribed: HashSet<String>,
        step_plan: StepPlan,
    ) -> Self {
        Self {
            id: NEXT_TEMPLATE.fetch_add(1, Ordering::Relaxed),
            builder: Arc::new(builder),
            layout,
            time_axis,
            graph,
            nodes,
            collection,
            prescribed,
            step_plan,
        }
    }

    /// The layout prescribed data must match.
    pub fn layout(&self) -> &PrescribedLayout {
        &self.layout
    }

    pub fn time_axis(&self) -> &Arc<TimeAxis> {
        &self.time_axis
    }

    pub fn step_plan(&self) -> &StepPlan {
        &self.step_plan
    }

    /// Convert prescribed data into storage for this template's members.
    ///
    /// Fails, naming each variable, unless the data has exactly the template's layout,
    /// or if a unit cannot be converted into the stored one.
    pub fn prepare(&self, prescribed: TimeseriesCollection) -> RSCMResult<Scenario> {
        let differences = self.layout.differences(&PrescribedLayout::of(&prescribed));
        if !differences.is_empty() {
            return Err(RSCMError::Error(format!(
                "The prescribed data does not match the template's layout: {}",
                differences.join(", ")
            )));
        }
        let builder = &self.builder;
        let time_axis = &self.time_axis;
        let mut warnings = Vec::new();
        let mut series = Vec::new();
        for (slot, item) in self.collection.iter().enumerate() {
            let name = &item.name;
            if !self.prescribed.contains(name) {
                continue;
            }
            let Some(data) = prescribed.get_data(name) else {
                continue;
            };
            let unit = item.data.unit();
            let warnings = &mut warnings;
            let stored = match (&item.data, data) {
                (TimeseriesData::Scalar(_), TimeseriesData::Scalar(ts)) => {
                    ModelBuilder::prescribed_in_unit(name, ts, unit, time_axis, warnings)?.into()
                }
                (TimeseriesData::FourBox(_), TimeseriesData::FourBox(ts)) => {
                    ModelBuilder::prescribed_in_unit(name, ts, unit, time_axis, warnings)?
                        .with_grid(builder.create_four_box_grid())
                        .into()
                }
                (TimeseriesData::Hemispheric(_), TimeseriesData::Hemispheric(ts)) => {
                    ModelBuilder::prescribed_in_unit(name, ts, unit, time_axis, warnings)?
                        .with_grid(builder.create_hemispheric_grid())
                        .into()
                }
                // Data on another grid than storage is ignored, as when building.
                _ => continue,
            };
            series.push((slot, stored));
        }
        Ok(Scenario {
            template: self.id,
            series,
            source: prescribed,
            warnings,
        })
    }

    /// Make a model at its first step from `scenario`, with `patch` applied.
    ///
    /// The model's builder is this template's with the patch and the scenario's data,
    /// so a checkpoint of it restores without the template.
    /// Fails for a scenario another template prepared, an initial value for an unknown variable,
    /// or a replacement component of another type or with other definitions.
    pub fn instantiate(&self, scenario: &Scenario, patch: &Patch) -> RSCMResult<Model> {
        if scenario.template != self.id {
            return Err(RSCMError::Error(
                "The scenario was prepared by another template".to_string(),
            ));
        }
        let mut builder = (*self.builder).clone();
        builder.prescribed_variables = scenario.source.clone();

        let mut graph = self.graph.clone();
        for (label, component) in &patch.components {
            let node = self.nodes[builder.replace_component(label, component.clone())?];
            check_same_definitions(label, &graph[node].definitions(), &component.definitions())?;
            graph[node] = component.clone();
        }

        let mut collection = self.collection.clone();
        for (slot, series) in &scenario.series {
            *collection.data_mut(*slot) = series.clone();
        }
        let filled: HashSet<usize> = scenario.series.iter().map(|(slot, _)| *slot).collect();
        for (name, values) in &patch.initial_values {
            let slot = collection.position(name).ok_or_else(|| {
                let names: Vec<&str> = collection.iter().map(|item| item.name.as_str()).collect();
                RSCMError::UnknownInitialValue {
                    variable: name.clone(),
                    suggestions: close_matches(name, &names),
                }
            })?;
            let initial = InitialValue {
                values: values.clone(),
                unit: None,
            };
            // Prescribed data supplies its own first value, as when building.
            if !filled.contains(&slot) {
                let data = collection.data_mut(slot);
                let resolved = initial.resolve(name, data.unit(), data.grid())?;
                set_first(data, &resolved);
            }
            builder.with_initial_value(name.clone(), initial.values, None);
        }

        Ok(Model::from_plan(
            graph,
            collection,
            self.time_axis.clone(),
            self.step_plan.clone(),
            Arc::new(builder),
        ))
    }
}

/// Fail unless a replacement for `label` declares exactly the definitions of the component it replaces.
fn check_same_definitions(
    label: &str,
    existing: &[VariableDefinition],
    replacement: &[VariableDefinition],
) -> RSCMResult<()> {
    if existing == replacement {
        return Ok(());
    }
    let differs = |a: &[VariableDefinition], b: &[VariableDefinition]| {
        a.iter().find(|d| !b.contains(d)).map(|d| d.name.clone())
    };
    let detail = match (
        differs(existing, replacement),
        differs(replacement, existing),
    ) {
        (Some(name), _) | (None, Some(name)) => format!("its definition of '{name}' differs"),
        (None, None) => "its definitions are in another order".to_string(),
    };
    Err(RSCMError::Error(format!(
        "Component '{label}' cannot be replaced by one with other definitions, {detail}"
    )))
}

fn set_first(data: &mut TimeseriesData, values: &[FloatValue]) {
    match data {
        TimeseriesData::Scalar(ts) => ts.set_all(0, values),
        TimeseriesData::FourBox(ts) => ts.set_all(0, values),
        TimeseriesData::Hemispheric(ts) => ts.set_all(0, values),
    }
}
