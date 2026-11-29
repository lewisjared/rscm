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
use crate::timeseries_collection::{TimeseriesCollection, TimeseriesData, TimeseriesItem};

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
/// A clone shares all of it.
#[derive(Debug, Clone)]
pub struct Template {
    id: u64,
    /// The builder compiled, without its prescribed data.
    builder: Arc<ModelBuilder>,
    layout: Arc<PrescribedLayout>,
    time_axis: Arc<TimeAxis>,
    graph: Arc<CGraph>,
    /// The node of each component, aligned with the builder's labels.
    nodes: Arc<[NodeIndex]>,
    /// Empty storage with the builder's initial values, in the order the step plan's slots index.
    collection: Arc<TimeseriesCollection>,
    /// Variables read from prescribed data.
    prescribed: Arc<HashSet<String>>,
    step_plan: Arc<StepPlan>,
}

/// Prescribed data converted for one [`Template`], to instantiate any number of members from.
///
/// Members share its series until they write to one.
#[derive(Debug, Clone)]
pub struct Scenario {
    template: u64,
    /// Each prescribed series in its storage unit and on the time axis, keyed by slot.
    series: Vec<(usize, Arc<TimeseriesItem>)>,
    /// The template's builder with the data as given, so a member's record is self-contained.
    builder: Arc<ModelBuilder>,
    warnings: Vec<String>,
}

/// A validated [`Patch`] for one scenario, ready to apply to a member's storage.
struct Member {
    builder: Arc<ModelBuilder>,
    components: Vec<(NodeIndex, C)>,
    /// The first values of variables no prescribed data fills, by slot.
    first_values: Vec<(usize, Vec<FloatValue>)>,
}

impl Member {
    /// Apply this and `scenario` to a graph and storage at their template's first step.
    fn fill(&self, scenario: &Scenario, graph: &mut CGraph, collection: &mut TimeseriesCollection) {
        let items = collection.items_mut();
        for (slot, series) in &scenario.series {
            items[*slot] = series.clone();
        }
        self.apply(graph, collection);
    }

    /// Apply the replacement components and first values, over storage already holding the scenario.
    fn apply(&self, graph: &mut CGraph, collection: &mut TimeseriesCollection) {
        for (node, component) in &self.components {
            graph[*node] = component.clone();
        }
        for (slot, values) in &self.first_values {
            set_first(collection.data_mut(*slot), values);
        }
    }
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
            layout: Arc::new(layout),
            time_axis,
            graph: Arc::new(graph),
            nodes: nodes.into(),
            collection: Arc::new(collection),
            prescribed: Arc::new(prescribed),
            step_plan: Arc::new(step_plan),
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
            let name = name.clone();
            series.push((slot, Arc::new(TimeseriesItem { data: stored, name })));
        }
        let mut builder = (*self.builder).clone();
        builder.prescribed_variables = prescribed;
        Ok(Scenario {
            template: self.id,
            series,
            builder: Arc::new(builder),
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
        let member = self.member(scenario, patch)?;
        let mut graph = (*self.graph).clone();
        let mut collection = (*self.collection).clone();
        member.fill(scenario, &mut graph, &mut collection);
        Ok(Model::from_plan(
            graph,
            collection,
            self.time_axis.clone(),
            self.step_plan.clone(),
            member.builder,
            self.clone(),
        ))
    }

    /// Return `graph` and `collection`, made from this template, to its first step for `scenario`.
    ///
    /// Storage nothing else shares has the template's or scenario's values copied back in place.
    pub(super) fn reset(
        &self,
        scenario: &Scenario,
        patch: &Patch,
        graph: &mut CGraph,
        collection: &mut TimeseriesCollection,
    ) -> RSCMResult<Arc<ModelBuilder>> {
        let member = self.member(scenario, patch)?;
        for node in graph.node_indices() {
            graph[node] = self.graph[node].clone();
        }
        let mut sources: Vec<&Arc<TimeseriesItem>> = self.collection.items().iter().collect();
        for (slot, series) in &scenario.series {
            sources[*slot] = series;
        }
        for (item, source) in collection.items_mut().iter_mut().zip(sources) {
            if Arc::ptr_eq(item, source) {
                continue;
            }
            match Arc::get_mut(item) {
                Some(owned) => owned.data.copy_steps_from(&source.data, source.data.len()),
                None => *item = source.clone(),
            }
        }
        member.apply(graph, collection);
        Ok(member.builder)
    }

    /// Check `patch` against this template and `scenario`, without changing any storage.
    fn member(&self, scenario: &Scenario, patch: &Patch) -> RSCMResult<Member> {
        if scenario.template != self.id {
            return Err(RSCMError::Error(
                "The scenario was prepared by another template".to_string(),
            ));
        }
        if patch.is_empty() {
            return Ok(Member {
                builder: scenario.builder.clone(),
                components: Vec::new(),
                first_values: Vec::new(),
            });
        }
        let mut builder = (*scenario.builder).clone();
        let mut components = Vec::with_capacity(patch.components.len());
        for (label, component) in &patch.components {
            let node = self.nodes[builder.replace_component(label, component.clone())?];
            let existing = self.graph[node].definitions();
            check_same_definitions(label, &existing, &component.definitions())?;
            components.push((node, component.clone()));
        }
        let mut first_values = Vec::with_capacity(patch.initial_values.len());
        for (name, values) in &patch.initial_values {
            let collection = &self.collection;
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
            let data = &collection.items()[slot].data;
            let resolved = initial.resolve(name, data.unit(), data.grid())?;
            // Prescribed data supplies its own first value, as when building.
            if !scenario.series.iter().any(|(filled, _)| *filled == slot) {
                first_values.push((slot, resolved));
            }
            builder.with_initial_value(name.clone(), initial.values, None);
        }
        Ok(Member {
            builder: Arc::new(builder),
            components,
            first_values,
        })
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
