//! A compiled model: planned once, then instantiated into many members.
//!
//! [`ModelBuilder::compile`] makes every structural decision into a [`Template`].
//! [`Template::prepare`] converts a scenario's prescribed data into storage once,
//! and [`Template::instantiate`] makes a [`Model`] from it with a [`Patch`] of per-member changes.
//! [`Template::restore`] and [`Template::branch`] make one from a [`Record`] of the same structure.

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use petgraph::graph::NodeIndex;
use serde::{Deserialize, Serialize};

use crate::component::{GridType, VariableDefinition};
use crate::errors::{close_matches, RSCMError, RSCMResult};
use crate::timeseries::{FloatValue, TimeAxis};
use crate::timeseries_collection::{TimeseriesCollection, TimeseriesData, TimeseriesItem};

use super::builder::{component_type, InitialValue, ModelBuilder, RegionValues};
use super::initialise::{run_hooks, set_first};
use super::parameters::{ParameterSpace, Patcher};
use super::plan::StepPlan;
use super::record::{Load, Record};
use super::runtime::Model;
use super::types::{CGraph, C};

static NEXT_TEMPLATE: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    static COMPILES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn count_compile() {
    COMPILES.with(|count| count.set(count.get() + 1));
}

/// How many times [`ModelBuilder::compile`] has run on this thread.
#[cfg(test)]
pub(super) fn compiles() -> usize {
    COMPILES.with(|count| count.get())
}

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
    /// The index of each component members cannot share, whose node holds an unrun copy.
    private: Arc<[usize]>,
}

/// Which instance of a component members cannot share a new member runs.
#[derive(Clone, Copy)]
enum Instances {
    /// A copy of the template's or the patch's.
    Copies,
    /// The builder's own, for the one member of a model built directly.
    Builders,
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

    /// Run the initialise hooks of `graph` over `collection`, which [`Self::fill`] has filled.
    fn initialise(
        &self,
        scenario: &Scenario,
        plan: &StepPlan,
        time_axis: &TimeAxis,
        graph: &CGraph,
        collection: &mut TimeseriesCollection,
    ) -> RSCMResult<()> {
        // Members of a model without hooks allocate nothing per prescribed variable.
        let hooked = plan
            .steps
            .iter()
            .any(|step| !graph[step.node].initialised_variables().is_empty());
        if !hooked {
            return Ok(());
        }
        let configured: HashSet<usize> = collection
            .iter()
            .enumerate()
            .filter(|(slot, item)| {
                scenario.series.iter().any(|(filled, _)| filled == slot)
                    || self.builder.has_initial_value(&item.name)
            })
            .map(|(slot, _)| slot)
            .collect();
        run_hooks(graph, plan, time_axis, collection, &configured)
    }
}

impl Scenario {
    /// The first time step at which this scenario's prescribed data differs from `other`'s,
    /// or None if all of it agrees.
    pub(super) fn first_difference(&self, other: &Scenario) -> Option<usize> {
        if self.template != other.template || self.series.len() != other.series.len() {
            return Some(0);
        }
        self.series
            .iter()
            .zip(&other.series)
            .filter_map(|((slot, series), (other_slot, other_series))| {
                if slot != other_slot {
                    Some(0)
                } else if Arc::ptr_eq(series, other_series) {
                    None
                } else {
                    series.data.first_difference(&other_series.data)
                }
            })
            .min()
    }

    /// Warnings from preparing the data, such as data that had to be extrapolated.
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }
}

/// What one member changes from its [`Template`].
#[derive(Debug, Clone, Default)]
pub struct Patch {
    components: BTreeMap<String, C>,
    initial_values: BTreeMap<String, InitialValue>,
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
        self.with_initial_value_in(name, value, None)
    }

    /// Set a variable's initial value in every region, in `unit` or the stored unit when `None`.
    pub(super) fn with_initial_value_in(
        &mut self,
        name: impl Into<String>,
        value: FloatValue,
        unit: Option<String>,
    ) -> &mut Self {
        let values = RegionValues::Uniform(value);
        self.initial_values
            .insert(name.into(), InitialValue { values, unit });
        self
    }

    /// Set a grid variable's initial value, one per region in grid order, in its stored unit.
    pub fn with_initial_grid_values(
        &mut self,
        name: impl Into<String>,
        values: Vec<FloatValue>,
    ) -> &mut Self {
        let values = RegionValues::PerRegion(values);
        self.initial_values
            .insert(name.into(), InitialValue { values, unit: None });
        self
    }

    /// The replacement for the component labelled `label`, if the patch has one.
    pub fn component(&self, label: &str) -> Option<&C> {
        self.components.get(label)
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
        mut graph: CGraph,
        nodes: Vec<NodeIndex>,
        collection: TimeseriesCollection,
        prescribed: HashSet<String>,
        step_plan: StepPlan,
    ) -> RSCMResult<Self> {
        let mut private = Vec::new();
        for (index, (_, component)) in builder.labelled_components().enumerate() {
            // One that cannot be copied stays the builder's, so only a model built directly can run it.
            match component.member_instance() {
                Ok(None) => continue,
                Ok(Some(instance)) => graph[nodes[index]] = instance,
                Err(err @ RSCMError::Interrupt(_)) => return Err(err),
                Err(_) => {}
            }
            private.push(index);
        }
        Ok(Self {
            id: NEXT_TEMPLATE.fetch_add(1, Ordering::Relaxed),
            builder: Arc::new(builder),
            layout: Arc::new(layout),
            time_axis,
            graph: Arc::new(graph),
            nodes: nodes.into(),
            collection: Arc::new(collection),
            prescribed: Arc::new(prescribed),
            step_plan: Arc::new(step_plan),
            private: private.into(),
        })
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

    /// The name and unit of each variable a member stores, prescribed ones included.
    pub(crate) fn stored_variables(&self) -> impl Iterator<Item = (&str, &str)> {
        self.collection
            .iter()
            .map(|item| (item.name.as_str(), item.data.unit()))
    }

    /// Fail unless this template prepared `scenario`.
    pub(crate) fn check_patcher(&self, patcher: &Patcher) -> RSCMResult<()> {
        if patcher.template() != self.id {
            return Err(RSCMError::Error(
                "The patcher was made by another template".to_string(),
            ));
        }
        Ok(())
    }

    pub(crate) fn check_scenario(&self, scenario: &Scenario) -> RSCMResult<()> {
        if scenario.template != self.id {
            return Err(RSCMError::Error(
                "The scenario was prepared by another template".to_string(),
            ));
        }
        Ok(())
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

    /// A patch replacing each component `values` changes, with every target of each parameter set.
    ///
    /// Fails, naming the parameter, for an unknown name, a kind other than [`Value`](super::ParameterKind::Value),
    /// a parameter with no targets, a pointer that does not resolve or holds no number,
    /// a value that is not an integer for an integer field, a Python component,
    /// or an initial value of a variable the template does not have.
    /// A rebuilt component is deserialised, so a constructor's checks of its parameters do not run.
    pub fn patch(
        &self,
        space: &ParameterSpace,
        values: &[(&str, FloatValue)],
    ) -> RSCMResult<Patch> {
        let names: Vec<&str> = values.iter().map(|(name, _)| *name).collect();
        let numbers: Vec<FloatValue> = values.iter().map(|(_, value)| *value).collect();
        self.patcher(space, &names)?.into_patch(&numbers)
    }

    /// A patcher for many patches of the parameters `names`, each taking their values in that order.
    ///
    /// Fails as [`Self::patch`] does for anything but a value.
    pub fn patcher(&self, space: &ParameterSpace, names: &[&str]) -> RSCMResult<Patcher> {
        Patcher::new(self.id, &self.builder, &self.collection, space, names)
    }

    /// Make a model at its first step from `scenario`, with `patch` applied.
    ///
    /// The model's builder is this template's with the patch and the scenario's data,
    /// so a checkpoint of it restores without the template.
    /// The model runs its own copy of each component that [`crate::component::Component::member_instance`] copies.
    /// Fails for a scenario another template prepared, an initial value for an unknown variable,
    /// a replacement component of another type or with other definitions,
    /// or a component that fails to copy.
    pub fn instantiate(&self, scenario: &Scenario, patch: &Patch) -> RSCMResult<Model> {
        self.instantiate_with(scenario, patch, true, Instances::Copies)
    }

    /// [`Self::instantiate`] with an empty patch, running the builder's own components,
    /// so a model built directly runs the instances it was given.
    pub(super) fn instantiate_built(&self, scenario: &Scenario) -> RSCMResult<Model> {
        self.instantiate_with(scenario, &Patch::new(), true, Instances::Builders)
    }

    /// [`Self::instantiate`], running the initialise hooks only if `hooks`.
    fn instantiate_with(
        &self,
        scenario: &Scenario,
        patch: &Patch,
        hooks: bool,
        instances: Instances,
    ) -> RSCMResult<Model> {
        let member = self.member(scenario, patch, instances)?;
        let mut graph = (*self.graph).clone();
        let mut collection = (*self.collection).clone();
        member.fill(scenario, &mut graph, &mut collection);
        if hooks {
            member.initialise(
                scenario,
                &self.step_plan,
                &self.time_axis,
                &graph,
                &mut collection,
            )?;
        }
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
    /// Fails, changing nothing, unless the patch is valid.
    /// Otherwise returns the member's builder with the result of its initialise hooks.
    pub(super) fn reset(
        &self,
        scenario: &Scenario,
        patch: &Patch,
        graph: &mut CGraph,
        collection: &mut TimeseriesCollection,
    ) -> RSCMResult<(Arc<ModelBuilder>, RSCMResult<()>)> {
        let member = self.member(scenario, patch, Instances::Copies)?;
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
                Some(owned) => owned.data.copy_from(&source.data),
                None => *item = source.clone(),
            }
        }
        member.apply(graph, collection);
        let hooks = member.initialise(
            scenario,
            &self.step_plan,
            &self.time_axis,
            graph,
            collection,
        );
        Ok((member.builder, hooks))
    }

    /// Check `patch` against this template and `scenario`, without changing any storage.
    fn member(
        &self,
        scenario: &Scenario,
        patch: &Patch,
        instances: Instances,
    ) -> RSCMResult<Member> {
        self.check_scenario(scenario)?;
        let mut member = if patch.is_empty() {
            Member {
                builder: scenario.builder.clone(),
                components: Vec::new(),
                first_values: Vec::new(),
            }
        } else {
            self.patched(scenario, patch)?
        };
        self.isolate(&mut member, instances)?;
        Ok(member)
    }

    /// Give `member` its instance of each component members cannot share.
    fn isolate(&self, member: &mut Member, instances: Instances) -> RSCMResult<()> {
        if let Instances::Copies = instances {
            // A replacement may need its own instance even where the component it replaces did not.
            for (node, component) in member.components.iter_mut() {
                let index = self.nodes.iter().position(|n| n == node);
                let Some(index) = index.filter(|i| !self.private.contains(i)) else {
                    continue;
                };
                let label = self
                    .builder
                    .labelled_components()
                    .nth(index)
                    .map(|(l, _)| l);
                let label = label
                    .expect("the builder has the template's labels")
                    .to_string();
                if let Some(instance) = member_instance(&label, component)? {
                    Arc::make_mut(&mut member.builder)
                        .replace_component(&label, instance.clone())?;
                    *component = instance;
                }
            }
        }
        for &index in self.private.iter() {
            let node = self.nodes[index];
            let (label, current) = member
                .builder
                .labelled_components()
                .nth(index)
                .expect("the builder has the template's labels");
            let label = label.to_string();
            let instance = match instances {
                Instances::Builders => current.clone(),
                Instances::Copies => {
                    let patched = member.components.iter().find(|(n, _)| *n == node);
                    let source = patched.map_or(&self.graph[node], |(_, component)| component);
                    let Some(instance) = member_instance(&label, source)? else {
                        continue;
                    };
                    Arc::make_mut(&mut member.builder)
                        .replace_component(&label, instance.clone())?;
                    instance
                }
            };
            member.components.retain(|(n, _)| *n != node);
            member.components.push((node, instance));
        }
        Ok(())
    }

    /// The member `patch` makes, before [`Self::isolate`].
    fn patched(&self, scenario: &Scenario, patch: &Patch) -> RSCMResult<Member> {
        let mut builder = (*scenario.builder).clone();
        let mut components = Vec::with_capacity(patch.components.len());
        for (label, component) in &patch.components {
            let node = self.nodes[builder.replace_component(label, component.clone())?];
            let existing = self.graph[node].definitions();
            check_same_definitions(label, &existing, &component.definitions())?;
            check_same_initialised(label, &self.graph[node], component)?;
            components.push((node, component.clone()));
        }
        let mut first_values = Vec::with_capacity(patch.initial_values.len());
        for (name, initial) in &patch.initial_values {
            let collection = &self.collection;
            let slot = collection.position(name).ok_or_else(|| {
                let names: Vec<&str> = collection.iter().map(|item| item.name.as_str()).collect();
                RSCMError::UnknownInitialValue {
                    variable: name.clone(),
                    suggestions: close_matches(name, &names),
                }
            })?;
            let data = &collection.items()[slot].data;
            let resolved = initial.resolve(name, data.unit(), data.grid())?;
            // Prescribed data supplies its own first value, as when building.
            if !scenario.series.iter().any(|(filled, _)| *filled == slot) {
                first_values.push((slot, resolved));
            }
            builder.with_initial_value(name.clone(), initial.values.clone(), initial.unit.clone());
        }
        Ok(Member {
            builder: Arc::new(builder),
            components,
            first_values,
        })
    }

    /// Make a model from a record of a member of this template, with its components,
    /// loading all its values and states.
    ///
    /// Returns the warnings [`Model::restore_with_warnings`] does.
    /// Fails, naming the difference, unless the record's builder has this template's labels,
    /// component types and definitions, time axis, lags, schema, grid weights and prescribed layout.
    /// Also fails as [`Model::restore_with_warnings`] does.
    pub fn restore(&self, record: &Record) -> RSCMResult<(Model, Vec<String>)> {
        let mut warnings = record.check_readable()?;
        self.check_structure(&record.builder)?;
        let differences = self.layout.differences(&record.builder.layout());
        if !differences.is_empty() {
            return Err(structure_mismatch(format!(
                "its prescribed data differs, {}",
                differences.join(", ")
            )));
        }
        let scenario = self.prepare(record.builder.prescribed_variables.clone())?;
        warnings.extend_from_slice(scenario.warnings());
        let model = self.member_from(record, &scenario, &Patch::new(), Load::All)?;
        Ok((model, warnings))
    }

    /// Make a model from a record with a new scenario, and a patch over the record's components,
    /// keeping the record's values up to its step and its component states.
    ///
    /// Returns the warnings [`Model::branch_with_warnings`] does.
    /// Fails as [`Self::restore`] does, except the record's prescribed data may have another layout.
    pub fn branch(
        &self,
        scenario: &Scenario,
        patch: &Patch,
        record: &Record,
    ) -> RSCMResult<(Model, Vec<String>)> {
        let mut warnings = record.check_readable()?;
        self.check_structure(&record.builder)?;
        warnings.extend_from_slice(scenario.warnings());
        let model = self.member_from(record, scenario, patch, Load::History)?;
        Ok((model, warnings))
    }

    /// Like [`Self::branch`] with an empty patch, for a template compiled from the record's builder
    /// with replacement components, which may change definitions where storage stays the same.
    pub(super) fn branch_compiled(
        &self,
        scenario: &Scenario,
        record: &Record,
    ) -> RSCMResult<(Model, Vec<String>)> {
        let mut warnings = record.check_readable()?;
        warnings.extend_from_slice(scenario.warnings());
        let model = self
            .instantiate(scenario, &Patch::new())?
            .load_record(record, Load::History)?;
        Ok((model, warnings))
    }

    /// A member with the record's components and initial values, the patch applied over them,
    /// and the record loaded.
    fn member_from(
        &self,
        record: &Record,
        scenario: &Scenario,
        patch: &Patch,
        load: Load,
    ) -> RSCMResult<Model> {
        let mut components: BTreeMap<String, C> = record
            .builder
            .labelled_components()
            .map(|(label, component)| (label.to_string(), component.clone()))
            .collect();
        components.extend(patch.components.clone());
        let mut initial_values: BTreeMap<String, InitialValue> = record
            .builder
            .initial_values()
            .map(|(name, initial)| (name.clone(), initial.clone()))
            .collect();
        initial_values.extend(patch.initial_values.clone());
        let member = Patch {
            components,
            initial_values,
        };
        // A restored record supplies every value, so its hooks would only be overwritten.
        let hooks = matches!(load, Load::History);
        self.instantiate_with(scenario, &member, hooks, Instances::Copies)?
            .load_record(record, load)
    }

    /// Fail, naming the first difference, unless `builder` has this template's components, time axis,
    /// lags, schema and grid weights.
    fn check_structure(&self, builder: &ModelBuilder) -> RSCMResult<()> {
        let ours: Vec<_> = self.builder.labelled_components().collect();
        let theirs: Vec<_> = builder.labelled_components().collect();
        let labels = |components: &[(&str, &C)]| {
            let labels: Vec<&str> = components.iter().map(|(label, _)| *label).collect();
            labels.join(", ")
        };
        if labels(&ours) != labels(&theirs) {
            return Err(structure_mismatch(format!(
                "its components are labelled {}, the template's {}",
                labels(&theirs),
                labels(&ours)
            )));
        }
        for ((label, expected), (_, actual)) in ours.iter().zip(&theirs) {
            let (expected_type, actual_type) = (component_type(expected), component_type(actual));
            if expected_type != actual_type {
                return Err(structure_mismatch(format!(
                    "'{label}' is a {}, the template's is a {}",
                    actual_type.1, expected_type.1
                )));
            }
            let definitions = (expected.definitions(), actual.definitions());
            if let Some(detail) = definitions_difference(&definitions.0, &definitions.1) {
                return Err(structure_mismatch(format!(
                    "component '{label}' differs, {detail}"
                )));
            }
        }
        let same_axis = builder
            .time_axis()
            .is_some_and(|axis| axis.bounds() == self.time_axis.bounds());
        if !same_axis {
            return Err(structure_mismatch("its time axis differs".to_string()));
        }
        match self.builder.coupling_difference(builder) {
            Some(detail) => Err(structure_mismatch(detail)),
            None => Ok(()),
        }
    }
}

/// A member's own instance of `component`, or `None` when members share it.
pub(super) fn member_instance(label: &str, component: &C) -> RSCMResult<Option<C>> {
    component.member_instance().map_err(|e| match e {
        RSCMError::Interrupt(_) => e,
        _ => RSCMError::Error(format!("Could not copy component {label}: {e}")),
    })
}

fn structure_mismatch(detail: String) -> RSCMError {
    RSCMError::Error(format!("The record does not match the template: {detail}"))
}

/// Fail unless a replacement for `label` declares exactly the definitions of the component it replaces.
fn check_same_definitions(
    label: &str,
    existing: &[VariableDefinition],
    replacement: &[VariableDefinition],
) -> RSCMResult<()> {
    match definitions_difference(existing, replacement) {
        None => Ok(()),
        Some(detail) => Err(RSCMError::Error(format!(
            "Component '{label}' cannot be replaced by one with other definitions, {detail}"
        ))),
    }
}

/// Fail unless a replacement for `label` initialises exactly the variables of the component it replaces.
fn check_same_initialised(label: &str, existing: &C, replacement: &C) -> RSCMResult<()> {
    let sorted = |component: &C| {
        let mut names = component.initialised_variables();
        names.sort();
        names
    };
    let (existing, replacement) = (sorted(existing), sorted(replacement));
    if existing == replacement {
        return Ok(());
    }
    let show = |names: &[String]| {
        if names.is_empty() {
            "none".to_string()
        } else {
            names.join(", ")
        }
    };
    Err(RSCMError::Error(format!(
        "Component '{label}' cannot be replaced by one that initialises other variables, \
         it initialises {}, the template's {}",
        show(&replacement),
        show(&existing)
    )))
}

/// How `replacement` differs from `existing`, or `None` when they are the same.
fn definitions_difference(
    existing: &[VariableDefinition],
    replacement: &[VariableDefinition],
) -> Option<String> {
    if existing == replacement {
        return None;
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
    Some(detail)
}
