//! Parameters by name, each setting fields of a template's components.
//!
//! A [`ParameterSpace`] maps each parameter name to one or more targets:
//! a component label and a JSON pointer into that component's serialised form,
//! or a variable whose initial value it sets.
//! [`Template::patch`](super::Template::patch) applies values to the template's components in Rust,
//! so a member's parameters need no replacement components built by the caller.

use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::errors::{close_matches, RSCMError, RSCMResult};
use crate::non_finite;
use crate::timeseries::FloatValue;
use crate::timeseries_collection::TimeseriesCollection;

use super::builder::ModelBuilder;
use super::template::Patch;
use super::types::C;

/// The typetag name of components implemented in Python, whose state is opaque to a pointer.
const PYTHON_COMPONENT: &str = "PythonComponent";

/// What changing a parameter changes, which decides whether a patch can apply it.
#[pyclass(module = "rscm._lib.core", eq, eq_int)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParameterKind {
    /// A value inside components, which a [`Patch`] can set per member.
    Value,
    /// A choice of prescribed data, which needs its own scenario.
    Scenario,
    /// A choice of components or couplings, which needs its own template.
    Structure,
}

/// What one parameter sets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParameterTarget {
    /// A component field: a component label and an RFC 6901 pointer into its serialised form.
    Field { component: String, pointer: String },
    /// A variable's initial value in every region,
    /// in the unit the template's builder gives that variable's initial value in.
    InitialValue { variable: String },
}

/// One named parameter and the fields it sets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Parameter {
    pub name: String,
    pub kind: ParameterKind,
    #[serde(with = "non_finite")]
    pub default: FloatValue,
    pub targets: Vec<ParameterTarget>,
}

impl Parameter {
    pub fn new(name: impl Into<String>, kind: ParameterKind, default: FloatValue) -> Self {
        Self {
            name: name.into(),
            kind,
            default,
            targets: Vec::new(),
        }
    }

    /// Also set the field at `pointer` in the component labelled `component`.
    pub fn with_target(mut self, component: impl Into<String>, pointer: impl Into<String>) -> Self {
        self.targets.push(ParameterTarget::Field {
            component: component.into(),
            pointer: pointer.into(),
        });
        self
    }

    /// Also set the initial value of `variable`.
    pub fn with_initial_value(mut self, variable: impl Into<String>) -> Self {
        self.targets.push(ParameterTarget::InitialValue {
            variable: variable.into(),
        });
        self
    }
}

/// The parameters a template's members can vary, by name.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ParameterSpace {
    parameters: Vec<Parameter>,
}

impl ParameterSpace {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a parameter, replacing any earlier one of the same name.
    pub fn with_parameter(&mut self, parameter: Parameter) -> &mut Self {
        match self
            .parameters
            .iter_mut()
            .find(|p| p.name == parameter.name)
        {
            Some(existing) => *existing = parameter,
            None => self.parameters.push(parameter),
        }
        self
    }

    pub fn get(&self, name: &str) -> Option<&Parameter> {
        self.parameters.iter().find(|p| p.name == name)
    }

    /// Each parameter, in the order added.
    pub fn iter(&self) -> impl Iterator<Item = &Parameter> {
        self.parameters.iter()
    }

    fn lookup(&self, name: &str) -> RSCMResult<&Parameter> {
        self.get(name).ok_or_else(|| {
            let names: Vec<&str> = self.parameters.iter().map(|p| p.name.as_str()).collect();
            let hint = did_you_mean(name, &names);
            RSCMError::Error(format!("Unknown parameter '{name}'{hint}"))
        })
    }
}

/// One field of a component's serialised form that a parameter sets.
#[derive(Debug, Clone)]
struct FieldTarget {
    /// The parameter's position in the values a [`Patcher`] takes.
    parameter: usize,
    pointer: String,
    integer: bool,
}

/// A component's serialised form, with the fields parameters set in it.
#[derive(Debug, Clone)]
struct ComponentTargets {
    label: String,
    value: Value,
    fields: Vec<FieldTarget>,
    /// The names of the parameters that set a field, for errors.
    parameters: Vec<String>,
}

#[derive(Debug, Clone)]
struct InitialValueTarget {
    parameter: usize,
    variable: String,
    unit: Option<String>,
}

/// Makes patches for one list of parameter names, checked and serialised once.
///
/// Each patch only sets fields in the stored forms and rebuilds the changed components,
/// so it costs a fraction of [`Template::patch`](super::Template::patch) for many members.
#[derive(Debug, Clone)]
pub struct Patcher {
    /// The id of the template whose components the patches replace.
    template: u64,
    names: Vec<String>,
    components: Vec<ComponentTargets>,
    initial_values: Vec<InitialValueTarget>,
}

impl Patcher {
    /// Fails as [`Template::patch`](super::Template::patch) does for anything but a value.
    pub(super) fn new(
        template: u64,
        builder: &ModelBuilder,
        variables: &TimeseriesCollection,
        space: &ParameterSpace,
        names: &[&str],
    ) -> RSCMResult<Self> {
        let mut components: Vec<ComponentTargets> = Vec::new();
        let mut initial_values = Vec::new();
        for (index, &name) in names.iter().enumerate() {
            if names[..index].contains(&name) {
                return Err(RSCMError::Error(format!(
                    "Parameter '{name}' is given more than once"
                )));
            }
            let parameter = space.lookup(name)?;
            if parameter.kind != ParameterKind::Value {
                return Err(RSCMError::Error(format!(
                    "Parameter '{name}' is a {:?} parameter, so a patch cannot set it",
                    parameter.kind
                )));
            }
            if parameter.targets.is_empty() {
                return Err(RSCMError::Error(format!(
                    "Parameter '{name}' has no targets, so a patch cannot set it"
                )));
            }
            for target in &parameter.targets {
                let (label, pointer) = match target {
                    ParameterTarget::Field { component, pointer } => (component, pointer),
                    ParameterTarget::InitialValue { variable } => {
                        initial_values.push(initial_value_target(
                            builder, variables, name, index, variable,
                        )?);
                        continue;
                    }
                };
                let position = components.iter().position(|c| &c.label == label);
                let entry = match position {
                    Some(position) => &mut components[position],
                    None => {
                        let component = builder.labelled(label).map_err(|e| {
                            RSCMError::Error(format!(
                                "Parameter '{name}' targets no component: {e}"
                            ))
                        })?;
                        components.push(ComponentTargets {
                            label: label.clone(),
                            value: serialise(name, label, component)?,
                            fields: Vec::new(),
                            parameters: Vec::new(),
                        });
                        components.last_mut().expect("just pushed")
                    }
                };
                let field = entry.value.pointer(pointer).ok_or_else(|| {
                    RSCMError::Error(format!(
                        "Parameter '{name}' targets '{pointer}' in component '{label}', which does not resolve"
                    ))
                })?;
                let integer = is_integer(field);
                if !integer && !is_float(field) {
                    return Err(RSCMError::Error(format!(
                        "Parameter '{name}' targets '{pointer}' in component '{label}', which holds {field}, not a number"
                    )));
                }
                entry.fields.push(FieldTarget {
                    parameter: index,
                    pointer: pointer.clone(),
                    integer,
                });
                if !entry.parameters.iter().any(|p| p == name) {
                    entry.parameters.push(name.to_string());
                }
            }
        }
        components.sort_by(|a, b| a.label.cmp(&b.label));
        Ok(Self {
            template,
            names: names.iter().map(|name| name.to_string()).collect(),
            components,
            initial_values,
        })
    }

    /// The parameter names each patch takes a value for, in order.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    pub(crate) fn template(&self) -> u64 {
        self.template
    }

    /// Check `values` as [`Self::patch`] does, without rebuilding any component.
    pub fn check(&self, values: &[FloatValue]) -> RSCMResult<()> {
        self.check_len(values)?;
        for component in &self.components {
            for field in &component.fields {
                self.encode(component, field, values[field.parameter])?;
            }
        }
        Ok(())
    }

    fn check_len(&self, values: &[FloatValue]) -> RSCMResult<()> {
        if values.len() != self.names.len() {
            return Err(RSCMError::Error(format!(
                "Expected {} parameter values, got {}",
                self.names.len(),
                values.len()
            )));
        }
        Ok(())
    }

    /// `number` as the JSON value `field` of `component` holds.
    fn encode(
        &self,
        component: &ComponentTargets,
        field: &FieldTarget,
        number: FloatValue,
    ) -> RSCMResult<Value> {
        let name = &self.names[field.parameter];
        if field.integer {
            integer(number).ok_or_else(|| {
                RSCMError::Error(format!(
                    "Parameter '{name}' targets '{}' in component '{}', which holds an integer, not {number}",
                    field.pointer, component.label
                ))
            })
        } else {
            serde_json::to_value(non_finite::Encode(&number))
                .map_err(|e| RSCMError::Error(format!("Could not encode parameter '{name}': {e}")))
        }
    }

    /// A patch setting each parameter to the value at its position in `values`.
    ///
    /// Fails for the wrong number of values, a value that is not an integer for an integer field,
    /// or a component that cannot be rebuilt.
    pub fn patch(&self, values: &[FloatValue]) -> RSCMResult<Patch> {
        let serialised = self.components.iter().map(|c| c.value.clone());
        self.patch_from(values, serialised)
    }

    /// [`Self::patch`] for one patch, rebuilding from the patcher's own copies of the components.
    pub fn into_patch(mut self, values: &[FloatValue]) -> RSCMResult<Patch> {
        let serialised: Vec<Value> = self
            .components
            .iter_mut()
            .map(|c| std::mem::take(&mut c.value))
            .collect();
        self.patch_from(values, serialised)
    }

    fn patch_from(
        &self,
        values: &[FloatValue],
        serialised: impl IntoIterator<Item = Value>,
    ) -> RSCMResult<Patch> {
        self.check_len(values)?;
        let mut patch = Patch::new();
        for target in &self.initial_values {
            patch.with_initial_value_in(
                &target.variable,
                values[target.parameter],
                target.unit.clone(),
            );
        }
        for (component, mut value) in self.components.iter().zip(serialised) {
            for field in &component.fields {
                let encoded = self.encode(component, field, values[field.parameter])?;
                *value
                    .pointer_mut(&field.pointer)
                    .expect("the pointer resolved when the patcher was made") = encoded;
            }
            let rebuilt: Box<dyn crate::component::Component> = serde_json::from_value(value)
                .map_err(|e| {
                    RSCMError::Error(format!(
                        "Component '{}' could not be rebuilt with parameters {}: {e}",
                        component.label,
                        component.parameters.join(", ")
                    ))
                })?;
            patch.with_component(&component.label, C::from(rebuilt));
        }
        Ok(patch)
    }
}

fn initial_value_target(
    builder: &ModelBuilder,
    variables: &TimeseriesCollection,
    name: &str,
    parameter: usize,
    variable: &str,
) -> RSCMResult<InitialValueTarget> {
    if variables.position(variable).is_none() {
        let names: Vec<&str> = variables.iter().map(|item| item.name.as_str()).collect();
        let hint = did_you_mean(variable, &names);
        return Err(RSCMError::Error(format!(
            "Parameter '{name}' targets the initial value of '{variable}', which is not a model variable{hint}"
        )));
    }
    let unit = builder
        .initial_values()
        .find(|(configured, _)| *configured == variable)
        .and_then(|(_, initial)| initial.unit.clone());
    Ok(InitialValueTarget {
        parameter,
        variable: variable.to_string(),
        unit,
    })
}

fn did_you_mean(name: &str, candidates: &[&str]) -> String {
    let suggestions = close_matches(name, candidates);
    if suggestions.is_empty() {
        String::new()
    } else {
        format!(", did you mean {}?", suggestions.join(", "))
    }
}

fn serialise(name: &str, label: &str, component: &C) -> RSCMResult<Value> {
    if component.typetag_name() == PYTHON_COMPONENT {
        return Err(RSCMError::Error(format!(
            "Parameter '{name}' targets component '{label}', which is a Python component and cannot be patched"
        )));
    }
    serde_json::to_value(&**component).map_err(|e| {
        RSCMError::Error(format!(
            "Parameter '{name}' targets component '{label}', which could not be serialised: {e}"
        ))
    })
}

/// Whether a serialised field holds a float, as a number or a non-finite string.
fn is_float(field: &Value) -> bool {
    matches!(field, Value::Number(_) | Value::String(_))
        && non_finite::Decode::<FloatValue>::deserialize(field).is_ok()
}

fn is_integer(field: &Value) -> bool {
    field.is_i64() || field.is_u64()
}

/// `value` as a JSON integer, or `None` unless it is integral and fits one.
fn integer(value: FloatValue) -> Option<Value> {
    if value.fract() != 0.0 {
        return None;
    }
    if (0.0..u64::MAX as FloatValue).contains(&value) {
        return Some(Value::from(value as u64));
    }
    if (i64::MIN as FloatValue..0.0).contains(&value) {
        return Some(Value::from(value as i64));
    }
    None
}
