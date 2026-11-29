//! Parameters by name, each setting fields of a template's components.
//!
//! A [`ParameterSpace`] maps each parameter name to one or more targets,
//! a component label and a JSON pointer into that component's serialised form.
//! [`Template::patch`](super::Template::patch) applies values to the template's components in Rust,
//! so a member's parameters need no replacement components built by the caller.

use std::collections::btree_map::Entry;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::errors::{close_matches, RSCMError, RSCMResult};
use crate::non_finite;
use crate::timeseries::FloatValue;

use super::builder::ModelBuilder;
use super::template::Patch;
use super::types::C;

/// The typetag name of components implemented in Python, whose state is opaque to a pointer.
const PYTHON_COMPONENT: &str = "PythonComponent";

/// What changing a parameter changes, which decides whether a patch can apply it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParameterKind {
    /// A value inside components, which a [`Patch`] can set per member.
    Value,
    /// A choice of prescribed data, which needs its own scenario.
    Scenario,
    /// A choice of components or couplings, which needs its own template.
    Structure,
}

/// A field one parameter sets: a component label and an RFC 6901 pointer into its serialised form.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParameterTarget {
    pub component: String,
    pub pointer: String,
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
        self.targets.push(ParameterTarget {
            component: component.into(),
            pointer: pointer.into(),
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
            let suggestions = close_matches(name, &names);
            let hint = if suggestions.is_empty() {
                String::new()
            } else {
                format!(", did you mean {}?", suggestions.join(", "))
            };
            RSCMError::Error(format!("Unknown parameter '{name}'{hint}"))
        })
    }
}

/// A component's serialised form, with the parameters that changed it.
struct Edited {
    value: Value,
    parameters: Vec<String>,
}

/// Set each value's targets in `builder`'s components, returning the changed components as a patch.
pub(super) fn patch(
    builder: &ModelBuilder,
    space: &ParameterSpace,
    values: &[(&str, FloatValue)],
) -> RSCMResult<Patch> {
    let mut edited: BTreeMap<&str, Edited> = BTreeMap::new();
    for (index, (name, value)) in values.iter().enumerate() {
        if values[..index].iter().any(|(earlier, _)| earlier == name) {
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
        let encoded = serde_json::to_value(non_finite::Encode(value))
            .map_err(|e| RSCMError::Error(format!("Could not encode parameter '{name}': {e}")))?;
        for target in &parameter.targets {
            let label = target.component.as_str();
            let entry = match edited.entry(label) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let component = builder.labelled(label).map_err(|e| {
                        RSCMError::Error(format!("Parameter '{name}' targets no component: {e}"))
                    })?;
                    let value = serialise(name, label, component)?;
                    entry.insert(Edited {
                        value,
                        parameters: Vec::new(),
                    })
                }
            };
            let field = entry.value.pointer_mut(&target.pointer).ok_or_else(|| {
                RSCMError::Error(format!(
                    "Parameter '{name}' targets '{}' in component '{label}', which does not resolve",
                    target.pointer
                ))
            })?;
            if is_integer(field) {
                *field = integer(*value).ok_or_else(|| {
                    RSCMError::Error(format!(
                        "Parameter '{name}' targets '{}' in component '{label}', which holds an integer, not {value}",
                        target.pointer
                    ))
                })?;
            } else if is_float(field) {
                *field = encoded.clone();
            } else {
                return Err(RSCMError::Error(format!(
                    "Parameter '{name}' targets '{}' in component '{label}', which holds {field}, not a number",
                    target.pointer
                )));
            }
            if !entry.parameters.iter().any(|p| p == name) {
                entry.parameters.push(name.to_string());
            }
        }
    }

    let mut patch = Patch::new();
    for (label, Edited { value, parameters }) in edited {
        let component: Box<dyn crate::component::Component> = serde_json::from_value(value)
            .map_err(|e| {
                RSCMError::Error(format!(
                    "Component '{label}' could not be rebuilt with parameters {}: {e}",
                    parameters.join(", ")
                ))
            })?;
        patch.with_component(label, C::from(component));
    }
    Ok(patch)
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
