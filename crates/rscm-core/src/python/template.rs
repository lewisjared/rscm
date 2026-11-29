use std::collections::HashMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::model::{Patch, PrescribedLayout, Scenario, Template};
use crate::python::model::{to_component, warn_all, PyModel, PyRecord};
use crate::python::timeseries::{time_axis_repr, PyTimeAxis};
use crate::python::timeseries_collection::PyTimeseriesCollection;
use crate::timeseries::FloatValue;

/// The name, unit and grid of each prescribed variable of a template's data.
#[pyclass(module = "rscm._lib.core", frozen, eq)]
#[pyo3(name = "PrescribedLayout")]
#[derive(PartialEq)]
pub struct PyPrescribedLayout(pub PrescribedLayout);

#[pymethods]
impl PyPrescribedLayout {
    /// The layout of the data in `collection`.
    #[staticmethod]
    fn of(collection: PyRef<'_, PyTimeseriesCollection>) -> Self {
        Self(PrescribedLayout::of(&collection.0))
    }

    fn __len__(&self) -> usize {
        self.0.iter().count()
    }

    fn __contains__(&self, name: &str) -> bool {
        self.0.contains(name)
    }

    fn __repr__(&self) -> String {
        let variables: Vec<String> = self
            .0
            .iter()
            .map(|(name, v)| format!("{name:?}: ({:?}, {})", v.unit, v.grid))
            .collect();
        format!("PrescribedLayout({{{}}})", variables.join(", "))
    }
}

/// A model planned once, to instantiate members from.
#[pyclass(module = "rscm._lib.core", frozen)]
#[pyo3(name = "Template")]
pub struct PyTemplate(pub Template);

#[pymethods]
impl PyTemplate {
    fn __repr__(&self) -> String {
        format!(
            "Template(time_axis={}, prescribed={})",
            time_axis_repr(self.0.time_axis()),
            self.0.layout().iter().count()
        )
    }

    /// The layout prescribed data must match.
    #[getter]
    fn layout(&self) -> PyPrescribedLayout {
        PyPrescribedLayout(self.0.layout().clone())
    }

    #[getter]
    fn time_axis(&self) -> PyTimeAxis {
        PyTimeAxis(self.0.time_axis().clone())
    }

    /// Convert prescribed data for this template's members, warning about extrapolated data.
    fn prepare(
        &self,
        py: Python<'_>,
        prescribed: PyRef<'_, PyTimeseriesCollection>,
    ) -> PyResult<PyScenario> {
        let scenario = self
            .0
            .prepare(prescribed.0.clone())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        warn_all(py, scenario.warnings())?;
        Ok(PyScenario(scenario))
    }

    /// Make an unrun model from `scenario`, with `patch` applied.
    #[pyo3(signature = (scenario, patch = None))]
    fn instantiate(
        &self,
        scenario: PyRef<'_, PyScenario>,
        patch: Option<PyRef<'_, PyPatch>>,
    ) -> PyResult<PyModel> {
        let empty = Patch::new();
        let patch = patch.as_deref().map_or(&empty, |p| &p.0);
        self.0
            .instantiate(&scenario.0, patch)
            .map(PyModel)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Make a model from a record of a member of this template, loading its values and states.
    fn restore(&self, py: Python<'_>, record: PyRef<'_, PyRecord>) -> PyResult<PyModel> {
        let (model, warnings) = self
            .0
            .restore(&record.0)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        warn_all(py, &warnings)?;
        Ok(PyModel(model))
    }

    /// Make a model from a record with a new scenario and a patch over the record's components.
    fn branch(
        &self,
        py: Python<'_>,
        scenario: PyRef<'_, PyScenario>,
        patch: Option<PyRef<'_, PyPatch>>,
        record: PyRef<'_, PyRecord>,
    ) -> PyResult<PyModel> {
        let empty = Patch::new();
        let patch = patch.as_deref().map_or(&empty, |p| &p.0);
        let (model, warnings) = self
            .0
            .branch(&scenario.0, patch, &record.0)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        warn_all(py, &warnings)?;
        Ok(PyModel(model))
    }
}

/// Prescribed data converted for one template, to instantiate any number of members from.
#[pyclass(module = "rscm._lib.core", frozen)]
#[pyo3(name = "Scenario")]
pub struct PyScenario(pub Scenario);

#[pymethods]
impl PyScenario {
    fn __repr__(&self) -> String {
        format!("Scenario(warnings={})", self.0.warnings().len())
    }

    /// Warnings from preparing the data, such as data that had to be extrapolated.
    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.0.warnings().to_vec()
    }
}

/// What one member changes from its template.
#[pyclass(module = "rscm._lib.core", frozen)]
#[pyo3(name = "Patch")]
pub struct PyPatch(pub Patch);

#[pymethods]
impl PyPatch {
    #[new]
    #[pyo3(signature = (components = None, initial_values = None, initial_grid_values = None))]
    fn new(
        components: Option<HashMap<String, Bound<'_, PyAny>>>,
        initial_values: Option<HashMap<String, FloatValue>>,
        initial_grid_values: Option<HashMap<String, Vec<FloatValue>>>,
    ) -> PyResult<Self> {
        let mut patch = Patch::new();
        for (label, component) in components.unwrap_or_default() {
            patch.with_component(label, to_component(component)?);
        }
        for (name, value) in initial_values.unwrap_or_default() {
            patch.with_initial_value(name, value);
        }
        for (name, values) in initial_grid_values.unwrap_or_default() {
            patch.with_initial_grid_values(name, values);
        }
        Ok(Self(patch))
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}
