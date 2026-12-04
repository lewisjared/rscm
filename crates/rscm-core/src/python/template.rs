use std::collections::HashMap;

use numpy::{PyArray1, PyArray4, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::errors::RSCMError;
use crate::model::{
    run_members, Cancel, EnsembleOptions, Members, Patch, PrescribedLayout, Scenario, Template,
};
use crate::python::interrupt::{detach_interruptible, PyCancellation};
use crate::python::model::{to_component, warn_all, PyModel, PyRecord};
use crate::python::parameter_space::PyPatchTable;
use crate::python::pool::{resolve_pool, PyThreadPool};
use crate::python::timeseries::{time_axis_repr, PyTimeAxis};
use crate::python::timeseries_collection::PyTimeseriesCollection;
use crate::python::value_error;
use crate::timeseries::{FloatValue, Time};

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

    /// The name of each variable a member stores, prescribed ones included.
    #[getter]
    fn variables(&self) -> Vec<String> {
        self.0
            .stored_variables()
            .map(|(name, _)| name.to_string())
            .collect()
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
        py: Python<'_>,
        scenario: PyRef<'_, PyScenario>,
        patch: Option<PyRef<'_, PyPatch>>,
    ) -> PyResult<PyModel> {
        let empty = Patch::new();
        let patch = patch.as_deref().map_or(&empty, |p| &p.0);
        let scenario = &scenario.0;
        py.detach(|| self.0.instantiate(scenario, patch))
            .map(PyModel)
            .map_err(value_error)
    }

    /// Make a model from a record of a member of this template, loading its values and states.
    fn restore(&self, py: Python<'_>, record: PyRef<'_, PyRecord>) -> PyResult<PyModel> {
        let (model, warnings) = self.0.restore(&record.0).map_err(value_error)?;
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
            .map_err(value_error)?;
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

/// The named outputs of every member of an ensemble.
#[pyclass(module = "rscm._lib.core", frozen)]
#[pyo3(name = "EnsembleOutput")]
pub struct PyEnsembleOutput {
    values: Py<PyArray4<FloatValue>>,
    outputs: Vec<String>,
    units: Vec<String>,
    time: Py<PyArray1<Time>>,
    errors: Vec<(usize, usize, String)>,
}

#[pymethods]
impl PyEnsembleOutput {
    fn __repr__(&self, py: Python<'_>) -> String {
        format!(
            "EnsembleOutput(shape={:?}, outputs={:?}, errors={})",
            self.values.bind(py).shape(),
            self.outputs,
            self.errors.len()
        )
    }

    /// Values with axes (scenario, member, variable, time), NaN for a failed member.
    #[getter]
    fn values(&self, py: Python<'_>) -> Py<PyArray4<FloatValue>> {
        self.values.clone_ref(py)
    }

    #[getter]
    fn outputs(&self) -> Vec<String> {
        self.outputs.clone()
    }

    /// The unit each output is stored in.
    #[getter]
    fn units(&self) -> Vec<String> {
        self.units.clone()
    }

    #[getter]
    fn time(&self, py: Python<'_>) -> Py<PyArray1<Time>> {
        self.time.clone_ref(py)
    }

    /// Each failed member as `(scenario, member, message)`.
    #[getter]
    fn errors(&self) -> Vec<(usize, usize, String)> {
        self.errors.clone()
    }
}

/// The members `run_ensemble` takes: patches, or a table it patches as each member runs.
#[derive(FromPyObject)]
pub enum EnsemblePatches<'py> {
    Table(PyRef<'py, PyPatchTable>),
    Patches(Vec<PyRef<'py, PyPatch>>),
}

/// Run every pair of scenarios and patches of a template in parallel, keeping the named outputs.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(
    name = "run_ensemble",
    signature = (template, scenarios, patches, outputs, *, n_threads = None, pool = None, share_history = false, cancel = None)
)]
pub fn py_run_ensemble(
    py: Python<'_>,
    template: PyRef<'_, PyTemplate>,
    scenarios: Vec<PyRef<'_, PyScenario>>,
    patches: EnsemblePatches<'_>,
    outputs: Vec<String>,
    n_threads: Option<usize>,
    pool: Option<PyRef<'_, PyThreadPool>>,
    share_history: bool,
    cancel: Option<Py<PyCancellation>>,
) -> PyResult<PyEnsembleOutput> {
    let pool = resolve_pool(n_threads, pool.as_deref())?;
    let scenarios: Vec<Scenario> = scenarios.iter().map(|s| s.0.clone()).collect();
    let template = &template.0;
    let (table, patches): (Option<PyPatchTable>, Vec<Patch>) = match patches {
        EnsemblePatches::Table(table) => (Some((*table).clone()), Vec::new()),
        EnsemblePatches::Patches(patches) => (None, patches.iter().map(|p| p.0.clone()).collect()),
    };
    let members = table
        .as_ref()
        .map_or(Members::Patches(&patches), PyPatchTable::members);
    let cancel = cancel.as_ref().map(|c| c.get().flag());
    let output = detach_interruptible(py, cancel, |cancel| {
        let options = EnsembleOptions {
            share_history,
            cancel,
            ..Default::default()
        };
        run_members(template, &scenarios, members, &outputs, &pool, options)
    })?;
    if cancel.is_some_and(Cancel::is_cancelled) {
        return Err(PyRuntimeError::new_err("run_ensemble was cancelled"));
    }
    let output = output.map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut failed = output.errors;
    if let Some(i) = failed
        .iter()
        .position(|e| matches!(e.error, RSCMError::Interrupt(_)))
    {
        return Err(failed.swap_remove(i).error.into());
    }
    let errors = failed
        .into_iter()
        .map(|e| (e.scenario, e.member, e.error.to_string()))
        .collect();
    Ok(PyEnsembleOutput {
        values: PyArray4::from_owned_array(py, output.values).unbind(),
        outputs: output.outputs,
        units: output.units,
        time: PyArray1::from_owned_array(py, output.time).unbind(),
        errors,
    })
}
