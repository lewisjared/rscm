use std::sync::Arc;

use ndarray::Array2;
use numpy::PyReadonlyArray1;
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;

use crate::model::{
    Members, Parameter, ParameterKind, ParameterSpace, ParameterTarget, Patch, Patcher,
};
use crate::python::pool::resolve_pool;
use crate::python::resolve_index;
use crate::python::template::{PyPatch, PyTemplate};
use crate::timeseries::FloatValue;
use std::borrow::Cow;

/// One named parameter, the component fields it sets and the initial values it sets.
#[pyclass(module = "rscm._lib.core", frozen, eq)]
#[pyo3(name = "Parameter")]
#[derive(Clone, PartialEq)]
pub struct PyParameter(pub Parameter);

#[pymethods]
impl PyParameter {
    #[new]
    #[pyo3(signature = (name, kind, default, targets = Vec::new(), initial_values = Vec::new()))]
    fn new(
        name: String,
        kind: ParameterKind,
        default: FloatValue,
        targets: Vec<(String, String)>,
        initial_values: Vec<String>,
    ) -> Self {
        let mut parameter = Parameter::new(name, kind, default);
        for (component, pointer) in targets {
            parameter = parameter.with_target(component, pointer);
        }
        for variable in initial_values {
            parameter = parameter.with_initial_value(variable);
        }
        Self(parameter)
    }

    #[getter]
    fn name(&self) -> &str {
        &self.0.name
    }

    #[getter]
    fn kind(&self) -> ParameterKind {
        self.0.kind
    }

    #[getter]
    fn default(&self) -> FloatValue {
        self.0.default
    }

    /// Each `(component, pointer)` field the parameter sets.
    #[getter]
    fn targets(&self) -> Vec<(String, String)> {
        self.0
            .targets
            .iter()
            .filter_map(|target| match target {
                ParameterTarget::Field { component, pointer } => {
                    Some((component.clone(), pointer.clone()))
                }
                ParameterTarget::InitialValue { .. } => None,
            })
            .collect()
    }

    /// Each variable whose initial value the parameter sets.
    #[getter]
    fn initial_values(&self) -> Vec<String> {
        self.0
            .targets
            .iter()
            .filter_map(|target| match target {
                ParameterTarget::InitialValue { variable } => Some(variable.clone()),
                ParameterTarget::Field { .. } => None,
            })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "Parameter({:?}, ParameterKind.{:?}, {:?}, targets={:?}, initial_values={:?})",
            self.0.name,
            self.0.kind,
            self.0.default,
            self.targets(),
            self.initial_values()
        )
    }
}

/// The parameters a template's members can vary, by name.
#[pyclass(module = "rscm._lib.core")]
#[pyo3(name = "ParameterSpace")]
pub struct PyParameterSpace(pub ParameterSpace);

#[pymethods]
impl PyParameterSpace {
    #[new]
    #[pyo3(signature = (parameters = Vec::new()))]
    fn new(parameters: Vec<PyRef<'_, PyParameter>>) -> Self {
        let mut space = ParameterSpace::new();
        for parameter in parameters {
            space.with_parameter(parameter.0.clone());
        }
        Self(space)
    }

    /// Add a parameter, replacing any earlier one of the same name.
    fn with_parameter<'py>(
        mut slf: PyRefMut<'py, Self>,
        parameter: PyRef<'_, PyParameter>,
    ) -> PyRefMut<'py, Self> {
        slf.0.with_parameter(parameter.0.clone());
        slf
    }

    fn get(&self, name: &str) -> Option<PyParameter> {
        self.0.get(name).cloned().map(PyParameter)
    }

    /// Each parameter's name, in the order added.
    fn names(&self) -> Vec<String> {
        self.0.iter().map(|p| p.name.clone()).collect()
    }

    fn __len__(&self) -> usize {
        self.0.iter().count()
    }

    fn __contains__(&self, name: &str) -> bool {
        self.0.get(name).is_some()
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let parameters: Vec<PyParameter> = self.0.iter().cloned().map(PyParameter).collect();
        PyList::new(py, parameters)?.try_iter().map(Bound::into_any)
    }

    fn __repr__(&self) -> String {
        let parameters: Vec<String> = self
            .0
            .iter()
            .map(|p| PyParameter(p.clone()).__repr__())
            .collect();
        format!("ParameterSpace([{}])", parameters.join(", "))
    }

    /// A patch setting each parameter in `values` on `template`'s components and initial values.
    fn patch(
        &self,
        template: PyRef<'_, PyTemplate>,
        values: &Bound<'_, PyAny>,
    ) -> PyResult<PyPatch> {
        let mut pairs: Vec<(String, FloatValue)> = Vec::new();
        for item in values.call_method0("items")?.try_iter()? {
            pairs.push(item?.extract()?);
        }
        let values: Vec<(&str, FloatValue)> = pairs.iter().map(|(n, v)| (n.as_str(), *v)).collect();
        template
            .0
            .patch(&self.0, &values)
            .map(PyPatch)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// One patch per row of `table`, a mapping from parameter name to a column of values.
    fn patches(
        &self,
        py: Python<'_>,
        template: PyRef<'_, PyTemplate>,
        table: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<PyPatch>> {
        let table = self.table(py, template, table)?;
        let pool = resolve_pool(None, None)?;
        let patches = py.detach(|| {
            pool.install(|| {
                (0..table.values.nrows())
                    .into_par_iter()
                    .map(|row| table.patch(row))
                    .collect::<Vec<_>>()
                    .into_iter()
                    .collect::<Result<Vec<Patch>, String>>()
            })
        });
        patches
            .map(|patches| patches.into_iter().map(PyPatch).collect())
            .map_err(PyValueError::new_err)
    }

    /// The rows of `table` as members whose patches are made as each runs, checking every row.
    fn patch_table(
        &self,
        py: Python<'_>,
        template: PyRef<'_, PyTemplate>,
        table: &Bound<'_, PyAny>,
    ) -> PyResult<PyPatchTable> {
        let table = self.table(py, template, table)?;
        let pool = resolve_pool(None, None)?;
        // Each patch is built and dropped, so a row that fails to rebuild fails here, not mid-run.
        py.detach(|| {
            pool.install(|| {
                (0..table.values.nrows())
                    .into_par_iter()
                    .map(|row| table.patch(row).map(drop))
                    .find_first(Result::is_err)
                    .unwrap_or(Ok(()))
            })
        })
        .map_err(PyValueError::new_err)?;
        Ok(table)
    }
}

impl PyParameterSpace {
    /// The rows of `table` as members, checking the columns and names but not the values.
    fn table(
        &self,
        py: Python<'_>,
        template: PyRef<'_, PyTemplate>,
        table: &Bound<'_, PyAny>,
    ) -> PyResult<PyPatchTable> {
        let columns = columns(py, table)?;
        let rows = columns.first().map_or(0, |(_, column)| column.len());
        if let Some((name, column)) = columns.iter().find(|(_, c)| c.len() != rows) {
            return Err(PyValueError::new_err(format!(
                "Column '{name}' has {} values, but column '{}' has {rows}",
                column.len(),
                columns[0].0
            )));
        }
        let template = &template.0;
        let space = &self.0;
        // A table with no rows has no members to patch, so its names go unchecked.
        let columns = if rows == 0 { Vec::new() } else { columns };
        let names: Vec<&str> = columns.iter().map(|(name, _)| name.as_str()).collect();
        let patcher = template
            .patcher(space, &names)
            .map_err(|e| PyValueError::new_err(format!("Row 0: {e}")))?;
        let values = Array2::from_shape_fn((rows, columns.len()), |(row, column)| {
            columns[column].1[row]
        });
        Ok(PyPatchTable {
            patcher: Arc::new(patcher),
            values: Arc::new(values),
        })
    }
}

/// Members of an ensemble as rows of parameter values,
/// each patched only while it runs, so an ensemble does not hold every member's patch.
#[pyclass(module = "rscm._lib.core", frozen)]
#[pyo3(name = "PatchTable")]
#[derive(Clone)]
pub struct PyPatchTable {
    pub patcher: Arc<Patcher>,
    /// One row per member, one column per name of the patcher.
    pub values: Arc<Array2<FloatValue>>,
}

impl PyPatchTable {
    pub fn members(&self) -> Members<'_> {
        Members::Table {
            patcher: &self.patcher,
            values: self.values.view(),
        }
    }

    fn patch(&self, row: usize) -> Result<Patch, String> {
        self.members()
            .patch(row)
            .map(Cow::into_owned)
            .map_err(|e| format!("Row {row}: {e}"))
    }
}

/// Each member's patch of a [`PyPatchTable`], made as it is reached.
#[pyclass(module = "rscm._lib.core", frozen)]
#[pyo3(name = "PatchTableIterator")]
pub struct PyPatchTableIterator {
    table: PyPatchTable,
    next: std::sync::atomic::AtomicUsize,
}

#[pymethods]
impl PyPatchTableIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<PyPatch>> {
        let row = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if row >= self.table.values.nrows() {
            return Ok(None);
        }
        py.detach(|| self.table.patch(row))
            .map(|patch| Some(PyPatch(patch)))
            .map_err(PyValueError::new_err)
    }
}

#[pymethods]
impl PyPatchTable {
    fn __len__(&self) -> usize {
        self.values.nrows()
    }

    /// The patch of member `index`.
    fn __getitem__(&self, py: Python<'_>, index: isize) -> PyResult<PyPatch> {
        let n = self.values.nrows();
        let row = resolve_index(index, n).ok_or_else(|| {
            PyIndexError::new_err(format!("member {index} is out of range for {n} members"))
        })?;
        py.detach(|| self.patch(row))
            .map(PyPatch)
            .map_err(PyValueError::new_err)
    }

    fn __iter__(&self) -> PyPatchTableIterator {
        PyPatchTableIterator {
            table: self.clone(),
            next: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// The parameter names, one per column of values.
    #[getter]
    fn names(&self) -> Vec<String> {
        self.patcher.names().to_vec()
    }

    fn __repr__(&self) -> String {
        format!(
            "PatchTable(members={}, names={:?})",
            self.values.nrows(),
            self.patcher.names()
        )
    }
}

/// Each `(name, column)` of `table` as floats, read through its `items()`.
fn columns(py: Python<'_>, table: &Bound<'_, PyAny>) -> PyResult<Vec<(String, Vec<FloatValue>)>> {
    let numpy = py.import("numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.getattr("float64")?)?;
    let mut columns = Vec::new();
    for item in table.call_method0("items")?.try_iter()? {
        let (name, column): (String, Bound<'_, PyAny>) = item?.extract()?;
        let array = numpy.call_method("asarray", (column,), Some(&kwargs))?;
        let array: PyReadonlyArray1<'_, FloatValue> = array.extract().map_err(|_| {
            PyValueError::new_err(format!("Column '{name}' is not one-dimensional"))
        })?;
        columns.push((name, array.as_array().to_vec()));
    }
    Ok(columns)
}
