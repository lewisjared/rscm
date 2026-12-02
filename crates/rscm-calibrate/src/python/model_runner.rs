//! Python bindings for the ModelRunner trait.
//!
//! This module provides a runner that wraps a Python function,
//! and one that runs members of a compiled template.

use crate::likelihood::{ModelOutput, VariableOutput};
use crate::model_runner::ModelRunner;
use crate::template_runner::TemplateRunner;
use crate::{Error, Result};
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rscm_core::errors::RSCMError;
use rscm_core::python::parameter_space::PyParameterSpace;
use rscm_core::python::pool::resolve_pool;
use rscm_core::python::template::{PyScenario, PyTemplate};
use std::sync::{Arc, Mutex};

/// A runner of a Python function, for calibrating any model Python can run.
///
/// The function receives a dict of parameter values
/// and returns a dict of variable outputs.
///
/// # Example
///
/// ```python
/// def run_model(parameters):
///     # parameters is a dict like {"climate_sensitivity": 3.0, "ocean_diffusivity": 1200.0}
///     # Build and run model...
///     return {
///         "Surface Air Temperature Change": {2020.0: 1.2, 2021.0: 1.3, ...},
///         "Ocean Heat Content": {2020.0: 100.0, 2021.0: 105.0, ...}
///     }
///
/// runner = FunctionRunner(
///     function=run_model,
///     parameter_names=["climate_sensitivity", "ocean_diffusivity"],
///     output_variables=["Surface Air Temperature Change", "Ocean Heat Content"]
/// )
/// ```
#[pyclass(name = "FunctionRunner")]
#[derive(Clone)]
pub struct PyFunctionRunner {
    /// Python callable that runs the model and returns its outputs
    function: Arc<Mutex<Py<PyAny>>>,
    /// Parameter names in indexed order
    parameter_names: Vec<String>,
    /// Output variable names to extract
    output_variables: Vec<String>,
    /// A KeyboardInterrupt or SystemExit raised during a run, re-raised once the run stops
    interrupt: Arc<Mutex<Option<PyErr>>>,
}

#[pymethods]
impl PyFunctionRunner {
    /// Create a new function runner.
    ///
    /// Parameters
    /// ----------
    /// function : callable
    ///     Python function that takes a dict of parameters and returns a dict of outputs.
    ///     Signature: `function(parameters: dict[str, float]) -> dict[str, dict[float, float]]`
    ///     The outer dict keys are variable names, inner dict keys are times.
    /// parameter_names : list[str]
    ///     Names of parameters in the order they appear in parameter vectors
    /// output_variables : list[str]
    ///     Names of variables to extract from model output
    ///
    /// Returns
    /// -------
    /// FunctionRunner
    ///     A new function runner instance
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If function is not callable
    ///
    /// Example
    /// -------
    /// ```python
    /// def my_model(parameters):
    ///     temp = parameters["sensitivity"] * parameters["forcing"]
    ///     return {"Surface Air Temperature Change": {2020.0: temp}}
    ///
    /// runner = FunctionRunner(
    ///     function=my_model,
    ///     parameter_names=["sensitivity", "forcing"],
    ///     output_variables=["Surface Air Temperature Change"]
    /// )
    /// ```
    #[new]
    fn new(
        py: Python<'_>,
        function: Py<PyAny>,
        parameter_names: Vec<String>,
        output_variables: Vec<String>,
    ) -> PyResult<Self> {
        if !function.bind(py).is_callable() {
            return Err(PyValueError::new_err("function must be callable"));
        }

        Ok(Self {
            function: Arc::new(Mutex::new(function)),
            parameter_names,
            output_variables,
            interrupt: Arc::new(Mutex::new(None)),
        })
    }

    /// Get parameter names.
    ///
    /// Returns
    /// -------
    /// list[str]
    ///     Names of parameters in indexed order
    #[getter]
    fn parameter_names(&self) -> Vec<String> {
        self.parameter_names.clone()
    }

    /// Get output variable names.
    ///
    /// Returns
    /// -------
    /// list[str]
    ///     Names of variables to extract from model output
    #[getter]
    fn output_variables(&self) -> Vec<String> {
        self.output_variables.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "FunctionRunner(parameter_names={:?}, output_variables={:?})",
            self.parameter_names, self.output_variables
        )
    }

    /// Run the model with a parameter vector.
    ///
    /// Parameters
    /// ----------
    /// parameters : list[float]
    ///     Parameter values in the order specified by parameter_names
    ///
    /// Returns
    /// -------
    /// dict[str, dict[float, float]]
    ///     Model outputs as {variable_name: {time: value}}
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If parameters length doesn't match parameter_names
    /// Exception
    ///     If model execution fails
    #[pyo3(name = "run")]
    fn py_run(&self, py: Python<'_>, parameters: Vec<f64>) -> PyResult<Py<PyAny>> {
        if parameters.len() != self.parameter_names.len() {
            return Err(PyValueError::new_err(format!(
                "Expected {} parameters, got {}",
                self.parameter_names.len(),
                parameters.len()
            )));
        }

        // Build parameter dict
        let param_dict = PyDict::new(py);
        for (name, value) in self.parameter_names.iter().zip(parameters.iter()) {
            param_dict.set_item(name, value)?;
        }

        let function = self.function.lock().unwrap();
        let result = function.bind(py).call1((param_dict,)).map_err(|e| {
            if e.is_instance_of::<PyException>(py) {
                PyValueError::new_err(format!("Model function failed: {}", e))
            } else {
                e
            }
        })?;

        Ok(result.into())
    }
}

impl PyFunctionRunner {
    /// Take the interrupt raised during the last run, if any.
    pub(crate) fn take_interrupt(&self) -> Option<PyErr> {
        self.interrupt.lock().unwrap().take()
    }

    fn is_interrupted(&self) -> bool {
        self.interrupt.lock().unwrap().is_some()
    }

    /// Call the function, keeping a KeyboardInterrupt, SystemExit or pending signal to re-raise.
    fn call_function<'py>(
        &self,
        py: Python<'py>,
        param_dict: Bound<'py, PyDict>,
    ) -> Result<Bound<'py, PyAny>> {
        let function = self.function.lock().unwrap();
        let result = py
            .check_signals()
            .and_then(|()| function.bind(py).call1((param_dict,)));
        result.map_err(|e| {
            if e.is_instance_of::<PyException>(py) {
                Error::ModelError(format!("Model function failed: {}", e))
            } else {
                let message = e.to_string();
                *self.interrupt.lock().unwrap() = Some(e);
                Error::Interrupted(message)
            }
        })
    }
}

impl ModelRunner for PyFunctionRunner {
    fn parameter_names(&self) -> &[String] {
        &self.parameter_names
    }

    fn run(&self, parameters: &[f64]) -> Result<ModelOutput> {
        if parameters.len() != self.parameter_names.len() {
            return Err(Error::SamplingError(format!(
                "Expected {} parameters, got {}",
                self.parameter_names.len(),
                parameters.len()
            )));
        }

        // Call Python function with GIL
        Python::attach(|py| {
            // Build parameter dict
            let param_dict = PyDict::new(py);
            for (name, value) in self.parameter_names.iter().zip(parameters.iter()) {
                param_dict.set_item(name, value).map_err(|e| {
                    Error::SamplingError(format!("Failed to create parameter dict: {}", e))
                })?;
            }

            let result = self.call_function(py, param_dict)?;

            // Parse result: dict[str, dict[float, float]]
            let result_dict = result
                .cast::<PyDict>()
                .map_err(|_| Error::ModelError("Model function must return a dict".to_string()))?;

            let mut output = ModelOutput::new();

            for (var_name, var_data) in result_dict.iter() {
                let var_name_str: String = var_name
                    .extract()
                    .map_err(|_| Error::ModelError("Variable names must be strings".to_string()))?;

                // Check if this is a requested output variable
                if !self.output_variables.contains(&var_name_str) {
                    continue;
                }

                let var_dict = var_data.cast::<PyDict>().map_err(|_| {
                    Error::ModelError(format!("Variable '{}' data must be a dict", var_name_str))
                })?;

                let mut var_output = VariableOutput::new(var_name_str.clone());

                for (time, value) in var_dict.iter() {
                    let time_f64: f64 = time.extract().map_err(|_| {
                        Error::ModelError(format!(
                            "Time values must be floats for variable '{}'",
                            var_name_str
                        ))
                    })?;

                    let value_f64: f64 = value.extract().map_err(|_| {
                        Error::ModelError(format!(
                            "Output values must be floats for variable '{}'",
                            var_name_str
                        ))
                    })?;

                    if !value_f64.is_finite() {
                        return Err(Error::ModelError(format!(
                            "Model output contains NaN or infinity for variable '{}' at time {}",
                            var_name_str, time_f64
                        )));
                    }

                    var_output.add(time_f64, value_f64);
                }

                output.add_variable(var_output);
            }

            // Verify all requested variables are present
            for var_name in &self.output_variables {
                if !output.variables.contains_key(var_name) {
                    return Err(Error::ModelError(format!(
                        "Model output missing required variable: {}",
                        var_name
                    )));
                }
            }

            Ok(output)
        })
    }

    fn run_batch(&self, parameter_sets: &[Vec<f64>]) -> Vec<Result<ModelOutput>> {
        // Sequential: the GIL prevents parallel calls to a Python callable.
        parameter_sets
            .iter()
            .map(|parameters| {
                if self.is_interrupted() {
                    Err(Error::Interrupted(
                        "an earlier run was interrupted".to_string(),
                    ))
                } else {
                    self.run(parameters)
                }
            })
            .collect()
    }
}

/// Runs members of one template and scenario, patched by parameter name, in parallel batches.
///
/// The template is compiled and the scenario prepared once, so a proposal costs a patch and a run.
/// Each output's values are taken as its global mean for a grid variable, skipping NaN.
///
/// Raises ValueError for a parameter not in `space` or whose kind is not Value,
/// for an output the template does not store, or for a scenario another template prepared.
#[pyclass(name = "Runner", frozen)]
#[derive(Clone)]
pub struct PyRunner(Arc<TemplateRunner>);

#[pymethods]
impl PyRunner {
    /// Take `(template, scenario, space)`, or `(adapter, structure, inputs, time_axis)`
    /// staged as `rscm.run_one` stages them.
    #[new]
    #[pyo3(signature = (template, scenario, space, time_axis = None, *, parameters, outputs, n_threads = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        template: Bound<'_, PyAny>,
        scenario: Bound<'_, PyAny>,
        space: Bound<'_, PyAny>,
        time_axis: Option<Bound<'_, PyAny>>,
        parameters: Vec<String>,
        outputs: Vec<String>,
        n_threads: Option<usize>,
    ) -> PyResult<Self> {
        let (template, scenario, space) = match time_axis {
            None => (template, scenario, space),
            Some(time_axis) => {
                let staged = py
                    .import("rscm.runners")?
                    .getattr("_compile_one")?
                    .call1((template, scenario, space, time_axis))?;
                (
                    staged.get_item(1)?,
                    staged.get_item(2)?,
                    staged.get_item(3)?,
                )
            }
        };
        let template = template.extract::<PyRef<'_, PyTemplate>>()?.0.clone();
        let scenario = scenario.extract::<PyRef<'_, PyScenario>>()?.0.clone();
        let space = space.extract::<PyRef<'_, PyParameterSpace>>()?.0.clone();
        let pool = resolve_pool(n_threads, None)?;
        // Released because checking the outputs starts pool workers, which take the GIL.
        py.detach(|| TemplateRunner::new(template, scenario, space, parameters, outputs, pool))
            .map(|runner| Self(Arc::new(runner)))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[getter]
    fn parameter_names(&self) -> Vec<String> {
        self.0.parameter_names().to_vec()
    }

    #[getter]
    fn output_variables(&self) -> Vec<String> {
        self.0.outputs().to_vec()
    }

    #[getter]
    fn n_threads(&self) -> usize {
        self.0.n_threads()
    }

    fn __repr__(&self) -> String {
        format!(
            "Runner(parameter_names={:?}, output_variables={:?}, n_threads={})",
            self.0.parameter_names(),
            self.0.outputs(),
            self.0.n_threads()
        )
    }
}

impl PyRunner {
    pub(crate) fn take_interrupt(&self) -> Option<PyErr> {
        self.0.take_interrupt().map(PyErr::from)
    }

    /// Keep a pending signal's exception, as the function runner does before each proposal,
    /// so the runner's next run stops.
    fn check_signals(&self) {
        if let Err(err) = Python::attach(|py| py.check_signals()) {
            self.0.convert_error(RSCMError::Interrupt(err));
        }
    }
}

/// Either runner an estimator accepts from Python.
#[derive(FromPyObject, Clone)]
pub enum AnyRunner {
    Function(PyFunctionRunner),
    Template(PyRunner),
}

impl AnyRunner {
    /// Take the interrupt raised during the last run, if any.
    pub(crate) fn take_interrupt(&self) -> Option<PyErr> {
        match self {
            Self::Function(runner) => runner.take_interrupt(),
            Self::Template(runner) => runner.take_interrupt(),
        }
    }
}

impl ModelRunner for AnyRunner {
    fn parameter_names(&self) -> &[String] {
        match self {
            Self::Function(runner) => ModelRunner::parameter_names(runner),
            Self::Template(runner) => runner.0.parameter_names(),
        }
    }

    fn run(&self, parameters: &[f64]) -> Result<ModelOutput> {
        match self {
            Self::Function(runner) => runner.run(parameters),
            Self::Template(runner) => {
                runner.check_signals();
                runner.0.run(parameters)
            }
        }
    }

    fn run_batch(&self, parameter_sets: &[Vec<f64>]) -> Vec<Result<ModelOutput>> {
        match self {
            Self::Function(runner) => runner.run_batch(parameter_sets),
            Self::Template(runner) => {
                runner.check_signals();
                runner.0.run_batch(parameter_sets)
            }
        }
    }

    fn run_batch_until(
        &self,
        parameter_sets: &[Vec<f64>],
        end: Option<f64>,
    ) -> Vec<Result<ModelOutput>> {
        match self {
            Self::Function(runner) => runner.run_batch(parameter_sets),
            Self::Template(runner) => {
                runner.check_signals();
                runner.0.run_batch_until(parameter_sets, end)
            }
        }
    }
}
