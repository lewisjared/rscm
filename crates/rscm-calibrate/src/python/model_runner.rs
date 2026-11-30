//! Python bindings for ModelRunner.
//!
//! This module provides a Python-callable model runner that wraps a Python function,
//! and one that runs members of a compiled template.

use crate::likelihood::{ModelOutput, VariableOutput};
use crate::model_runner::ModelRunner;
use crate::template_runner::TemplateRunner;
use crate::{Error, Result};
use pyo3::exceptions::{PyException, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use rscm_core::errors::RSCMError;
use rscm_core::python::parameter_space::PyParameterSpace;
use rscm_core::python::pool::resolve_pool;
use rscm_core::python::template::{PyScenario, PyTemplate};
use std::sync::{Arc, Mutex};

/// Python wrapper for ModelRunner trait.
///
/// This class allows Python code to provide a model factory function that will be
/// called during calibration. The factory receives a dict of parameter values and
/// should return a dict of variable outputs.
///
/// # Example
///
/// ```python
/// def model_factory(parameters):
///     # parameters is a dict like {"climate_sensitivity": 3.0, "ocean_diffusivity": 1200.0}
///     # Build and run model...
///     return {
///         "Surface Air Temperature Change": {2020.0: 1.2, 2021.0: 1.3, ...},
///         "Ocean Heat Content": {2020.0: 100.0, 2021.0: 105.0, ...}
///     }
///
/// runner = ModelRunner(
///     model_factory=model_factory,
///     parameter_names=["climate_sensitivity", "ocean_diffusivity"],
///     output_variables=["Surface Air Temperature Change", "Ocean Heat Content"]
/// )
/// ```
#[pyclass(name = "ModelRunner")]
#[derive(Clone)]
pub struct PyModelRunner {
    /// Python callable that creates and runs models
    factory: Arc<Mutex<Py<PyAny>>>,
    /// Parameter names in indexed order
    parameter_names: Vec<String>,
    /// Output variable names to extract
    output_variables: Vec<String>,
    /// A KeyboardInterrupt or SystemExit raised during a run, re-raised once the run stops
    interrupt: Arc<Mutex<Option<PyErr>>>,
}

#[pymethods]
impl PyModelRunner {
    /// Create a new model runner.
    ///
    /// Parameters
    /// ----------
    /// model_factory : callable
    ///     Python function that takes a dict of parameters and returns a dict of outputs.
    ///     Signature: `model_factory(parameters: dict[str, float]) -> dict[str, dict[float, float]]`
    ///     The outer dict keys are variable names, inner dict keys are times.
    /// parameter_names : list[str]
    ///     Names of parameters in the order they appear in parameter vectors
    /// output_variables : list[str]
    ///     Names of variables to extract from model output
    ///
    /// Returns
    /// -------
    /// ModelRunner
    ///     A new model runner instance
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If model_factory is not callable
    ///
    /// Example
    /// -------
    /// ```python
    /// def my_model(parameters):
    ///     temp = parameters["sensitivity"] * parameters["forcing"]
    ///     return {"Surface Air Temperature Change": {2020.0: temp}}
    ///
    /// runner = ModelRunner(
    ///     model_factory=my_model,
    ///     parameter_names=["sensitivity", "forcing"],
    ///     output_variables=["Surface Air Temperature Change"]
    /// )
    /// ```
    #[new]
    fn new(
        py: Python<'_>,
        model_factory: Py<PyAny>,
        parameter_names: Vec<String>,
        output_variables: Vec<String>,
    ) -> PyResult<Self> {
        // Verify callable
        if !model_factory.bind(py).is_callable() {
            return Err(PyValueError::new_err("model_factory must be callable"));
        }

        Ok(Self {
            factory: Arc::new(Mutex::new(model_factory)),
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
            "ModelRunner(parameter_names={:?}, output_variables={:?})",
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

        // Call factory and return result directly
        let factory = self.factory.lock().unwrap();
        let result = factory.bind(py).call1((param_dict,)).map_err(|e| {
            if e.is_instance_of::<PyException>(py) {
                PyValueError::new_err(format!("Model factory failed: {}", e))
            } else {
                e
            }
        })?;

        Ok(result.into())
    }
}

impl PyModelRunner {
    /// Take the interrupt raised during the last run, if any.
    pub(crate) fn take_interrupt(&self) -> Option<PyErr> {
        self.interrupt.lock().unwrap().take()
    }

    fn is_interrupted(&self) -> bool {
        self.interrupt.lock().unwrap().is_some()
    }

    /// Call the factory, keeping a KeyboardInterrupt, SystemExit or pending signal to re-raise.
    fn call_factory<'py>(
        &self,
        py: Python<'py>,
        param_dict: Bound<'py, PyDict>,
    ) -> Result<Bound<'py, PyAny>> {
        let factory = self.factory.lock().unwrap();
        let result = py
            .check_signals()
            .and_then(|()| factory.bind(py).call1((param_dict,)));
        result.map_err(|e| {
            if e.is_instance_of::<PyException>(py) {
                Error::ModelError(format!("Model factory failed: {}", e))
            } else {
                let message = e.to_string();
                *self.interrupt.lock().unwrap() = Some(e);
                Error::Interrupted(message)
            }
        })
    }
}

impl ModelRunner for PyModelRunner {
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

            let result = self.call_factory(py, param_dict)?;

            // Parse result: dict[str, dict[float, float]]
            let result_dict = result
                .cast::<PyDict>()
                .map_err(|_| Error::ModelError("Model factory must return a dict".to_string()))?;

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
    #[pyo3(signature = (*args, parameters, outputs, n_threads = None))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        parameters: Vec<String>,
        outputs: Vec<String>,
        n_threads: Option<usize>,
    ) -> PyResult<Self> {
        let staged = match args.len() {
            3 => args.clone(),
            4 => {
                let staged = py
                    .import("rscm.runners")?
                    .getattr("_compile_one")?
                    .call1(args)?;
                PyTuple::new(py, staged.cast::<PyTuple>()?.iter().skip(1))?
            }
            n => {
                return Err(PyTypeError::new_err(format!(
                    "Runner takes 3 or 4 positional arguments, not {n}"
                )))
            }
        };
        let template = staged
            .get_item(0)?
            .extract::<PyRef<'_, PyTemplate>>()?
            .0
            .clone();
        let scenario = staged
            .get_item(1)?
            .extract::<PyRef<'_, PyScenario>>()?
            .0
            .clone();
        let space = staged
            .get_item(2)?
            .extract::<PyRef<'_, PyParameterSpace>>()?
            .0
            .clone();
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

    /// Keep a pending signal's exception, as the factory runner does before each proposal,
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
    Factory(PyModelRunner),
    Template(PyRunner),
}

impl AnyRunner {
    /// Take the interrupt raised during the last run, if any.
    pub(crate) fn take_interrupt(&self) -> Option<PyErr> {
        match self {
            Self::Factory(runner) => runner.take_interrupt(),
            Self::Template(runner) => runner.take_interrupt(),
        }
    }
}

impl ModelRunner for AnyRunner {
    fn parameter_names(&self) -> &[String] {
        match self {
            Self::Factory(runner) => ModelRunner::parameter_names(runner),
            Self::Template(runner) => runner.0.parameter_names(),
        }
    }

    fn run(&self, parameters: &[f64]) -> Result<ModelOutput> {
        match self {
            Self::Factory(runner) => runner.run(parameters),
            Self::Template(runner) => {
                runner.check_signals();
                runner.0.run(parameters)
            }
        }
    }

    fn run_batch(&self, parameter_sets: &[Vec<f64>]) -> Vec<Result<ModelOutput>> {
        match self {
            Self::Factory(runner) => runner.run_batch(parameter_sets),
            Self::Template(runner) => {
                runner.check_signals();
                runner.0.run_batch(parameter_sets)
            }
        }
    }
}
