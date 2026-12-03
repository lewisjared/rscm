//! Model runner trait for calibration.
//!
//! This module provides the interface between calibration algorithms and climate models.
//! The ModelRunner trait defines how to run models with parameter vectors and extract
//! outputs for comparison with observations.

use crate::likelihood::ModelOutput;
use crate::parameter_set::ParameterSet;
use crate::{Error, Result};

/// Trait for running models with parameter vectors.
///
/// This trait provides the interface between calibration algorithms and climate models.
/// Implementations handle:
/// - Mapping indexed parameter vectors to model parameters
/// - Running the model
/// - Extracting relevant outputs
/// - Handling model failures
///
/// # Design
///
/// Parameters are indexed (`Vec<f64>`) rather than named (`HashMap<String, f64>`) for performance.
/// The parameter order is defined by `parameter_names()` and must remain consistent across all
/// method calls.
///
/// # Example
///
/// ```ignore
/// let runner = MyModelRunner::new(/* ... */);
/// let parameter_names = runner.parameter_names();
/// // parameter_names = ["climate_sensitivity", "ocean_diffusivity"]
///
/// let parameters = vec![3.0, 1200.0];  // Must match order of parameter_names
/// let output = runner.run(&parameters)?;
/// ```
pub trait ModelRunner {
    /// Get the names of parameters in the order they appear in parameter vectors.
    ///
    /// This defines the indexed parameter order used by `run()` and `run_batch()`.
    /// The order must remain consistent for the lifetime of the ModelRunner.
    fn parameter_names(&self) -> &[String];

    /// Run the model with the given parameter vector.
    ///
    /// # Arguments
    ///
    /// * `parameters` - Parameter values indexed by `parameter_names()` order
    ///
    /// # Returns
    ///
    /// Model output for the requested variables, or an error if the model fails.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Parameter vector length doesn't match `parameter_names().len()`
    /// - Model construction fails (invalid parameters)
    /// - Model execution fails (solver divergence, NaN, etc.)
    /// - Output extraction fails (missing variables)
    fn run(&self, parameters: &[f64]) -> Result<ModelOutput>;

    /// Run the model for multiple parameter vectors.
    ///
    /// Default implementation calls `run()` sequentially. Implementations can override
    /// this to use parallel execution via rayon.
    ///
    /// # Arguments
    ///
    /// * `parameter_sets` - Multiple parameter vectors to evaluate
    ///
    /// # Returns
    ///
    /// Vector of results in the same order as `parameter_sets`. Failed runs are returned
    /// as `Err` values (not filtered out).
    ///
    /// # Errors
    ///
    /// Individual model failures are returned as `Err` items in the result vector.
    /// The method itself only fails if there's a fundamental problem (e.g., thread pool error).
    fn run_batch(&self, parameter_sets: &[Vec<f64>]) -> Vec<Result<ModelOutput>> {
        let mut interrupted = false;
        parameter_sets
            .iter()
            .map(|parameters| {
                if interrupted {
                    return Err(Error::Interrupted(
                        "an earlier run was interrupted".to_string(),
                    ));
                }
                let result = self.run(parameters);
                interrupted = matches!(result, Err(Error::Interrupted(_)));
                result
            })
            .collect()
    }

    /// [`Self::run_batch`], where outputs are only needed up to `end`, or for every time if `None`.
    ///
    /// A runner may stop each run once it reaches `end`. The default runs to the end.
    fn run_batch_until(
        &self,
        parameter_sets: &[Vec<f64>],
        end: Option<f64>,
    ) -> Vec<Result<ModelOutput>> {
        let _ = end;
        self.run_batch(parameter_sets)
    }
}

/// Maps vectors in [`ParameterSet`] order to the order of a runner's `parameter_names`.
///
/// Runners and parameter sets may list the same names in different orders.
#[derive(Debug, Clone)]
pub(crate) struct ParameterOrder(Option<Vec<usize>>);

impl ParameterOrder {
    /// Fails unless `runner_names` names each parameter in `parameters` exactly once.
    pub(crate) fn new(parameters: &ParameterSet, runner_names: &[String]) -> Result<Self> {
        let names = parameters.parameter_names();
        if names
            .iter()
            .copied()
            .eq(runner_names.iter().map(String::as_str))
        {
            return Ok(Self(None));
        }
        let order: Option<Vec<usize>> = runner_names
            .iter()
            .map(|name| names.iter().position(|p| p == name))
            .collect();
        match order {
            Some(order) if order.len() == names.len() && is_permutation(&order) => {
                Ok(Self(Some(order)))
            }
            _ => Err(Error::InvalidParameter(format!(
                "runner parameter_names {runner_names:?} must name each ParameterSet parameter \
                 {names:?} exactly once"
            ))),
        }
    }

    /// `values` (in parameter set order) in the runner's order.
    pub(crate) fn apply<'a>(&self, values: &'a [f64]) -> std::borrow::Cow<'a, [f64]> {
        match &self.0 {
            None => std::borrow::Cow::Borrowed(values),
            Some(order) => std::borrow::Cow::Owned(order.iter().map(|&i| values[i]).collect()),
        }
    }
}

fn is_permutation(order: &[usize]) -> bool {
    let mut seen = vec![false; order.len()];
    order
        .iter()
        .all(|&i| !std::mem::replace(&mut seen[i], true))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::likelihood::VariableOutput;

    #[test]
    fn a_default_batch_runs_nothing_after_an_interrupt() {
        struct Interrupting(std::sync::Mutex<usize>, Vec<String>);

        impl ModelRunner for Interrupting {
            fn parameter_names(&self) -> &[String] {
                &self.1
            }

            fn run(&self, parameters: &[f64]) -> Result<ModelOutput> {
                *self.0.lock().unwrap() += 1;
                match parameters[0] {
                    1.0 => Err(Error::ModelError("boom".to_string())),
                    2.0 => Err(Error::Interrupted("stop".to_string())),
                    _ => Ok(ModelOutput::new()),
                }
            }
        }

        let runner = Interrupting(Default::default(), vec!["x".to_string()]);
        let results = runner.run_batch(&[vec![0.0], vec![1.0], vec![2.0], vec![0.0], vec![0.0]]);
        assert_eq!(*runner.0.lock().unwrap(), 3);
        assert_eq!(results.len(), 5);
        assert!(results[0].is_ok());
        assert!(matches!(results[1], Err(Error::ModelError(_))));
        assert!(results[2..]
            .iter()
            .all(|r| matches!(r, Err(Error::Interrupted(_)))));
    }

    /// Simple test implementation that squares parameters
    struct TestRunner {
        parameter_names: Vec<String>,
        output_variables: Vec<String>,
    }

    impl TestRunner {
        fn new() -> Self {
            Self {
                parameter_names: vec!["param1".to_string(), "param2".to_string()],
                output_variables: vec!["output1".to_string()],
            }
        }
    }

    impl ModelRunner for TestRunner {
        fn parameter_names(&self) -> &[String] {
            &self.parameter_names
        }

        fn run(&self, parameters: &[f64]) -> Result<ModelOutput> {
            if parameters.len() != self.parameter_names.len() {
                return Err(Error::ModelError(format!(
                    "Expected {} parameters, got {}",
                    self.parameter_names.len(),
                    parameters.len()
                )));
            }

            // Simple test: output is sum of squared parameters
            let value = parameters.iter().map(|&p| p * p).sum::<f64>();

            let mut output = ModelOutput::new();
            let mut var = VariableOutput::new(&self.output_variables[0]);
            var.add(2020.0, value);
            output.add_variable(var);

            Ok(output)
        }
    }

    #[test]
    fn test_parameter_names() {
        let runner = TestRunner::new();
        assert_eq!(runner.parameter_names(), &["param1", "param2"]);
    }

    #[test]
    fn test_run_success() {
        let runner = TestRunner::new();
        let parameters = vec![3.0, 4.0]; // 3^2 + 4^2 = 9 + 16 = 25
        let output = runner.run(&parameters).unwrap();

        let var = output.get_variable("output1").unwrap();
        assert_eq!(var.get(2020.0), Some(25.0));
    }

    #[test]
    fn test_run_wrong_parameter_count() {
        let runner = TestRunner::new();
        let parameters = vec![3.0]; // Wrong length
        let result = runner.run(&parameters);

        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), Error::ModelError(_)));
    }

    #[test]
    fn test_run_batch_default_implementation() {
        let runner = TestRunner::new();
        let parameter_sets = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];

        let results = runner.run_batch(&parameter_sets);

        assert_eq!(results.len(), 3);

        // Check first result: 1^2 + 2^2 = 5
        let output1 = results[0].as_ref().unwrap();
        assert_eq!(
            output1.get_variable("output1").unwrap().get(2020.0),
            Some(5.0)
        );

        // Check second result: 3^2 + 4^2 = 25
        let output2 = results[1].as_ref().unwrap();
        assert_eq!(
            output2.get_variable("output1").unwrap().get(2020.0),
            Some(25.0)
        );

        // Check third result: 5^2 + 6^2 = 61
        let output3 = results[2].as_ref().unwrap();
        assert_eq!(
            output3.get_variable("output1").unwrap().get(2020.0),
            Some(61.0)
        );
    }

    #[test]
    fn test_run_batch_with_failures() {
        let runner = TestRunner::new();
        let parameter_sets = vec![
            vec![1.0, 2.0], // Valid
            vec![3.0],      // Invalid - wrong length
            vec![4.0, 5.0], // Valid
        ];

        let results = runner.run_batch(&parameter_sets);

        assert_eq!(results.len(), 3);
        assert!(results[0].is_ok());
        assert!(results[1].is_err());
        assert!(results[2].is_ok());
    }

    fn names(names: &[&str]) -> Vec<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parameter_order_maps_by_name() {
        let mut parameters = ParameterSet::new();
        parameters.add("a", Box::new(crate::Uniform::new(0.0, 1.0).unwrap()));
        parameters.add("b", Box::new(crate::Uniform::new(0.0, 1.0).unwrap()));

        let same = ParameterOrder::new(&parameters, &names(&["a", "b"])).unwrap();
        assert_eq!(same.apply(&[1.0, 2.0]).as_ref(), &[1.0, 2.0]);

        let swapped = ParameterOrder::new(&parameters, &names(&["b", "a"])).unwrap();
        assert_eq!(swapped.apply(&[1.0, 2.0]).as_ref(), &[2.0, 1.0]);

        for bad in [&["a"][..], &["a", "c"], &["a", "a"], &["a", "b", "c"]] {
            let err = ParameterOrder::new(&parameters, &names(bad)).unwrap_err();
            assert!(err.to_string().contains("parameter_names"));
        }
    }
}
