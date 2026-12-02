//! Point estimation for finding optimal parameter sets.
//!
//! This module provides infrastructure for point estimation (optimisation)
//! of model parameters by maximising the likelihood function.

use crate::{
    likelihood::{log_posterior, LikelihoodFn},
    model_runner::{ModelRunner, ParameterOrder},
    parameter_set::ParameterSet,
    target::Target,
    Error, Result,
};

/// Point estimator for finding optimal parameter sets.
///
/// Wraps the calibration components (parameters, model runner, likelihood, target)
/// and tracks all evaluated points and their likelihoods during optimisation.
pub struct PointEstimator<R: ModelRunner, L: LikelihoodFn> {
    /// Parameter set defining the prior distributions and bounds
    pub(crate) parameters: ParameterSet,

    /// Model runner for evaluating parameter sets
    runner: R,

    /// Likelihood function for computing log probability
    likelihood: L,

    /// Target observations
    target: Target,

    /// All evaluated parameter vectors (each row is one evaluation)
    evaluated_parameters: Vec<Vec<f64>>,

    /// Log likelihood values for each evaluated parameter set
    evaluated_log_likelihoods: Vec<f64>,

    /// Maps parameter set order to the runner's parameter order
    order: ParameterOrder,
}

impl<R: ModelRunner, L: LikelihoodFn> PointEstimator<R, L> {
    /// Create a new point estimator.
    ///
    /// # Arguments
    ///
    /// * `parameters` - Parameter set defining priors and bounds
    /// * `runner` - Model runner for evaluating parameter sets
    /// * `likelihood` - Likelihood function
    /// * `target` - Target observations
    ///
    /// # Errors
    ///
    /// Fails unless the runner's `parameter_names` name each parameter exactly once.
    /// The runner may list them in a different order: values are passed to it by name.
    pub fn new(parameters: ParameterSet, runner: R, likelihood: L, target: Target) -> Result<Self> {
        let order = ParameterOrder::new(&parameters, runner.parameter_names())?;
        Ok(Self {
            parameters,
            runner,
            likelihood,
            target,
            evaluated_parameters: Vec::new(),
            evaluated_log_likelihoods: Vec::new(),
            order,
        })
    }

    /// Get the model runner.
    pub fn runner(&self) -> &R {
        &self.runner
    }

    /// Get the number of parameters.
    pub fn n_parameters(&self) -> usize {
        self.parameters.len()
    }

    /// Get the parameter names.
    pub fn parameter_names(&self) -> Vec<&str> {
        self.parameters.parameter_names()
    }

    /// Get the parameter bounds for optimisation.
    ///
    /// Returns `(lower_bounds, upper_bounds)` as vectors.
    pub fn bounds(&self) -> (Vec<f64>, Vec<f64>) {
        self.parameters.bounds()
    }

    /// Evaluate the log posterior for a parameter vector.
    ///
    /// This method runs the model, computes the likelihood, and tracks
    /// the evaluation in the internal history.
    ///
    /// # Arguments
    ///
    /// * `parameters` - Parameter vector (must match order of parameter_names)
    ///
    /// # Returns
    ///
    /// The log posterior value. Returns negative infinity if:
    /// - Parameter is outside prior support
    /// - Model execution fails
    /// - Likelihood computation fails
    pub fn evaluate(&mut self, parameters: &[f64]) -> f64 {
        self.try_evaluate(parameters).unwrap_or(f64::NEG_INFINITY)
    }

    /// Evaluate the log posterior, returning why a prior, model or likelihood evaluation failed.
    ///
    /// A point outside the prior support is `Ok(-inf)`.
    /// The evaluation is recorded in the history either way.
    pub(crate) fn try_evaluate(&mut self, parameters: &[f64]) -> Result<f64> {
        let result = self.log_posterior_and_likelihood(parameters);
        let log_likelihood = result.as_ref().map_or(f64::NEG_INFINITY, |&(_, ll)| ll);

        self.evaluated_parameters.push(parameters.to_vec());
        self.evaluated_log_likelihoods.push(log_likelihood);

        result.map(|(log_posterior, _)| log_posterior)
    }

    /// [`Self::try_evaluate`] for many points, running the model for them as one batch.
    ///
    /// Results and the history are in the order of `parameter_sets`, ending at an interrupt.
    pub(crate) fn try_evaluate_batch(&mut self, parameter_sets: &[Vec<f64>]) -> Vec<Result<f64>> {
        let in_support: Vec<bool> = parameter_sets
            .iter()
            .map(|p| self.parameters.log_prior(p).is_ok_and(|lp| lp.is_finite()))
            .collect();
        let runner_sets: Vec<Vec<f64>> = parameter_sets
            .iter()
            .zip(&in_support)
            .filter(|(_, &run)| run)
            .map(|(p, _)| self.order.apply(p).into_owned())
            .collect();
        let end = self.likelihood.last_time(&self.target);
        let mut outputs = self.runner.run_batch_until(&runner_sets, end).into_iter();
        let mut results = Vec::with_capacity(parameter_sets.len());
        for (parameters, &run) in parameter_sets.iter().zip(&in_support) {
            let output = if run { outputs.next() } else { None };
            let result = log_posterior(
                &self.parameters,
                parameters,
                || output.expect("the model ran for every point in the prior support"),
                &self.likelihood,
                &self.target,
            );
            self.evaluated_parameters.push(parameters.clone());
            self.evaluated_log_likelihoods
                .push(result.as_ref().map_or(f64::NEG_INFINITY, |&(_, ll)| ll));
            let interrupted = matches!(result, Err(Error::Interrupted(_)));
            results.push(result.map(|(log_posterior, _)| log_posterior));
            if interrupted {
                break;
            }
        }
        results
    }

    fn log_posterior_and_likelihood(&self, parameters: &[f64]) -> Result<(f64, f64)> {
        log_posterior(
            &self.parameters,
            parameters,
            || self.runner.run(&self.order.apply(parameters)),
            &self.likelihood,
            &self.target,
        )
    }

    /// Get all evaluated parameter vectors.
    ///
    /// Returns a reference to the history of all parameter sets evaluated.
    pub fn evaluated_parameters(&self) -> &[Vec<f64>] {
        &self.evaluated_parameters
    }

    /// Get all evaluated log likelihood values.
    ///
    /// Returns a reference to the history of log likelihoods.
    /// Note: These are log likelihoods, not log posteriors (prior not included).
    pub fn evaluated_log_likelihoods(&self) -> &[f64] {
        &self.evaluated_log_likelihoods
    }

    /// Get the best parameter set found so far.
    ///
    /// Returns the parameter vector with the highest log likelihood,
    /// along with its log likelihood value.
    ///
    /// Returns `None` if no valid evaluations have been performed yet.
    pub fn best(&self) -> Option<(&[f64], f64)> {
        if self.evaluated_log_likelihoods.is_empty() {
            return None;
        }

        let mut best_idx = 0;
        let mut best_ll = self.evaluated_log_likelihoods[0];

        for (i, &ll) in self.evaluated_log_likelihoods.iter().enumerate().skip(1) {
            if ll > best_ll {
                best_ll = ll;
                best_idx = i;
            }
        }

        Some((&self.evaluated_parameters[best_idx], best_ll))
    }

    /// Clear the evaluation history.
    ///
    /// This can be useful when running multiple optimisation attempts
    /// and you want to track each attempt separately.
    pub fn clear_history(&mut self) {
        self.evaluated_parameters.clear();
        self.evaluated_log_likelihoods.clear();
    }

    /// Get the number of evaluations performed.
    pub fn n_evaluations(&self) -> usize {
        self.evaluated_parameters.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GaussianLikelihood, Normal, Observation};

    struct ConstantModel {
        parameter_names: Vec<String>,
        constant_value: f64,
    }

    impl ConstantModel {
        fn new(constant_value: f64) -> Self {
            Self {
                parameter_names: vec!["x".to_string()],
                constant_value,
            }
        }
    }

    impl ModelRunner for ConstantModel {
        fn parameter_names(&self) -> &[String] {
            &self.parameter_names
        }

        fn run(&self, _params: &[f64]) -> crate::Result<crate::likelihood::ModelOutput> {
            let mut output = crate::likelihood::ModelOutput::new();
            let mut var_output = crate::likelihood::VariableOutput::new("y");
            var_output.add(0.0, self.constant_value);
            var_output.add(1.0, self.constant_value);
            output.add_variable(var_output);
            Ok(output)
        }
    }

    #[test]
    fn test_point_estimator_creation() {
        let mut parameters = ParameterSet::new();
        parameters.add("x", Box::new(Normal::new(0.0, 1.0).unwrap()));

        let runner = ConstantModel::new(5.0);
        let likelihood = GaussianLikelihood::default();
        let target = Target::new();

        let estimator = PointEstimator::new(parameters, runner, likelihood, target).unwrap();

        assert_eq!(estimator.n_parameters(), 1);
        assert_eq!(estimator.parameter_names(), vec!["x"]);
        assert_eq!(estimator.n_evaluations(), 0);
    }

    #[test]
    fn test_point_estimator_evaluate() {
        let mut parameters = ParameterSet::new();
        parameters.add("x", Box::new(Normal::new(0.0, 1.0).unwrap()));

        let runner = ConstantModel::new(5.0);
        let likelihood = GaussianLikelihood::default();

        let mut target = Target::new();
        let obs1 = Observation::new(0.0, 5.0, 0.1).unwrap();
        let obs2 = Observation::new(1.0, 5.0, 0.1).unwrap();
        target
            .add_variable("y")
            .add_observation(obs1)
            .add_observation(obs2);

        let mut estimator = PointEstimator::new(parameters, runner, likelihood, target).unwrap();

        // Evaluate at x=0.0 (mean of prior)
        let log_post = estimator.evaluate(&[0.0]);
        assert!(log_post.is_finite());

        // Check history
        assert_eq!(estimator.n_evaluations(), 1);
        assert_eq!(estimator.evaluated_parameters(), &[vec![0.0]]);
        assert_eq!(estimator.evaluated_log_likelihoods().len(), 1);

        // Evaluate at another point
        let log_post2 = estimator.evaluate(&[1.0]);
        assert!(log_post2.is_finite());

        // Check history updated
        assert_eq!(estimator.n_evaluations(), 2);
    }

    #[test]
    fn test_point_estimator_best() {
        let mut parameters = ParameterSet::new();
        parameters.add("x", Box::new(Normal::new(0.0, 1.0).unwrap()));

        let runner = ConstantModel::new(5.0);
        let likelihood = GaussianLikelihood::default();

        let mut target = Target::new();
        let obs = Observation::new(0.0, 5.0, 0.1).unwrap();
        target.add_variable("y").add_observation(obs);

        let mut estimator = PointEstimator::new(parameters, runner, likelihood, target).unwrap();

        // No evaluations yet
        assert!(estimator.best().is_none());

        // Evaluate some points
        estimator.evaluate(&[0.0]);
        estimator.evaluate(&[1.0]);
        estimator.evaluate(&[0.5]);

        // Get best
        let (best_parameters, best_ll) = estimator.best().unwrap();
        assert_eq!(best_parameters.len(), 1);
        assert!(best_ll.is_finite());

        // Best should be one of the evaluated points
        assert!(estimator
            .evaluated_parameters()
            .contains(&best_parameters.to_vec()));
    }

    #[test]
    fn test_point_estimator_clear_history() {
        let mut parameters = ParameterSet::new();
        parameters.add("x", Box::new(Normal::new(0.0, 1.0).unwrap()));

        let runner = ConstantModel::new(5.0);
        let likelihood = GaussianLikelihood::default();
        let target = Target::new();

        let mut estimator = PointEstimator::new(parameters, runner, likelihood, target).unwrap();

        // Evaluate some points
        estimator.evaluate(&[0.0]);
        estimator.evaluate(&[1.0]);
        assert_eq!(estimator.n_evaluations(), 2);

        // Clear history
        estimator.clear_history();
        assert_eq!(estimator.n_evaluations(), 0);
        assert!(estimator.best().is_none());
    }

    #[test]
    fn test_point_estimator_bounds() {
        use crate::Uniform;

        let mut parameters = ParameterSet::new();
        parameters.add("x", Box::new(Uniform::new(0.0, 1.0).unwrap()));
        parameters.add("y", Box::new(Uniform::new(-5.0, 5.0).unwrap()));

        let runner = ConstantModel {
            parameter_names: vec!["x".to_string(), "y".to_string()],
            constant_value: 5.0,
        };
        let likelihood = GaussianLikelihood::default();
        let target = Target::new();

        let estimator = PointEstimator::new(parameters, runner, likelihood, target).unwrap();

        let (lower, upper) = estimator.bounds();

        assert_eq!(lower.len(), 2);
        assert_eq!(upper.len(), 2);

        assert_eq!(lower[0], 0.0);
        assert_eq!(upper[0], 1.0);
        assert_eq!(lower[1], -5.0);
        assert_eq!(upper[1], 5.0);
    }

    #[test]
    fn test_point_estimator_model_failure() {
        let mut parameters = ParameterSet::new();
        parameters.add("x", Box::new(Normal::new(0.0, 1.0).unwrap()));

        let runner = crate::test_support::FailingModel::new(None);
        let likelihood = GaussianLikelihood::default();
        let target = Target::new();

        let mut estimator = PointEstimator::new(parameters, runner, likelihood, target).unwrap();

        // Model failure should return NEG_INFINITY
        let log_post = estimator.evaluate(&[0.0]);
        assert_eq!(log_post, f64::NEG_INFINITY);

        // Should still track the evaluation
        assert_eq!(estimator.n_evaluations(), 1);
        assert_eq!(estimator.evaluated_log_likelihoods()[0], f64::NEG_INFINITY);
    }
}
