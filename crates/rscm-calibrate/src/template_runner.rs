//! A model runner that patches one compiled template per proposal and runs batches on a pool.

use std::sync::Mutex;

use ndarray::ArrayView2;
use rscm_core::errors::{close_matches, RSCMError, RSCMResult};
use rscm_core::model::{
    run_ensemble, run_members, EnsembleOptions, EnsembleOutput, Members, ParameterKind,
    ParameterSpace, Patcher, Pool, Scenario, Template,
};

use crate::likelihood::{ModelOutput, VariableOutput};
use crate::model_runner::ModelRunner;
use crate::{Error, Result};

/// Runs members of one template and scenario, each patched with a proposal's parameter values.
///
/// The template is compiled and the scenario prepared once,
/// so a proposal costs a patch and a run, with no model rebuilt.
pub struct TemplateRunner {
    template: Template,
    scenario: Scenario,
    patcher: Patcher,
    outputs: Vec<String>,
    pool: Pool,
    /// An interrupt raised by a member, kept until taken so the caller can re-raise it.
    interrupt: Mutex<Option<RSCMError>>,
}

impl TemplateRunner {
    /// Fails, naming the parameter, for a name not in `space` or one whose kind is not Value.
    /// Fails for no outputs, an output the template does not store,
    /// or a scenario another template prepared.
    pub fn new(
        template: Template,
        scenario: Scenario,
        space: ParameterSpace,
        parameter_names: Vec<String>,
        outputs: Vec<String>,
        pool: Pool,
    ) -> RSCMResult<Self> {
        for name in &parameter_names {
            let Some(parameter) = space.get(name) else {
                let names: Vec<&str> = space.iter().map(|p| p.name.as_str()).collect();
                let hint = match close_matches(name, &names).as_slice() {
                    [] => String::new(),
                    matches => format!(" (did you mean '{}'?)", matches.join("', '")),
                };
                return Err(RSCMError::Error(format!(
                    "Unknown parameter '{name}'{hint}"
                )));
            };
            if parameter.kind != ParameterKind::Value {
                return Err(RSCMError::Error(format!(
                    "Parameter '{name}' is a {:?} parameter, but a runner can only vary Value parameters",
                    parameter.kind
                )));
            }
        }
        let names: Vec<&str> = parameter_names.iter().map(String::as_str).collect();
        let patcher = template.patcher(&space, &names)?;
        // An empty ensemble checks the outputs and scenario without running anything.
        run_ensemble(
            &template,
            std::slice::from_ref(&scenario),
            &[],
            &outputs,
            &pool,
        )?;
        Ok(Self {
            template,
            scenario,
            patcher,
            outputs,
            pool,
            interrupt: Mutex::new(None),
        })
    }

    pub fn outputs(&self) -> &[String] {
        &self.outputs
    }

    pub fn n_threads(&self) -> usize {
        self.pool.n_threads()
    }

    /// Take the interrupt a member raised during an earlier run, if any.
    pub fn take_interrupt(&self) -> Option<RSCMError> {
        self.lock_interrupt().take()
    }

    fn lock_interrupt(&self) -> std::sync::MutexGuard<'_, Option<RSCMError>> {
        self.interrupt.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn check_len(&self, parameters: &[f64]) -> Result<()> {
        if parameters.len() != self.patcher.names().len() {
            return Err(Error::SamplingError(format!(
                "Expected {} parameters, got {}",
                self.patcher.names().len(),
                parameters.len()
            )));
        }
        Ok(())
    }

    /// Convert a member's error, keeping an interrupt to re-raise and stop later runs.
    pub fn convert_error(&self, error: RSCMError) -> Error {
        match error {
            RSCMError::Interrupt(_) => {
                let message = error.to_string();
                self.lock_interrupt().get_or_insert(error);
                Error::Interrupted(message)
            }
            error => Error::ModelError(error.to_string()),
        }
    }

    /// The outputs of `member`, skipping NaN values as for a model run directly.
    fn member_output(&self, ensemble: &EnsembleOutput, member: usize) -> ModelOutput {
        let mut output = ModelOutput::new();
        for (index, name) in ensemble.outputs.iter().enumerate() {
            let mut variable = VariableOutput::new(name);
            for (&time, &value) in
                ensemble
                    .time
                    .iter()
                    .zip(ensemble.values.slice(ndarray::s![0, member, index, ..]))
            {
                if !value.is_nan() {
                    variable.add(time, value);
                }
            }
            output.add_variable(variable);
        }
        output
    }
}

impl ModelRunner for TemplateRunner {
    fn parameter_names(&self) -> &[String] {
        self.patcher.names()
    }

    fn run(&self, parameters: &[f64]) -> Result<ModelOutput> {
        self.run_batch(&[parameters.to_vec()])
            .pop()
            .expect("one result per parameter set")
    }

    fn run_batch(&self, parameter_sets: &[Vec<f64>]) -> Vec<Result<ModelOutput>> {
        self.run_batch_until(parameter_sets, None)
    }

    fn run_batch_until(
        &self,
        parameter_sets: &[Vec<f64>],
        end: Option<f64>,
    ) -> Vec<Result<ModelOutput>> {
        if self.lock_interrupt().is_some() {
            return parameter_sets
                .iter()
                .map(|_| {
                    Err(Error::Interrupted(
                        "an earlier run was interrupted".to_string(),
                    ))
                })
                .collect();
        }
        let mut results: Vec<Option<Result<ModelOutput>>> =
            Vec::with_capacity(parameter_sets.len());
        let mut values = Vec::new();
        let mut members = Vec::new();
        for (index, parameters) in parameter_sets.iter().enumerate() {
            match self.check_len(parameters) {
                Ok(()) => {
                    values.extend_from_slice(parameters);
                    members.push(index);
                    results.push(None);
                }
                Err(error) => results.push(Some(Err(error))),
            }
        }
        if !members.is_empty() {
            let values =
                ArrayView2::from_shape((members.len(), self.patcher.names().len()), &values)
                    .expect("each member has a value per parameter");
            let ensemble = run_members(
                &self.template,
                std::slice::from_ref(&self.scenario),
                Members::Table {
                    patcher: &self.patcher,
                    values,
                },
                &self.outputs,
                &self.pool,
                EnsembleOptions {
                    end,
                    ..Default::default()
                },
            );
            match ensemble {
                Ok(mut ensemble) => {
                    let mut failed: Vec<Option<RSCMError>> = members.iter().map(|_| None).collect();
                    for member_error in std::mem::take(&mut ensemble.errors) {
                        failed[member_error.member] = Some(member_error.error);
                    }
                    for (member, (index, error)) in members.iter().zip(failed).enumerate() {
                        results[*index] = Some(match error {
                            Some(error) => Err(self.convert_error(error)),
                            None => Ok(self.member_output(&ensemble, member)),
                        });
                    }
                }
                Err(error) => {
                    let message = error.to_string();
                    for index in &members {
                        results[*index] = Some(Err(Error::ModelError(message.clone())));
                    }
                }
            }
        }
        results
            .into_iter()
            .map(|result| result.expect("every parameter set has a result"))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rscm_core::component::{
        Component, InputState, OutputState, VariableDefinition, VariableRole,
    };
    use rscm_core::model::{ModelBuilder, Parameter};
    use rscm_core::state::StateValue;
    use rscm_core::timeseries::{FloatValue, Time, TimeAxis};
    use rscm_core::timeseries_collection::TimeseriesCollection;
    use serde::{Deserialize, Serialize};
    use std::collections::HashMap;
    use std::sync::Arc;

    /// Grows its stock by `rate` times the stock plus `offset` each step.
    #[derive(Debug, Serialize, Deserialize)]
    struct Growth {
        rate: FloatValue,
        offset: FloatValue,
    }

    #[typetag::serde]
    impl Component for Growth {
        fn definitions(&self) -> Vec<VariableDefinition> {
            vec![VariableDefinition::new("Stock", "GtC", VariableRole::State)]
        }

        fn solve(&self, _: Time, _: Time, input_state: &InputState) -> RSCMResult<OutputState> {
            let stock = input_state.get_scalar_window("Stock").get();
            let next = stock + self.rate * stock + self.offset;
            Ok(HashMap::from([("Stock".into(), StateValue::Scalar(next))]))
        }
    }

    fn space() -> ParameterSpace {
        let mut space = ParameterSpace::new();
        space
            .with_parameter(
                Parameter::new("rate", ParameterKind::Value, 0.1).with_target("Growth", "/rate"),
            )
            .with_parameter(
                Parameter::new("offset", ParameterKind::Value, 0.0)
                    .with_target("Growth", "/offset"),
            )
            .with_parameter(Parameter::new("layout", ParameterKind::Structure, 0.0));
        space
    }

    fn runner(names: &[&str], n_threads: usize) -> RSCMResult<TemplateRunner> {
        let mut builder = ModelBuilder::new();
        builder
            .with_time_axis(Arc::new(TimeAxis::from_values(ndarray::Array::range(
                2000.0, 2020.0, 1.0,
            ))))
            .with_component_as(
                "Growth",
                Arc::new(Growth {
                    rate: 0.1,
                    offset: 0.0,
                }),
            )
            .with_initial_values(HashMap::from([("Stock".to_string(), 1.0)]));
        let template = builder.compile()?;
        let scenario = template.prepare(TimeseriesCollection::new())?;
        TemplateRunner::new(
            template,
            scenario,
            space(),
            names.iter().map(|n| n.to_string()).collect(),
            vec!["Stock".to_string()],
            Pool::new(Some(n_threads))?,
        )
    }

    fn bits(output: &ModelOutput) -> Vec<(String, u64)> {
        let stock = output.get_variable("Stock").unwrap();
        let mut values: Vec<(String, u64)> = stock
            .values
            .iter()
            .map(|(time, value)| (time.clone(), value.to_bits()))
            .collect();
        values.sort();
        values
    }

    #[test]
    fn template_runner_batches_match_single_runs_bitwise() {
        let sets: Vec<Vec<f64>> = (0..9)
            .map(|i| vec![0.01 * i as f64, 0.5 - 0.1 * i as f64])
            .collect();
        let sequential = runner(&["rate", "offset"], 1).unwrap();
        let expected: Vec<_> = sets
            .iter()
            .map(|set| bits(&sequential.run(set).unwrap()))
            .collect();
        assert_ne!(expected[0], expected[1]);
        assert_eq!(expected[0].len(), 20);
        for n_threads in [1, 4] {
            let batched = runner(&["rate", "offset"], n_threads).unwrap();
            let results: Vec<_> = batched
                .run_batch(&sets)
                .iter()
                .map(|result| bits(result.as_ref().unwrap()))
                .collect();
            assert_eq!(results, expected, "{n_threads} threads");
        }
    }

    #[test]
    fn template_runner_until_keeps_the_values_up_to_its_end() {
        let runner = runner(&["rate", "offset"], 2).unwrap();
        let sets = vec![vec![0.05, 0.1], vec![0.02, 0.3]];
        let full = runner.run_batch(&sets);
        let until = runner.run_batch_until(&sets, Some(2009.0));
        for (full, until) in full.iter().zip(&until) {
            let full = full.as_ref().unwrap().get_variable("Stock").unwrap();
            let until = until.as_ref().unwrap().get_variable("Stock").unwrap();
            assert_eq!(until.values.len(), 10);
            for (time, value) in &until.values {
                assert_eq!(value.to_bits(), full.values[time].to_bits());
            }
        }
    }

    #[test]
    fn a_run_until_the_likelihoods_last_time_scores_as_a_full_run() {
        use crate::likelihood::{GaussianLikelihood, LikelihoodFn};
        use crate::target::Target;

        let runner = runner(&["rate", "offset"], 2).unwrap();
        let mut target = Target::new();
        target
            .add_variable("Stock")
            .add(2003.0, 1.0, 0.1)
            .unwrap()
            .add(2008.9999999, 1.0, 0.1)
            .unwrap();
        let likelihood = GaussianLikelihood::new();
        let sets = vec![vec![0.05, 0.1]];
        let full = runner.run_batch(&sets).remove(0).unwrap();
        let until = runner
            .run_batch_until(&sets, likelihood.last_time(&target))
            .remove(0)
            .unwrap();
        assert_eq!(
            likelihood
                .log_likelihood(&until, &target)
                .unwrap()
                .to_bits(),
            likelihood.log_likelihood(&full, &target).unwrap().to_bits()
        );
    }

    #[test]
    fn template_runner_reports_a_bad_proposal_in_its_own_entry() {
        let runner = runner(&["rate", "offset"], 2).unwrap();
        let results = runner.run_batch(&[vec![0.1, 0.0], vec![0.1], vec![0.2, 1.0]]);
        assert!(results[0].is_ok());
        assert!(matches!(&results[1], Err(Error::SamplingError(m)) if m.contains("Expected 2")));
        assert!(results[2].is_ok());
    }

    #[test]
    fn template_runner_rejects_a_structure_parameter() {
        let err = runner(&["rate", "layout"], 1).err().unwrap().to_string();
        assert!(err.contains("'layout'"), "{err}");
        assert!(err.contains("Structure"), "{err}");
    }

    #[test]
    fn template_runner_rejects_an_unknown_parameter() {
        let err = runner(&["rat"], 1).err().unwrap().to_string();
        assert!(err.contains("Unknown parameter 'rat'"), "{err}");
        assert!(err.contains("did you mean 'rate'"), "{err}");
    }

    #[test]
    fn template_runner_rejects_an_unknown_output() {
        let mut builder = ModelBuilder::new();
        builder
            .with_time_axis(Arc::new(TimeAxis::from_values(ndarray::Array::range(
                2000.0, 2005.0, 1.0,
            ))))
            .with_component_as(
                "Growth",
                Arc::new(Growth {
                    rate: 0.1,
                    offset: 0.0,
                }),
            )
            .with_initial_values(HashMap::from([("Stock".to_string(), 1.0)]));
        let template = builder.compile().unwrap();
        let scenario = template.prepare(TimeseriesCollection::new()).unwrap();
        let err = TemplateRunner::new(
            template,
            scenario,
            space(),
            vec!["rate".to_string()],
            vec!["Stok".to_string()],
            Pool::new(Some(1)).unwrap(),
        )
        .err()
        .unwrap()
        .to_string();
        assert!(err.contains("'Stok'"), "{err}");
    }
}
