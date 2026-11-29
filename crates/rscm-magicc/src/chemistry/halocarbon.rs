//! Halocarbon Chemistry Component
//!
//! Calculates the concentrations, effective radiative forcing (ERF) and equivalent effective
//! stratospheric chlorine (EESC) of the F-gases and Montreal Protocol gases, following MAGICC7.
//!
//! The species come from the `fgases` and `montreal_gases` parameters, and `{species}` below
//! stands for each of them.
//! Their defaults are the 23 F-gases and 18 Montreal Protocol gases of MAGICC7 v7.5.3
//! (its `FGAS_*` and `MHALO_*` configuration), so by default the component declares about 128 variables.
//!
//! # Inputs
//!
//! - `Emissions|{species}` (kt {species}/yr): emissions of each species over the step
//! - `Prescribed Atmospheric Concentrations|{species}` (ppt): prescribed concentration of each F-gas
//!   with the `fgas_switch_year` parameter,
//!   and of each Montreal Protocol gas with `montreal_gases_switch_year`
//! - `Lifetime|CH4|OH` (yr), only with the `include_variable_oh_lifetime` parameter: scales the OH lifetimes
//! - `Surface Air Temperature Change` (K), only with the `include_variable_stratospheric_lifetime` parameter:
//!   shortens the stratospheric lifetimes
//! - `Emissions|CO2|Fossil` (GtC/yr), only with the `fgas_regions` parameter:
//!   spreads short-lived F-gases between the hemispheres,
//!   with each year after `last_split_year` split like that year
//!
//! # States
//!
//! - `Atmospheric Concentrations|{species}` (ppt): concentration of each species at the end of the step
//!
//! # Outputs
//!
//! - `Effective Radiative Forcing|F-Gases` (W/m^2): total F-gas ERF,
//!   on the four-box grid with the `fgas_regions` parameter
//! - `Effective Radiative Forcing|Montreal Protocol Halogen Gases` (W/m^2): total Montreal Protocol gas ERF
//! - `Effective Radiative Forcing|F-Gases|{species}` (W/m^2): ERF of each F-gas,
//!   on the four-box grid with the `fgas_regions` parameter
//! - `Effective Radiative Forcing|Montreal Protocol Halogen Gases|{species}` (W/m^2):
//!   ERF of each Montreal Protocol gas
//! - `Equivalent Effective Stratospheric Chlorine` (ppt):
//!   EESC from the chlorine and bromine of every species,
//!   from concentrations `stratospheric_delay` years earlier
//!
//! # Lifetimes
//!
//! $$\frac{1}{\tau} = \frac{1}{s_{OH} \tau_{OH}} + \frac{1}{s_{strat} \tau_{strat}} + \frac{1}{\tau_{other}}$$
//!
//! where $s_{OH}$ is the CH4 OH lifetime relative to its unperturbed value and
//! $s_{strat} = 1 / (1 + f \cdot k \cdot \max(0, T - T_{1980}))$ after 1980.
//!
//! # Concentrations
//!
//! Species with lifetimes of at least 5 years are integrated with Crank-Nicolson.
//! Shorter-lived species use the exact exponential solution.
//! Both use the emissions and lifetime at the start of the year.

use crate::parameters::{HalocarbonChemistryParameters, HalocarbonSpecies};
use crate::reference::{feedback_warming, prescribed_definition, prescribed_input, require_annual};
use rscm_core::component::{
    Component, ComponentState, InputState, OutputWriter, TimeseriesType, VariableDefinition,
};
use rscm_core::errors::{RSCMError, RSCMResult};
use rscm_core::model::InitialValues;
use rscm_core::names::{
    child, prescribed, ATMOSPHERIC_CONCENTRATIONS, EMISSIONS, EMISSIONS_CO2_FOSSIL,
    EQUIVALENT_EFFECTIVE_STRATOSPHERIC_CHLORINE, ERF_F_GASES, ERF_MONTREAL_PROTOCOL_HALOGEN_GASES,
    LIFETIME_CH4_OH, SURFACE_AIR_TEMPERATURE_CHANGE,
};
use rscm_core::state::{FourBoxSlice, ScalarWindow, StateValue};
use rscm_core::timeseries::{FloatValue, Time};
use rscm_core::ComponentMetadata;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// Halocarbon atmospheric chemistry component.
#[derive(Debug, Clone, Serialize, Deserialize, ComponentMetadata)]
#[component(tags = ["chemistry", "halocarbon", "magicc"], category = "Atmospheric Chemistry")]
pub struct HalocarbonChemistry {
    parameters: HalocarbonChemistryParameters,
    #[serde(skip)]
    names: OnceLock<[Vec<SpeciesNames>; 2]>,
}

/// Variables of one species, built once as every step reads or writes them.
#[derive(Debug, Clone)]
struct SpeciesNames {
    emissions: String,
    concentration: String,
    prescribed: String,
    forcing: String,
}

impl HalocarbonChemistry {
    /// Create a component with MAGICC7 default parameters.
    pub fn new() -> Self {
        Self::from_parameters(HalocarbonChemistryParameters::default())
    }

    /// Create a component from parameters.
    pub fn from_parameters(parameters: HalocarbonChemistryParameters) -> Self {
        Self {
            parameters,
            names: OnceLock::new(),
        }
    }

    /// Parameters of this component.
    pub fn parameters(&self) -> &HalocarbonChemistryParameters {
        &self.parameters
    }

    fn emissions_name(species: &str) -> String {
        child(EMISSIONS, species)
    }

    fn concentration_name(species: &str) -> String {
        child(ATMOSPHERIC_CONCENTRATIONS, species)
    }

    /// ERF variable of a species in group 0 (F-gases) or 1 (Montreal gases).
    pub fn forcing_name(group: usize, species: &str) -> String {
        format!(
            "{}|{species}",
            [ERF_F_GASES, ERF_MONTREAL_PROTOCOL_HALOGEN_GASES][group]
        )
    }

    /// Lifetime (yr) given the OH and stratospheric lifetime scale factors.
    pub fn lifetime(
        &self,
        species: &HalocarbonSpecies,
        oh_scale: FloatValue,
        strat_scale: FloatValue,
    ) -> FloatValue {
        let mut rate = 0.0;
        if species.oh_lifetime > 0.0 {
            rate += 1.0 / (species.oh_lifetime * oh_scale);
        }
        if species.stratospheric_lifetime > 0.0 {
            rate += 1.0 / (species.stratospheric_lifetime * strat_scale);
        }
        if let Some(tau) = species.other_lifetime() {
            rate += 1.0 / tau;
        }
        1.0 / rate
    }

    /// Concentration after one year (ppt).
    pub fn step_concentration(
        &self,
        species: &HalocarbonSpecies,
        concentration: FloatValue,
        emissions: FloatValue,
        tau: FloatValue,
    ) -> FloatValue {
        let factor = self.parameters.emission_to_concentration_factor(species);
        if tau >= 5.0 {
            let half = 1.0 / (2.0 * tau);
            (concentration * (1.0 - half) + emissions * factor) / (1.0 + half)
        } else {
            let decay = (-1.0 / tau).exp();
            tau * emissions * factor * (1.0 - decay) + concentration * decay
        }
    }

    /// ERF of a species at a concentration (W/m²), with its group's forcing scale.
    ///
    /// The scale multiplies the radiative efficiency, as in MAGICC7.
    pub fn species_forcing(
        species: &HalocarbonSpecies,
        concentration: FloatValue,
        scale: FloatValue,
    ) -> FloatValue {
        (concentration - species.concentration_pi) * (species.radiative_efficiency * scale / 1000.0)
    }

    /// EESC contribution of a species at a concentration (ppt).
    pub fn eesc_contribution(
        &self,
        species: &HalocarbonSpecies,
        concentration: FloatValue,
    ) -> FloatValue {
        let p = &self.parameters;
        let release = |atoms: u8| {
            FloatValue::from(atoms) * species.fractional_release * p.cfc11_release_factor
        };
        concentration * (p.br_cl_ratio * release(species.br_atoms) + release(species.cl_atoms))
    }

    fn scale_factors(&self, t_current: Time, input_state: &InputState) -> (FloatValue, FloatValue) {
        let p = &self.parameters;
        let oh_scale = if p.include_variable_oh_lifetime {
            let window = input_state.get_scalar_window(LIFETIME_CH4_OH);
            window.get() / p.initial_ch4_oh_lifetime()
        } else {
            1.0
        };
        let strat_scale = if p.include_variable_stratospheric_lifetime {
            let temperature = input_state.get_scalar_window(SURFACE_AIR_TEMPERATURE_CHANGE);
            let warming =
                feedback_warming(&temperature, t_current, p.meridional_flux_reference_year);
            1.0 / (1.0
                + warming
                    * p.meridional_flux_change_per_degree
                    * p.stratospheric_lifetime_sensitivity)
        } else {
            1.0
        };
        (oh_scale, strat_scale)
    }
}

impl HalocarbonChemistry {
    /// Names of each species in each group of [`Self::switch_years`].
    fn names(&self) -> &[Vec<SpeciesNames>; 2] {
        self.names.get_or_init(|| {
            let mut groups = self.switch_years().into_iter().enumerate();
            std::array::from_fn(|_| {
                let (group, (list, _)) = groups.next().expect("two species groups");
                list.iter()
                    .map(|species| {
                        let concentration = Self::concentration_name(&species.name);
                        SpeciesNames {
                            emissions: Self::emissions_name(&species.name),
                            prescribed: prescribed(&concentration),
                            forcing: Self::forcing_name(group, &species.name),
                            concentration,
                        }
                    })
                    .collect()
            })
        })
    }

    /// The forcing variable of each F-gas species.
    fn fgas_forcing_names(&self) -> Vec<String> {
        self.parameters
            .fgases
            .iter()
            .map(|species| Self::forcing_name(0, &species.name))
            .collect()
    }

    /// F-gases and Montreal gases with the last year of their prescribed concentrations.
    fn switch_years(&self) -> [(&[HalocarbonSpecies], Option<Time>); 2] {
        let p = &self.parameters;
        [
            (&p.fgases, p.fgas_switch_year),
            (&p.montreal_gases, p.montreal_gases_switch_year),
        ]
    }
}

impl Default for HalocarbonChemistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Value `lag` steps before the end of the step, clamped to the first.
fn lagged(window: &ScalarWindow, end: FloatValue, lag: usize) -> FloatValue {
    if lag == 0 {
        return end;
    }
    let offset = (lag - 1).min(window.history_len() - 1);
    window
        .history(offset)
        .expect("offsets below history_len are stored")
}

#[typetag::serde(name = "magicc.HalocarbonChemistry")]
impl Component for HalocarbonChemistry {
    fn definitions(&self) -> Vec<VariableDefinition> {
        // Declared in the order solve_into reads and writes them, so each lookup skips the search.
        let mut definitions = Vec::new();
        if self.parameters.include_variable_oh_lifetime {
            definitions.push(
                VariableDefinition::scalar_input(LIFETIME_CH4_OH, "yr")
                    .with_timeseries_type(TimeseriesType::Average),
            );
        }
        if self.parameters.include_variable_stratospheric_lifetime {
            definitions.push(VariableDefinition::scalar_input(
                SURFACE_AIR_TEMPERATURE_CHANGE,
                "K",
            ));
        }
        if self.parameters.fgas_regions.is_some() {
            definitions.push(VariableDefinition::scalar_input(
                EMISSIONS_CO2_FOSSIL,
                "GtC/yr",
            ));
        }
        let regional = self.parameters.fgas_regions.is_some();
        let forcing = |name: &str, four_box: bool| {
            if four_box {
                VariableDefinition::four_box_output(name, "W/m^2")
            } else {
                VariableDefinition::scalar_output(name, "W/m^2")
            }
        };
        for (group, (list, switch_year)) in self.switch_years().into_iter().enumerate() {
            for species in list {
                let concentration = Self::concentration_name(&species.name);
                definitions.push(VariableDefinition::scalar_state(&concentration, "ppt"));
                definitions.push(VariableDefinition::scalar_input(
                    &Self::emissions_name(&species.name),
                    &format!("kt {}/yr", species.name),
                ));
                definitions.extend(prescribed_definition(&concentration, "ppt", switch_year));
                let name = Self::forcing_name(group, &species.name);
                definitions.push(forcing(&name, regional && group == 0));
            }
        }
        definitions.push(forcing(ERF_F_GASES, regional));
        definitions.push(forcing(ERF_MONTREAL_PROTOCOL_HALOGEN_GASES, false));
        definitions.push(VariableDefinition::scalar_output(
            EQUIVALENT_EFFECTIVE_STRATOSPHERIC_CHLORINE,
            "ppt",
        ));
        definitions
    }

    fn initialised_variables(&self) -> Vec<String> {
        if self.parameters.fgas_regions.is_some() {
            let mut names = self.fgas_forcing_names();
            names.push(ERF_F_GASES.to_string());
            names
        } else {
            Vec::new()
        }
    }

    /// The four-box F-gas forcing of each species and in total starts from the first step's,
    /// as MAGICC7 starts that agent.
    fn initialise(&self, values: &mut InitialValues) -> RSCMResult<()> {
        if self.parameters.fgas_regions.is_none() {
            return Ok(());
        }
        let outputs = values.solve_first_step()?;
        for name in self.initialised_variables() {
            let boxes = outputs
                .get(&name)
                .and_then(StateValue::as_four_box)
                .ok_or_else(|| {
                    RSCMError::Error(format!(
                        "HalocarbonChemistry wrote {name} off the four-box grid"
                    ))
                })?;
            values.set_grid(&name, boxes.as_array().to_vec())?;
        }
        Ok(())
    }

    fn solve_into(
        &self,
        t_current: Time,
        t_next: Time,
        input_state: &InputState,
        _internal_state: &mut dyn ComponentState,
        out: &mut OutputWriter,
    ) -> RSCMResult<()> {
        require_annual("HalocarbonChemistry", t_current, t_next)?;
        let (oh_scale, strat_scale) = self.scale_factors(t_current, input_state);
        let names = self.names();
        let mut forcing = [0.0; 2];
        let mut fgas_boxes = [0.0; 4];
        let mut eesc = 0.0;
        let fossil_co2 = self.parameters.fgas_regions.as_ref().map(|regions| {
            let window = input_state.get_scalar_window(EMISSIONS_CO2_FOSSIL);
            split_emissions(&window, t_current, regions.last_split_year)
        });

        let scales = [
            self.parameters.fgas_forcing_scale,
            self.parameters.montreal_gases_forcing_scale,
        ];
        for (group, (list, switch_year)) in self.switch_years().into_iter().enumerate() {
            for (species, names) in list.iter().zip(&names[group]) {
                let window = input_state.get_scalar_window(&names.concentration);
                let emissions = input_state.get_scalar_window(&names.emissions).get();
                let tau = self.lifetime(species, oh_scale, strat_scale);
                let next = prescribed_input(input_state, &names.prescribed, switch_year, t_next)
                    .unwrap_or_else(|| {
                        self.step_concentration(species, window.get(), emissions, tau)
                    });
                let species_forcing = Self::species_forcing(species, next, scales[group]);
                forcing[group] += species_forcing;
                let value = if let (0, Some(regions), Some(fossil_co2)) =
                    (group, &self.parameters.fgas_regions, fossil_co2)
                {
                    let boxes = regions
                        .pattern(tau, fossil_co2)
                        .map(|s| species_forcing * s);
                    for (total, b) in fgas_boxes.iter_mut().zip(boxes) {
                        *total += b;
                    }
                    StateValue::FourBox(FourBoxSlice::from_array(boxes))
                } else {
                    StateValue::Scalar(species_forcing)
                };
                out.set(&names.concentration, next);
                out.set(&names.forcing, value);
                let delayed = lagged(&window, next, self.parameters.stratospheric_delay);
                eesc += self.eesc_contribution(species, delayed);
            }
        }

        let fgas = if self.parameters.fgas_regions.is_some() {
            StateValue::FourBox(FourBoxSlice::from_array(fgas_boxes))
        } else {
            StateValue::Scalar(forcing[0])
        };
        out.set(ERF_F_GASES, fgas);
        out.set(ERF_MONTREAL_PROTOCOL_HALOGEN_GASES, forcing[1]);
        out.set(EQUIVALENT_EFFECTIVE_STRATOSPHERIC_CHLORINE, eesc);
        Ok(())
    }
}

/// Fossil CO2 emissions that split the F-gas pattern in the year `t_current`.
///
/// After `last_split_year` it is that year's, or the earliest available after it.
fn split_emissions(
    window: &ScalarWindow<'_>,
    t_current: Time,
    last_split_year: Option<FloatValue>,
) -> FloatValue {
    match last_split_year {
        Some(year) if t_current > year => {
            let steps = (t_current - year).round() as usize;
            window
                .history(steps.min(window.history_len().saturating_sub(1)))
                .unwrap_or_else(|| window.get())
        }
        _ => window.get(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rscm_core::model::{Model, ModelBuilder, Patch};

    fn component() -> HalocarbonChemistry {
        HalocarbonChemistry::new()
    }

    fn species(name: &str) -> HalocarbonSpecies {
        component().parameters().get_species(name).unwrap().clone()
    }

    #[test]
    fn test_split_emissions_hold_the_last_split_year() {
        let ts = rscm_core::timeseries::Timeseries::from_values(
            ndarray::array![3.0, 2.0, 0.0, 0.0],
            ndarray::array![2013.0, 2014.0, 2015.0, 2016.0],
        );
        let window = |i| {
            let window = rscm_core::state::TimeseriesWindow::new(&ts, i, "e");
            ScalarWindow::Direct(window.with_timeseries_type(TimeseriesType::Average))
        };

        assert_eq!(split_emissions(&window(3), 2016.0, None), 0.0);
        assert_eq!(split_emissions(&window(1), 2014.0, Some(2014.0)), 2.0);
        assert_eq!(split_emissions(&window(3), 2016.0, Some(2014.0)), 2.0);
        assert_eq!(split_emissions(&window(3), 2016.0, Some(2000.0)), 3.0);
    }

    #[test]
    fn test_unscaled_lifetime_is_total() {
        let c = component();
        for s in c.parameters().all_species() {
            assert!(
                (c.lifetime(s, 1.0, 1.0) - s.total_lifetime).abs() < 1e-9,
                "{}",
                s.name
            );
        }
    }

    #[test]
    fn test_oh_scaling_lengthens_lifetime() {
        let c = component();
        let hcfc22 = species("HCFC22");
        assert!(c.lifetime(&hcfc22, 1.1, 1.0) > hcfc22.total_lifetime);
        let cfc11 = species("CFC11");
        assert!((c.lifetime(&cfc11, 1.1, 1.0) - cfc11.total_lifetime).abs() < 1e-9);
    }

    #[test]
    fn test_long_lived_decay_is_crank_nicolson() {
        let c = component();
        let cfc11 = species("CFC11");
        let tau = 52.0;
        let half = 1.0 / (2.0 * tau);
        let expected = 100.0 * (1.0 - half) / (1.0 + half);
        assert!((c.step_concentration(&cfc11, 100.0, 0.0, tau) - expected).abs() < 1e-12);
    }

    #[test]
    fn test_short_lived_decay_is_exponential() {
        let c = component();
        let ch3cl = species("CH3Cl");
        let next = c.step_concentration(&ch3cl, 100.0, 0.0, 0.9);
        assert!((next - 100.0 * (-1.0 / 0.9_f64).exp()).abs() < 1e-12);
    }

    #[test]
    fn test_steady_state_short_lived() {
        let c = component();
        let ch3cl = species("CH3Cl");
        let conv = c.parameters().emission_to_concentration_factor(&ch3cl);
        let steady = 1000.0 * conv * 0.9;
        assert!((c.step_concentration(&ch3cl, steady, 1000.0, 0.9) - steady).abs() < 1e-9);
    }

    #[test]
    fn test_forcing_relative_to_initial() {
        let cfc12 = species("CFC12");
        assert_eq!(
            HalocarbonChemistry::species_forcing(&cfc12, cfc12.concentration_pi, 1.0),
            0.0
        );
        assert!((HalocarbonChemistry::species_forcing(&cfc12, 500.0, 1.0) - 0.182).abs() < 1e-12);
    }

    #[test]
    fn test_forcing_scale_multiplies_radiative_efficiency() {
        let cfc12 = species("CFC12");
        assert!((HalocarbonChemistry::species_forcing(&cfc12, 500.0, 2.0) - 0.364).abs() < 1e-12);
    }

    #[test]
    fn test_eesc_contribution() {
        let c = component();
        let halon1301 = species("Halon1301");
        let expected = 3.0 * 62.5 * 0.28 * 0.75;
        assert!((c.eesc_contribution(&halon1301, 3.0) - expected).abs() < 1e-12);
    }

    /// A member of a template with HalocarbonChemistry alone, two F-gases and four-box F-gas forcing.
    fn regional_member(initial: &[(&str, FloatValue)], patch: &Patch) -> Model {
        use rscm_core::interpolate::strategies::{InterpolationStrategy, PreviousStrategy};
        use rscm_core::spatial::ScalarGrid;
        use rscm_core::timeseries::{TimeAxis, Timeseries};
        use rscm_core::timeseries_collection::TimeseriesCollection;

        let defaults = HalocarbonChemistryParameters::default();
        let parameters = HalocarbonChemistryParameters {
            fgases: defaults
                .fgases
                .iter()
                .filter(|s| ["HFC23", "HFC32"].contains(&s.name.as_str()))
                .cloned()
                .collect(),
            montreal_gases: Vec::new(),
            include_variable_oh_lifetime: false,
            include_variable_stratospheric_lifetime: false,
            fgas_regions: Some(Default::default()),
            ..defaults
        };
        let time_axis = std::sync::Arc::new(TimeAxis::from_values(ndarray::array![
            2000.0, 2001.0, 2002.0
        ]));
        let mut data = TimeseriesCollection::new();
        for (name, unit, value) in [
            ("Emissions|HFC23", "kt HFC23/yr", 10.0),
            ("Emissions|HFC32", "kt HFC32/yr", 20.0),
            (EMISSIONS_CO2_FOSSIL, "GtC/yr", 7.0),
        ] {
            let series = Timeseries::new(
                ndarray::Array2::from_elem((3, 1), value),
                time_axis.clone(),
                ScalarGrid,
                unit.to_string(),
                InterpolationStrategy::from(PreviousStrategy::new(true)),
            );
            data.add_timeseries(name.to_string(), series);
        }
        let mut initial: std::collections::HashMap<String, FloatValue> = initial
            .iter()
            .map(|(name, value)| (name.to_string(), *value))
            .collect();
        initial.insert("Atmospheric Concentrations|HFC23".into(), 15.0);
        initial.insert("Atmospheric Concentrations|HFC32".into(), 2.0);
        let mut builder = ModelBuilder::new();
        builder
            .with_time_axis(time_axis)
            .with_component_as(
                "HalocarbonChemistry",
                std::sync::Arc::new(HalocarbonChemistry::from_parameters(parameters)),
            )
            .with_prescribed_collection(data.clone())
            .with_initial_values(initial);
        let template = builder.compile().unwrap();
        let scenario = template.prepare(data).unwrap();
        template.instantiate(&scenario, patch).unwrap()
    }

    fn boxes(model: &Model, name: &str, index: usize) -> Vec<FloatValue> {
        let data = model.timeseries().get_data(name).unwrap();
        data.as_four_box().unwrap().at_time_index(index).unwrap()
    }

    fn fgas_boxes(model: &Model, index: usize) -> Vec<FloatValue> {
        boxes(model, ERF_F_GASES, index)
    }

    #[test]
    fn test_regional_fgas_forcing_starts_from_the_first_step() {
        let mut model = regional_member(&[], &Patch::new());
        let names = [ERF_F_GASES, "Effective Radiative Forcing|F-Gases|HFC23"];
        let first: Vec<_> = names.iter().map(|n| boxes(&model, n, 0)).collect();
        for values in &first {
            assert!(
                values.iter().all(|v| v.is_finite() && *v != 0.0),
                "{values:?}"
            );
        }
        model.step();
        for (name, values) in names.iter().zip(first) {
            assert_eq!(values, boxes(&model, name, 1), "{name}");
        }
    }

    #[test]
    fn test_configured_fgas_forcing_wins_over_the_hook() {
        let species = "Effective Radiative Forcing|F-Gases|HFC23";
        let mut patch = Patch::new();
        patch.with_initial_grid_values(ERF_F_GASES, vec![0.1, 0.2, 0.3, 0.4]);
        patch.with_initial_grid_values(species, vec![0.5, 0.6, 0.7, 0.8]);
        let model = regional_member(&[], &patch);
        assert_eq!(fgas_boxes(&model, 0), vec![0.1, 0.2, 0.3, 0.4]);
        assert_eq!(boxes(&model, species, 0), vec![0.5, 0.6, 0.7, 0.8]);
        let other = boxes(&model, "Effective Radiative Forcing|F-Gases|HFC32", 0);
        assert!(other.iter().all(|v| *v != 0.0), "{other:?}");
    }

    #[test]
    fn test_global_fgas_forcing_has_no_hook() {
        assert!(component().initialised_variables().is_empty());
    }
}
