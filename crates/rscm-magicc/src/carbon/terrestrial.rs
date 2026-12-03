//! Terrestrial Carbon Cycle Component
//!
//! Simulates carbon in three terrestrial pools and the net atmosphere to land CO2 flux,
//! following the MAGICC7 `TERRCARBON2` subroutine.
//! It offers three CO2 fertilisation methods and two respiration methods,
//! with time-varying turnover times, no-feedback reference pools for regrowth
//! attribution, and a mass conservation correction.
//! It integrates with an implicit trapezoidal (Crank-Nicolson) method for numerical stability.
//!
//! # Pools
//!
//! - Plant biomass (living vegetation)
//! - Detritus/litter (dead organic matter)
//! - Soil carbon (long-lived organic carbon)
//!
//! # Feedbacks
//!
//! 1. **CO2 Fertilisation**: Three blendable methods (logarithmic, Gifford, sigmoid)
//! 2. **Temperature on NPP**: Exponential sensitivity
//! 3. **Temperature on decay**: Separate sensitivities for detritus and soil
//! 4. **Time-varying turnover**: Cumulative deforestation reduces turnover times
//!
//! # Algorithm
//!
//! For each step:
//!
//! 1. Extrapolate CO2 to mid-year (quadratic)
//! 2. Calculate CO2 fertilisation factor (3 methods with blending)
//! 3. Calculate temperature feedback factors
//! 4. Calculate NPP and respiration with feedbacks
//! 5. Compute time-varying turnover times
//! 6. Update pools using the implicit trapezoidal method
//! 7. Advance no-feedback reference pools and compute regrowth
//! 8. Apply mass conservation correction
//!
//! # Nitrogen limitation
//!
//! With the `nitrogen` parameter, a nitrogen budget limits NPP.
//! Nitrogen fixation is an input unless fixation is prognostic, when it is an output.
//!
//! # Inputs
//!
//! - `Nitrogen Flux|Deposition` (Gt N/yr), only with the `nitrogen` parameter
//!   and no deposition from emissions
//! - `Emissions|NOx|{Fossil,Biosphere}` and `Emissions|NH3|{Fossil,Biosphere}` (Mt N/yr),
//!   only with deposition from emissions
//! - `Nitrogen Flux|Fixation` (Gt N/yr), only with the `nitrogen` parameter and no prognostic fixation
//!
//! # Outputs
//!
//! - `Nitrogen Flux|Fixation` (Gt N/yr), only with the `nitrogen` parameter and prognostic fixation
//! - `Nitrogen Limitation Factor` (1), only with the `nitrogen` parameter
//! - `Nitrogen Pool` (Gt N), only with the `nitrogen` parameter
//! - `Nitrogen Flux|{Uptake,Recycling,Losses}` (Gt N/yr), only with the `nitrogen` parameter

use crate::bounds::Bounded;
use rscm_core::names::{NITROGEN_FLUX_DEPOSITION, NITROGEN_FLUX_FIXATION};
use std::any::Any;

use super::nitrogen::{NitrogenBudget, NitrogenDrivers, NitrogenState};
use crate::parameters::TerrestrialCarbonParameters;
use crate::reference::feedback_warming;
use crate::{NH3_SECTORS, NOX_SECTORS};
use rscm_core::component::{
    Component, ComponentState, GridType, InputState, OutputBuffer, OutputState, OutputWriter,
    TimeseriesType, VariableDefinition, VariableRole,
};
use rscm_core::errors::{RSCMError, RSCMResult};
use rscm_core::state::{ScalarWindow, StateValue};
use rscm_core::timeseries::{FloatValue, Time};
use rscm_core::ComponentIO;
use serde::{Deserialize, Serialize};

/// Internal state persisted across steps.
///
/// Tracks no-feedback reference pools, regrowth history, CO2 reference,
/// and cumulative Biosphere CO2 emissions for the MAGICC7 attribution scheme.
#[rscm_core::params]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TerrestrialCarbonState {
    /// No-feedback reference pools [plant, detritus, soil] (GtC).
    /// Evolve without CO2 fertilisation or temperature feedbacks.
    pub nofeedback_pools: [FloatValue; 3],

    /// Previous year regrowth fluxes [plant, detritus, soil] (GtC/yr).
    pub prev_regrowth: [FloatValue; 3],

    /// Reference CO2 for fertilisation (ppm).
    /// Tracks current CO2 before fertilisation start year; after the start year
    /// it is capped at `co2_ref_max` (cannot exceed this ceiling, but may
    /// still vary below it).
    pub co2_ref: FloatValue,

    /// CO2 reference ceiling (ppm). Set to the CO2 value at the fertilisation
    /// start year; used to cap `co2_ref` after the start year.
    pub co2_ref_max: FloatValue,

    /// Cumulative Biosphere CO2 emissions (GtC).
    pub cumulative_landuse: FloatValue,

    /// CO2 history for quadratic extrapolation: [t-2, t-1] (ppm).
    pub co2_history: [FloatValue; 2],

    /// Whether the state has been initialised (first step completed).
    pub initialised: bool,

    /// Total respiration of the previous year (GtC/yr), which drives nitrogen recycling.
    #[serde(default)]
    pub prev_respiration: Option<FloatValue>,

    /// Nitrogen limitation reference.
    #[serde(default)]
    pub nitrogen: NitrogenState,
}

impl Default for TerrestrialCarbonState {
    fn default() -> Self {
        Self {
            nofeedback_pools: [0.0; 3],
            prev_regrowth: [0.0; 3],
            co2_ref: 0.0,
            co2_ref_max: 0.0,
            cumulative_landuse: 0.0,
            co2_history: [0.0; 2],
            initialised: false,
            prev_respiration: None,
            nitrogen: NitrogenState::default(),
        }
    }
}

#[typetag::serde(name = "magicc.TerrestrialCarbonState")]
impl ComponentState for TerrestrialCarbonState {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Terrestrial carbon cycle component.
#[derive(Debug, Clone, Serialize, Deserialize, ComponentIO)]
#[serde(from = "SerialisedTerrestrialCarbon")]
#[component(tags = ["carbon-cycle", "terrestrial", "magicc"], category = "Carbon Cycle")]
#[inputs(
    co2_concentration { name = "Atmospheric Concentrations|CO2", unit = "ppm", description = "Atmospheric CO2 concentration, extrapolated to mid-year for fertilisation" },
    temperature { name = "Surface Air Temperature Change", unit = "K", description = "Drives the feedbacks through the warming since `temperature_feedback_start_year`, floored at zero" },
    landuse_emissions { name = "Emissions|CO2|Biosphere", unit = "GtC/yr", description = "Biosphere CO2 emissions over the step, taken from the pools as deforestation" },
)]
#[states(
    plant_pool { name = "Carbon Pool|Plant", unit = "GtC", description = "Carbon in living vegetation at the end of the step" },
    detritus_pool { name = "Carbon Pool|Detritus", unit = "GtC", description = "Carbon in detritus and litter at the end of the step" },
    soil_pool { name = "Carbon Pool|Soil", unit = "GtC", description = "Carbon in soil at the end of the step" },
)]
#[outputs(
    net_flux { name = "Net Atmosphere to Land Flux|CO2", unit = "GtC/yr", description = "Net atmosphere to land flux over the step, positive for land uptake and including deforestation" },
    gross_deforestation { name = "Emissions|CO2|Gross Deforestation", unit = "GtC/yr", description = "Gross deforestation emissions over the step, before regrowth" },
    total_regrowth { name = "Carbon Flux|Regrowth", unit = "GtC/yr", description = "Carbon taken up by regrowth on deforested land over the step" },
    npp { name = "Net Primary Production", unit = "GtC/yr", description = "Net primary production over the step, with fertilisation and temperature feedbacks" },
    total_respiration { name = "Respiration|Land", unit = "GtC/yr", description = "Respiration and decay over the step, the NPP that is neither stored nor deforested" },
)]
pub struct TerrestrialCarbon {
    /// The parameters as given, so a patched field is normalised again.
    #[serde(rename = "parameters")]
    given: TerrestrialCarbonParameters,

    #[serde(skip)]
    parameters: TerrestrialCarbonParameters,
}

/// The serialised form of [`TerrestrialCarbon`], from which the normalised parameters are rebuilt.
#[derive(Deserialize)]
struct SerialisedTerrestrialCarbon {
    parameters: TerrestrialCarbonParameters,
}

impl From<SerialisedTerrestrialCarbon> for TerrestrialCarbon {
    fn from(value: SerialisedTerrestrialCarbon) -> Self {
        Self::from_parameters(value.parameters)
    }
}

impl TerrestrialCarbon {
    /// Create a new terrestrial carbon component with default parameters.
    pub fn new() -> Self {
        Self::from_parameters(TerrestrialCarbonParameters::default())
    }

    /// Create a new terrestrial carbon component from parameters.
    ///
    /// The parameters are [normalised](TerrestrialCarbonParameters::normalised) as in MAGICC7.
    pub fn from_parameters(parameters: TerrestrialCarbonParameters) -> Self {
        Self {
            parameters: parameters.clone().normalised(),
            given: parameters,
        }
    }

    /// Extrapolate CO2 to mid-year using quadratic formula.
    ///
    /// MAGICC7: `CO2_EXTRAP = (3*CO2(t-2) - 10*CO2(t-1) + 15*CO2(t)) / 8`
    fn extrapolate_co2(&self, state: &TerrestrialCarbonState, co2: FloatValue) -> FloatValue {
        if !state.initialised {
            return co2;
        }
        (3.0 * state.co2_history[0] - 10.0 * state.co2_history[1] + 15.0 * co2) / 8.0
    }

    /// Logarithmic fertilisation (Keeling-Bacastow 1973).
    ///
    /// $$\beta_{log} = 1 + \beta_0 \ln(CO_2 / CO_{2,ref})$$
    fn fert_logarithmic(&self, co2: FloatValue, co2_ref: FloatValue) -> FloatValue {
        if co2 <= 0.0 || co2_ref <= 0.0 {
            return 1.0;
        }
        1.0 + self.parameters.fertilisation_factor * (co2 / co2_ref).ln()
    }

    /// Gifford rectangular hyperbolic / Michaelis-Menten fertilisation.
    ///
    /// Wigley (1993) Equations A2 and A5.
    fn fert_gifford(&self, co2: FloatValue, co2_ref: FloatValue) -> FloatValue {
        if co2 <= 0.0 || co2_ref <= 0.0 {
            return 1.0;
        }

        let zero = self.parameters.gifford_concentration_for_zero_npp;

        // Gifford R: ratio of NPP at 680 to NPP at 340, using logarithmic formula
        let r = (1.0 + self.parameters.fertilisation_factor * (680.0 / co2_ref).ln())
            / (1.0 + self.parameters.fertilisation_factor * (340.0 / co2_ref).ln());

        let ar = 680.0 - zero;
        let br = 340.0 - zero;

        if (r - 1.0).abs() < 1e-15 {
            return 1.0;
        }

        // Wigley (1993) Eq A5, divided in MAGICC7's order so the result matches to the bit.
        let bee = (ar / br - r) / (r - 1.0) / ar;

        let dr = co2 - zero;
        let cr = co2_ref - zero;

        if dr.abs() < 1e-15 || cr.abs() < 1e-15 {
            return 1.0;
        }

        // Wigley (1993) Eq A2
        (1.0 / cr + bee) / (1.0 / dr + bee)
    }

    /// Saturating sigmoid fertilisation (A. Norton).
    ///
    /// $$\beta_{sig} = A / (1 + \exp(-(CO_2 - CO_{2,ref,sig}) / B))$$
    ///
    /// Requires `beta > 1.0` for meaningful sigmoid fertilisation. If `beta <= 1.0`,
    /// the asymptote is `1 + 1e-6`, as in MAGICC7, and the sigmoid provides almost no
    /// fertilisation enhancement.
    fn fert_sigmoid(&self, co2: FloatValue, co2_ref: FloatValue) -> FloatValue {
        let factor = self.parameters.fertilisation_factor;
        // MAGICC7 writes this offset as `1E-6`, a single-precision literal.
        let a = if factor <= 1.0 {
            1.0 + FloatValue::from(1e-6_f32)
        } else {
            factor
        };
        let b = self.parameters.fertilisation_factor2;

        if b.abs() < 1e-15 {
            return 1.0;
        }

        // Calculate reference so that beta = 1 at co2_ref
        let co2_ref_sig = co2_ref + b * (a - 1.0).ln();

        a / (1.0 + (-(co2 - co2_ref_sig) / b).exp())
    }

    /// Calculate CO2 fertilisation factor with method blending.
    ///
    /// MAGICC7 `CO2_EFF_FERTILIZATION_FACTOR`.
    fn fertilisation_factor(&self, co2: FloatValue, co2_ref: FloatValue) -> FloatValue {
        use crate::parameters::FertilisationMethod;

        match &self.parameters.fertilisation_method {
            FertilisationMethod::None => 1.0,
            FertilisationMethod::Logarithmic => self.fert_logarithmic(co2, co2_ref),
            FertilisationMethod::Gifford => self.fert_gifford(co2, co2_ref),
            FertilisationMethod::Sigmoid => self.fert_sigmoid(co2, co2_ref),
            FertilisationMethod::Blended(method) => {
                let method = method.clamp(1.0, 3.0);
                if method <= 2.0 {
                    let w = method - 1.0;
                    (1.0 - w) * self.fert_logarithmic(co2, co2_ref)
                        + w * self.fert_gifford(co2, co2_ref)
                } else {
                    let w = method - 2.0;
                    (1.0 - w) * self.fert_gifford(co2, co2_ref)
                        + w * self.fert_sigmoid(co2, co2_ref)
                }
            }
        }
    }

    /// Calculate temperature effect multiplier.
    ///
    /// $$f_T(\Delta T) = e^{\gamma \times \Delta T}$$
    fn temperature_factor(&self, temperature: FloatValue, sensitivity: FloatValue) -> FloatValue {
        (sensitivity * temperature).exp()
    }

    /// Calculate respiration from plant pool with feedbacks.
    ///
    /// R_h = R_h0 * (1 + alpha*(beta-1)) * min(1, C_P/C_P0) * f_T
    ///
    /// Pool-ratio scaling ensures respiration decreases when the plant pool
    /// shrinks below PI (e.g., from deforestation). The `alpha` parameter
    /// (`plant_respiration_fertilisation_scale`) controls how much CO2 fertilisation
    /// amplifies respiration.
    fn calculate_respiration(
        &self,
        beta_fert: FloatValue,
        temperature: FloatValue,
        plant_pool: FloatValue,
    ) -> FloatValue {
        let alpha = self.parameters.plant_respiration_fertilisation_scale;
        let pool_ratio = (plant_pool / self.parameters.plant_pool_pi).clamp(0.0, 1.0);
        let temp_effect = self.temperature_factor(
            temperature,
            self.parameters.respiration_temperature_sensitivity,
        );

        self.parameters.respiration_pi
            * (1.0 + alpha * (beta_fert - 1.0))
            * pool_ratio
            * temp_effect
    }

    /// Update a carbon pool using implicit trapezoidal integration.
    ///
    /// $$C_{n+1} = \frac{C_n (1 - 0.5 k_{eff} \Delta t) + F_{in} \Delta t}{1 + 0.5 k_{eff} \Delta t}$$
    ///
    /// MAGICC7 floors only the plant pool at zero, so only that call sets `non_negative`.
    fn implicit_pool_step(
        pool_current: FloatValue,
        tau: FloatValue,
        flux_in: FloatValue,
        temp_factor: FloatValue,
        dt: FloatValue,
        non_negative: bool,
    ) -> (FloatValue, FloatValue) {
        let k_eff = (1.0 / tau) * temp_factor;
        let half_k = 0.5 * k_eff * dt;

        let new_pool = ((1.0 - half_k) * pool_current + flux_in * dt) / (1.0 + half_k);
        let new_pool = if non_negative {
            new_pool.at_least(0.0)
        } else {
            new_pool
        };

        // Turnover flux (average over step)
        let turnover = 0.5 * k_eff * (pool_current + new_pool);

        (new_pool, turnover)
    }

    /// Calculate time-varying turnover time for a pool.
    ///
    /// Turnover decreases as cumulative deforestation increases.
    /// MAGICC7: `tau(t) = (C0 - f_norgrwth * f_defo * cum_CO2B) / flux0`
    fn time_varying_tau(
        pool_pi: FloatValue,
        norgrwth_frac: FloatValue,
        defo_frac: FloatValue,
        cumulative_landuse: FloatValue,
        flux_pi: FloatValue,
    ) -> FloatValue {
        if flux_pi.abs() < 1e-10 {
            return 100.0;
        }
        let numerator = pool_pi - norgrwth_frac * defo_frac * cumulative_landuse;
        numerator / flux_pi
    }

    /// Advance a set of 3 pools by one step.
    ///
    /// Returns (new_pools, turnover_plant, turnover_detritus, turnover_soil).
    #[allow(clippy::too_many_arguments)]
    fn advance_pools(
        &self,
        pools: &[FloatValue; 3],
        npp: FloatValue,
        respiration: FloatValue,
        gross_defo: &[FloatValue; 3],
        tau_plant: FloatValue,
        tau_detritus: FloatValue,
        tau_soil: FloatValue,
        temp_factor_detritus: FloatValue,
        temp_factor_soil: FloatValue,
        dt: FloatValue,
    ) -> ([FloatValue; 3], FloatValue, FloatValue, FloatValue) {
        let [plant, detritus, soil] = *pools;

        let npp_to_plant = npp * self.parameters.npp_to_plant_fraction;
        let flux_in_plant = npp_to_plant - respiration - gross_defo[0];
        let (new_plant, turnover_plant) =
            Self::implicit_pool_step(plant, tau_plant, flux_in_plant, 1.0, dt, true);

        let npp_to_detritus = npp * self.parameters.npp_to_detritus_fraction;
        let flux_in_detritus = npp_to_detritus
            + self.parameters.plant_to_detritus_fraction * turnover_plant
            - gross_defo[1];
        let (new_detritus, turnover_detritus) = Self::implicit_pool_step(
            detritus,
            tau_detritus,
            flux_in_detritus,
            temp_factor_detritus,
            dt,
            false,
        );

        let npp_to_soil = npp * self.parameters.npp_to_soil_fraction();
        let plant_to_soil = (1.0 - self.parameters.plant_to_detritus_fraction) * turnover_plant;
        let detritus_to_soil = self.parameters.detritus_to_soil_fraction * turnover_detritus;
        let flux_in_soil = npp_to_soil + plant_to_soil + detritus_to_soil - gross_defo[2];
        let (new_soil, turnover_soil) =
            Self::implicit_pool_step(soil, tau_soil, flux_in_soil, temp_factor_soil, dt, false);

        (
            [new_plant, new_detritus, new_soil],
            turnover_plant,
            turnover_detritus,
            turnover_soil,
        )
    }

    /// Solve the terrestrial carbon cycle for one annual step (public API without state).
    ///
    /// This is a simplified interface that creates a temporary state. For full
    /// MAGICC7 fidelity (regrowth, mass conservation), use `solve_with_state`.
    ///
    /// # Panics
    ///
    /// Panics if `dt` is not one year.
    pub fn solve_pools(
        &self,
        co2: FloatValue,
        temperature: FloatValue,
        landuse_emissions: FloatValue,
        pools: [FloatValue; 3],
        dt: FloatValue,
    ) -> ([FloatValue; 3], FloatValue) {
        // Pre-initialise state with PI pools and CO2 reference so the
        // stateless API gets meaningful fertilisation (co2_ref = co2_pi,
        // not the current CO2 which would give beta = 1.0).
        let mut state = TerrestrialCarbonState {
            nofeedback_pools: pools,
            co2_ref: self.parameters.co2_pi,
            co2_ref_max: self.parameters.co2_pi,
            co2_history: [co2, co2],
            initialised: true,
            ..Default::default()
        };
        let result = self.solve_terrestrial(
            &mut state,
            co2,
            temperature,
            landuse_emissions,
            pools,
            dt,
            None,
            (0.0, 0.0),
        );
        (result.new_pools, result.net_flux)
    }

    /// Full solve returning all diagnostics.
    ///
    /// `nitrogen_inputs` holds deposition and prescribed fixation (Gt N/yr).
    #[allow(clippy::too_many_arguments)]
    fn solve_terrestrial(
        &self,
        state: &mut TerrestrialCarbonState,
        co2: FloatValue,
        temperature: FloatValue,
        landuse_emissions: FloatValue,
        pools: [FloatValue; 3],
        dt: FloatValue,
        current_year: Option<FloatValue>,
        nitrogen_inputs: (FloatValue, FloatValue),
    ) -> TerrestrialResult {
        assert!(
            (dt - 1.0).abs() < 1e-6,
            "TerrestrialCarbon only supports annual steps (dt=1.0), got dt={dt}"
        );

        let p = &self.parameters;

        // Initialise state on first call, using provided pool state and CO2
        // as the baseline (supports non-PI initial conditions)
        if !state.initialised {
            state.nofeedback_pools = pools;
            state.co2_ref = co2;
            state.co2_ref_max = co2;
            state.co2_history = [co2, co2];
            state.initialised = true;
        }

        // Step 1: CO2 extrapolation to mid-year
        let co2_extrap = self.extrapolate_co2(state, co2);

        // Step 2: Update reference CO2 for fertilisation
        let year = current_year.unwrap_or(p.fertilisation_start_year + 1.0);
        if year < p.fertilisation_start_year {
            state.co2_ref = co2_extrap;
            state.co2_ref_max = co2_extrap;
        } else {
            state.co2_ref = co2_extrap.at_most(state.co2_ref_max);
        }
        let co2_ref = state.co2_ref;

        // Step 3: Temperature feedback factors
        let apply_temp = p.include_temperature_feedback
            && current_year.is_none_or(|y| y >= p.temperature_feedback_start_year);
        let temp = if apply_temp { temperature } else { 0.0 };

        let temp_npp = self.temperature_factor(temp, p.npp_temperature_sensitivity);
        let temp_detritus = self.temperature_factor(temp, p.detritus_temperature_sensitivity);
        let temp_soil = self.temperature_factor(temp, p.soil_temperature_sensitivity);

        // Step 4: CO2 fertilisation
        let beta_fert = self.fertilisation_factor(co2_extrap, co2_ref);

        // Step 5: NPP with feedbacks
        let mut npp = p.npp_pi * beta_fert * temp_npp;
        let nitrogen = p.nitrogen.as_ref().map(|n| {
            let (deposition, fixation) = nitrogen_inputs;
            let drivers = NitrogenDrivers {
                npp,
                respiration: state.prev_respiration.unwrap_or(npp),
                fertilisation: beta_fert,
                temperature_factor: temp_npp,
                deposition,
                fixation,
            };
            n.solve(
                &mut state.nitrogen,
                &drivers,
                year >= p.fertilisation_start_year,
            )
        });
        if let Some(budget) = &nitrogen {
            npp *= budget.limitation;
        }

        // Step 6: Respiration (recomputes temp factor internally from `temp`)
        let respiration = self.calculate_respiration(beta_fert, temp, pools[0]);

        // Step 7: Time-varying turnover times
        let cum_lu = state.cumulative_landuse + landuse_emissions * dt;
        let tau_plant = Self::time_varying_tau(
            p.plant_pool_pi,
            p.deforestation_no_regrowth_fraction,
            p.deforestation_plant_fraction,
            cum_lu,
            p.net_flux_to_plant_pi(),
        );
        let tau_detritus = Self::time_varying_tau(
            p.detritus_pool_pi,
            p.deforestation_no_regrowth_fraction,
            p.deforestation_detritus_fraction,
            cum_lu,
            p.flux_into_detritus_pi(),
        );
        let detritus_left = p.detritus_pool_pi
            - p.deforestation_no_regrowth_fraction * p.deforestation_detritus_fraction * cum_lu;
        let tau_soil = Self::time_varying_tau(
            p.soil_pool_pi,
            p.deforestation_no_regrowth_fraction,
            p.deforestation_soil_fraction(),
            cum_lu,
            p.flux_into_soil(detritus_left, tau_detritus),
        );

        // Steps 8-12: MAGICC7 regrowth calculation
        //
        // For each pool, the algorithm is:
        // 1. Compute a preliminary no-feedback advance without current regrowth
        // 2. Algebraically derive the current regrowth from that preliminary state
        // 3. Compute gross deforestation = net deforestation + regrowth
        // 4. Re-advance the no-feedback pool with gross deforestation

        let nf_net_flux_plant = p.npp_pi * p.npp_to_plant_fraction - p.respiration_pi;
        let net_defo = [
            p.deforestation_plant_fraction * landuse_emissions,
            p.deforestation_detritus_fraction * landuse_emissions,
            p.deforestation_soil_fraction() * landuse_emissions,
        ];

        let mut regrowth = [0.0; 3];
        let mut gross_defo = [0.0; 3];
        let mut new_nf_pools = state.nofeedback_pools;

        // Plant pool regrowth (Step 10 in MAGICC7)
        let nf_preliminary_plant;
        {
            let half_k = 0.5 / tau_plant;
            let nf_pool = state.nofeedback_pools[0];

            // Preliminary advance: subtract net defo and previous regrowth
            let nf_new_no_regrwth = (nf_pool * (1.0 - half_k) + nf_net_flux_plant
                - net_defo[0]
                - state.prev_regrowth[0])
                / (1.0 + half_k);

            nf_preliminary_plant = nf_new_no_regrwth;

            // Algebraic regrowth calculation
            regrowth[0] = nf_new_no_regrwth * (1.0 + half_k) - nf_pool * (1.0 + half_k)
                + net_defo[0]
                + state.prev_regrowth[0];

            gross_defo[0] = net_defo[0] + regrowth[0];

            // Re-advance no-feedback pool with gross deforestation
            new_nf_pools[0] =
                (nf_pool * (1.0 - half_k) + nf_net_flux_plant - gross_defo[0]) / (1.0 + half_k);
        }

        // No-feedback plant turnover uses preliminary pool (before gross defo),
        // matching MAGICC7's NOFEED_CURNTFLUX_PLANT2DETRSOIL
        let nf_turnover_plant =
            0.5 / tau_plant * (state.nofeedback_pools[0] + nf_preliminary_plant);

        // Detritus pool regrowth (Step 11 in MAGICC7)
        let nf_preliminary_detritus;
        {
            let half_k = 0.5 / tau_detritus;
            let nf_pool = state.nofeedback_pools[1];
            let nf_net_flux = p.npp_pi * p.npp_to_detritus_fraction
                + p.plant_to_detritus_fraction * nf_turnover_plant;

            let nf_new_no_regrwth =
                (nf_pool * (1.0 - half_k) + nf_net_flux - net_defo[1] - state.prev_regrowth[1])
                    / (1.0 + half_k);

            nf_preliminary_detritus = nf_new_no_regrwth;

            regrowth[1] = (nf_new_no_regrwth - nf_pool) * (1.0 + half_k)
                + net_defo[1]
                + state.prev_regrowth[1];

            gross_defo[1] = net_defo[1] + regrowth[1];

            new_nf_pools[1] =
                (nf_pool * (1.0 - half_k) + nf_net_flux - gross_defo[1]) / (1.0 + half_k);
        }

        // No-feedback detritus turnover for soil (uses preliminary pool)
        let nf_turnover_detritus =
            0.5 / tau_detritus * (state.nofeedback_pools[1] + nf_preliminary_detritus);

        // Soil pool regrowth (Step 12 in MAGICC7)
        {
            let half_k = 0.5 / tau_soil;
            let nf_pool = state.nofeedback_pools[2];
            let nf_net_flux = p.npp_pi * p.npp_to_soil_fraction()
                + (1.0 - p.plant_to_detritus_fraction) * nf_turnover_plant
                + p.detritus_to_soil_fraction * nf_turnover_detritus;

            let nf_new_no_regrwth =
                (nf_pool * (1.0 - half_k) + nf_net_flux - net_defo[2] - state.prev_regrowth[2])
                    / (1.0 + half_k);

            regrowth[2] = (nf_new_no_regrwth - nf_pool) * (1.0 + half_k)
                + net_defo[2]
                + state.prev_regrowth[2];

            gross_defo[2] = net_defo[2] + regrowth[2];

            new_nf_pools[2] =
                (nf_pool * (1.0 - half_k) + nf_net_flux - gross_defo[2]) / (1.0 + half_k);
        }

        // Step 13: Advance main pools with feedbacks using gross deforestation
        let (mut new_pools, _, _, _) = self.advance_pools(
            &pools,
            npp,
            respiration,
            &gross_defo,
            tau_plant,
            tau_detritus,
            tau_soil,
            temp_detritus,
            temp_soil,
            dt,
        );

        // Step 14: Mass conservation correction, unfloored as in MAGICC7
        let [nf_plant, nf_detritus, nf_soil] = state.nofeedback_pools;
        let nf_delta = (new_nf_pools[2] + new_nf_pools[1] - nf_detritus - nf_soil)
            + (new_nf_pools[0] - nf_plant);
        let correction = landuse_emissions * dt + nf_delta;
        new_pools[0] -= correction;
        new_nf_pools[0] -= correction;

        // Step 15: Calculate net flux and diagnostics
        let total_gross_defo: FloatValue = gross_defo.iter().sum();
        let total_regrowth: FloatValue = regrowth.iter().sum();

        // Net flux = change in total pool (positive = land uptake)
        let pool_change: FloatValue = (0..3).map(|i| new_pools[i] - pools[i]).sum();
        let net_flux = pool_change / dt;
        // Include the mass correction in respiration, matching TERRCARBON2.
        let total_respiration = npp - net_flux - total_gross_defo;

        // Update state for next step
        state.nofeedback_pools = new_nf_pools;
        state.prev_regrowth = regrowth;
        state.cumulative_landuse += landuse_emissions * dt;
        state.co2_history[0] = state.co2_history[1];
        state.co2_history[1] = co2;
        state.prev_respiration = Some(total_respiration);

        TerrestrialResult {
            new_pools,
            net_flux,
            gross_deforestation: total_gross_defo,
            total_regrowth,
            npp,
            total_respiration,
            nitrogen,
        }
    }

    /// Reject initial pools that would give a zero or negative turnover time.
    ///
    /// MAGICC7 writes NaN for these instead.
    fn check_initial_pools(&self) -> RSCMResult<()> {
        let p = &self.parameters;
        for (name, pool) in [
            ("plant_pool_pi", p.plant_pool_pi),
            ("detritus_pool_pi", p.detritus_pool_pi),
            ("soil_pool_pi", p.soil_pool_pi),
        ] {
            if pool.is_nan() || pool <= 0.0 {
                return Err(RSCMError::Error(format!(
                    "invalid {name}: must be positive, got {pool}"
                )));
            }
        }
        Ok(())
    }

    /// Internal solve used by both `solve()` and `solve_with_state()`.
    fn solve_impl(
        &self,
        t_current: Time,
        t_next: Time,
        input_state: &InputState,
        state: &mut TerrestrialCarbonState,
        out: &mut OutputWriter,
    ) -> RSCMResult<()> {
        let dt = t_next - t_current;
        if !dt.is_finite() || (dt - 1.0).abs() >= 1e-6 {
            return Err(RSCMError::Error(format!(
                "TerrestrialCarbon only supports annual steps (dt=1.0), got dt={dt}"
            )));
        }
        self.check_initial_pools()?;
        let inputs = TerrestrialCarbonInputs::from_input_state(input_state);

        let co2 = inputs.co2_concentration.get();
        let temperature = feedback_warming(
            &inputs.temperature,
            t_current,
            self.parameters.temperature_feedback_start_year,
        );
        let landuse = inputs.landuse_emissions.get();
        let nitrogen_inputs = match &self.parameters.nitrogen {
            None => (0.0, 0.0),
            Some(n) => (
                match &n.deposition_from_emissions {
                    Some(d) => {
                        let sectors = |names: [&str; 2]| {
                            names.map(|name| input_state.get_scalar_window(name).get())
                        };
                        d.deposition(sectors(NOX_SECTORS), sectors(NH3_SECTORS))
                    }
                    None => input_state
                        .get_scalar_window(NITROGEN_FLUX_DEPOSITION)
                        .get(),
                },
                if n.prognostic_fixation.is_some() {
                    0.0
                } else {
                    input_state.get_scalar_window(NITROGEN_FLUX_FIXATION).get()
                },
            ),
        };

        let plant = inputs.plant_pool.get();
        let detritus = inputs.detritus_pool.get();
        let soil = inputs.soil_pool.get();

        let result = self.solve_terrestrial(
            state,
            co2,
            temperature,
            landuse,
            [plant, detritus, soil],
            dt,
            Some(t_current),
            nitrogen_inputs,
        );

        let outputs = TerrestrialCarbonOutputs {
            plant_pool: result.new_pools[0],
            detritus_pool: result.new_pools[1],
            soil_pool: result.new_pools[2],
            net_flux: result.net_flux,
            gross_deforestation: result.gross_deforestation,
            total_regrowth: result.total_regrowth,
            npp: result.npp,
            total_respiration: result.total_respiration,
        };

        outputs.write_to(out);
        if let Some(budget) = result.nitrogen {
            let values = [
                budget.limitation,
                budget.pool,
                budget.uptake,
                budget.recycling,
                budget.losses,
            ];
            for ((name, _, _), value) in NITROGEN_OUTPUTS.iter().zip(values) {
                out.set(name, value);
            }
            if self.prognostic_fixation() {
                out.set(NITROGEN_FLUX_FIXATION, budget.fixation);
            }
        }
        Ok(())
    }

    fn prognostic_fixation(&self) -> bool {
        self.parameters
            .nitrogen
            .as_ref()
            .is_some_and(|n| n.prognostic_fixation.is_some())
    }
}

const NITROGEN_OUTPUTS: [(&str, &str, TimeseriesType); 5] = [
    // The factor applied over a step, which MAGICC7 labels by the step's start
    ("Nitrogen Limitation Factor", "1", TimeseriesType::Average),
    ("Nitrogen Pool", "Gt N", TimeseriesType::Point),
    ("Nitrogen Flux|Uptake", "Gt N/yr", TimeseriesType::Average),
    (
        "Nitrogen Flux|Recycling",
        "Gt N/yr",
        TimeseriesType::Average,
    ),
    ("Nitrogen Flux|Losses", "Gt N/yr", TimeseriesType::Average),
];

/// Internal result struct for solve_terrestrial.
struct TerrestrialResult {
    new_pools: [FloatValue; 3],
    net_flux: FloatValue,
    gross_deforestation: FloatValue,
    total_regrowth: FloatValue,
    npp: FloatValue,
    total_respiration: FloatValue,
    nitrogen: Option<NitrogenBudget>,
}

impl Default for TerrestrialCarbon {
    fn default() -> Self {
        Self::new()
    }
}

#[typetag::serde(name = "magicc.TerrestrialCarbon")]
impl Component for TerrestrialCarbon {
    fn definitions(&self) -> Vec<VariableDefinition> {
        let mut definitions = Self::generated_definitions();
        if let Some(n) = &self.parameters.nitrogen {
            if n.deposition_from_emissions.is_some() {
                for name in NOX_SECTORS.into_iter().chain(NH3_SECTORS) {
                    definitions.push(VariableDefinition::scalar_input(name, "Mt N/yr"));
                }
            } else {
                definitions.push(VariableDefinition::scalar_input(
                    NITROGEN_FLUX_DEPOSITION,
                    "Gt N/yr",
                ));
            }
            definitions.push(if n.prognostic_fixation.is_some() {
                VariableDefinition::scalar_output(NITROGEN_FLUX_FIXATION, "Gt N/yr")
                    .with_timeseries_type(TimeseriesType::Average)
            } else {
                VariableDefinition::scalar_input(NITROGEN_FLUX_FIXATION, "Gt N/yr")
            });
            for (name, unit, timeseries_type) in NITROGEN_OUTPUTS {
                definitions.push(
                    VariableDefinition::scalar_output(name, unit)
                        .with_timeseries_type(timeseries_type),
                );
            }
        }
        definitions
    }

    fn create_initial_state(&self) -> Box<dyn ComponentState> {
        Box::new(TerrestrialCarbonState::default())
    }

    fn solve_with_state(
        &self,
        t_current: Time,
        t_next: Time,
        input_state: &InputState,
        internal_state: &mut dyn ComponentState,
    ) -> RSCMResult<OutputState> {
        OutputBuffer::collect(&self.definitions(), |out| {
            self.solve_into(t_current, t_next, input_state, internal_state, out)
        })
    }

    fn solve_into(
        &self,
        t_current: Time,
        t_next: Time,
        input_state: &InputState,
        internal_state: &mut dyn ComponentState,
        out: &mut OutputWriter,
    ) -> RSCMResult<()> {
        let state = internal_state
            .as_any_mut()
            .downcast_mut::<TerrestrialCarbonState>()
            .expect("Internal state should be TerrestrialCarbonState");
        self.solve_impl(t_current, t_next, input_state, state, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parameters::FertilisationMethod;

    fn default_component() -> TerrestrialCarbon {
        TerrestrialCarbon::from_parameters(TerrestrialCarbonParameters::default())
    }

    fn pi_pools() -> [FloatValue; 3] {
        let params = TerrestrialCarbonParameters::default();
        [
            params.plant_pool_pi,
            params.detritus_pool_pi,
            params.soil_pool_pi,
        ]
    }

    #[test]
    fn test_deserialising_normalises_a_patched_field() {
        let mut json = serde_json::to_value(default_component()).unwrap();
        json["parameters"]["npp_to_plant_fraction"] = 0.7.into();
        let patched: TerrestrialCarbon = serde_json::from_value(json.clone()).unwrap();
        let built = TerrestrialCarbon::from_parameters(TerrestrialCarbonParameters {
            npp_to_plant_fraction: 0.7,
            ..TerrestrialCarbonParameters::default()
        });
        assert!(built.parameters.npp_to_plant_fraction < 0.7);
        assert_eq!(format!("{patched:?}"), format!("{built:?}"));
        assert_eq!(serde_json::to_value(&patched).unwrap(), json);
    }

    #[test]
    fn test_rejects_an_empty_initial_pool() {
        let component = TerrestrialCarbon::from_parameters(TerrestrialCarbonParameters {
            detritus_pool_pi: 0.0,
            ..TerrestrialCarbonParameters::default()
        });
        let err = component.check_initial_pools().unwrap_err();
        assert!(err.to_string().contains("detritus_pool_pi"), "{err}");
        assert!(TerrestrialCarbon::new().check_initial_pools().is_ok());
    }

    #[test]
    #[should_panic(expected = "only supports annual steps")]
    fn test_solve_pools_rejects_nonannual_step() {
        let component = TerrestrialCarbon::from_parameters(TerrestrialCarbonParameters::default());
        let p = &component.parameters;
        component.solve_pools(
            p.co2_pi,
            0.0,
            2.0,
            [p.plant_pool_pi, p.detritus_pool_pi, p.soil_pool_pi],
            0.5,
        );
    }

    #[test]
    fn test_respiration_balances_corrected_pools() {
        let component = TerrestrialCarbon::from_parameters(TerrestrialCarbonParameters::default());
        let p = &component.parameters;
        let mut state = TerrestrialCarbonState::default();
        let mut pools = [p.plant_pool_pi, p.detritus_pool_pi, p.soil_pool_pi];
        for _ in 0..10 {
            let result = component.solve_terrestrial(
                &mut state,
                p.co2_pi,
                0.0,
                2.0,
                pools,
                1.0,
                None,
                (0.0, 0.0),
            );
            let balance = result.npp
                - result.total_respiration
                - result.gross_deforestation
                - result.net_flux;
            assert!(balance.abs() < 1e-10, "carbon balance residual: {balance}");
            pools = result.new_pools;
        }
    }

    #[test]
    fn test_steady_state_at_preindustrial() {
        let component = default_component();
        let pools = pi_pools();
        let co2_pi = component.parameters.co2_pi;

        let (new_pools, net_flux) = component.solve_pools(co2_pi, 0.0, 0.0, pools, 1.0);

        for (i, (old, new)) in pools.iter().zip(new_pools.iter()).enumerate() {
            let rel_change = ((new - old) / old).abs();
            assert!(
                rel_change < 0.05,
                "Pool {} should be stable at PI: {:.2} -> {:.2} ({:.1}% change)",
                i,
                old,
                new,
                rel_change * 100.0
            );
        }

        assert!(
            net_flux.abs() < 1.0,
            "Net flux should be ~0 at steady state, got {:.2} GtC/yr",
            net_flux
        );
    }

    #[test]
    fn test_fert_logarithmic_at_pi() {
        let component = default_component();
        let co2_pi = component.parameters.co2_pi;
        let factor = component.fert_logarithmic(co2_pi, co2_pi);
        assert!(
            (factor - 1.0).abs() < 1e-10,
            "Log fertilisation should be 1.0 at PI CO2"
        );
    }

    #[test]
    fn test_fert_logarithmic_at_doubled_co2() {
        let component = default_component();
        let co2_pi = component.parameters.co2_pi;
        let factor = component.fert_logarithmic(co2_pi * 2.0, co2_pi);
        let expected = 1.0 + component.parameters.fertilisation_factor * 2.0_f64.ln();
        assert!(
            (factor - expected).abs() < 0.01,
            "Log fertilisation at 2xCO2 should be {:.3}, got {:.3}",
            expected,
            factor
        );
    }

    #[test]
    fn test_fert_gifford_at_pi() {
        let component = default_component();
        let co2_pi = component.parameters.co2_pi;
        let factor = component.fert_gifford(co2_pi, co2_pi);
        assert!(
            (factor - 1.0).abs() < 1e-10,
            "Gifford fertilisation should be 1.0 at PI CO2, got {:.6}",
            factor
        );
    }

    #[test]
    fn test_fert_gifford_increases_with_co2() {
        let component = default_component();
        let co2_pi = component.parameters.co2_pi;
        let factor_350 = component.fert_gifford(350.0, co2_pi);
        let factor_500 = component.fert_gifford(500.0, co2_pi);
        assert!(
            factor_500 > factor_350,
            "Gifford factor should increase with CO2: {:.4} vs {:.4}",
            factor_350,
            factor_500
        );
    }

    #[test]
    fn test_fert_sigmoid_at_pi() {
        let component = default_component();
        let co2_pi = component.parameters.co2_pi;
        let factor = component.fert_sigmoid(co2_pi, co2_pi);
        assert!(
            (factor - 1.0).abs() < 0.01,
            "Sigmoid fertilisation should be ~1.0 at PI CO2, got {:.6}",
            factor
        );
    }

    #[test]
    fn test_fertilisation_blending_method_1_pure_log() {
        let params = TerrestrialCarbonParameters {
            fertilisation_method: FertilisationMethod::Logarithmic,
            ..Default::default()
        };
        let component = TerrestrialCarbon::from_parameters(params);
        let co2_pi = component.parameters.co2_pi;

        let blended = component.fertilisation_factor(400.0, co2_pi);
        let pure_log = component.fert_logarithmic(400.0, co2_pi);
        assert!(
            (blended - pure_log).abs() < 1e-10,
            "Method 1.0 should be pure logarithmic: {:.6} vs {:.6}",
            blended,
            pure_log
        );
    }

    #[test]
    fn test_fertilisation_blending_method_2_pure_gifford() {
        let params = TerrestrialCarbonParameters {
            fertilisation_method: FertilisationMethod::Gifford,
            ..Default::default()
        };
        let component = TerrestrialCarbon::from_parameters(params);
        let co2_pi = component.parameters.co2_pi;

        let blended = component.fertilisation_factor(400.0, co2_pi);
        let pure_giff = component.fert_gifford(400.0, co2_pi);
        assert!(
            (blended - pure_giff).abs() < 1e-10,
            "Method 2.0 should be pure Gifford: {:.6} vs {:.6}",
            blended,
            pure_giff
        );
    }

    #[test]
    fn test_fertilisation_no_fert_below_1() {
        let params = TerrestrialCarbonParameters {
            fertilisation_method: FertilisationMethod::None,
            ..Default::default()
        };
        let component = TerrestrialCarbon::from_parameters(params);
        let factor = component.fertilisation_factor(500.0, 278.0);
        assert!(
            (factor - 1.0).abs() < 1e-10,
            "Method < 1.0 should give factor 1.0, got {:.6}",
            factor
        );
    }

    #[test]
    fn test_respiration_method2_at_pi() {
        let params = TerrestrialCarbonParameters {
            plant_respiration_fertilisation_scale: 0.5,
            ..Default::default()
        };
        let component = TerrestrialCarbon::from_parameters(params.clone());

        // At PI: beta=1, temp=0, pool=pool_pi -> resp = resp_pi
        let resp = component.calculate_respiration(1.0, 0.0, params.plant_pool_pi);
        assert!(
            (resp - params.respiration_pi).abs() < 1e-10,
            "Method 2 at PI should match R_h0: {:.6} vs {:.6}",
            resp,
            params.respiration_pi
        );
    }

    #[test]
    fn test_higher_co2_increases_uptake() {
        let component = default_component();
        let pools = pi_pools();
        let co2_pi = component.parameters.co2_pi;

        let (_, flux_pi) = component.solve_pools(co2_pi, 0.0, 0.0, pools, 1.0);
        let (_, flux_high) = component.solve_pools(co2_pi * 1.5, 0.0, 0.0, pools, 1.0);

        assert!(
            flux_high > flux_pi,
            "Higher CO2 should increase net uptake: {:.2} vs {:.2}",
            flux_high,
            flux_pi
        );
    }

    #[test]
    fn test_warming_changes_net_uptake() {
        // With MAGICC7 default parameters (negative detritus_temperature_sensitivity),
        // warming has competing effects: increases respiration but slows detritus
        // decay. The net direction depends on the balance of feedbacks.
        let component = default_component();
        let pools = pi_pools();
        let co2_high = component.parameters.co2_pi * 1.5;

        let (_, flux_cold) = component.solve_pools(co2_high, 0.0, 0.0, pools, 1.0);
        let (_, flux_warm) = component.solve_pools(co2_high, 3.0, 0.0, pools, 1.0);

        assert!(
            (flux_warm - flux_cold).abs() > 0.1,
            "Warming should change net uptake: warm={:.2}, cold={:.2}",
            flux_warm,
            flux_cold
        );
    }

    #[test]
    fn test_excluded_temperature_feedback_matches_zero_sensitivities() {
        let defaults = TerrestrialCarbonParameters::default();
        let excluded = TerrestrialCarbon::from_parameters(TerrestrialCarbonParameters {
            include_temperature_feedback: false,
            ..defaults.clone()
        });
        let zeroed = TerrestrialCarbon::from_parameters(TerrestrialCarbonParameters {
            npp_temperature_sensitivity: 0.0,
            respiration_temperature_sensitivity: 0.0,
            detritus_temperature_sensitivity: 0.0,
            soil_temperature_sensitivity: 0.0,
            ..defaults.clone()
        });
        let co2 = defaults.co2_pi * 1.5;
        let warm = |c: &TerrestrialCarbon| c.solve_pools(co2, 3.0, 0.0, pi_pools(), 1.0);
        assert_eq!(warm(&excluded), warm(&zeroed));
        assert_ne!(warm(&excluded), warm(&default_component()));
    }

    #[test]
    fn test_pools_remain_positive() {
        let component = default_component();
        let pools = pi_pools();

        let (new_pools, _) =
            component.solve_pools(component.parameters.co2_pi, 10.0, 5.0, pools, 1.0);

        for (i, pool) in new_pools.iter().enumerate() {
            assert!(
                *pool >= 0.0,
                "Pool {} should remain non-negative, got {}",
                i,
                pool
            );
        }
    }

    #[test]
    fn test_deforestation_distributed_across_pools() {
        let component = default_component();
        let pools = pi_pools();

        let (pools_no_lu, _) =
            component.solve_pools(component.parameters.co2_pi, 0.0, 0.0, pools, 1.0);
        let (pools_with_lu, _) =
            component.solve_pools(component.parameters.co2_pi, 0.0, 5.0, pools, 1.0);

        // Plant pool should decrease most (70% of deforestation)
        assert!(
            pools_with_lu[0] < pools_no_lu[0],
            "Land use should reduce plant pool"
        );
    }

    #[test]
    fn test_multi_year_stability() {
        let component = default_component();
        let mut pools = pi_pools();
        let co2_pi = component.parameters.co2_pi;

        for _ in 0..100 {
            let (new_pools, _) = component.solve_pools(co2_pi, 0.0, 0.0, pools, 1.0);
            pools = new_pools;
        }

        let initial = pi_pools();
        let total_initial: FloatValue = initial.iter().sum();
        let total_final: FloatValue = pools.iter().sum();

        let rel_change = ((total_final - total_initial) / total_initial).abs();
        assert!(
            rel_change < 0.1,
            "Total pool should be stable over 100 years: {:.1} -> {:.1} ({:.1}% change)",
            total_initial,
            total_final,
            rel_change * 100.0
        );
    }

    #[test]
    fn test_elevated_co2_increases_total_pool() {
        let component = default_component();
        let mut pools = pi_pools();
        let co2_elevated = component.parameters.co2_pi * 1.5;

        for _ in 0..50 {
            let (new_pools, _) = component.solve_pools(co2_elevated, 0.0, 0.0, pools, 1.0);
            pools = new_pools;
        }

        let initial_total: FloatValue = pi_pools().iter().sum();
        let final_total: FloatValue = pools.iter().sum();

        assert!(
            final_total > initial_total,
            "Elevated CO2 should increase total terrestrial carbon: {:.1} -> {:.1}",
            initial_total,
            final_total
        );
    }

    #[test]
    fn test_definitions() {
        let component = default_component();
        let defs = component.definitions();

        // 3 inputs + 3 states + 5 outputs = 11 definitions
        assert!(
            defs.len() >= 11,
            "Should have at least 11 definitions, got {}",
            defs.len()
        );

        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert!(names.contains(&"Atmospheric Concentrations|CO2"));
        assert!(names.contains(&"Surface Air Temperature Change"));
        assert!(names.contains(&"Emissions|CO2|Biosphere"));
        assert!(names.contains(&"Carbon Pool|Plant"));
        assert!(names.contains(&"Carbon Pool|Detritus"));
        assert!(names.contains(&"Carbon Pool|Soil"));
        assert!(names.contains(&"Net Atmosphere to Land Flux|CO2"));
        assert!(names.contains(&"Net Primary Production"));
        assert!(names.contains(&"Respiration|Land"));
    }

    #[test]
    fn test_serialisation() {
        let component = default_component();
        let json = serde_json::to_string(&component).expect("Serialisation failed");
        let parsed: TerrestrialCarbon =
            serde_json::from_str(&json).expect("Deserialisation failed");

        assert!(
            (component.parameters.npp_pi - parsed.parameters.npp_pi).abs() < 1e-10,
            "Parameters should survive round-trip serialisation"
        );
    }

    #[test]
    fn test_state_serialisation() {
        let state = TerrestrialCarbonState {
            initialised: true,
            cumulative_landuse: 42.0,
            co2_ref: 300.0,
            ..Default::default()
        };

        let json = serde_json::to_string(&state).expect("State serialisation failed");
        let parsed: TerrestrialCarbonState =
            serde_json::from_str(&json).expect("State deserialisation failed");

        assert!(parsed.initialised);
        assert!((parsed.cumulative_landuse - 42.0).abs() < 1e-10);
        assert!((parsed.co2_ref - 300.0).abs() < 1e-10);
    }

    #[test]
    fn test_very_low_co2() {
        let component = default_component();
        let pools = pi_pools();

        let (new_pools, net_flux) = component.solve_pools(100.0, 0.0, 0.0, pools, 1.0);

        assert!(
            new_pools.iter().all(|p| p.is_finite()),
            "Pools should remain finite at low CO2"
        );
        assert!(
            net_flux.is_finite(),
            "Net flux should remain finite at low CO2"
        );
    }

    #[test]
    fn test_very_high_co2() {
        let component = default_component();
        let pools = pi_pools();

        let (new_pools, net_flux) = component.solve_pools(2000.0, 0.0, 0.0, pools, 1.0);

        assert!(
            new_pools.iter().all(|p| p.is_finite() && *p > 0.0),
            "Pools should remain finite and positive at high CO2"
        );
        assert!(
            net_flux.is_finite() && net_flux > 0.0,
            "Net flux should be positive at high CO2"
        );
    }

    #[test]
    fn test_extreme_warming() {
        let component = default_component();
        let pools = pi_pools();

        let (new_pools, net_flux) =
            component.solve_pools(component.parameters.co2_pi, 10.0, 0.0, pools, 1.0);

        assert!(
            new_pools.iter().all(|p| p.is_finite() && *p >= 0.0),
            "Pools should remain finite and non-negative under extreme warming"
        );
        assert!(
            net_flux.is_finite(),
            "Net flux should remain finite under extreme warming"
        );
        // With competing temperature feedbacks (negative detritus sensitivity),
        // extreme warming produces a significant flux change from the PI steady state
        assert!(
            net_flux.abs() > 1.0,
            "Extreme warming should cause a significant flux change, got {:.2}",
            net_flux
        );
    }

    #[test]
    fn test_time_varying_turnover() {
        let p = TerrestrialCarbonParameters::default();

        let tau_0 = TerrestrialCarbon::time_varying_tau(
            p.plant_pool_pi,
            p.deforestation_no_regrowth_fraction,
            p.deforestation_plant_fraction,
            0.0,
            p.net_flux_to_plant_pi(),
        );
        let tau_100 = TerrestrialCarbon::time_varying_tau(
            p.plant_pool_pi,
            p.deforestation_no_regrowth_fraction,
            p.deforestation_plant_fraction,
            100.0,
            p.net_flux_to_plant_pi(),
        );

        assert!(
            tau_100 < tau_0,
            "Cumulative deforestation should reduce turnover time: {:.2} vs {:.2}",
            tau_100,
            tau_0
        );
    }
}
