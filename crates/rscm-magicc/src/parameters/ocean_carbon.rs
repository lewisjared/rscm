//! Ocean Carbon Parameters
//!
//! Parameters for the IRF-based ocean carbon cycle model with air-sea exchange
//! and temperature feedback.
//!
//! # Reference
//!
//! Based on MAGICC7's ocean carbon cycle, which implements an Impulse
//! Response Function (IRF) approach to emulate the behaviour of complex 3D
//! ocean models (GFDL, HILDA, BERN 2.5D, BOXDIFF).
//!
//! # Method Selection
//!
//! MAGICC7 supports four ocean carbon IRF methods with runtime selection via
//! `OCEANCC_MODEL`. Each method has different IRF functional forms, physical
//! parameters, and characteristic timescales. The default is 3D-GFDL.
//!
//! The IRF form varies by method and time regime:
//! - **3D-GFDL**: Polynomial (pre-switch, first year) + exponential sum (post-switch)
//! - **2D-BERN**: Exponential sum for both regimes (switch at 9.9 years)
//! - **HILDA**: Exponential sum for both regimes (switch at 2.0 years)
//!
//! See `docs/modules/module_10_ocean_carbon.md` for full specification.

use super::co2_budget::GTC_PER_PPM;
use rscm_core::non_finite::NonFinite;
use rscm_core::timeseries::FloatValue;
use serde::{Deserialize, Deserializer, Serialize};

/// Unit conversion constant: micromol/(ppm * m^3/kg).
///
/// Used to convert between flux (ppm/month) and DIC (micromol/kg).
/// Calculated as: 1e6 / (5.65770e-15 ppm/mol) / (1026.5 kg/m^3)
pub const OCEAN_MICROMOL_PER_PPM_M3_PER_KG: FloatValue =
    1.0e6 / OCEAN_PPM_PER_MOL / OCEAN_DENSITY_KG_PER_M3;

/// Atmospheric CO2 mixing ratio change per mole of carbon (ppm/mol).
pub const OCEAN_PPM_PER_MOL: FloatValue = 5.65770e-15;

/// Seawater density used by MAGICC7 (kg/m^3).
pub const OCEAN_DENSITY_KG_PER_M3: FloatValue = 1026.5;

/// Joos A24 polynomial offsets for pCO2-DIC relationship.
pub const DELTA_OSPP_OFFSETS: [FloatValue; 5] = [1.5568, 7.4706, 1.2748, 2.4491, 1.5468];

/// Joos A24 polynomial temperature coefficients for pCO2-DIC relationship.
pub const DELTA_OSPP_COEFFICIENTS: [FloatValue; 5] =
    [-0.013993, -0.20207, -0.12015, -0.12639, -0.15326];

/// Ocean carbon IRF method, named after the ocean model whose response it emulates.
///
/// Controls which impulse response function and physical parameters are used
/// for the ocean carbon cycle. Corresponds to MAGICC7's `OCEANCC_MODEL`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OceanCarbonMethod {
    /// 3D-GFDL model (MAGICC7 default).
    ///
    /// Uses polynomial IRF for the first year, exponential sum thereafter.
    /// Physical parameters: h=50.9m, A=3.55e14 m^2, SST_pi=17.7C.
    #[serde(rename = "3D-GFDL")]
    Gfdl3d,

    /// 2D-BERN model.
    ///
    /// Uses exponential sum IRF for both early and late regimes.
    /// Physical parameters: h=50.0m, A=3.5375e14 m^2, SST_pi=18.2997C.
    #[serde(rename = "2D-BERN")]
    Bern2d,

    /// HILDA model.
    ///
    /// Uses exponential sum IRF for both early and late regimes.
    /// Physical parameters: h=75.0m, A=3.62e14 m^2, SST_pi=18.1716C.
    #[serde(rename = "HILDA")]
    Hilda,
}

/// Impulse Response Function form.
///
/// Represents the mathematical form of the IRF used to calculate how a pulse
/// of carbon in the mixed layer decays over time. Different ocean models use
/// different functional forms for different time regimes.
#[rscm_core::params]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum IRFForm {
    /// Polynomial: $IRF(t) = \sum_i c_i \cdot t^i$ where $t$ is in years.
    ///
    /// Used by 3D-GFDL for the pre-switch regime (first year).
    Polynomial {
        /// Polynomial coefficients in ascending order of power: [c_0, c_1, ..., c_n].
        coefficients: Vec<FloatValue>,
    },

    /// Exponential sum: $IRF(t) = a_0 + \sum_i a_i \cdot \exp(-t / \tau_i)$.
    ///
    /// Used by all models for the post-switch regime, and by 2D-BERN/HILDA/BOXDIFF
    /// for the pre-switch regime.
    ExponentialSum {
        /// Constant term $a_0$, MAGICC7's infinite timescale.
        #[serde(default)]
        constant: FloatValue,
        /// Amplitude coefficients $a_i$.
        coefficients: Vec<FloatValue>,
        /// Characteristic timescales $\tau_i$ in years.
        timescales: Vec<FloatValue>,
        /// Divide `t` by each timescale rather than multiply by its reciprocal,
        /// as MAGICC7's pre-switch 2D-BERN and HILDA IRFs do.
        #[serde(default)]
        divide: bool,
    },
}

impl IRFForm {
    /// Evaluate the IRF at time `t` (years).
    pub fn evaluate(&self, t: FloatValue) -> FloatValue {
        match self {
            // Summed term by term in ascending powers, as MAGICC7 does
            IRFForm::Polynomial { coefficients } => coefficients
                .iter()
                .enumerate()
                .fold(0.0, |sum, (i, &c)| sum + c * t.powf(i as FloatValue)),
            IRFForm::ExponentialSum {
                constant,
                coefficients,
                timescales,
                divide,
            } => {
                debug_assert_eq!(
                    coefficients.len(),
                    timescales.len(),
                    "ExponentialSum coefficients ({}) and timescales ({}) must have equal length",
                    coefficients.len(),
                    timescales.len()
                );
                let mut sum = *constant;
                for (a, tau) in coefficients.iter().zip(timescales.iter()) {
                    let x = if *divide { t / tau } else { t * tau.recip() };
                    sum += (-x).exp() * a;
                }
                sum
            }
        }
    }
}

/// Parameters for the ocean carbon cycle.
///
/// The ocean carbon cycle uses an Impulse Response Function (IRF) approach
/// to calculate how carbon absorbed at the surface is transported into the
/// deep ocean. The IRF represents the "memory" of the mixed layer.
///
/// # Air-Sea Exchange
///
/// The fundamental flux equation is:
/// $$F = k \times (pCO2_{atm} - pCO2_{ocn})$$
///
/// where $k$ is the gas exchange rate and pCO2 is partial pressure.
///
/// # Ocean pCO2 Calculation (Joos Equations)
///
/// The ocean surface pCO2 is calculated using:
/// 1. **Joos A24**: DIC effect on pCO2 via polynomial expansion
/// 2. **Joos A25**: Temperature effect: $pCO2 = pCO2_{DIC} \times e^{\alpha_T \Delta T}$
///
/// When deserialised, `method` selects the defaults of the other fields,
/// as `for_method` gives them.
#[rscm_core::params]
#[derive(Debug, Clone, Serialize)]
pub struct OceanCarbonParameters {
    /// Ocean carbon method (MAGICC7 `OCEANCC_MODEL`).
    ///
    /// Deserialising selects this method's IRF and physical parameters
    /// for every field not given.
    /// Constructing the struct directly does not, so use `for_method` there.
    pub method: OceanCarbonMethod,

    /// Pre-industrial atmospheric CO2 concentration (MAGICC7 `CO2_PREINDCO2CONC`)
    ///
    /// unit: ppm
    pub co2_pi: FloatValue,

    /// Pre-industrial ocean surface pCO2.
    ///
    /// unit: ppm
    ///
    /// When unset, the initial `Ocean Surface Partial Pressure|CO2` is used.
    /// MAGICC7 takes the first-year atmospheric concentration.
    pub pco2_pi: Option<FloatValue>,

    /// Gas exchange rate scaling factor (MAGICC7 `OCEANCC_SCALE_GASXCHANGE`)
    ///
    /// unit: dimensionless
    pub gas_exchange_scale: FloatValue,

    /// Characteristic time for air-sea equilibration, which depends on the method
    ///
    /// unit: yr
    pub gas_exchange_tau: FloatValue,

    /// Temperature sensitivity of pCO2, the Joos A25 exponent (MAGICC7 `OCEANCC_TEMPFEEDBACK`)
    ///
    /// unit: K^-1
    pub temperature_sensitivity: FloatValue,

    /// IRF scaling factor (MAGICC7 `OCEANCC_SCALE_IMPULSERESPONSE`)
    ///
    /// unit: dimensionless
    pub irf_scale: FloatValue,

    /// Mixed layer depth, which depends on the method
    ///
    /// unit: m
    pub mixed_layer_depth: FloatValue,

    /// Ocean surface area, which depends on the method
    ///
    /// unit: m^2
    pub ocean_surface_area: FloatValue,

    /// Pre-industrial sea surface temperature for the Joos A24 pCO2-DIC polynomial.
    ///
    /// unit: degC
    ///
    /// It depends on the method.
    pub sst_pi: FloatValue,

    /// Substeps per year, 12 (monthly) by default as in MAGICC7
    pub steps_per_year: usize,

    /// Maximum flux history length in substeps, or `None` to keep the whole run as MAGICC7 does
    ///
    /// A cap drops the oldest fluxes from the IRF convolution.
    pub maximum_history_months: Option<usize>,

    /// Time at which the IRF switches from its early to its late form
    ///
    /// unit: yr
    pub irf_switch_time: FloatValue,

    /// IRF form for the early regime, before the switch time
    pub irf_early: IRFForm,

    /// IRF form for the late regime, after the switch time
    pub irf_late: IRFForm,

    /// Joos A24 polynomial offsets
    pub delta_ospp_offsets: [FloatValue; 5],

    /// Joos A24 polynomial temperature coefficients
    pub delta_ospp_coefficients: [FloatValue; 5],

    /// Apply the temperature feedback on pCO2 (MAGICC7 `CO2_TEMPFEEDBACK_SWITCH`)
    pub include_temperature_feedback: bool,

    /// Year from which warming drives the pCO2 temperature feedback (MAGICC7 `CO2_TEMPFEEDBACK_YRSTART`).
    ///
    /// unit: yr
    ///
    /// The feedback uses the warming since this year, floored at zero.
    pub temperature_feedback_start_year: FloatValue,

    /// Largest change in air-sea flux between substeps.
    ///
    /// unit: ppm/yr
    ///
    /// MAGICC7 applies this limiter for stability.
    /// A non-positive value disables it.
    pub flux_change_limit: FloatValue,

    /// Conversion factor from atmospheric carbon mass to CO2 concentration, which must agree with `CO2Budget`
    ///
    /// unit: GtC/ppm
    pub gtc_per_ppm: FloatValue,

    /// Add `Emissions|CO2|Permafrost` to the other sources (MAGICC7 `PF_APPLY`).
    ///
    /// Must agree with `CO2Budget`.
    pub include_permafrost: bool,

    /// Last year of prescribed CO2, interpolated within the year's substeps
    /// (MAGICC7 `CO2_SWITCHFROMCONC2EMIS_YEAR`).
    ///
    /// unit: yr
    ///
    /// Must agree with `CO2Budget`.
    pub concentration_switch_year: Option<FloatValue>,
}

/// Fields given when deserialising, each replacing its method's default.
#[rscm_core::params]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GivenOceanCarbonParameters {
    method: Option<OceanCarbonMethod>,
    co2_pi: Option<FloatValue>,
    #[serde(default, deserialize_with = "given_floats")]
    pco2_pi: Option<Option<FloatValue>>,
    gas_exchange_scale: Option<FloatValue>,
    gas_exchange_tau: Option<FloatValue>,
    temperature_sensitivity: Option<FloatValue>,
    irf_scale: Option<FloatValue>,
    mixed_layer_depth: Option<FloatValue>,
    ocean_surface_area: Option<FloatValue>,
    sst_pi: Option<FloatValue>,
    steps_per_year: Option<usize>,
    #[serde(default, deserialize_with = "given")]
    maximum_history_months: Option<Option<usize>>,
    irf_switch_time: Option<FloatValue>,
    irf_early: Option<IRFForm>,
    irf_late: Option<IRFForm>,
    delta_ospp_offsets: Option<[FloatValue; 5]>,
    delta_ospp_coefficients: Option<[FloatValue; 5]>,
    include_temperature_feedback: Option<bool>,
    temperature_feedback_start_year: Option<FloatValue>,
    flux_change_limit: Option<FloatValue>,
    gtc_per_ppm: Option<FloatValue>,
    include_permafrost: Option<bool>,
    #[serde(default, deserialize_with = "given_floats")]
    concentration_switch_year: Option<Option<FloatValue>>,
}

/// Distinguishes a given null from an absent field.
fn given<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Option<T>, D::Error> {
    T::deserialize(d).map(Some)
}

/// Like [`given`], reading floats with [`rscm_core::non_finite`].
fn given_floats<'de, D: Deserializer<'de>, T: NonFinite>(d: D) -> Result<Option<T>, D::Error> {
    T::deserialize_non_finite(d).map(Some)
}

impl<'de> Deserialize<'de> for OceanCarbonParameters {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let given = GivenOceanCarbonParameters::deserialize(deserializer)?;
        let mut parameters = Self::for_method(given.method.unwrap_or(OceanCarbonMethod::Gfdl3d));
        macro_rules! replace {
            ($($field:ident),* $(,)?) => {
                $(if let Some(value) = given.$field {
                    parameters.$field = value;
                })*
            };
        }
        replace!(
            co2_pi,
            pco2_pi,
            gas_exchange_scale,
            gas_exchange_tau,
            temperature_sensitivity,
            irf_scale,
            mixed_layer_depth,
            ocean_surface_area,
            sst_pi,
            steps_per_year,
            maximum_history_months,
            irf_switch_time,
            irf_early,
            irf_late,
            delta_ospp_offsets,
            delta_ospp_coefficients,
            include_temperature_feedback,
            temperature_feedback_start_year,
            flux_change_limit,
            gtc_per_ppm,
            include_permafrost,
            concentration_switch_year,
        );
        Ok(parameters)
    }
}

impl OceanCarbonParameters {
    /// Parameters of the ocean model that `method` emulates.
    pub fn for_method(method: OceanCarbonMethod) -> Self {
        match method {
            OceanCarbonMethod::Gfdl3d => Self::gfdl_3d(),
            OceanCarbonMethod::Bern2d => Self::bern_2d(),
            OceanCarbonMethod::Hilda => Self::hilda(),
        }
    }

    /// Construct parameters for the 3D-GFDL ocean carbon model (MAGICC7 default).
    ///
    /// 3D-GFDL uses a polynomial IRF for the first year and exponential sum
    /// thereafter. Physical parameters from MAGICC7 Fortran source
    /// (`carbon_cycle_ocean.f90` lines 124-132).
    pub fn gfdl_3d() -> Self {
        Self {
            method: OceanCarbonMethod::Gfdl3d,

            co2_pi: 278.0,
            pco2_pi: None,

            gas_exchange_scale: 1.833492,
            gas_exchange_tau: 7.66,

            temperature_sensitivity: 0.03717879,

            irf_scale: 0.9492864,
            irf_switch_time: 1.0,

            // MAGICC7 carries more digits than the Joos et al. (2001) table.
            irf_early: IRFForm::Polynomial {
                coefficients: vec![
                    1.0, -2.261725, 14.00231, -48.77024, 82.98591, -67.52663, 21.0369,
                ],
            },
            // In MAGICC7's order, which sets the rounding
            irf_late: IRFForm::ExponentialSum {
                constant: 0.01481883,
                coefficients: vec![0.70367, 0.0664848, 0.0383437, 0.249664, 0.0194392],
                timescales: vec![0.7017658, 15.28116, 65.35929, 2.348814, 347.547],
                divide: false,
            },

            mixed_layer_depth: 50.9,
            ocean_surface_area: 3.55e14,
            sst_pi: 17.7,

            delta_ospp_offsets: DELTA_OSPP_OFFSETS,
            delta_ospp_coefficients: DELTA_OSPP_COEFFICIENTS,

            steps_per_year: 12,
            maximum_history_months: None,
            include_temperature_feedback: true,
            temperature_feedback_start_year: 1900.0,
            flux_change_limit: 0.04,
            gtc_per_ppm: GTC_PER_PPM,
            include_permafrost: false,
            concentration_switch_year: None,
        }
    }

    /// Construct parameters for the 2D-BERN ocean carbon model.
    ///
    /// 2D-BERN uses exponential sum IRF for both early and late regimes.
    /// Physical parameters from MAGICC7 Fortran source
    /// (`carbon_cycle_ocean.f90` lines 134-142).
    pub fn bern_2d() -> Self {
        Self {
            method: OceanCarbonMethod::Bern2d,

            co2_pi: 278.0,
            pco2_pi: None,

            gas_exchange_scale: 1.833492,
            gas_exchange_tau: 7.46,

            temperature_sensitivity: 0.03717879,

            irf_scale: 0.9492864,
            irf_switch_time: 9.9,

            // In the order and form of MAGICC7's `FUNCTION_OCNIRF_2D`, which set the rounding.
            irf_early: IRFForm::ExponentialSum {
                constant: 0.058648,
                coefficients: vec![0.12429, 0.41413, 0.07515, 0.079338, 0.24845],
                timescales: vec![0.032825, 0.7603, 9.6218, 9.2364, 0.16294],
                divide: true,
            },
            irf_late: IRFForm::ExponentialSum {
                constant: 0.013691,
                coefficients: vec![0.036608, 0.026994, 0.026933, 0.06738, 0.012456],
                timescales: vec![11.677, 38.946, 107.57, 10.515, 331.54],
                divide: false,
            },

            mixed_layer_depth: 50.0,
            ocean_surface_area: 3.5375e14,
            sst_pi: 18.2997,

            delta_ospp_offsets: DELTA_OSPP_OFFSETS,
            delta_ospp_coefficients: DELTA_OSPP_COEFFICIENTS,

            steps_per_year: 12,
            maximum_history_months: None,
            include_temperature_feedback: true,
            temperature_feedback_start_year: 1900.0,
            flux_change_limit: 0.04,
            gtc_per_ppm: GTC_PER_PPM,
            include_permafrost: false,
            concentration_switch_year: None,
        }
    }

    /// Construct parameters for the HILDA ocean carbon model.
    ///
    /// HILDA uses exponential sum IRF for both early and late regimes.
    /// Physical parameters from MAGICC7 Fortran source
    /// (`carbon_cycle_ocean.f90` lines 144-152, 506-554).
    pub fn hilda() -> Self {
        Self {
            method: OceanCarbonMethod::Hilda,

            co2_pi: 278.0,
            pco2_pi: None,

            gas_exchange_scale: 1.833492,
            gas_exchange_tau: 9.06,

            temperature_sensitivity: 0.03717879,

            irf_scale: 0.9492864,
            irf_switch_time: 2.0,

            // In the order and form of MAGICC7's `FUNCTION_OCNIRF_HILDA`, which set the rounding.
            irf_early: IRFForm::ExponentialSum {
                constant: 0.12935,
                coefficients: vec![0.21898, 0.17003, 0.24071, 0.24093],
                timescales: vec![0.034569, 0.26936, 0.96083, 4.9792],
                divide: true,
            },
            irf_late: IRFForm::ExponentialSum {
                constant: 0.022936,
                coefficients: vec![0.24278, 0.13963, 0.089318, 0.037820, 0.035549],
                timescales: vec![1.2679, 5.2528, 18.601, 68.736, 232.30],
                divide: false,
            },

            mixed_layer_depth: 75.0,
            ocean_surface_area: 3.62e14,
            sst_pi: 18.1716,

            delta_ospp_offsets: DELTA_OSPP_OFFSETS,
            delta_ospp_coefficients: DELTA_OSPP_COEFFICIENTS,

            steps_per_year: 12,
            maximum_history_months: None,
            include_temperature_feedback: true,
            temperature_feedback_start_year: 1900.0,
            flux_change_limit: 0.04,
            gtc_per_ppm: GTC_PER_PPM,
            include_permafrost: false,
            concentration_switch_year: None,
        }
    }

    /// Calculate the gas exchange rate (per year).
    ///
    /// $$k = \frac{\text{scale}}{\tau}$$
    pub fn gas_exchange_rate(&self) -> FloatValue {
        self.gas_exchange_scale * self.gas_exchange_tau.recip()
    }

    /// Calculate the IRF value at a given time (years).
    ///
    /// The early form is scaled nonlinearly. As in MAGICC7, the late form is
    /// multiplied by the ratio of the scaled to unscaled early form at the switch time.
    pub fn irf(&self, t: FloatValue) -> FloatValue {
        self.irf_evaluator()(t)
    }

    /// The IRF as a function of time, with the late-form constant evaluated once.
    pub(crate) fn irf_evaluator(&self) -> impl Fn(FloatValue) -> FloatValue + '_ {
        let at_switch = self.irf_early.evaluate(self.irf_switch_time);
        let late_factor = if at_switch == 0.0 {
            self.irf_scale
        } else {
            self.scale_irf(at_switch) / at_switch
        };
        move |t| {
            if t < self.irf_switch_time {
                self.scale_irf(self.irf_early.evaluate(t))
            } else {
                self.irf_late.evaluate(t) * late_factor
            }
        }
    }

    /// Apply nonlinear IRF scaling.
    ///
    /// $$IRF_{scaled} = \frac{IRF \times f}{IRF \times f + 1 - IRF}$$
    ///
    /// This ensures the scaled IRF stays bounded between 0 and 1.
    fn scale_irf(&self, irf: FloatValue) -> FloatValue {
        let f = self.irf_scale;
        (irf * f) / ((1.0 - irf) + irf * f)
    }

    /// Calculate delta pCO2 from DIC change using Joos A24 polynomial.
    ///
    /// $$\Delta pCO2 = \Delta DIC \sum_{i=1}^{5} (b_i + c_i T_0) \times g_i(\Delta DIC)$$
    ///
    /// Evaluated as MAGICC7's `ANZETA` buffer factor times the DIC change.
    pub fn delta_pco2_from_dic(&self, delta_dic: FloatValue) -> FloatValue {
        let [a1, a2, a3, a4, a5]: [FloatValue; 5] = std::array::from_fn(|i| {
            self.delta_ospp_offsets[i] + self.delta_ospp_coefficients[i] * self.sst_pi
        });
        let zeta = (((a2 * 1e-3 * delta_dic + a1) - a3 * 1e-5 * (delta_dic * delta_dic))
            + a4 * 1e-7 * delta_dic.powf(3.0))
            - a5 * 1e-10 * delta_dic.powf(4.0);
        zeta * delta_dic
    }

    /// Calculate ocean pCO2 with temperature effect (Joos A25).
    ///
    /// $$pCO2_{ocn} = (pCO2_{pi} + \Delta pCO2_{DIC}) \times e^{\alpha_T \Delta T}$$
    pub fn ocean_pco2(
        &self,
        pco2_reference: FloatValue,
        delta_pco2_dic: FloatValue,
        warming: FloatValue,
    ) -> FloatValue {
        let temp_factor = if self.include_temperature_feedback {
            (self.temperature_sensitivity * warming).exp()
        } else {
            1.0
        };

        (pco2_reference + delta_pco2_dic) * temp_factor
    }

    /// Mixed-layer DIC change (micromol/kg) from the IRF-weighted sum of substep fluxes (ppm/yr).
    pub fn delta_dic(&self, flux_integral: FloatValue) -> FloatValue {
        let per_ppm = OCEAN_MICROMOL_PER_PPM_M3_PER_KG / self.ocean_surface_area;
        (flux_integral / self.steps_per_year as FloatValue * per_ppm) / self.mixed_layer_depth
    }
}

impl Default for OceanCarbonParameters {
    fn default() -> Self {
        Self::gfdl_3d()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_is_gfdl_3d() {
        let params = OceanCarbonParameters::default();
        assert_eq!(params.method, OceanCarbonMethod::Gfdl3d);
        assert!((params.co2_pi - 278.0).abs() < 1e-10);
        assert!(params.pco2_pi.is_none());
        assert!((params.temperature_sensitivity - 0.03717879).abs() < 1e-10);
        assert!((params.mixed_layer_depth - 50.9).abs() < 1e-10);
        assert!((params.irf_switch_time - 1.0).abs() < 1e-10);
        assert!(params.include_temperature_feedback);
        assert_eq!(params.steps_per_year, 12);
    }

    #[test]
    fn test_bern_2d_constructor() {
        let params = OceanCarbonParameters::bern_2d();
        assert_eq!(params.method, OceanCarbonMethod::Bern2d);
        assert!((params.mixed_layer_depth - 50.0).abs() < 1e-10);
        assert!((params.sst_pi - 18.2997).abs() < 1e-10);
        assert!((params.irf_switch_time - 9.9).abs() < 1e-10);
        assert!((params.gas_exchange_tau - 7.46).abs() < 1e-10);
    }

    #[test]
    fn test_hilda_constructor() {
        let params = OceanCarbonParameters::hilda();
        assert_eq!(params.method, OceanCarbonMethod::Hilda);
        assert!((params.mixed_layer_depth - 75.0).abs() < 1e-10);
        assert!((params.sst_pi - 18.1716).abs() < 1e-10);
        assert!((params.irf_switch_time - 2.0).abs() < 1e-10);
        assert!((params.gas_exchange_tau - 9.06).abs() < 1e-10);
        assert!((params.ocean_surface_area - 3.62e14).abs() < 1e10);
    }

    #[test]
    fn test_irf_hilda_decays() {
        let params = OceanCarbonParameters::hilda();

        let irf_0 = params.irf(0.0);
        let irf_10 = params.irf(10.0);
        let irf_100 = params.irf(100.0);

        assert!(
            irf_0 > 0.9,
            "HILDA IRF at t=0 should be close to 1.0, got {:.4}",
            irf_0
        );
        assert!(irf_10 < irf_0, "HILDA IRF should decay at t=10");
        assert!(
            irf_100 < irf_10,
            "HILDA IRF should continue decaying at t=100"
        );
        assert!(irf_100 > 0.0, "HILDA IRF should remain positive");
    }

    #[test]
    fn test_irf_switch_time_gfdl_3d() {
        // 3D-GFDL switches from polynomial to exponential sum at 1.0 year.
        // The forms are different, so a small discontinuity is expected,
        // but both values should be positive and in a reasonable range.
        let params = OceanCarbonParameters::gfdl_3d();
        let eps = 1e-6;

        let before = params.irf(params.irf_switch_time - eps);
        let after = params.irf(params.irf_switch_time + eps);

        assert!(
            before > 0.0 && before < 1.5,
            "IRF just before switch should be in (0, 1.5), got {:.6}",
            before
        );
        assert!(
            after > 0.0 && after < 1.5,
            "IRF just after switch should be in (0, 1.5), got {:.6}",
            after
        );
        // Both sides should be in the same order of magnitude
        assert!(
            (before / after) > 0.1 && (before / after) < 10.0,
            "IRF should not jump by more than 10x at switch: before={:.6}, after={:.6}",
            before,
            after
        );
    }

    #[test]
    fn test_irf_switch_time_bern_2d() {
        // 2D-BERN uses exponential sums on both sides of switch at 9.9 years.
        let params = OceanCarbonParameters::bern_2d();
        let eps = 1e-6;

        let before = params.irf(params.irf_switch_time - eps);
        let after = params.irf(params.irf_switch_time + eps);

        assert!(
            before > 0.0,
            "IRF just before switch should be positive, got {:.6}",
            before
        );
        assert!(
            after > 0.0,
            "IRF just after switch should be positive, got {:.6}",
            after
        );
    }

    #[test]
    fn test_irf_switch_time_hilda() {
        // HILDA uses exponential sums on both sides of switch at 2.0 years.
        let params = OceanCarbonParameters::hilda();
        let eps = 1e-6;

        let before = params.irf(params.irf_switch_time - eps);
        let after = params.irf(params.irf_switch_time + eps);

        assert!(
            before > 0.0,
            "IRF just before switch should be positive, got {:.6}",
            before
        );
        assert!(
            after > 0.0,
            "IRF just after switch should be positive, got {:.6}",
            after
        );
    }

    #[test]
    fn test_gas_exchange_rate() {
        let params = OceanCarbonParameters::default();
        let rate = params.gas_exchange_rate();

        let expected = params.gas_exchange_scale / params.gas_exchange_tau;
        assert!(
            (rate - expected).abs() < 1e-6,
            "Gas exchange rate: expected {:.6}, got {:.6}",
            expected,
            rate
        );
        assert!(rate > 0.0, "Gas exchange rate should be positive");
    }

    #[test]
    fn test_polynomial_irf_at_zero() {
        // 3D-GFDL polynomial: at t=0, only the constant term survives = 1.0
        let irf_form = OceanCarbonParameters::gfdl_3d().irf_early;
        let val = irf_form.evaluate(0.0);
        assert!(
            (val - 1.0).abs() < 1e-10,
            "Polynomial IRF at t=0 should be 1.0, got {:.6}",
            val
        );
    }

    #[test]
    fn test_polynomial_irf_at_half_year() {
        let irf_form = OceanCarbonParameters::gfdl_3d().irf_early;
        let val = irf_form.evaluate(0.5);
        // 1 - 2.261725/2 + 14.00231/4 - 48.77024/8 + 82.98591/16 - 67.52663/32 + 21.0369/64
        assert!(
            (val - 0.67854875).abs() < 1e-12,
            "Polynomial IRF at t=0.5yr should be 0.67854875, got {:.10}",
            val
        );
    }

    #[test]
    fn test_exponential_sum_irf_at_zero() {
        // 2D-BERN early: coefficients sum to ~1.0 at t=0
        let irf_form = OceanCarbonParameters::bern_2d().irf_early;
        let val = irf_form.evaluate(0.0);
        let expected_sum: FloatValue = [0.058648, 0.07515, 0.079338, 0.41413, 0.24845, 0.12429]
            .iter()
            .sum();
        assert!(
            (val - expected_sum).abs() < 1e-10,
            "ExponentialSum at t=0 should equal coefficient sum {:.6}, got {:.6}",
            expected_sum,
            val
        );
    }

    #[test]
    fn test_irf_at_zero() {
        let params = OceanCarbonParameters::default();
        let irf = params.irf(0.0);

        // At t=0, 3D-GFDL polynomial gives 1.0. With scaling (f=0.9492864):
        // scaled = (1.0 * f) / (1.0 * f + 1.0 - 1.0) = 1.0
        assert!(
            (irf - 1.0).abs() < 0.01,
            "IRF at t=0 should be approximately 1.0, got {:.6}",
            irf
        );
    }

    #[test]
    fn test_irf_decays_over_time() {
        let params = OceanCarbonParameters::default();

        let irf_0 = params.irf(0.0);
        let irf_10 = params.irf(10.0);
        let irf_100 = params.irf(100.0);

        assert!(
            irf_10 < irf_0,
            "IRF should decay: {:.4} (t=10) should be < {:.4} (t=0)",
            irf_10,
            irf_0
        );
        assert!(
            irf_100 < irf_10,
            "IRF should continue decaying: {:.4} (t=100) should be < {:.4} (t=10)",
            irf_100,
            irf_10
        );
        assert!(
            irf_100 > 0.0,
            "IRF should remain positive, got {:.4}",
            irf_100
        );
    }

    #[test]
    fn test_irf_bern_2d_decays() {
        let params = OceanCarbonParameters::bern_2d();

        let irf_0 = params.irf(0.0);
        let irf_10 = params.irf(10.0);
        let irf_100 = params.irf(100.0);

        assert!(
            irf_0 > 0.9,
            "BERN IRF at t=0 should be close to 1.0, got {:.4}",
            irf_0
        );
        assert!(irf_10 < irf_0, "BERN IRF should decay at t=10");
        assert!(
            irf_100 < irf_10,
            "BERN IRF should continue decaying at t=100"
        );
        assert!(irf_100 > 0.0, "BERN IRF should remain positive");
    }

    #[test]
    fn test_delta_pco2_zero_dic() {
        let params = OceanCarbonParameters::default();
        let delta_pco2 = params.delta_pco2_from_dic(0.0);

        assert!(
            delta_pco2.abs() < 1e-10,
            "Zero DIC change should give zero pCO2 change, got {:.4}",
            delta_pco2
        );
    }

    #[test]
    fn test_delta_pco2_positive_dic() {
        let params = OceanCarbonParameters::default();
        let delta_pco2 = params.delta_pco2_from_dic(50.0);

        assert!(
            delta_pco2 > 0.0,
            "Positive DIC should increase pCO2, got {:.4}",
            delta_pco2
        );
    }

    #[test]
    fn test_ocean_pco2_no_change() {
        let params = OceanCarbonParameters::default();
        let pco2 = params.ocean_pco2(278.0, 0.0, 0.0);

        assert!(
            (pco2 - 278.0).abs() < 1e-10,
            "With no DIC or temp change, pCO2 should equal PI: {:.2}",
            pco2
        );
    }

    #[test]
    fn test_ocean_pco2_warming() {
        let params = OceanCarbonParameters::default();

        let pco2_cold = params.ocean_pco2(278.0, 0.0, 0.0);
        let pco2_warm = params.ocean_pco2(278.0, 0.0, 1.0);

        assert!(
            pco2_warm > pco2_cold,
            "Warming should increase pCO2: cold={:.2}, warm={:.2}",
            pco2_cold,
            pco2_warm
        );

        let expected_factor = (params.temperature_sensitivity * 1.0).exp();
        let actual_factor = pco2_warm / pco2_cold;
        assert!(
            (actual_factor - expected_factor).abs() < 0.01,
            "Warming factor: expected {:.4}, got {:.4}",
            expected_factor,
            actual_factor
        );
    }

    #[test]
    fn test_ocean_pco2_temp_feedback_disabled() {
        let params = OceanCarbonParameters {
            include_temperature_feedback: false,
            ..Default::default()
        };

        let pco2_cold = params.ocean_pco2(278.0, 0.0, 0.0);
        let pco2_warm = params.ocean_pco2(278.0, 0.0, 5.0);

        assert!(
            (pco2_cold - pco2_warm).abs() < 1e-10,
            "With feedback disabled, pCO2 should not change with temperature"
        );
    }

    #[test]
    fn test_dic_conversion_factor_reasonable() {
        let params = OceanCarbonParameters::default();
        let factor = params.delta_dic(params.steps_per_year as FloatValue);

        assert!(factor > 0.0, "DIC conversion factor should be positive");
        assert!(factor.is_finite(), "DIC conversion factor should be finite");

        // Order of magnitude check: ~1e17 / (50.9 * 3.55e14) ≈ 5.5
        assert!(
            factor > 1.0 && factor < 100.0,
            "DIC conversion factor seems out of range: {:.2}",
            factor
        );
    }

    #[test]
    fn optional_floats_keep_non_finite_values() {
        let params = OceanCarbonParameters {
            pco2_pi: Some(FloatValue::NAN),
            concentration_switch_year: Some(FloatValue::INFINITY),
            ..OceanCarbonParameters::default()
        };
        let json = serde_json::to_value(&params).unwrap();
        assert_eq!(json["pco2_pi"], "NaN");
        let parsed: OceanCarbonParameters = serde_json::from_value(json).unwrap();
        assert!(parsed.pco2_pi.unwrap().is_nan());
        assert_eq!(parsed.concentration_switch_year, Some(FloatValue::INFINITY));
    }

    #[test]
    fn test_serialisation_roundtrip() {
        let params = OceanCarbonParameters::default();
        let json = serde_json::to_string(&params).expect("Serialisation failed");
        let parsed: OceanCarbonParameters =
            serde_json::from_str(&json).expect("Deserialisation failed");

        assert!(
            (params.co2_pi - parsed.co2_pi).abs() < 1e-10,
            "Parameters should survive round-trip"
        );
        assert_eq!(params.method, parsed.method);
    }

    #[test]
    fn test_irf_form_tags_are_snake_case() {
        let params = OceanCarbonParameters::gfdl_3d();
        let early = serde_json::to_value(&params.irf_early).expect("Serialisation failed");
        let late = serde_json::to_value(&params.irf_late).expect("Serialisation failed");
        assert_eq!(early["type"], "polynomial");
        assert_eq!(late["type"], "exponential_sum");
    }

    #[test]
    fn test_serialisation_bern_2d_roundtrip() {
        let params = OceanCarbonParameters::bern_2d();
        let json = serde_json::to_string(&params).expect("Serialisation failed");
        let parsed: OceanCarbonParameters =
            serde_json::from_str(&json).expect("Deserialisation failed");

        assert_eq!(parsed.method, OceanCarbonMethod::Bern2d);
        assert!((parsed.irf_switch_time - 9.9).abs() < 1e-10);
    }

    #[test]
    fn test_deserialising_method_selects_its_defaults() {
        let parsed: OceanCarbonParameters =
            serde_json::from_str(r#"{"method": "2D-BERN", "co2_pi": 280.0}"#)
                .expect("Deserialisation failed");

        let bern = OceanCarbonParameters::bern_2d();
        assert_eq!(parsed.method, OceanCarbonMethod::Bern2d);
        assert_eq!(parsed.irf_switch_time, bern.irf_switch_time);
        assert_eq!(parsed.mixed_layer_depth, bern.mixed_layer_depth);
        assert_eq!(parsed.co2_pi, 280.0);
    }

    #[test]
    fn test_serialised_parameters_deserialise() {
        let hilda = serde_json::to_value(OceanCarbonParameters::hilda()).unwrap();
        let parsed: OceanCarbonParameters = serde_json::from_value(hilda).unwrap();
        assert_eq!(parsed.method, OceanCarbonMethod::Hilda);
        assert_eq!(parsed.sst_pi, OceanCarbonParameters::hilda().sst_pi);
    }

    #[test]
    fn test_polynomial_matches_horner() {
        let irf = OceanCarbonParameters::gfdl_3d().irf_early;
        let IRFForm::Polynomial {
            coefficients: coeffs,
        } = &irf
        else {
            panic!("3D-GFDL early IRF should be a polynomial");
        };

        let t = 0.75;
        let horner = coeffs.iter().rev().fold(0.0, |acc, &c| acc * t + c);
        assert!((irf.evaluate(t) - horner).abs() < 1e-12);
    }

    #[test]
    fn test_gfdl_late_irf_scaled_by_early_form_at_switch() {
        let params = OceanCarbonParameters::gfdl_3d();
        // The polynomial at t=1 is the sum of its coefficients
        let a = 1.0 - 2.261725 + 14.00231 - 48.77024 + 82.98591 - 67.52663 + 21.0369;
        let f = params.irf_scale;
        let factor = f / (a * f + 1.0 - a);
        for t in [1.0, 10.0, 100.0] {
            let expected = params.irf_late.evaluate(t) * factor;
            assert!((params.irf(t) - expected).abs() < 1e-14, "t={t}");
        }
        assert!((params.irf(10.0) - 0.101_800_181_891_533_1).abs() < 1e-15);
    }

    #[test]
    fn test_bern_2d_irf_constants() {
        // MAGICC7.f90 BERN timescale and a0 coefficient
        let params = OceanCarbonParameters::bern_2d();
        let IRFForm::ExponentialSum { timescales, .. } = &params.irf_early else {
            panic!("2D-BERN early IRF should be an exponential sum");
        };
        assert_eq!(timescales[0], 0.032825);
        let IRFForm::ExponentialSum { constant, .. } = &params.irf_late else {
            panic!("2D-BERN late IRF should be an exponential sum");
        };
        assert_eq!(*constant, 0.013691);
    }

    #[test]
    fn test_dic_conversion_factor_value() {
        // 1e6 / (5.6577e-15 ppm/mol * 1026.5 kg/m^3 * 50.9 m * 3.55e14 m^2)
        let params = OceanCarbonParameters::gfdl_3d();
        let factor = params.delta_dic(params.steps_per_year as FloatValue);
        assert!((factor - 9.529_168_263_473_53).abs() < 1e-12, "{factor}");
    }
}
