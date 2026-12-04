//! Ocean column solver for the UDEB climate model.
//!
//! Contains the tridiagonal diffusion-advection solver and related ocean
//! physics: depth-dependent diffusivity, upwelling dynamics, heat uptake,
//! and ocean heat content diagnostics.

use super::{heat_capacity_per_metre, ClimateUDEB};
use crate::bounds::Bounded;
use crate::climate::state::ClimateUDEBState;
use crate::parameters::{
    CP_SEAWATER, DIFFUSIVITY_CM2S_TO_M2YR, EARTH_SURFACE_AREA, RHO_SEAWATER,
    WATT_YEAR_PER_M2_TO_1E22_J,
};
use rscm_core::state::FourBoxSlice;
use rscm_core::timeseries::FloatValue;
use rscm_core::utils::linear_algebra::thomas_solve_inplace;

impl ClimateUDEB {
    /// Calculate depth-dependent vertical diffusivity for each layer boundary.
    ///
    /// Diffusivity varies with the temperature gradient between the surface
    /// and bottom layer, decreasing linearly with relative depth:
    ///
    /// $$K_l = \max(K_{min}, K_0 + \frac{dK}{dT} \times (1 - l/(n-1)) \times (T_{top} - T_{bottom})) \times 3155.76$$
    ///
    /// Returns a Vec of length `n_layers - 1` (diffusivity at each layer boundary).
    #[cfg(test)]
    pub(super) fn layer_diffusivities(
        &self,
        state: &ClimateUDEBState,
        hemi: usize,
    ) -> Vec<FloatValue> {
        let mut kappas = vec![0.0; self.kappa_slopes.len()];
        self.layer_diffusivities_into(state, hemi, &mut kappas);
        kappas
    }

    /// [`Self::layer_diffusivities`], written into `kappas`.
    fn layer_diffusivities_into(
        &self,
        state: &ClimateUDEBState,
        hemi: usize,
        kappas: &mut [FloatValue],
    ) {
        let n = self.parameters.n_layers;
        let t_top = state.ocean_temperatures[hemi][0];
        let t_bottom = state.ocean_temperatures[hemi][n - 1];

        let kappa_min_m2yr = self.parameters.kappa_min_m2_per_yr();

        for (kappa, slope) in kappas.iter_mut().zip(&self.kappa_slopes) {
            let k = (slope * (t_top - t_bottom) + self.parameters.vertical_diffusivity)
                * DIFFUSIVITY_CM2S_TO_M2YR;
            *kappa = k.at_least(kappa_min_m2yr);
        }
    }

    /// Step forward by dt (in years) for a single hemisphere.
    ///
    /// Uses implicit Thomas algorithm for the diffusion-advection equation
    /// with depth-dependent ocean area factors and inter-hemispheric heat
    /// exchange.
    /// The coefficients follow MAGICC7's operation order so the result matches it bit for bit.
    ///
    /// When ground heat capacity is enabled, the ground reservoir flux
    /// $K_{lg} (T_{land} - T_{ground})$ is subtracted explicitly from the mixed-layer RHS.
    ///
    /// # Arguments
    ///
    /// * `state` - Mutable reference to component state
    /// * `hemi` - Hemisphere index (0 = NH, 1 = SH)
    /// * `column` - Room for five values per layer, which the call overwrites
    /// * `ocean_forcing` - Forcing for this hemisphere's ocean box ($\text{W/m}^2$)
    /// * `land_forcing` - Forcing for this hemisphere's land box ($\text{W/m}^2$)
    /// * `dt` - Step in years
    /// * `lambda_ocean` - Ocean feedback parameter ($\text{W/m}^2\text{/K}$)
    /// * `lambda_land` - Land feedback parameter ($\text{W/m}^2\text{/K}$)
    /// * `north_south_heat_flux` - Inter-hemispheric heat flux ($\text{W/m}^2$), computed
    ///   explicitly from previous substep air temperatures (MAGICC7 lines 3174-3177)
    /// * `ground_temp` - Ground reservoir temperature before this substep's update
    /// * `alpha_eff` - Effective SST-to-air-temperature ratio from the previous substep's SST
    ///
    /// # Returns
    ///
    /// Mixed layer temperature anomaly (K)
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_hemisphere(
        &self,
        state: &mut ClimateUDEBState,
        hemi: usize,
        column: &mut [FloatValue],
        ocean_forcing: FloatValue,
        land_forcing: FloatValue,
        dt: FloatValue,
        lambda_ocean: FloatValue,
        lambda_land: FloatValue,
        north_south_heat_flux: FloatValue,
        ground_temp: FloatValue,
        alpha_eff: FloatValue,
    ) -> FloatValue {
        let p = &self.parameters;
        let n = p.n_layers;
        // Coefficients the solve leaves unset must be zero, as in a fresh column.
        column.fill(0.0);
        let (kappas, coefficients) = column.split_at_mut(n);
        self.layer_diffusivities_into(state, hemi, &mut kappas[..n - 1]);
        let kappas = &kappas[..n - 1];
        let w = state.upwelling_rates[hemi];
        let dw = state.upwelling_delta[hemi];
        let dz = p.layer_thickness;
        let dz1 = dz / 2.0;
        let pi_ratio = p.polar_sinking_ratio;
        let aft = &self.area_factors.af_top[hemi];
        let afb = &self.area_factors.af_bottom[hemi];
        let afd = &self.area_factors.af_diff[hemi];
        let init = &state.initial_ocean_profile[hemi];
        let t_polar = state.initial_polar_sinking_temperature;
        let temps = &state.ocean_temperatures[hemi];

        let c = heat_capacity_per_metre();
        let [nh_ocean, nh_land, sh_ocean, sh_land] = *p.grid().weights();
        let (f_o, f_l) = if hemi == 0 {
            (nh_ocean, nh_land)
        } else {
            (sh_ocean, sh_land)
        };
        let denom = (lambda_land * f_l + p.land_ocean_heat_exchange) * f_o;

        let (a, rest) = coefficients.split_at_mut(n);
        let (b, rest) = rest.split_at_mut(n);
        let (cc, d) = rest.split_at_mut(n);

        let dtpdm = dt / p.mixed_layer_depth;
        let feedback =
            ((p.amplify_ocean_to_land * (lambda_land * p.land_ocean_heat_exchange)) * f_l) / denom
                + lambda_ocean;
        b[0] = ((kappas[0] / dz1) * afb[0]
            + (pi_ratio * w) * afb[0]
            + (feedback * ((1.0 / c) * alpha_eff)) * aft[0])
            * dtpdm
            + 1.0;
        cc[0] = -((((kappas[0] / dz1) + w) * dtpdm) * afb[0]);
        let flux = ((p.land_ocean_heat_exchange * land_forcing) * f_l) / denom
            + (north_south_heat_flux + ocean_forcing);
        d[0] = (((flux * dtpdm) / c) * aft[0] + temps[0])
            + ((init[1] - t_polar) * (dtpdm * dw)) * afb[0];
        if p.include_land_heat_capacity {
            d[0] -= (((aft[0] * dtpdm) / (f_o * c)) * p.land_ground_heat_exchange)
                * (state.land_temperatures[hemi] - ground_temp);
        }

        let dtpdz = dt / dz;
        let dw_dtpdz = dw * dtpdz;
        let up = ((temps[0] * pi_ratio) * dtpdz) * w;
        let polar = t_polar * dw_dtpdz;

        // Diffusion and advection terms of a boundary, shared by the rows above and below it.
        let boundary = |kappa: FloatValue| ((dtpdz * kappa) / dz, ((kappa / dz) + w) * dtpdz);
        let (mut diffusion_above, mut advection_above) = boundary(kappas[0]);
        for i in 1..n - 1 {
            let (diffusion_below, advection_below) = boundary(kappas[i]);
            if i == 1 {
                a[1] = -(((kappas[0] * dtpdz) / dz1) * aft[1]);
                b[1] = ((((kappas[0] * dtpdz) / dz1) * aft[1] + 1.0) + diffusion_below * afb[1])
                    + (w * dtpdz) * aft[1];
            } else {
                a[i] = -(diffusion_above * aft[i]);
                b[i] = advection_above * aft[i] + (diffusion_below * afb[i] + 1.0);
            }
            cc[i] = -(advection_below * afb[i]);
            d[i] = ((temps[i] + (init[i + 1] * afb[i] - init[i] * aft[i]) * dw_dtpdz)
                + up * afd[i])
                + afd[i] * polar;
            (diffusion_above, advection_above) = (diffusion_below, advection_below);
        }

        a[n - 1] = -(diffusion_above * aft[n - 1]);
        b[n - 1] = advection_above * aft[n - 1] + 1.0;
        d[n - 1] =
            aft[n - 1] * (dw_dtpdz * (t_polar - init[n - 1])) + (temps[n - 1] + up * aft[n - 1]);

        thomas_solve_inplace(a, b, cc, d);

        state.ocean_temperatures[hemi].copy_from_slice(d);

        state.ocean_temperatures[hemi][0]
    }

    /// Update upwelling rate based on global temperature.
    ///
    /// Upwelling decreases with warming (thermohaline circulation weakening):
    ///
    /// $$w = \max(w_0 (1 - f_{var}), w_0 - f_{var} w_0 T_{global} / T_{threshold})$$
    ///
    /// The change from $w_0$ is kept for the next substep's RHS correction.
    pub(super) fn update_upwelling(&self, state: &mut ClimateUDEBState, global_temp: FloatValue) {
        let w_0 = self.parameters.initial_upwelling_rate;
        let fw = self.parameters.upwelling_variable_fraction * w_0;
        let w_min = (1.0 - self.parameters.upwelling_variable_fraction) * w_0;
        let thresholds = [
            self.parameters.upwelling_threshold_temperature_nh,
            self.parameters
                .upwelling_threshold_temperature_sh
                .unwrap_or(self.parameters.upwelling_threshold_temperature_nh),
        ];
        for (hemi, thr) in thresholds.into_iter().enumerate() {
            let x = (fw * global_temp) / thr;
            let (w, delta) = if w_min > w_0 - x {
                (w_min, -fw)
            } else {
                (w_0 - x, -x)
            };
            state.upwelling_rates[hemi] = w;
            state.upwelling_delta[hemi] = delta;
        }
    }

    /// Calculate ocean heat uptake ($\text{W/m}^2$).
    ///
    /// $$\text{Heat uptake} = Q - \sum_i f_i \lambda_i T_i$$
    pub(super) fn calculate_heat_uptake(
        &self,
        forcing: &FourBoxSlice,
        temperature: &FourBoxSlice,
        lambda_ocean: FloatValue,
        lambda_land: FloatValue,
    ) -> FloatValue {
        let weights = *self.parameters.grid().weights();
        let lambdas = [lambda_ocean, lambda_land, lambda_ocean, lambda_land];

        let mut q_global = 0.0;
        let mut feedback_global = 0.0;
        for (i, &w) in weights.iter().enumerate() {
            q_global += w * forcing.0[i];
            feedback_global += w * lambdas[i] * temperature.0[i];
        }

        q_global - feedback_global
    }

    /// Calculate the global ocean heat content ($\text{J}$).
    ///
    /// Integrates the temperature anomaly over the ocean layers and the ocean area of each hemisphere.
    pub(super) fn calculate_ocean_heat_content(&self, state: &ClimateUDEBState) -> FloatValue {
        let dz = self.parameters.layer_thickness;
        let dz_mix = self.parameters.mixed_layer_depth;

        let rho_c = RHO_SEAWATER * CP_SEAWATER;
        let ocean_area = [
            self.parameters.nh_ocean_fraction(),
            self.parameters.sh_ocean_fraction(),
        ]
        .map(|fraction| 0.5 * EARTH_SURFACE_AREA * fraction);

        let mut total_heat = 0.0;

        for (hemi, area) in ocean_area.iter().enumerate() {
            let mut column = dz_mix * state.ocean_temperatures[hemi][0];
            for layer in 1..self.parameters.n_layers {
                column += dz * state.ocean_temperatures[hemi][layer];
            }
            total_heat += rho_c * column * area;
        }

        total_heat
    }

    /// MAGICC7's ocean heat content anomaly over the whole column (1e22 J).
    ///
    /// Weights each layer's area-weighted mean warming by the mean area of its two hemispheres,
    /// and adds the heat that the polar sinking water carries out of the mixed layer.
    /// `ocean_air_temperatures` are the air temperatures of the two ocean boxes.
    pub(super) fn magicc7_ocean_heat_content(
        &self,
        state: &ClimateUDEBState,
        ocean_air_temperatures: [FloatValue; 2],
    ) -> FloatValue {
        let p = &self.parameters;
        let [nh_ocean, _, sh_ocean, _] = *p.grid().weights();
        let ocean = [nh_ocean, sh_ocean];
        let ocean_sum = nh_ocean + sh_ocean;
        let c = heat_capacity_per_metre();
        let dz = p.layer_thickness;
        let temperatures = &state.ocean_temperatures;

        // MAGICC7 caps the column at 5000 m below the mixed layer.
        let depth = ((p.n_layers - 1) as FloatValue * dz).min(5000.0);
        let mut n_layers = p.n_layers.min(((depth + 0.01) / dz) as usize + 1);
        let mut last_fraction = (depth - (n_layers - 1) as FloatValue * dz) / dz;
        if last_fraction > 0.0 {
            n_layers = p.n_layers.min(n_layers + 1);
        } else if last_fraction == 0.0 {
            last_fraction = 1.0;
        }

        let sinking: [FloatValue; 2] = std::array::from_fn(|hemi| {
            p.ocean_area_at_depth(hemi, p.mixed_layer_depth)
                * state.upwelling_rates[hemi]
                * ocean_air_temperatures[hemi]
                * p.polar_sinking_ratio
                * c
                * ocean[hemi]
                * WATT_YEAR_PER_M2_TO_1E22_J
        });

        let mut heat = 0.0;
        for l in 0..n_layers {
            let fraction = if l == n_layers - 1 {
                last_fraction
            } else {
                1.0
            };
            let thickness = if l == 0 { p.mixed_layer_depth } else { dz };
            let [area_nh, area_sh] = [self.layer_areas[0][l], self.layer_areas[1][l]];
            let (w_nh, w_sh) = (nh_ocean * area_nh, sh_ocean * area_sh);
            let warming = (w_nh * temperatures[0][l] + w_sh * temperatures[1][l]) / (w_nh + w_sh);
            heat += fraction
                * thickness
                * warming
                * c
                * ocean_sum
                * WATT_YEAR_PER_M2_TO_1E22_J
                * (area_nh + area_sh)
                / 2.0;
            if l == 0 {
                heat += fraction * (sinking[0] + sinking[1]);
            }
        }
        heat
    }

    /// MAGICC7's ground heat content anomaly (1e22 J).
    pub(super) fn magicc7_ground_heat_content(&self, state: &ClimateUDEBState) -> FloatValue {
        let [_, nh_land, _, sh_land] = *self.parameters.grid().weights();
        let c = heat_capacity_per_metre() * self.parameters.land_heat_capacity_effective_thickness;
        state.ground_temperatures[0] * nh_land * c * WATT_YEAR_PER_M2_TO_1E22_J
            + state.ground_temperatures[1] * sh_land * c * WATT_YEAR_PER_M2_TO_1E22_J
    }
}
