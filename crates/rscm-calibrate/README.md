# rscm-calibrate

Parameter calibration and uncertainty quantification for reduced-complexity climate models.

## Features

- **Prior distributions**: Uniform, Normal, LogNormal, Bound wrappers
- **Point estimation**: Optimisation-based parameter estimation
- **Bayesian inference**: Ensemble MCMC sampling
- **Parallel execution**: Multi-core model evaluation via rayon
- **Diagnostics**: Convergence checks (Gelman-Rubin, ESS)

## Usage

```rust
use rscm_calibrate::{Uniform, Normal, Bound};

// Create a uniform prior over [0, 1]
let prior = Uniform::new(0.0, 1.0)?;

// Create a bounded normal distribution
let bounded_normal = Bound::new(
    Normal::new(0.0, 1.0)?,
    -2.0,
    2.0
)?;

// Sample from the distribution
let mut rng = rand::thread_rng();
let sample = prior.sample(&mut rng);

// Evaluate log probability density
let log_prob = prior.log_pdf(0.5);
```

## License

Apache-2.0
