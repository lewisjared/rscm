"""
Type stubs for rscm._lib.calibrate module.

This module provides calibration and parameter estimation functionality.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Self, final, overload

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from rscm._lib.core import ParameterSpace, Scenario, Template, TimeAxis
from rscm.spec import Adapter

# Type aliases
Arr = NDArray[np.float64]
F = np.float64 | float

# ==================== Distribution Types ====================

@final
class Uniform:
    """
    Uniform distribution over a bounded interval.

    Parameters
    ----------
    low : float
        Lower bound (inclusive)
    high : float
        Upper bound (inclusive)

    Raises
    ------
    ValueError
        If low >= high
    """

    def __init__(self, low: F, high: F) -> None: ...
    def sample(self) -> F:
        """Sample a random value from the distribution."""
    def log_pdf(self, x: F) -> F:
        """Compute the log probability density at x."""
    def bounds(self) -> tuple[F, F]:
        """Return the (low, high) bounds of the distribution."""
    @property
    def low(self) -> F:
        """Lower bound of the distribution."""
    @property
    def high(self) -> F:
        """Upper bound of the distribution."""

@final
class Normal:
    """
    Normal (Gaussian) distribution.

    Parameters
    ----------
    mean : float
        Mean of the distribution
    std_dev : float
        Standard deviation (must be positive)

    Raises
    ------
    ValueError
        If std_dev <= 0
    """

    def __init__(self, mean: F, std_dev: F) -> None: ...
    def sample(self) -> F:
        """Sample a random value from the distribution."""
    def log_pdf(self, x: F) -> F:
        """Compute the log probability density at x."""
    def bounds(self) -> tuple[F, F] | None:
        """Return None (unbounded distribution)."""
    @property
    def mean(self) -> F:
        """Mean of the distribution."""
    @property
    def std_dev(self) -> F:
        """Standard deviation of the distribution."""

@final
class LogNormal:
    """
    Log-normal distribution.

    Can be constructed using either (mu, sigma) parameters of the underlying
    normal distribution, or (mean, std_dev) of the log-normal distribution itself.

    Parameters
    ----------
    mu : float, optional
        Mean of the underlying normal distribution (log-space)
    sigma : float, optional
        Standard deviation of underlying normal distribution (log-space, positive)
    mean : float, optional
        Mean of the log-normal distribution (real-space, must be positive)
    std_dev : float, optional
        Standard deviation of the log-normal distribution (real-space, must be positive)

    Notes
    -----
    Must provide exactly one of:

    - (mu, sigma): log-space parameters
    - (mean, std_dev): real-space parameters

    Raises
    ------
    ValueError
        If invalid parameter combination provided or if parameters are out of range
    """

    def __init__(
        self,
        *,
        mu: F | None = None,
        sigma: F | None = None,
        mean: F | None = None,
        std_dev: F | None = None,
    ) -> None: ...
    def sample(self) -> F:
        """Sample a random value from the distribution."""
    def log_pdf(self, x: F) -> F:
        """Compute the log probability density at x."""
    def bounds(self) -> tuple[F, F] | None:
        """Return (0, inf) bounds for log-normal distribution."""
    @property
    def mu(self) -> F:
        """Mean of the underlying normal distribution (log-space)."""
    @property
    def sigma(self) -> F:
        """Standard deviation of the underlying normal distribution (log-space)."""

@final
class Bound:
    """
    Bounded wrapper for any distribution.

    Truncates an underlying distribution to [low, high], sampling by inverse CDF.

    Parameters
    ----------
    distribution : Uniform | Normal | LogNormal | Bound
        The distribution to bound
    low : float
        Lower bound (inclusive, may be -inf)
    high : float
        Upper bound (inclusive, may be inf)

    Raises
    ------
    ValueError
        If low >= high or either is NaN, or [low, high] holds no probability mass
        of the distribution
    """

    def __init__(
        self, distribution: Uniform | Normal | LogNormal | Bound, low: F, high: F
    ) -> None: ...
    def sample(self) -> F:
        """Sample a random value from the bounded distribution."""
    def log_pdf(self, x: F) -> F:
        """Compute the log probability density at x (unnormalised)."""
    def bounds(self) -> tuple[F, F]:
        """Return the (low, high) bounds."""

# ==================== Parameter Set ====================

@final
class ParameterSet:
    """
    Collection of named parameters with prior distributions.

    Can be constructed from a dictionary or built incrementally using the
    fluent add() method.

    Parameters
    ----------
    parameters : dict[str, Uniform | Normal | LogNormal | Bound], optional
        Dictionary mapping parameter names to distributions

    Examples
    --------
    >>> # Dict constructor
    >>> parameters = ParameterSet({"x": Uniform(0, 1), "y": Normal(0, 1)})
    >>>
    >>> # Fluent builder
    >>> parameters = ParameterSet().add("x", Uniform(0, 1)).add("y", Normal(0, 1))
    """

    def __init__(
        self, parameters: dict[str, Uniform | Normal | LogNormal | Bound] | None = None
    ) -> None: ...
    def add(
        self, name: str, distribution: Uniform | Normal | LogNormal | Bound
    ) -> Self:
        """
        Add a parameter to the set.

        Parameters
        ----------
        name : str
            Parameter name
        distribution : Distribution
            Prior distribution for this parameter

        Returns
        -------
        Self
            Returns self for method chaining

        Raises
        ------
        ValueError
            If a parameter called `name` already exists
        """
    def sample_random(self, n: int) -> Arr:
        """
        Sample n parameter vectors randomly from the priors.

        Parameters
        ----------
        n : int
            Number of samples

        Returns
        -------
        NDArray[np.float64]
            Array of shape (n, n_parameters) with random samples
        """
    def sample_lhs(self, n: int) -> Arr:
        """
        Sample n parameter vectors using Latin Hypercube Sampling.

        LHS provides better parameter space coverage than random sampling.

        Parameters
        ----------
        n : int
            Number of samples

        Returns
        -------
        NDArray[np.float64]
            Array of shape (n, n_parameters) with LHS samples
        """
    def log_prior(self, parameters: Sequence[F]) -> F:
        """
        Compute log prior probability for a parameter vector.

        Parameters
        ----------
        parameters : array-like
            Parameter values in the order given by parameter_names

        Returns
        -------
        float
            Log prior probability

        Raises
        ------
        ValueError
            If parameters length doesn't match number of parameters
        """
    def bounds(self) -> tuple[list[F], list[F]]:
        """
        Get parameter bounds for optimisation.

        Returns
        -------
        lower : list[float]
            Lower bounds for each parameter (-inf for unbounded)
        upper : list[float]
            Upper bounds for each parameter (+inf for unbounded)
        """
    @property
    def parameter_names(self) -> list[str]:
        """Get parameter names in definition order."""

# ==================== Observations and Targets ====================

@final
class Observation:
    """
    Single observation at a specific time.

    Parameters
    ----------
    time : float
        Time of observation
    value : float
        Observed value
    uncertainty : float
        Observation uncertainty (standard deviation)

    Raises
    ------
    ValueError
        If uncertainty <= 0
    """

    def __init__(self, time: F, value: F, uncertainty: F) -> None: ...
    @property
    def time(self) -> F:
        """Time of observation."""
    @property
    def value(self) -> F:
        """Observed value."""
    @property
    def uncertainty(self) -> F:
        """Observation uncertainty (standard deviation)."""

@final
class VariableTarget:
    """
    Read-only snapshot of one variable's target observations.

    Returned by `Target.get_variable`.
    Later changes to the Target do not show up in it.
    Edit observations through the `Target` methods instead.

    Attributes
    ----------
    name : str
        Variable name
    observations : list[Observation]
        List of observations for this variable
    reference_period : tuple[float, float] | None
        Reference period for anomaly calculation, if set
    """

    @property
    def name(self) -> str:
        """Variable name."""
    @property
    def observations(self) -> list[Observation]:
        """List of observations."""
    @property
    def reference_period(self) -> tuple[F, F] | None:
        """Reference period (start, end) for anomaly calculation, or None."""
    def time_range(self) -> tuple[F, F] | None:
        """
        Get the time range covered by observations.

        Returns
        -------
        tuple[float, float] | None
            (min_time, max_time) or None if no observations
        """

@final
class Target:
    """
    Collection of observation targets for multiple variables.

    Examples
    --------
    >>> target = Target()
    >>> target.add_observation("Surface Air Temperature Change", 2020, 1.2, 0.1)
    >>> target.add_observation("Surface Air Temperature Change", 2021, 1.3, 0.1)
    >>> target.set_reference_period("Surface Air Temperature Change", 1850, 1900)
    >>>
    >>> # Using relative uncertainty
    >>> target.add_observation_relative(
    ...     "Ocean Heat Content", 2020, 200, 0.1
    ... )  # 10% error
    """

    def __init__(self) -> None: ...
    def add_observation(self, variable: str, time: F, value: F, uncertainty: F) -> Self:
        """
        Add an observation with absolute uncertainty.

        Parameters
        ----------
        variable : str
            Variable name
        time : float
            Observation time
        value : float
            Observed value
        uncertainty : float
            Absolute uncertainty (standard deviation)

        Returns
        -------
        Self
            Returns self for method chaining

        Raises
        ------
        ValueError
            If uncertainty <= 0
        """
    def add_observation_relative(
        self, variable: str, time: F, value: F, relative_uncertainty: F
    ) -> Self:
        """
        Add an observation with relative uncertainty.

        Computes uncertainty as relative_uncertainty * abs(value).

        Parameters
        ----------
        variable : str
            Variable name
        time : float
            Observation time
        value : float
            Observed value
        relative_uncertainty : float
            Relative uncertainty as a fraction (e.g., 0.1 for 10%)

        Returns
        -------
        Self
            Returns self for method chaining

        Raises
        ------
        ValueError
            If relative_uncertainty <= 0 or computed uncertainty <= 0
        """
    def set_reference_period(self, variable: str, start: F, end: F) -> Self:
        """
        Set reference period for anomaly calculation.

        Parameters
        ----------
        variable : str
            Variable name
        start : float
            Start of reference period
        end : float
            End of reference period

        Returns
        -------
        Self
            Returns self for method chaining

        Raises
        ------
        ValueError
            If variable not found, or start and end are not finite with start <= end
        """
    def get_variable(self, name: str) -> VariableTarget | None:
        """
        Get a read-only snapshot of a variable.

        Parameters
        ----------
        name : str
            Variable name

        Returns
        -------
        VariableTarget | None
            Copy of the variable target, or None if not found.
            Edit the variable through `add_observation`, `add_observation_relative`
            and `set_reference_period`.
        """
    def variable_names(self) -> list[str]:
        """Get names of all variables with observations."""
    def n_observations(self) -> int:
        """Get the total number of observations across all variables."""
    @staticmethod
    def from_dataframe(
        df: pd.DataFrame,
        variable: str | None = None,
        time_col: str = "time",
        value_col: str = "value",
        uncertainty_col: str | None = None,
        relative_error: F | None = None,
    ) -> Target:
        """
        Create a Target from a pandas DataFrame, one observation per row.

        Columns may also be index levels.
        See `rscm.calibrate.pandas_helpers.target_from_dataframe`.

        Raises
        ------
        ValueError
            If a required column is missing, `variable` is needed but not given,
            a `variable` entry is missing, or an observation is invalid
        TypeError
            If the time column is not numeric
        """
    def time_range(self) -> tuple[F, F] | None:
        """
        Get the time range covered by all observations.

        Returns
        -------
        tuple[float, float] | None
            (min_time, max_time) or None if no observations
        """

# ==================== Likelihood ====================

@final
class GaussianLikelihood:
    """
    Gaussian likelihood function for model-data comparison.

    Computes log-likelihood assuming independent Gaussian errors with
    observation-specific uncertainties.

    Parameters
    ----------
    normalise : bool, optional
        Whether to include normalisation constant (default: False for MCMC).
        Set to True for maximum likelihood estimation or model comparison.

    Notes
    -----
    The log-likelihood is computed internally by EnsembleSampler and
    PointEstimator. This class is not intended to be called directly.
    """

    def __init__(self, normalise: bool = False) -> None: ...

# ==================== Model Runner ====================

@final
class ModelRunner:
    """
    Model runner that executes a model callable with parameter vectors.

    This class wraps a Python callable that takes a parameter dict and
    returns model output in the required format.

    Parameters
    ----------
    model_factory : callable
        Function that takes dict[str, float] and returns dict[str, dict[float, float]]
    parameter_names : list[str]
        Parameter names in the order expected by indexed parameter vectors
    output_variables : list[str]
        Names of output variables to extract from model

    Examples
    --------
    >>> def run_model(parameters):
    ...     # Run model with parameters
    ...     return {"Surface Air Temperature Change": {2020: 1.2, 2021: 1.3}}
    >>>
    >>> runner = ModelRunner(
    ...     run_model, ["param1", "param2"], ["Surface Air Temperature Change"]
    ... )
    >>> result = runner.run([0.5, 1.0])
    """

    def __init__(
        self,
        model_factory: Callable[[dict[str, F]], dict[str, dict[F, F]]],
        parameter_names: list[str],
        output_variables: list[str],
    ) -> None: ...
    def run(self, parameters: Sequence[F]) -> dict[str, dict[F, F]]:
        """
        Run the model with a parameter vector.

        Parameters
        ----------
        parameters : list[float]
            Parameter values in the order specified by parameter_names

        Returns
        -------
        dict[str, dict[float, float]]
            Model outputs as {variable_name: {time: value}}

        Raises
        ------
        ValueError
            If parameters length doesn't match parameter_names
        Exception
            If model execution fails
        """
    @property
    def parameter_names(self) -> list[str]:
        """Get parameter names."""
    @property
    def output_variables(self) -> list[str]:
        """Get output variable names."""

@final
class Runner:
    """
    Runs members of one template and scenario in parallel batches, patched by name.

    The template is compiled and the scenario prepared once,
    so a proposal costs a patch and a run, with no model rebuilt.
    Each output is taken as its global mean for a grid variable, skipping NaN values.

    It takes a template, a scenario it prepared and a parameter space,
    or an adapter, a structure, one scenario's inputs and a time axis,
    which it stages as [rscm.run_one][rscm.runners.run_one] does.

    Parameters
    ----------
    template
        The compiled template to run members of.
    scenario
        Prescribed data prepared by `template`.
    space
        The parameters members can vary.
    adapter
        The adapter whose spec, inputs and parameters to stage.
    structure
        What `adapter.spec` takes.
    inputs
        What `adapter.inputs` takes for one scenario.
    time_axis
        The time axis to compile and prepare on.
    parameters
        Names in `space` of the Value parameters to vary, in parameter vector order.
    outputs
        Names of variables the template stores to compare with observations.
    n_threads
        Threads to run each batch on, or one per core for None.

    Raises
    ------
    ValueError
        For a parameter not in `space` or whose kind is not Value,
        an output the template does not store, or a scenario another template prepared.
    """

    @overload
    def __init__(
        self,
        template: Template,
        scenario: Scenario,
        space: ParameterSpace,
        /,
        *,
        parameters: Sequence[str],
        outputs: Sequence[str],
        n_threads: int | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self,
        adapter: Adapter,
        structure: Mapping[str, Any],
        inputs: Any,
        time_axis: TimeAxis,
        /,
        *,
        parameters: Sequence[str],
        outputs: Sequence[str],
        n_threads: int | None = None,
    ) -> None: ...
    @property
    def parameter_names(self) -> list[str]:
        """Names of the varied parameters, in parameter vector order."""
    @property
    def output_variables(self) -> list[str]:
        """Names of the outputs each run returns."""
    @property
    def n_threads(self) -> int:
        """Threads each batch runs on."""

# ==================== MCMC Ensemble Sampling ====================

@final
class ProgressInfo:
    """
    Progress information for MCMC sampling.

    Attributes
    ----------
    iteration : int
        Current iteration number
    n_iterations : int
        Number of iterations in the run
    acceptance_rate : float
        Mean acceptance rate across walkers
    mean_log_prob : float
        Mean log probability across walkers
    """

    @property
    def iteration(self) -> int:
        """Current iteration."""
    @property
    def n_iterations(self) -> int:
        """Number of iterations in the run."""
    @property
    def acceptance_rate(self) -> F:
        """Mean acceptance rate."""
    @property
    def mean_log_prob(self) -> F:
        """Mean log probability."""

@final
class WalkerInit:
    """
    Walker initialisation strategy for MCMC sampler.

    Use static methods to construct initialisation strategies.

    Examples
    --------
    >>> # Sample from prior
    >>> init = WalkerInit.from_prior()
    >>>
    >>> # Initialise in ball around point
    >>> init = WalkerInit.ball([0.5, 1.0], radius=0.1)
    >>>
    >>> # Explicit positions
    >>> positions = np.random.rand(32, 2)  # 32 walkers, 2 parameters
    >>> init = WalkerInit.explicit(positions)
    """

    @staticmethod
    def from_prior() -> WalkerInit:
        """Sample initial walker positions from parameter priors."""
    @staticmethod
    def ball(centre: Sequence[F], radius: F) -> WalkerInit:
        """
        Initialise walkers in a box around a point.

        Each coordinate is drawn uniformly from `centre ± radius / 2`.

        Parameters
        ----------
        centre : array-like
            Centre point for initialisation
        radius : float
            Width of the box in each parameter, finite and positive

        Raises
        ------
        ValueError
            If `radius` is not finite and positive
        """
    @staticmethod
    def explicit(positions: list[list[F]]) -> WalkerInit:
        """
        Initialise walkers at explicit positions.

        The number of rows sets the number of walkers,
        unless `n_walkers` is passed to the run.

        Parameters
        ----------
        positions : list[list[float]]
            2D list of walker positions, shape (n_walkers, n_parameters)

        Raises
        ------
        ValueError
            If there are fewer than 2 rows or the rows differ in length
        """

@final
class Chain:
    """
    MCMC chain storage with diagnostics.

    Attributes
    ----------
    parameter_names : list[str]
        Parameter names
    thin : int
        Thinning interval
    n_iterations : int
        Total iterations run

    Examples
    --------
    >>> # Extract samples
    >>> samples = chain.flat_samples(discard=100)
    >>> log_probs = chain.flat_log_probs(discard=100)
    >>>
    >>> # Check convergence
    >>> r_hat = chain.r_hat(discard=100)
    >>> print(f"R-hat: {r_hat}")
    >>> converged = chain.is_converged(discard=100, threshold=1.1)
    >>>
    >>> # Get parameter dict
    >>> param_dict = chain.to_parameter_dict(discard=100)
    """

    def flat_samples(self, discard: int = 0) -> Arr:
        """
        Get flattened samples array.

        Parameters
        ----------
        discard : int, optional
            Number of initial samples to discard as burn-in

        Returns
        -------
        NDArray[np.float64]
            Array of shape (n_samples * n_walkers, n_parameters) with all samples
        """
    def flat_log_probs(self, discard: int = 0) -> Arr:
        """
        Get flattened log probabilities.

        Parameters
        ----------
        discard : int, optional
            Number of initial samples to discard as burn-in

        Returns
        -------
        NDArray[np.float64]
            Array of shape (n_samples * n_walkers,) with log probabilities
        """
    def to_parameter_dict(self, discard: int = 0) -> dict[str, Arr]:
        """
        Get samples as dictionary of parameter arrays.

        Parameters
        ----------
        discard : int, optional
            Number of initial samples to discard as burn-in

        Returns
        -------
        dict[str, NDArray[np.float64]]
            Dictionary mapping parameter names to sample arrays
        """
    def r_hat(self, discard: int = 0) -> dict[str, F]:
        """
        Compute Gelman-Rubin convergence diagnostic (R-hat).

        Parameters
        ----------
        discard : int, optional
            Number of initial samples to discard as burn-in

        Returns
        -------
        dict[str, float]
            R-hat statistic for each parameter. Values < 1.1 indicate convergence..
            Empty, with a UserWarning, if fewer than 4 samples remain after discard.
        """
    def ess(self, discard: int = 0) -> dict[str, F]:
        """
        Compute effective sample size.

        Parameters
        ----------
        discard : int, optional
            Number of initial samples to discard as burn-in

        Returns
        -------
        dict[str, float]
            Effective sample size for each parameter.
            Empty, with a UserWarning, if fewer than 10 samples remain after discard.
        """
    def autocorr_time(self, discard: int = 0) -> dict[str, F]:
        """
        Compute autocorrelation time.

        Parameters
        ----------
        discard : int, optional
            Number of initial samples to discard as burn-in

        Returns
        -------
        dict[str, float]
            Autocorrelation time for each parameter.
            Empty, with a UserWarning, if fewer than 10 samples remain after discard.
        """
    def is_converged(self, discard: int = 0, threshold: F = 1.1) -> bool:
        """
        Check if chain has converged based on R-hat.

        Parameters
        ----------
        discard : int, optional
            Number of initial samples to discard as burn-in
        threshold : float, optional
            R-hat threshold for convergence (default: 1.1)

        Returns
        -------
        bool
            True if all parameters have R-hat < threshold
        """
    def save(self, path: str) -> None:
        """
        Save chain to file.

        Parameters
        ----------
        path : str
            File path for saving
        """
    @staticmethod
    def load(path: str) -> Chain:
        """
        Load chain from file.

        Parameters
        ----------
        path : str
            File path to load from

        Returns
        -------
        Chain
            Loaded chain object
        """
    def merge(self, other: Chain) -> None:
        """
        Merge another chain into this one (in-place).

        Merging a chain with itself doubles it.

        Parameters
        ----------
        other : Chain
            Chain to merge into this one (must have same parameters and thin)

        Raises
        ------
        ValueError
            If chains have incompatible parameters or thinning
        """
    @property
    def parameter_names(self) -> list[str]:
        """Parameter names."""
    @property
    def thin(self) -> int:
        """Thinning interval."""
    @property
    def n_iterations(self) -> int:
        """Total iterations run."""
    @property
    def n_failed_evaluations(self) -> int:
        """
        Number of evaluations rejected because the prior, model or likelihood failed.

        Counts only the run that produced this chain object, not a loaded chain.
        """
    @property
    def first_failure(self) -> str | None:
        """Message of the first failed evaluation, or None if none failed."""
    def to_dataframe(self, discard: int = 0) -> pd.DataFrame:
        """
        Convert the chain to a pandas DataFrame.

        Parameters
        ----------
        discard : int, optional
            Number of initial samples to discard as burn-in

        Returns
        -------
        pandas.DataFrame
            One column per parameter plus log_prob, indexed by (walker, iteration)
        """
    def __len__(self) -> int:
        """Return number of stored samples per walker."""

@final
class EnsembleSampler:
    """
    Affine-invariant ensemble MCMC sampler.

    Implements the Goodman & Weare (2010) stretch move algorithm for
    MCMC sampling with parallel walkers.

    Parameters
    ----------
    parameters : ParameterSet
        Parameter set with prior distributions
    runner : ModelRunner | Runner
        Model runner for evaluating likelihoods
    likelihood : GaussianLikelihood
        Likelihood function
    target : Target
        Observation targets

    Raises
    ------
    ValueError
        If the runner's `parameter_names` do not name each parameter exactly once.
        They may be in a different order: values are passed to the runner by name.

    Examples
    --------
    >>> sampler = EnsembleSampler(parameters, runner, likelihood, target)
    >>> chain = sampler.run(1000, WalkerInit.from_prior(), thin=1)
    """

    def __init__(
        self,
        parameters: ParameterSet,
        runner: ModelRunner | Runner,
        likelihood: GaussianLikelihood,
        target: Target,
    ) -> None: ...
    def default_n_walkers(self) -> int:
        """
        Get the default number of walkers for this sampler.

        Returns
        -------
        int
            Default number of walkers (max(2 * n_parameters, 32))
        """
    def run(
        self,
        n_iterations: int,
        init: WalkerInit,
        thin: int = 1,
        *,
        n_walkers: int | None = None,
        seed: int | None = None,
    ) -> Chain:
        """
        Run MCMC sampling.

        Parameters
        ----------
        n_iterations : int
            Number of iterations to run
        init : WalkerInit
            Initialisation strategy
        thin : int, optional
            Store every Nth sample, between 1 and `n_iterations` (default: 1)
        n_walkers : int, optional
            Number of walkers, even and at least 2.
            Defaults to the rows of explicit positions, else `default_n_walkers()`.
        seed : int, optional
            Seed for walker initialisation and sampling.
            Equal seeds give equal chains.

        Returns
        -------
        Chain
            MCMC chain with samples

        Raises
        ------
        ValueError
            If no initial walker has a finite log posterior.
            The message includes the first prior, model or likelihood error.

        Warns
        -----
        RuntimeWarning
            If evaluations failed and their proposals were rejected.
            `Chain.n_failed_evaluations` and `Chain.first_failure` give the details.
        """
    def run_with_progress(
        self,
        n_iterations: int,
        init: WalkerInit,
        thin: int,
        progress_callback: Callable[[ProgressInfo], None],
        *,
        n_walkers: int | None = None,
        seed: int | None = None,
    ) -> Chain:
        """
        Run MCMC with progress callback.

        Parameters
        ----------
        n_iterations : int
            Number of iterations to run
        init : WalkerInit
            Initialisation strategy
        thin : int
            Thinning interval (store every thin-th sample)
        progress_callback : callable
            Function called with ProgressInfo after each iteration.
            An exception it raises stops sampling and propagates unchanged.
        n_walkers : int, optional
            Number of walkers, even and at least 2.
            Defaults to the rows of explicit positions, else `default_n_walkers()`.
        seed : int, optional
            Seed for walker initialisation and sampling.
            Equal seeds give equal chains.

        Returns
        -------
        Chain
            MCMC chain with samples
        """
    def run_with_checkpoint(
        self,
        n_iterations: int,
        init: WalkerInit,
        thin: int,
        checkpoint_every: int,
        checkpoint_path: str,
        progress_callback: Callable[[ProgressInfo], None] | None = None,
        *,
        n_walkers: int | None = None,
        seed: int | None = None,
    ) -> Chain:
        """
        Run MCMC with checkpointing.

        Parameters
        ----------
        n_iterations : int
            Number of iterations to run
        init : WalkerInit
            Initialisation strategy
        thin : int
            Thinning interval (store every thin-th sample)
        checkpoint_every : int
            Save checkpoint every N iterations
        checkpoint_path : str
            Base path for checkpoint files (will append .state and .chain)
        progress_callback : callable, optional
            Progress callback function.
            An exception it raises stops sampling and propagates unchanged.
        n_walkers : int, optional
            Number of walkers, even and at least 2.
            Defaults to the rows of explicit positions, else `default_n_walkers()`.
        seed : int, optional
            Seed for walker initialisation and sampling.
            Equal seeds give equal chains.

        Returns
        -------
        Chain
            MCMC chain with samples
        """
    def resume_from_checkpoint(
        self,
        n_iterations: int,
        thin: int,
        checkpoint_every: int,
        checkpoint_path: str,
        progress_callback: Callable[[ProgressInfo], None] | None = None,
        *,
        seed: int | None = None,
    ) -> Chain:
        """
        Resume sampling from checkpoint.

        Parameters
        ----------
        n_iterations : int
            Total number of iterations to reach (including already completed)
        thin : int
            Thinning interval (must match original run)
        checkpoint_every : int
            Checkpoint interval
        checkpoint_path : str
            Base path for checkpoint files
        progress_callback : callable, optional
            Progress callback function.
            An exception it raises stops sampling and propagates unchanged.
        seed : int, optional
            Seed for the remaining iterations

        Returns
        -------
        Chain
            MCMC chain with all samples (original + new)

        Raises
        ------
        ValueError
            If the checkpoint's parameter names or thinning interval
            differ from this run's
        """
    @staticmethod
    def with_stretch_parameter(
        parameters: ParameterSet,
        runner: ModelRunner | Runner,
        likelihood: GaussianLikelihood,
        target: Target,
        a: F,
    ) -> EnsembleSampler:
        """
        Create a sampler with custom stretch move parameter.

        Parameters
        ----------
        parameters : ParameterSet
            Parameter set defining prior distributions
        runner : ModelRunner | Runner
            Model runner for evaluating parameter sets
        likelihood : GaussianLikelihood
            Likelihood function for computing log probability
        target : Target
            Target observations to calibrate against
        a : float
            Stretch move parameter, finite and greater than 1.
            `EnsembleSampler(...)` uses 2.0.

        Returns
        -------
        EnsembleSampler
            New sampler with custom stretch parameter

        Notes
        -----
        The stretch parameter controls the proposal distribution. Larger values
        lead to more aggressive proposals. The default of 2.0 is recommended
        for most applications.
        """

# ==================== Point Estimation ====================

@final
class Optimiser:
    """
    Optimisation algorithm selector.

    Use static methods to construct optimiser instances.

    Examples
    --------
    >>> optimiser = Optimiser.random_search()
    """

    @staticmethod
    def random_search() -> Optimiser:
        """Random search optimiser (samples n points from the prior, returns best)."""

@final
class OptimisationResult:
    """
    Result from point estimation optimisation.

    Attributes
    ----------
    best_parameters : list[float]
        Best parameter values found
    best_log_likelihood : float
        Log-likelihood at best parameters (not including prior)
    best_log_posterior : float
        Log posterior at best parameters (prior + likelihood)
    n_evaluations : int
        Number of model evaluations performed
    converged : bool
        Whether the optimiser converged
    """

    @property
    def best_parameters(self) -> list[F]:
        """Best parameter values."""
    @property
    def best_log_likelihood(self) -> F:
        """Best log-likelihood found (not including prior)."""
    @property
    def best_log_posterior(self) -> F:
        """Best log posterior found (prior + likelihood)."""
    @property
    def n_evaluations(self) -> int:
        """Number of evaluations performed."""
    @property
    def converged(self) -> bool:
        """Whether the optimiser converged."""
    @property
    def n_failed_evaluations(self) -> int:
        """Number of evaluations rejected because prior, model or likelihood failed."""
    @property
    def first_failure(self) -> str | None:
        """Message of the first failed evaluation, or None if none failed."""

@final
class PointEstimator:
    """
    Point estimation optimiser for finding best-fit parameters.

    Parameters
    ----------
    parameters : ParameterSet
        Parameter set with prior distributions
    runner : ModelRunner | Runner
        Model runner
    likelihood : GaussianLikelihood
        Likelihood function
    target : Target
        Observation targets

    Raises
    ------
    ValueError
        If the runner's `parameter_names` do not name each parameter exactly once.
        They may be in a different order: values are passed to the runner by name.

    Examples
    --------
    >>> estimator = PointEstimator(parameters, runner, likelihood, target)
    >>> result = estimator.optimise(Optimiser.random_search(), n_samples=1000)
    >>> print(f"Best parameters: {result.best_parameters}")
    >>> print(f"Best log-likelihood: {result.best_log_likelihood}")
    """

    def __init__(
        self,
        parameters: ParameterSet,
        runner: ModelRunner | Runner,
        likelihood: GaussianLikelihood,
        target: Target,
    ) -> None: ...
    def optimise(
        self, optimiser: Optimiser, n_samples: int, *, seed: int | None = None
    ) -> OptimisationResult:
        """
        Run optimisation to find best-fit parameters.

        Parameters
        ----------
        optimiser : Optimiser
            Optimisation algorithm
        n_samples : int
            Number of samples to evaluate (for random search), at least 1
        seed : int, optional
            Seed for sampling, so equal seeds give equal results

        Returns
        -------
        OptimisationResult
            Optimisation result with best parameters

        Raises
        ------
        ValueError
            If `n_samples` is 0, or no sample has a finite log posterior

        Warns
        -----
        RuntimeWarning
            If evaluations failed and were rejected
        """
    def clear_history(self) -> None:
        """Clear evaluation history."""
    def best(self) -> tuple[list[F], F] | None:
        """
        Get best parameters and log-likelihood from history.

        Returns
        -------
        tuple[list[float], float] | None
            (best_parameters, best_log_likelihood) or None if no evaluations
        """
    def evaluated_parameters(self) -> list[list[F]]:
        """Get all evaluated parameter vectors."""
    def evaluated_log_likelihoods(self) -> list[F]:
        """Get all evaluated log-likelihoods."""
    @property
    def n_parameters(self) -> int:
        """Number of parameters."""
    @property
    def parameter_names(self) -> list[str]:
        """Parameter names."""
    @property
    def n_evaluations(self) -> int:
        """Number of evaluations performed."""
