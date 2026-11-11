# Bayes-VPop

Bayesian inference over virtual-patient populations from finite-cohort summary
statistics. Import as `bayes_vpop`.

```sh
pip install .
python -m unittest discover -s tests
```

The package takes arrays and callables. It contains no datasets, trained
emulators, file-loading side effects, plotting, or experiment settings.

## Model

`make_model(log_likelihood, dimension, reduction=None)` returns a NumPyro model
with standard-normal population-center and population-width coordinates. Supply
a function `log_likelihood(z_mu, z_w)` that maps these coordinates to population
parameters, predicts patient outputs, and evaluates the cohort likelihood.

```python
import jax.numpy as jnp
from bayes_vpop import make_model
from bayes_vpop.likelihood import log_likelihood

# Minimal one-parameter population and a published cohort mean.
noise = jnp.array([[-1.0], [-0.5], [0.5], [1.0]])
indices = [jnp.array([[0, 1], [1, 2], [2, 3], [0, 3]])]
cohorts = [{"observed": jnp.array([1.0]),
            "statistics": [{"column": 0, "kind": "mean"}]}]

def likelihood(z_mu, z_w):
    patients = z_mu + jnp.exp(z_w) * noise
    return log_likelihood(patients, cohorts, indices, center="finite")

model = make_model(likelihood, dimension=1)
# Pass model to a NumPyro sampler; choose its settings for your application.
```

## Modules

| Module | Responsibility |
| --- | --- |
| `model` | Standardized population prior and NumPyro likelihood factor |
| `likelihood` | Untransformed finite-cohort summaries and synthetic likelihood |
| `cohorts` | Transformed summaries, weighted resampling, joint covariance |
| `reduction` | Whitened sensitivity bases and omitted-coordinate covariance |
| `reconstruction` | Conditional Gaussian draws in omitted directions |
| `population` | Positive and bounded population-margin transforms |
| `pool` | Array-based mixture design for emulator training |

`likelihood` uses `{column, kind, q}` statistic specifications and `observed`
cohort values. `cohorts` supports `{observable, type, q, transform}` specifications
and `observed_stats_transformed`; transforms are identity, log, logit, and asinh.
The two existing numerical paths are retained to preserve the paper's calculations.
Population SD uses denominator N; bootstrap cohort SD uses n−1.

Inputs must contain valid cohort sizes, observable indices, and finite values
in each transform's domain. Eligibility weights must be nonnegative with positive
total mass; uniforms lie in [0, 1). Keep patient and bootstrap random numbers fixed
while evaluating a likelihood. Weight-based inverse-CDF resampling is discontinuous;
use a sampler appropriate to that likelihood.

`make_reduction(moments, dimension, fraction=.99)` takes a callable returning
cohort `(mean, covariance)` blocks at concatenated standardized coordinates.
Pass the returned bases to `make_model` and its `V_omit` to the joint likelihood.
Reconstruction is a local Gaussian approximation, not an exact full posterior.

The companion **bayes-vpop-paper** project contains the scientific models,
reproduction commands, and the exact NumPyro revision used for the paper's
ensemble sampler. Package installation alone does not select that paper environment.

## Origin

Extracted from `jeliason/vpop2` at commit
`fcae7daec982cd38efe710cd91856d69d892e3fa`. The original repository retains
the development history; this repository starts with the cleaned project.

## Population transforms and training pools

`bayes_vpop.population.apply_margins(mu, omega, noise, logit=None)` returns log
natural parameters, including for bounded parameters. `logit_median_coords`
converts log-median inputs and their spreads to the bounded-margin coordinates.

`bayes_vpop.pool.training_pool(mu_0, L_sigma_1, omega_0, L_R, *, n_design,
n_score=0, logit=None, seed=0)` returns `(theta, component)`. `theta` is in natural
units; rows after `n_design` are an independently drawn scoring block. Parameter
names and file I/O belong to the caller. Set JAX precision explicitly when exact
agreement with a historical training design is required.

These numerical expressions were extracted from `popellab/vpop` revision
`0bf443977573bd14a5299bcadae20ff189501a37` and checked against its PDAC design.
The package imports no legacy campaign, corpus, or prior framework.

## Complete joint-summary replicate matrices

Use `bayes_vpop.synthetic.joint_summary_moments(replicates,
ridge_absolute=..., ridge_relative=...)` when each row contains all transformed
summaries from one coherent replicate experiment. Columns may represent different
visits, outcomes or overlapping contributor groups. The function retains their
full sample covariance (denominator B-1), rather than assembling cohort blocks.
The caller generates shared participants, membership and reading errors; this API
cannot recover missing dependence from independently simulated columns.

`joint_summary_log_likelihood(observed, moments)` evaluates the Gaussian plug-in
density in those same coordinates. Transformations and any density Jacobian are
the caller's responsibility. Finite replicate estimates define an approximation,
not an unbiased likelihood estimator. Freeze random-number banks during parameter
evaluation when using common random numbers, and assess budget/seed sensitivity.

Both ridge arguments are required. The added diagonal is `ridge_absolute +
ridge_relative * mean(sample variances)`, with no implicit unit-scale floor.
Both zero means unregularized. The returned moments retain the raw covariance,
actual diagonal ridge and replicate count for audit. Choose coordinate scaling
and regularization explicitly; a nonzero ridge changes the numerical target.
Eager invalid inputs and singular likelihood covariance raise errors. JAX JIT
and differentiation are supported on valid inputs; traced invalid numerical
inputs return negative-infinite density. Set JAX precision explicitly.

The legacy `likelihood` and `cohorts` APIs retain their historical jitter and
block assembly unchanged. The new API is additive and selects no priors or RNGs.
