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
