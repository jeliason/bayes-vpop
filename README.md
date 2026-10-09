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
| `cohorts` | Transformed summaries, weighted resampling, direct mean moments, joint covariance |
| `observations` | Masked Gaussian records, multinomial counts, and grouped beta-binomial counts |
| `evidence` | Table-defined sums and ratios within explicit measurement contexts |
| `integration` | Fixed Gaussian/Sobol banks, eligibility-normalized patient likelihoods |
| `reduction` | Whitened sensitivity bases and omitted-coordinate covariance |
| `reconstruction` | Conditional Gaussian draws in omitted directions |

`likelihood` uses `{column, kind, q}` statistic specifications and `observed`
cohort values. `cohorts` supports `{observable, type, q, transform}` specifications
and `observed_stats_transformed`; transforms are identity, log, logit, and asinh.
The two existing numerical paths are retained to preserve the paper's calculations.
Population SD uses denominator N; bootstrap cohort SD uses n−1.

## Individual patient observations

The initial IPD building block evaluates joint continuous patient records.
Rows identify real patients; columns identify measurement types (for example,
tumor volume and a biomarker). Source IDs, units, and column mappings stay in
the evidence tables and application code. Mark missing entries explicitly with a
Boolean mask. Likelihoods accept arrays directly; validate fixed observations
once during setup, outside JIT. Validators raise on invalid data, return `None`,
and do not modify arrays. Likelihoods check static shapes and sanitize masked
entries during evaluation. They do not repeat data-value validation.

This replaces the previous record constructors and named-tuple wrappers. Pass
the observation arrays and optional `observed` mask directly to each likelihood.

```python
from bayes_vpop.observations import validate_measurements, gaussian_patient_log_likelihood

values = jnp.array([[10., 2.], [12., float("nan")]])
observed = jnp.array([[True, True], [True, False]])
validate_measurements(values, observed)
predictions = jnp.array([[9., 1.5], [11., 2.5], [13., 3.]])  # virtual patients
loglik = gaussian_patient_log_likelihood(values, predictions, scale=[1., .5], observed=observed)
# loglik.shape == (2, 3): real patients x virtual patients
```

`scale` is an explicit observation-error standard deviation, separate from the
bootstrap covariance of cohort summaries. The values above are illustrative;
applications need justified scales or an inference model with priors for them.
Scales can be scalar, per measurement type, or per record entry. Predictions can
also have shape `(real patients, virtual patients, measurement types)` for
patient-specific covariates or simulation settings.

The function sums measurement log densities within each patient, assuming
conditionally independent Gaussian errors and ignorable missingness. Entirely
missing records contribute zero. Invalid scales or nonfinite predictions at
observed entries give `-inf` for the affected patient/candidate pair.
Population integration averages each patient's **likelihood** over eligible
virtual patients using normalized weights and log-sum-exp, then sums patient
log-likelihoods:

```python
from bayes_vpop.integration import population_log_likelihood

eligible = jnp.array([True, True, False])  # application-supplied selection rule
total = population_log_likelihood(loglik, weights=eligible)  # scalar, no prior
```

Omit weights for an equal-weight average over all candidates. Weights may be
shared `(V,)` or patient-specific `(P, V)` and need not be normalized. For unequal
integration weights, multiply them by eligibility first. The helper
`marginal_patient_log_likelihood` returns the individual patient contributions.
`normalized_log_weights(weights)` exposes the normalization independently;
exponentiate its result to reuse the weights for population predictions or
eligibility diagnostics. Invalid rows are entirely `-inf` (zero mass after
exponentiation), so check for positive mass before using them as a distribution.
Invalid weights or zero eligible mass return `-inf`; zero mass can indicate an
inadequate candidate bank rather than an impossible population. Check stability
across bank sizes and independently fixed draws.

The application generates candidates from fixed base draws at each proposal,
simulates predictions, evaluates records, and integrates them in the callable
passed to `make_model`. Add independent aggregate-data log-likelihoods there
when applicable, without double-counting participants. The summary-based
dimension-reduction correction has not been derived for IPD.

For mutually exclusive, exhaustive tissue categories, use a single count vector
per independent patient:

```python
from bayes_vpop.observations import validate_multinomial_counts, multinomial_patient_log_likelihood

counts = jnp.array([[12, 8, 30], [5, 10, 15]])
validate_multinomial_counts(counts)
probabilities = jnp.array([[.2, .3, .5], [.4, .2, .4]])  # virtual patients x categories
conditional = multinomial_patient_log_likelihood(counts, probabilities)
total = population_log_likelihood(conditional, weights=None)
```

Each row's sum supplies its denominator. Cells share their real patient's latent
parameters: evaluate the joint count vector before integrating over candidates.
Probabilities may also have shape `(P, V, K)`. An optional Boolean `(P,)` mask
omits whole records; partially missing categories need an explicit observation
model. Invalid probabilities return `-inf`; zero probabilities with zero counts
are supported. Add conditional log-likelihoods from linked modalities before
integration only when their conditional independence is justified. Repeated
regions, overlapping categories, or extra-multinomial variation require further
modeling.

### Grouped binary counts and donor heterogeneity

For binary counts from several regions of the same donor, preserve one row per
donor and one column per region. Use a Boolean mask to pad donors with fewer
regions. For CD8 composition, `counts` is CD8 and `totals` is CD4 + CD8; totals
are observed denominators, not the number of independent patients.

```python
from bayes_vpop.observations import (
    validate_binomial_counts, grouped_beta_binomial_patient_log_likelihood,
)

counts = jnp.array([[3, 8, 5], [12, 9, float("nan")]])
totals = jnp.array([[10, 20, 15], [20, 18, float("nan")]])
observed = jnp.array([[True, True, True], [True, True, False]])
validate_binomial_counts(counts, totals, observed)
p = jnp.array([.2, .5, .8])  # model-predicted mean fractions for three candidates
conditional = grouped_beta_binomial_patient_log_likelihood(
    counts, totals, p, concentration=20., observed=observed)
total = population_log_likelihood(conditional)  # conditional.shape == (2, 3)
```

Each region has a latent fraction drawn from `Beta(kappa*p, kappa*(1-p))`, then
binomial cell counts given that fraction. The likelihood integrates out region
fractions analytically and sums region log probabilities within each donor
**before** population integration. Regions are independent conditional on the
donor's mechanistic parameters and concentration; this does not model additional
spatial correlation or preferential ROI selection.

`concentration` accepts a scalar or a vector of length `P` (one per real donor).
`probabilities` accepts `(V,)` or `(P, V)`. A vector of donor concentrations works
with a noncentered NumPyro hierarchy in the callable passed to `make_model`:

```python
import numpyro
import numpyro.distributions as dist

# Inside the NumPyro model/likelihood callable. These priors are illustrative.
log_kappa_mean = numpyro.sample("log_kappa_mean", dist.Normal(jnp.log(20.), 1.))
if hierarchical:
    log_kappa_sd = numpyro.sample("log_kappa_sd", dist.HalfNormal(.5))
    offsets = numpyro.sample("kappa_offset", dist.Normal(0, 1).expand([P]).to_event(1))
    kappa = jnp.exp(log_kappa_mean + log_kappa_sd * offsets)
else:
    kappa = jnp.exp(log_kappa_mean)
conditional = grouped_beta_binomial_patient_log_likelihood(counts, totals, p, kappa, observed=observed)
```

Small `log_kappa_sd` shrinks donor concentrations toward a common value. The
hierarchy assumes these donor effects are independent of the mechanistic patient
parameters. With only three or four regions per donor, concentration and its
between-donor spread may remain prior-sensitive; compare shared and hierarchical
fits and check predictive ROI variation. The numerical observation helper assigns
no priors and does not force either model choice.

Observed counts/totals must be finite integers satisfying `0 <= count <= total`.
Missing regions and observed `(0, 0)` regions contribute zero. Probabilities must
be strictly between zero and one, and concentrations finite and positive;
invalid parameters reject the affected informative donor/candidate pair. Exact
probability endpoints are not implemented as degenerate beta limits. Use float64
for large cell totals or large concentrations and check numerical accuracy.

`PYTHONPATH=src python -m examples.pdac_counts` connects the evidence tables to
the grouped likelihood (34 ROIs, nine donors). Its `make_imc_model` accepts a
caller-supplied PDAC state predictor and supports shared or partially pooled
concentrations; see the [evidence guide](data/pdac-evidence/README.md#connecting-to-inference).

`PYTHONPATH=src python examples/grouped_counts.py --mode both` demonstrates both
models on the same synthetic nine-donor dataset with three or four ROIs per donor.
Use `--output output/grouped-counts` to save observations, settings and chain draws;
the output directory must be new. The example exposes prior scales and reports
sampling diagnostics; it does not establish repeated-simulation calibration or
candidate-bank convergence. Deterministic tests separately check the probability
law, grouped integration against quadrature, gradients and both model densities.
The full validation configuration also checks grouped-count integration across
bank sizes. Its deliberately demanding probes exposed inadequate candidate
support even in some 8,192- and 32,768-candidate cases; see the
[validation guide](validation/README.md). The small bank in this wiring example
is not a recommended production size.

Run `python examples/patient_records.py` for a small AIES/differential-evolution
example with eligibility. It is a wiring demonstration, not a convergence study.
Both AIES examples check the complementary-ensemble update before sampling.
The workspace's PyPI NumPyro 0.21.0 fails that check; use the paper's corrected
environment (commit `2fc2fa2924d319eeb5b9f2ffff35686441547a12`) with `PYTHONPATH=src`
to load this worktree's package. The numerical likelihood helpers do not depend
on that sampler fix.

### Mixed-evidence benchmark

`examples/mixed_evidence.py` reuses the companion paper's Kirschner–Panetta ODE,
trained emulator, population parameterization, and synthetic eligibility rule:

```sh
PYTHONPATH=src /path/to/bayes-vpop-paper/.venv/bin/python examples/mixed_evidence.py \
  --paper-root /path/to/bayes-vpop-paper \
  --output output/mixed-evidence \
  --patients 8192 --warmup 1000 --samples 2000
```

The paper checkout and emulator are read-only external inputs. The script generates
two disjoint studies from exact ODE simulations: untreated patient records and
adoptive-treatment aggregate means, both at day 15. Measurements are effector
and tumor cell counts on the `log10(1+state)` scale, with illustrative independent
Gaussian error SD 0.10. The IPD study uses the paper's synthetic probabilistic
enrollment rule; the aggregate study uses its complement to exercise different
selection conditions. This is a new synthetic experiment, not a paper reproduction.

The default uses direct weighted moments for aggregate means and 8,192-candidate
scrambled Sobol patient banks. In the completed four-chain NUTS benchmark,
increasing to 32,768 candidates changed posterior means by at most 0.035 posterior
SD and SDs by about 2.4%; all fits had maximum R-hat below 1.002 and no divergences
or tree-depth hits. This is a practical default for this benchmark, not a universal
integration guarantee. Check larger banks and independent scrambles for more
informative records or more restrictive eligibility.

With normalized eligibility weights `w`, predicted measurements
`y`, and independent patient measurement covariance `R`:

```python
from bayes_vpop.cohorts import weighted_mean_moments
from bayes_vpop.integration import gaussian_base_draws

base_draws = gaussian_base_draws(8192, dimension=8, seed=42)  # create once
mean, covariance = weighted_mean_moments(y, n=30, weights=w, observation_covariance=R)
# mean = sum_j w_j y_j
# covariance = (sum_j w_j (y_j - mean)(y_j - mean).T + R) / 30
```

These are exact moments for the finite weighted bank, assuming iid cohort members
and zero-mean independent measurement errors with common covariance `R`. They
preserve cross-measurement covariance and real cohort size without cohort
resampling. The candidate bank and Gaussian summary likelihood remain approximations.
Other summaries or nonlinear transforms of a cohort mean need their own treatment.
Invalid weight rows return NaN moments; likelihood callers must reject them.

Use `--aggregate-method bootstrap --bank-method random --bootstraps 256` to retain
the earlier benchmark path. Existing bootstrap likelihood APIs are unchanged.
Sobol banks require powers of two; doubling with the same seed preserves the
smaller bank as a prefix. Independent scrambles provide integration-error checks.

The benchmark fits all 16 population coordinates with AIES differential-evolution
moves, comparing IPD-only, aggregate-only, and combined evidence. Each fit uses
independent ensembles; combined fits also use a doubled bank and an independent
bank. Each proposal shares a virtual-patient bank across studies, with separate
eligibility weights. Base deviates stay fixed during fits, as do uniforms when
using the optional bootstrap path.
No study effects or omitted-direction correction are used.

Outputs include observations, posterior arrays indexed by ensemble/walker/iteration,
source hashes, emulator error on generated data patients, and a JSON report of
ensemble agreement, temporal drift, and bank sensitivity. Split R-hat and effective
sample size are calculated separately for each fixed walker index across independent
ensembles; interacting walkers are not pooled as independent chains. These checks
do not automatically establish convergence. Analytic Gaussian tests separately check likelihood
composition and the cohort-size dependence of biological and measurement variance.

To compare ordinary and Sobol banks at identical parameter points without MCMC:

```sh
PYTHONPATH=src /path/to/bayes-vpop-paper/.venv/bin/python examples/mixed_evidence.py \
  --paper-root /path/to/bayes-vpop-paper --output output/integration-audit \
  --integration-check --audit-posterior output/mixed-evidence/base_combined.npz
```

Omit `--audit-posterior` to use fixed local probes instead of saved posterior
points. The audit uses four seeds per method/size, two independent larger Sobol
references, and checks gradients against finite differences. It reports errors
in log-likelihood differences from a fixed anchor and the effective number of
candidates explaining each patient. This separates integration error from MCMC
error. It does not establish posterior-wide accuracy or NUTS performance.

To compare NUTS and corrected AIES on combined evidence, using exactly the saved
observations from an earlier benchmark:

```sh
PYTHONPATH=src /path/to/bayes-vpop-paper/.venv/bin/python examples/mixed_evidence.py \
  --paper-root /path/to/bayes-vpop-paper --output output/sampler-comparison \
  --compare-samplers --observations output/mixed-evidence/observations.npz \
  --patients 8192 --warmup 300 --samples 500 --nuts-chains 2
```

This uses float64, direct mean moments, and the same Sobol bank for both samplers,
then repeats with an independent bank. NUTS adapts a dense mass matrix; AIES uses
differential-evolution moves and the paper's sampler regression guard. Reports
include posterior agreement, divergences, tree-depth hits, diagnostics, and
estimated effective samples per second for posterior means. For AIES, the latter
uses time batches of ensemble averages to account for interacting walkers.
Runtime includes compilation and warmup; short runs and autocorrelation beyond
the batch length can make efficiency estimates unreliable.

## Reusable validation

`make test` runs the fast synthetic regression suite. `make validate` stages a
versioned snapshot and submits the full Rockfish CPU suite: fast tests, 32
prior-predictive recovery/calibration datasets against an analytic reference,
integration stress in 1, 2, 4, and 8 latent dimensions, and shared/hierarchical
grouped-count integration checks. Each run records seeds,
source hashes, observations, posterior draws, and explicit regression gates.
Submission success is not a validation verdict; the dependent report job produces
the final PASS/FAIL assessment and records failures without dropping replicates.

See [the validation guide](validation/README.md) for commands, scope, thresholds,
and how to add cases when introducing new inference machinery. Run fast tests on
routine changes and the full suite before accepting changes to inference behavior.

## Cohort integration and reduction

The recommended aggregate-mean path is `weighted_mean_moments`, also the default
in the mixed-evidence benchmark. With smooth eligibility and a differentiable
simulator, use NUTS and check both MCMC convergence and candidate-bank sensitivity.
Direct moments are exact for the finite bank; the Gaussian likelihood for a
cohort mean and the population integration remain approximations.

Current development is restricted to synthetic validation of the inference
machinery; real-data ingestion and calibration are deferred. The joint-observation
tests additionally compare linked Gaussian measurements and multinomial counts
against independent quadrature, including missing modalities and smooth selection.

The validation scripts cover three complementary checks:

- `hpc/bank-sensitivity-rockfish.sbatch`: four-chain NUTS fits at 2,048, 8,192,
  and 32,768 candidates, each with two independent Sobol scrambles and identical
  saved Kirschner–Panetta observations.
- `examples/validate_population.py recovery`: four nonzero population truths,
  comparing integrated and analytic Gaussian likelihoods under smooth selection.
  These are recovery smoke checks, not a coverage study.
- `examples/validate_population.py stress` and `counts`: linked-record integration
  under changing record length, measurement noise, and eligibility concentration;
  and logistic-normal multinomial population recovery with independent banks.

`hpc/population-validation-rockfish.sbatch` runs the recovery and observation checks
as a CPU array. `examples/summarize_population_validation.py` assembles their reports
with the bank-sensitivity results. Both Slurm scripts use the staged comparison
directory's environment and paper assets. Each output directory must be new.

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
