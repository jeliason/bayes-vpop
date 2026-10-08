# Default synthetic inference validation

This is the reusable test suite for changes to likelihoods, population integration,
eligibility, priors, and sampling. It uses generated data and analytic references;
no clinical datasets or paper assets are required.

## Run it

```sh
make test       # fast CPU regression tests; returns nonzero on failure
make validate   # stage a snapshot and submit the full CPU suite to Rockfish
```

`make test` runs unittest discovery, so new `tests/test_*.py` files are included
automatically. It covers observation probabilities, missingness, linked modalities,
integration, cohort size, gradients, synthetic reference calculations, and the
validation runner itself. Run it for every inference change.

`make validate` submits fast tests first, then an array of synthetic inference and
stress cases, then an automatic assessment job. Eight array tasks can run
concurrently. Run this tier before accepting changes to inference behavior;
documentation-only edits do not need the expensive suite. Submission returning
success means jobs were submitted, not that scientific validation passed. The
assessment job exits nonzero if a gate fails or task reports are missing.

The default remote environment is the existing Rockfish CPU environment used in
this worktree. Override `VPOP_HOST`, `VPOP_REMOTE_PARENT`, and `VPOP_REMOTE_PYTHON`
to use another staged environment; `PYTHON` selects the local Python for Make.
The Slurm account and partition are declared in the two `hpc/regression*` /
`hpc/submit-regression.sh` scripts. This is a runnable developer workflow, not an
installed Git hook or CI service.

Each invocation creates a new `output/regression-*/` directory with configuration,
seeds, source hashes, a snapshot, and job IDs in `submission.txt`. Task reports,
generated observations, chain checkpoints, and final `results/SUMMARY.md` and
`results/report.json` are written in its corresponding remote directory. Retrieve
the results after the report job finishes. Never merge runs with different manifests.

## Default expensive suite

`default.json` is the versioned specification. Thresholds are fixed before each
run and captured in its manifest.

- **32 prior-predictive calibration datasets.** Each population truth is drawn
  from the inference prior. Independent random streams generate selected-Gaussian
  linked measurements and a separate aggregate mean, the candidate bank, and MCMC.
  Each dataset is fit with both analytic and integrated likelihoods using four
  NUTS chains, 500 warmup, 1,000 retained iterations, and 8,192 Sobol candidates.
- **Four integration stress tasks.** Latent patient dimensions 1, 2, 4, and 8;
  linked record lengths 1, 4, and 12; measurement SD 0.05, 0.20, and 0.50;
  eligibility widths 0.15 and 0.60. Two independent scrambles at each of 2,048,
  8,192, and 32,768 candidates are compared against an analytic selected-Gaussian
  likelihood at five population-parameter points. The resulting 432 cases
  distinguish record information from integration dimensionality.
- **Two grouped-count integration tasks.** Shared and donor-specific concentrations
  are checked against independent adaptive quadrature for a logistic-normal
  patient population. Nine donors have three or four ROIs each. Concentrations
  5, 20, and 80, denominators 50 and 300, and two independent Sobol banks at each
  of 512, 8,192, 32,768 and 131,072 candidates produce 96 cases at three population probes.
  Every 131,072-candidate case must have log-likelihood-ratio error <= 0.05;
  all cases must be finite. These are conditional integration checks with fixed
  donor concentrations, not calibration of the hierarchy's hyperparameters.

The first grouped-count audit required error <= 0.05 at 8,192 candidates and
failed in three shared-concentration cases (worst error 0.0912, as few as 3.6
effective candidates for one donor). At 32,768, one shared case still failed
(error 0.0537). The expanded configuration retains the smaller-bank cases and
increases the gated computational budget to 131,072,
keeping the same accuracy tolerance, observations, probes and seeds. This is a
bank-size correction, not evidence that 8,192 is sufficient for grouped counts.

Selection acts on every latent coordinate in the stress tests. Repeated
measurements of a coordinate share that patient's latent value. The stress
reference uses the full joint covariance, preserving patient linkage.

## Gates and their interpretation

Every calibration fit must have finite draws, maximum split R-hat <= 1.01,
minimum standard ESS >= 400, zero divergences, and zero tree-depth hits. Integrated
and analytic fits must agree within 0.15 reference posterior SD in their means
and 15% in posterior SD. Diagnostic failures are retained and reported; they are
not discarded to improve coverage estimates.

Coverage is checked at 50% and 90% for both population coordinates and both
likelihoods. Exact binomial tests use family-level alpha 0.01 across those eight
comparisons. Coverage confidence intervals are reported. Thirty-two datasets
provide a coarse regression screen with limited power, not precise calibration
assurance. This is prior-predictive interval calibration, not fixed-truth
frequentist coverage at every parameter value. Posterior CDF summaries are
descriptive; correlated MCMC samples are not treated as independent uniform ranks.

Stress cases report whether maximum absolute log-likelihood-ratio error exceeds
0.1. Concentrated high-dimensional cases are expected to expose limitations.
The regression gate requires finite evaluations and error <= 0.05 in predeclared
benign cases (dimensions <= 2, measurement SD 0.5, eligibility width 0.6, bank
size >= 8,192). A PASS does not certify all stress cases. Inspect the full stress
results whenever changing the integration method or choosing a bank size.

## Extending the suite

For a new observation family, add deterministic probability/support tests and
an independent analytic or quadrature reference under `tests/`. Check linked
and missing records where relevant. Add a recovery/stress task to `tasks()` and
the versioned configuration when the change introduces a new inference regime.
The default repeated calibration currently covers Gaussian mixed evidence;
multinomial probability/integration and linked Gaussian/count checks are in the
fast tier, with the earlier count-recovery example available separately.
Grouped beta-binomial support, gradients, missing ROIs, grouping and both
NumPyro model densities are also in the fast tier. The full suite includes
the grouped-count integration tasks above. `examples/grouped_counts.py` separately
demonstrates sampling shared and hierarchical concentration models on the same
few-ROI dataset; its illustrative priors and one dataset are not a coverage study.

Add new scientific acceptance criteria before collecting their outcomes. A failed
criterion calls for diagnosis; do not silently loosen it or substitute favorable
replicates. A new configuration produces a new manifest and run directory.
