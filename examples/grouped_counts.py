"""Synthetic few-ROI example with shared or partially pooled concentrations.

Run: PYTHONPATH=src python examples/grouped_counts.py --mode hierarchical
Priors here are illustrative, not calibrated PDAC priors. No real data are fit.
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

from bayes_vpop import make_model
from bayes_vpop.integration import gaussian_base_draws, population_log_likelihood
from bayes_vpop.observations import (validate_binomial_counts,
                                   grouped_beta_binomial_patient_log_likelihood)


def make_count_model(counts, totals, predict_probabilities, dimension, mode='shared', *, observed=None,
                     log_kappa_center=np.log(20.), log_kappa_prior_sd=1.,
                     heterogeneity_prior_sd=.5):
    """Compose a probability callback with grouped counts and illustrative priors.

    predict_probabilities(z_mu, z_w) returns (V,) or (P, V) probabilities,
    using a fixed integration bank. Patient-specific predictions must follow
    the counts row order. Candidates have equal integration weights here.

    Hierarchical concentrations use a noncentered lognormal hierarchy. Its
    donor offsets are sampled nuisance parameters, not new virtual-patient
    draws: the same donor's concentration applies to every candidate and ROI.
    All choices of prior scale are explicit arguments. The hierarchy assumes
    donor heterogeneity is independent of the mechanistic patient parameters.
    """
    if mode not in {'shared', 'hierarchical'}:
        raise ValueError("mode must be 'shared' or 'hierarchical'")
    if (not np.isfinite(log_kappa_center) or not np.isfinite(log_kappa_prior_sd)
            or log_kappa_prior_sd <= 0 or not np.isfinite(heterogeneity_prior_sd)
            or heterogeneity_prior_sd <= 0):
        raise ValueError('prior center must be finite and prior scales finite and positive')
    validate_binomial_counts(counts, totals, observed)
    counts, totals = jnp.asarray(counts), jnp.asarray(totals)
    patients = counts.shape[0]

    def likelihood(z_mu, z_w):
        log_mean = numpyro.sample('log_kappa_mean', dist.Normal(log_kappa_center, log_kappa_prior_sd))
        if mode == 'hierarchical':
            log_sd = numpyro.sample('log_kappa_sd', dist.HalfNormal(heterogeneity_prior_sd))
            offsets = numpyro.sample('kappa_offset', dist.Normal(0, 1).expand([patients]).to_event(1))
            kappa = numpyro.deterministic('kappa', jnp.exp(log_mean + log_sd * offsets))
        else:
            kappa = numpyro.deterministic('kappa', jnp.exp(log_mean))
        p = predict_probabilities(z_mu, z_w)
        conditional = grouped_beta_binomial_patient_log_likelihood(counts, totals, p, kappa, observed=observed)
        return population_log_likelihood(conditional)

    return make_model(likelihood, dimension=dimension)


def make_grouped_model(counts, totals, base_draws, mode='shared', **kwargs):
    """Toy logistic-normal population, distinct from within-donor ROI variation."""
    base_draws = jnp.asarray(base_draws)
    if base_draws.ndim != 1 or base_draws.size == 0:
        raise ValueError('base_draws must be a nonempty fixed vector')

    def predict(z_mu, z_w):
        return jax.nn.sigmoid(.6*z_mu[0] + .6*jnp.exp(.35*z_w[0])*base_draws)

    return make_count_model(counts, totals, predict, 1, mode, **kwargs)


def synthetic_data(seed=42):
    """Nine donors with three or four ROIs, independent of integration draws."""
    rng = np.random.default_rng(seed)
    p = 1 / (1 + np.exp(-rng.normal(.2, .6, 9)))
    kappa = np.exp(rng.normal(np.log(20.), .5, 9))
    mask = np.ones((9, 4), dtype=bool)
    mask[::2, -1] = False
    totals = rng.integers(40, 300, size=mask.shape)
    region_p = rng.beta((p*kappa)[:, None], ((1-p)*kappa)[:, None], size=mask.shape)
    counts = rng.binomial(totals, region_p)
    return counts, totals, mask, dict(p=p, kappa=kappa)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['shared', 'hierarchical', 'both'], default='both')
    parser.add_argument('--warmup', type=int, default=500)
    parser.add_argument('--samples', type=int, default=1000)
    parser.add_argument('--chains', type=int, default=4)
    parser.add_argument('--bank-size', type=int, default=512)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--heterogeneity-prior-sd', type=float, default=.5)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if min(args.warmup, args.samples, args.chains) < 1:
        parser.error('warmup, samples and chains must be positive')
    jax.config.update('jax_enable_x64', True)
    counts, totals, observed, truth = synthetic_data(args.seed)
    bank = gaussian_base_draws(args.bank_size, 1, args.seed+1)[:, 0]
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        np.savez(args.output/'observations.npz', counts=counts, totals=totals,
                 observed=observed, **truth)
        (args.output/'settings.json').write_text(json.dumps({**vars(args), 'output': str(args.output)}, indent=2)+'\n')
    modes = ['shared', 'hierarchical'] if args.mode == 'both' else [args.mode]
    for index, mode in enumerate(modes):
        model = make_grouped_model(counts, totals, bank, mode, observed=observed,
                                   heterogeneity_prior_sd=args.heterogeneity_prior_sd)
        sampler = MCMC(NUTS(model, target_accept_prob=.9, max_tree_depth=9),
                       num_warmup=args.warmup, num_samples=args.samples, num_chains=args.chains,
                       chain_method='sequential', progress_bar=False)
        sampler.run(jax.random.PRNGKey(args.seed+10+index), extra_fields=('diverging', 'num_steps'))
        sampler.print_summary(exclude_deterministic=True)
        samples, extras = sampler.get_samples(group_by_chain=True), sampler.get_extra_fields(group_by_chain=True)
        print(mode, 'finite:', all(np.isfinite(x).all() for x in samples.values()),
              'divergences:', int(extras['diverging'].sum()),
              'tree-depth hits:', int((extras['num_steps'] >= 511).sum()), flush=True)
        if args.output:
            np.savez(args.output/f'{mode}.npz', **samples, **extras)
    print('This example demonstrates sampling; a short run does not establish calibration or bank convergence.')


if __name__ == '__main__':
    main()
