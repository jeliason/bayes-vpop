"""Analytic recovery, IPD integration stress, and multinomial recovery checks.

Run inference on a compute node. Gaussian selection is a Gaussian enrollment
probability, giving an analytic selected population and joint record density.
This isolates integration from emulator error and imperfect identifiability.
"""

import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from numpyro.infer import MCMC, NUTS, init_to_uniform
from scipy.special import expit

from bayes_vpop import make_model
from bayes_vpop.cohorts import weighted_mean_moments
from bayes_vpop.integration import gaussian_base_draws, normalized_log_weights, population_log_likelihood
from bayes_vpop.observations import (patient_records, gaussian_patient_log_likelihood,
                                   multinomial_records, multinomial_patient_log_likelihood)
if __package__:
    from .compare_mixed_samplers import summarize, difference
else:
    from compare_mixed_samplers import summarize, difference


def selected_moments(z, width):
    mu, variance = .4*z[0], (.3*jnp.exp(.35*z[1]))**2
    selected_variance = 1 / (1 / variance + 1 / width**2)
    return selected_variance * (mu / variance + .25 / width**2), selected_variance


def analytic_records(y, z, scale, width):
    mean, variance = selected_moments(z, width)
    k = y.shape[1]
    residual = jnp.sum((y - y.mean(axis=1, keepdims=True))**2, axis=1)
    return -.5 * jnp.sum(k*jnp.log(2*jnp.pi) + (k-1)*jnp.log(scale**2)
                        + jnp.log(scale**2+k*variance) + residual/scale**2
                        + k*(y.mean(axis=1)-mean)**2/(scale**2+k*variance))


def gaussian_data(z, patients, visits, scale, width, seed, cohort_n=40):
    rng = np.random.default_rng(seed)
    mean, variance = map(float, selected_moments(jnp.asarray(z), width))
    latent = rng.normal(mean, np.sqrt(variance), patients)
    y = latent[:, None] + rng.normal(0, scale, (patients, visits))
    aggregate = rng.normal(mean, np.sqrt(variance + scale**2), cohort_n).mean()
    return y, float(aggregate)


def candidate_records(z, noise, y, scale, width):
    latent = .4*z[0] + .3*jnp.exp(.35*z[1])*noise[:, 0]
    weights = jnp.exp(-.5*((latent-.25)/width)**2)
    prediction = jnp.broadcast_to(latent[:, None], (len(latent), y.shape[1]))
    conditional = gaussian_patient_log_likelihood(patient_records_from_arrays(y), prediction, scale)
    return conditional, latent, weights


def patient_records_from_arrays(y):
    # Data were validated outside JIT; this wrapper contains no host conversions.
    from bayes_vpop.observations import PatientRecords
    return PatientRecords(y, jnp.ones_like(y, dtype=bool))


def fit(loglik, output, seed, warmup, samples):
    kernel = NUTS(make_model(lambda m, w: loglik(jnp.concatenate([m, w])), 1),
                  dense_mass=True, target_accept_prob=.9, max_tree_depth=9,
                  init_strategy=init_to_uniform(radius=.5))
    sampler = MCMC(kernel, num_warmup=warmup, num_samples=samples,
                   num_chains=1, progress_bar=False)
    draws, extras = [], []
    start = time.perf_counter()
    for chain in range(4):
        sampler.run(jax.random.PRNGKey(seed+chain), extra_fields=('diverging', 'num_steps'))
        s = sampler.get_samples()
        draws.append(np.concatenate([np.asarray(s['z_mu']), np.asarray(s['z_w'])], axis=-1))
        extras.append(sampler.get_extra_fields())
    draws = np.stack(draws)
    seconds = time.perf_counter()-start
    np.savez_compressed(output, draws=draws)
    result = summarize(draws, seconds, False)
    result['divergences'] = int(sum(np.asarray(e['diverging']).sum() for e in extras))
    result['tree_depth_hits'] = int(sum((np.asarray(e['num_steps']) >= 511).sum() for e in extras))
    return result


def recovery(args):
    truths = [[.6, -.4], [-.8, .7], [.3, .5], [-.4, -.6]]
    truth = np.asarray(truths[args.replicate])
    scale, width, cohort_n = .2, .6, 40
    y, aggregate = gaussian_data(truth, 64, 3, scale, width, 700+args.replicate, cohort_n)
    y = patient_records(y).values
    noise = jnp.asarray(gaussian_base_draws(8192, 1, 900+args.replicate))
    np.savez(args.output/'observations.npz', y=y, aggregate=aggregate, truth=truth,
             measurement_sd=scale, eligibility_width=width, aggregate_n=cohort_n)

    def analytic(z):
        mean, variance = selected_moments(z, width)
        v = (variance+scale**2)/cohort_n
        return analytic_records(y, z, scale, width) - .5*(jnp.log(2*jnp.pi*v)+(aggregate-mean)**2/v)

    def integrated(z):
        conditional, latent, weights = candidate_records(z, noise, y, scale, width)
        mean, covariance = weighted_mean_moments(latent[:, None], cohort_n, weights, jnp.array([[scale**2]]))
        v = covariance[0, 0]
        return population_log_likelihood(conditional, weights) - .5*(jnp.log(2*jnp.pi*v)+(aggregate-mean[0])**2/v)

    report = {'truth': truth.tolist(), 'kind': 'gaussian_recovery', 'fits': {}}
    for name, ll in [('analytic', analytic), ('integrated', integrated)]:
        r = fit(ll, args.output/f'{name}.npz', 1200+args.replicate*10, args.warmup, args.samples)
        interval = np.asarray(r['interval_90'])
        r['truth_in_90_interval'] = ((interval[0] <= truth) & (truth <= interval[1])).tolist()
        report['fits'][name] = r
        print(name, r['split_rhat_max'], r['truth_in_90_interval'], flush=True)
    report['integration_agreement'] = difference(report['fits']['analytic'], report['fits']['integrated'])
    report['interpretation'] = 'Four fixed-truth recovery examples are smoke checks, not a coverage calibration study.'
    return report


def stress(args):
    truth = np.array([.6, -.4])
    points = np.array([truth, [0., 0.], [-1., 1.], [1., -1.], [.9, .2]])
    rows = []
    for visits in [1, 4, 12]:
        for scale in [.05, .2]:
            for width in [.15, .6]:
                y, _ = gaussian_data(truth, 8, visits, scale, width, 100+visits)
                y = patient_records(y).values
                reference = np.array([analytic_records(y, jnp.asarray(z), scale, width) for z in points])

                @jax.jit
                def evaluate(z, noise):
                    conditional, _, weights = candidate_records(z, noise, y, scale, width)
                    terms = conditional + normalized_log_weights(weights)
                    terms -= jax.scipy.special.logsumexp(terms, axis=1, keepdims=True)
                    support = jnp.exp(-jax.scipy.special.logsumexp(2*terms, axis=1))
                    return population_log_likelihood(conditional, weights), jnp.min(support)

                for size in [2048, 8192, 32768]:
                    for seed in [41, 42]:
                        noise = jnp.asarray(gaussian_base_draws(size, 1, seed))
                        results = np.asarray([evaluate(jnp.asarray(z), noise) for z in points])
                        error = (results[:, 0]-results[0, 0])-(reference-reference[0])
                        rows.append(dict(visits=visits, measurement_sd=scale, eligibility_width=width,
                                         candidates=size, seed=seed, delta_loglik_rmse=float(np.sqrt(np.mean(error[1:]**2))),
                                         max_abs_delta_loglik_error=float(np.max(np.abs(error))),
                                         min_effective_candidates=float(results[:, 1].min())))
                print(f'stress: visits={visits}, sd={scale}, eligibility width={width}', flush=True)
    return {'kind': 'ipd_stress', 'rows': rows,
            'interpretation': 'Analytic selected-Gaussian reference; one latent dimension, five fixed parameter points. Does not certify the eight-dimensional emulator bank.'}


def counts_recovery(args):
    rng = np.random.default_rng(721)
    truth = np.array([.7, -.3])
    latent = rng.normal(.4*truth[0], .3*np.exp(.35*truth[1]), 100)
    totals = rng.integers(30, 101, len(latent))
    positive = rng.binomial(totals, expit(latent))
    records = multinomial_records(np.column_stack([positive, totals-positive]))
    np.savez(args.output/'observations.npz', counts=records.counts, truth=truth)
    report = {'kind': 'multinomial_recovery', 'truth': truth.tolist(), 'fits': {}}
    # Independent scrambles; multinomial observations are exact conditional on
    # probabilities, but population integration remains numerical.
    for name, seed in [('base', 43), ('independent', 44)]:
        noise = jnp.asarray(gaussian_base_draws(8192, 1, seed))[:, 0]
        def ll(z):
            p = jax.nn.sigmoid(.4*z[0]+.3*jnp.exp(.35*z[1])*noise)
            return population_log_likelihood(multinomial_patient_log_likelihood(records, jnp.stack([p, 1-p], axis=1)))
        result = fit(ll, args.output/f'{name}.npz', 1400, args.warmup, args.samples)
        interval = np.asarray(result['interval_90'])
        result['truth_in_90_interval'] = ((interval[0] <= truth) & (truth <= interval[1])).tolist()
        report['fits'][name] = result
        print(name, result['split_rhat_max'], result['truth_in_90_interval'], flush=True)
    report['bank_agreement'] = difference(report['fits']['base'], report['fits']['independent'])
    report['interpretation'] = 'One logistic-normal population with two exhaustive categories; not a tissue hierarchy or coverage study.'
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=['recovery', 'stress', 'counts'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replicate', type=int, choices=range(4), default=0)
    parser.add_argument('--warmup', type=int, default=500)
    parser.add_argument('--samples', type=int, default=1000)
    args = parser.parse_args()
    if args.warmup < 1 or args.samples < 100:
        parser.error('Use positive warmup and at least 100 retained samples.')
    jax.config.update('jax_enable_x64', True)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'recovery': recovery, 'stress': stress, 'counts': counts_recovery}[args.kind](args)
    report['settings'] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
