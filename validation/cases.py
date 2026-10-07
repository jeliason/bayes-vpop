"""Analytic references and reproducible expensive validation cases."""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from numpyro.infer import MCMC, NUTS, init_to_uniform
from scipy.stats import multivariate_normal

from bayes_vpop import make_model
from bayes_vpop.cohorts import weighted_mean_moments
from bayes_vpop.integration import gaussian_base_draws, normalized_log_weights, population_log_likelihood
from bayes_vpop.observations import PatientRecords, gaussian_patient_log_likelihood
from examples.compare_mixed_samplers import difference, summarize
from examples.validate_population import analytic_records, gaussian_data, selected_moments


def posterior(loglik, config, seed, output):
    kernel = NUTS(make_model(lambda m, w: loglik(jnp.concatenate([m, w])), 1),
                  dense_mass=True, target_accept_prob=.9, max_tree_depth=9,
                  init_strategy=init_to_uniform(radius=.5))
    sampler = MCMC(kernel, num_warmup=config['warmup'], num_samples=config['samples'],
                   num_chains=1, progress_bar=False)
    draws, extras = [], []
    start = time.perf_counter()
    for chain in range(config['chains']):
        sampler.run(jax.random.PRNGKey(seed+chain), extra_fields=('diverging', 'num_steps'))
        s = sampler.get_samples()
        draws.append(np.concatenate([s['z_mu'], s['z_w']], axis=-1))
        extras.append({k: np.asarray(v) for k, v in sampler.get_extra_fields().items()})
        np.savez_compressed(output/f'chain_{chain}.npz', draws=draws[-1], **extras[-1])
        print(f'{output.name}: chain {chain+1}/{config["chains"]}', flush=True)
    draws = np.stack(draws)
    report = summarize(draws, time.perf_counter()-start, False)
    report.update(divergences=int(sum(e['diverging'].sum() for e in extras)),
                  tree_depth_hits=int(sum((e['num_steps'] >= 511).sum() for e in extras)))
    return draws, report


def calibration(config, replicate, output):
    seed = config['seed']+100*replicate
    # Independent streams for population truth, observations, bank, and MCMC.
    truth = np.random.default_rng(seed).normal(size=2)
    scale, width, n = config['measurement_sd'], config['eligibility_width'], config['cohort_n']
    y, aggregate = gaussian_data(truth, config['ipd_patients'], config['visits'], scale, width, seed+1, n)
    np.savez(output/'observations.npz', truth=truth, y=y, aggregate=aggregate,
             scale=scale, eligibility_width=width, cohort_n=n)
    y = jnp.asarray(y)
    records = PatientRecords(y, jnp.ones_like(y, dtype=bool))
    noise = jnp.asarray(gaussian_base_draws(config['bank_size'], 1, seed+2))[:, 0]

    def analytic(z):
        mean, variance = selected_moments(z, width)
        v = (variance+scale**2)/n
        return analytic_records(y, z, scale, width) - .5*(jnp.log(2*jnp.pi*v)+(aggregate-mean)**2/v)

    def integrated(z):
        latent = .4*z[0]+.3*jnp.exp(.35*z[1])*noise
        weight = jnp.exp(-.5*((latent-.25)/width)**2)
        prediction = jnp.broadcast_to(latent[:, None], (len(latent), y.shape[1]))
        conditional = gaussian_patient_log_likelihood(records, prediction, scale)
        mean, covariance = weighted_mean_moments(latent[:, None], n, weight, jnp.array([[scale**2]]))
        v = covariance[0, 0]
        return population_log_likelihood(conditional, weight)-.5*(jnp.log(2*jnp.pi*v)+(aggregate-mean[0])**2/v)

    report = dict(kind='calibration', replicate=replicate, truth=truth.tolist(), fits={})
    for name, ll, offset in [('analytic', analytic, 10), ('integrated', integrated, 20)]:
        folder = output/name
        folder.mkdir()
        draws, fit = posterior(ll, config, seed+offset, folder)
        pooled = draws.reshape(-1, 2)
        fit['coverage'] = {}
        for probability in [.5, .9]:
            interval = np.quantile(pooled, [(1-probability)/2, (1+probability)/2], axis=0)
            fit['coverage'][str(probability)] = ((interval[0] <= truth) & (truth <= interval[1])).tolist()
        # Descriptive only: correlated posterior draws do not give independent
        # discrete uniform ranks. Coverage gates below operate across datasets.
        fit['posterior_cdf_at_truth'] = np.mean(pooled < truth, axis=0).tolist()
        report['fits'][name] = fit
        (output/f'{name}.json').write_text(json.dumps(fit, indent=2)+'\n')
    report['agreement'] = difference(report['fits']['analytic'], report['fits']['integrated'])
    return report


def selected_multivariate(z, width, dimension):
    """Independent Gaussian coordinates selected by a Gaussian enrollment rule."""
    mu, variance = .4*z[0], (.3*np.exp(.35*z[1]))**2
    center = np.linspace(.25, -.25, dimension)
    v = 1/(1/variance+1/width**2)
    return v*(mu/variance+center/width**2), v


def reference_loglik(y, z, scale, width, dimension):
    mean, variance = selected_multivariate(z, width, dimension)
    index = np.arange(y.shape[1]) % dimension
    covariance = variance*(index[:, None] == index[None, :])+scale**2*np.eye(len(index))
    return float(np.sum(multivariate_normal.logpdf(y, mean[index], covariance)))


@jax.jit
def stress_evaluate(z, noise, y, scale, width):
    dimension = noise.shape[1]
    latent = .4*z[0]+.3*jnp.exp(.35*z[1])*noise
    center = jnp.linspace(.25, -.25, dimension)
    weight = jnp.exp(-.5*jnp.sum(((latent-center)/width)**2, axis=1))
    prediction = latent[:, jnp.arange(y.shape[1]) % dimension]
    conditional = gaussian_patient_log_likelihood(PatientRecords(y, jnp.ones_like(y, dtype=bool)), prediction, scale)
    terms = conditional+normalized_log_weights(weight)
    terms -= jax.scipy.special.logsumexp(terms, axis=1, keepdims=True)
    support = jnp.exp(-jax.scipy.special.logsumexp(2*terms, axis=1))
    return population_log_likelihood(conditional, weight), jnp.min(support)


def stress(config, dimension, output):
    truth = np.array([.6, -.4])
    points = np.array([truth, [0., 0.], [-1., 1.], [1., -1.], [.9, .2]])
    rows, datasets = [], {}
    case = 0
    for visits in config['stress_visits']:
        for scale in config['stress_measurement_sd']:
            for width in config['stress_eligibility_width']:
                rng = np.random.default_rng(config['seed']+50000+case+100*dimension)
                mean, variance = selected_multivariate(truth, width, dimension)
                latent = rng.normal(size=(8, dimension))*np.sqrt(variance)+mean
                y = latent[:, np.arange(visits) % dimension]+rng.normal(0, scale, (8, visits))
                datasets[f'y_{case}'] = y
                reference = np.array([reference_loglik(y, z, scale, width, dimension) for z in points])
                for size in config['stress_bank_sizes']:
                    for scramble in range(config['stress_scrambles']):
                        noise = gaussian_base_draws(size, dimension, config['seed']+60000+scramble)
                        result = np.asarray([stress_evaluate(jnp.asarray(z), jnp.asarray(noise), jnp.asarray(y),
                                                            jnp.asarray(scale), jnp.asarray(width)) for z in points])
                        error = (result[:, 0]-result[0, 0])-(reference-reference[0])
                        max_error = float(np.max(np.abs(error)))
                        rows.append(dict(case=case, dimension=dimension, visits=visits, measurement_sd=scale,
                                         eligibility_width=width, candidates=size, scramble=scramble,
                                         max_log_ratio_error=max_error, min_effective_candidates=float(result[:, 1].min()),
                                         adequate=bool(np.isfinite(max_error) and max_error <= config['gates']['stress_adequacy_log_ratio_error']),
                                         benign=bool(dimension <= 2 and scale == .5 and width == .6 and size >= 8192)))
                print(f'dimension={dimension} visits={visits} sd={scale} eligibility={width}', flush=True)
                case += 1
    np.savez_compressed(output/'observations.npz', points=points, **datasets)
    return dict(kind='stress', dimension=dimension, rows=rows,
                interpretation='Fixed-point stress with Gaussian selection in every latent dimension. Hard cases characterize limits, not a universal pass requirement.')
