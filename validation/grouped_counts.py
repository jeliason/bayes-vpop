"""Fixed-point population integration audit for few-ROI beta-binomial records."""
import json
import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad
from scipy.special import expit, logsumexp
from scipy.stats import betabinom, norm

from bayes_vpop.integration import gaussian_base_draws, population_log_likelihood
from bayes_vpop.observations import validate_binomial_counts, grouped_beta_binomial_patient_log_likelihood


def stress(config, mode, output):
    settings = config['grouped_counts']
    seed = config['seed'] + 70000 + (1000 if mode == 'hierarchical' else 0)
    rng = np.random.default_rng(seed)
    mask = np.ones((9, 4), dtype=bool)
    mask[::2, -1] = False
    p_truth = expit(rng.normal(.2, .6, 9))
    offsets = np.linspace(-1., 1., 9)
    probes = np.array([[-1., 0.], [0., 0.], [1., .5]])
    rows, datasets = [], []

    @jax.jit
    def evaluate(counts, totals, observed, bank, kappa, z):
        p = jax.nn.sigmoid(.6*z[0]+.6*jnp.exp(.35*z[1])*bank)
        ll = grouped_beta_binomial_patient_log_likelihood(counts, totals, p, kappa, observed=observed)
        return population_log_likelihood(ll), ll

    for concentration in settings['concentrations']:
        kappa = np.full(9, float(concentration))
        if mode == 'hierarchical':
            kappa *= np.exp(.5*offsets)
        for total in settings['totals']:
            totals = np.full((9, 4), total)
            q = rng.beta((p_truth*kappa)[:, None], ((1-p_truth)*kappa)[:, None], size=totals.shape)
            counts = rng.binomial(totals, q)
            validate_binomial_counts(counts, totals, mask)
            datasets.append(dict(concentration=concentration, totals=totals.tolist(), counts=counts.tolist(),
                                 observed=mask.tolist(), kappa=kappa.tolist()))
            references = []
            for z in probes:
                value = 0.
                for i in range(9):
                    def log_integrand(t):
                        p = expit(.6*z[0]+.6*np.exp(.35*z[1])*t)
                        if not 0 < p < 1:
                            return -np.inf
                        ll = betabinom.logpmf(counts[i, mask[i]], totals[i, mask[i]], kappa[i]*p, kappa[i]*(1-p)).sum()
                        return ll + norm.logpdf(t)
                    # A full donor record can have a tiny probability. Scale
                    # before quadrature so an absolute tolerance cannot accept
                    # an unresolved integral merely because it is close to zero.
                    shift = max(log_integrand(t) for t in np.linspace(-12, 12, 97))
                    integral, error = quad(lambda t: np.exp(log_integrand(t)-shift), -12, 12,
                                           epsabs=1e-12, epsrel=1e-10, limit=200)
                    if integral <= 0 or not np.isfinite(integral) or error > 1e-6*integral:
                        raise ValueError(f'Unresolved grouped-count quadrature: mode={mode}, kappa={kappa[i]}, '
                                         f'total={total}, donor={i}, probe={z}, value={integral}, error={error}')
                    value += np.log(integral)+shift
                references.append(value)
            reference_ratios = np.asarray(references)-references[0]
            for size in settings['bank_sizes']:
                for scramble in range(settings['scrambles']):
                    bank = gaussian_base_draws(size, 1, seed+100+scramble)[:, 0]
                    values, ess = [], []
                    for z in probes:
                        value, ll = evaluate(counts, totals, mask, bank, kappa, z)
                        values.append(float(value))
                        ll = np.asarray(ll)
                        ess.append(float(np.exp(2*logsumexp(ll, axis=1)-logsumexp(2*ll, axis=1)).min()))
                    error = float(np.max(np.abs(np.asarray(values)-values[0]-reference_ratios)))
                    rows.append(dict(mode=mode, concentration=concentration, total=total,
                                     bank_size=size, scramble=scramble, max_log_ratio_error=error,
                                     min_effective_candidates=min(ess),
                                     benign=size >= settings['gated_bank_size'],
                                     adequate=error <= config['gates']['stress_adequacy_log_ratio_error']))
    (output/'observations.json').write_text(json.dumps(dict(probes=probes.tolist(), datasets=datasets), indent=2)+'\n')
    return dict(kind='grouped_counts', mode=mode, rows=rows)
