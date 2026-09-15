"""Mixture training design; returns natural parameters and component indices.

Arrays describe the population prior; file formats and parameter names belong
to the caller. Rows after n_design form the independent scoring block.
"""

import numpy as np

POOL_TAU_S = .50
N_COMPONENTS = 32
MU_SCALE = .25

def training_pool(mu_0, L_sigma_1, omega_0, L_R, *, logit=None, n_design: int, n_score: int=0, seed: int=0, n_components: int=N_COMPONENTS, mu_scale: float=MU_SCALE, pool_tau_s: float=POOL_TAU_S):
    from .population import apply_margins
    mu_0, L_sigma_1, omega_0, L_R = [np.asarray(a, dtype=float) for a in (mu_0, L_sigma_1, omega_0, L_R)]
    P = len(mu_0)
    for value, shape in [(mu_0, (P,)), (omega_0, (P,)), (L_sigma_1, (P, P)), (L_R, (P, P))]:
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError('Prior arrays have incompatible shapes or nonfinite values')
    if P == 0 or np.any(omega_0 <= 0) or n_score < 0:
        raise ValueError('Use a nonempty prior, positive widths, and nonnegative scoring size')
    if logit is not None:
        logit = np.asarray(logit, dtype=bool)
        if logit.shape != (P,):
            raise ValueError('logit must have one entry per parameter')
    n_rows = n_design + n_score
    if n_design <= 0:
        raise ValueError('n_design must be positive')
    if n_components < 1:
        raise ValueError('n_components must be at least 1; component 0 is the operating point and is what makes the design cover it')
    mix_seed, z_seed, score_seed = np.random.SeedSequence(seed).spawn(3)
    mix = np.random.default_rng(mix_seed)
    centres = mu_0[None, :] + mu_scale * (mix.standard_normal((n_components, P)) @ L_sigma_1.T)
    widths = np.exp(pool_tau_s * mix.standard_normal(n_components))
    centres[0] = mu_0
    widths[0] = 1.0
    component = np.arange(n_rows) % n_components
    if n_score and n_components > 1:
        tail = np.arange(n_design, n_rows)
        half = n_design + n_score // 2
        component[tail] = np.where(tail < half, 0, tail % max(n_components - 1, 1) + 1)
    z = np.random.default_rng(z_seed).standard_normal((n_design, P))
    if n_score:
        z = np.concatenate([z, np.random.default_rng(score_seed).standard_normal((n_score, P))])
    zL = z @ L_R.T
    theta = np.asarray(np.exp(apply_margins(centres[component], omega_0, zL * widths[component][:, None], logit)), dtype=float)
    if not np.isfinite(theta).all():
        raise RuntimeError('the pool holds non-finite parameter values')
    if (theta <= 0).any():
        raise RuntimeError('the pool holds non-positive parameter values')
    if logit is not None:
        over = theta[:, logit] >= 1.0
        if over.any():
            bad = np.flatnonzero(logit)
            raise RuntimeError(f'a bounded-margin parameter left its bound ({bad[int(np.argmax(over.any(axis=0)))]}). The margin cannot do that, so the mask and omega are out of step with the fit.')
    return theta, component
