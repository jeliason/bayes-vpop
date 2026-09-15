"""Population margins, extracted from vpop's tested numerical expressions.

mu is log-median for positive parameters and logit-median for bounded ones;
apply_margins returns log natural parameters in both cases.
"""

import jax
import jax.numpy as jnp
import numpy as np

def apply_margins(mu, omega, zL, logit=None) -> jnp.ndarray:
    mu = jnp.asarray(mu)
    mu = mu if mu.ndim == 2 else mu[None, :]
    log_theta = mu + zL * omega[None, :]
    if logit is None:
        return log_theta
    logit = jnp.asarray(logit)
    log_theta_b = jax.nn.log_sigmoid(mu + zL * omega[None, :])
    return jnp.where(logit[None, :], log_theta_b, log_theta)

def logit_median_coords(mu_0, sd_1, logit):
    mu_0 = np.array(mu_0, dtype=float, copy=True)
    sd_1 = np.array(sd_1, dtype=float, copy=True)
    if logit is None:
        return (mu_0, sd_1)
    mask = np.asarray(logit, dtype=bool)
    if not mask.any():
        return (mu_0, sd_1)
    m = np.exp(mu_0[mask])
    if np.any(m >= 1.0):
        bad = int(np.argmax(m >= 1.0))
        raise ValueError(f'a logit-margin parameter has median exp(mu_0) = {m[bad]:.4g}, which is not inside (0, 1). The bound is a property of the parameter, so this is the marginal being wrong rather than something to clamp.')
    mu_0[mask] = np.log(m) - np.log1p(-m)
    sd_1[mask] = sd_1[mask] / (1.0 - m)
    return (mu_0, sd_1)
