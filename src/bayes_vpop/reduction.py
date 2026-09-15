"""Whitened sensitivity reduction of standardized population coordinates."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import block_diag

def rank_for_fraction(singular_values, fraction):
    energy = np.cumsum(np.asarray(singular_values) ** 2)
    return int(np.searchsorted(energy, fraction * energy[-1]) + 1)


def make_reduction(moments, dimension, fraction=.99):
    """Reduce a callable returning (mean, covariance) blocks at [z_mu, z_w]."""
    q0 = jnp.zeros(2 * dimension)
    blocks = moments(q0)
    covariance = block_diag(*[cov for _, cov in blocks])
    mean_vector = lambda q: jnp.concatenate([mean for mean, _ in moments(q)])
    jacobian = jax.jacrev(mean_vector)(q0)
    whitened = jnp.linalg.solve(jnp.linalg.cholesky(covariance), jacobian)
    _, s_mu, vt_mu = jnp.linalg.svd(whitened[:, :dimension], full_matrices=False)
    _, s_w, vt_w = jnp.linalg.svd(whitened[:, dimension:], full_matrices=False)
    k_mu = rank_for_fraction(s_mu, fraction)
    k_w = rank_for_fraction(s_w, fraction)
    b_mu, b_w = vt_mu[:k_mu].T, vt_w[:k_w].T
    p_mu = jnp.eye(dimension) - b_mu @ b_mu.T
    p_w = jnp.eye(dimension) - b_w @ b_w.T
    omitted = (jacobian[:, :dimension] @ p_mu @ jacobian[:, :dimension].T
               + jacobian[:, dimension:] @ p_w @ jacobian[:, dimension:].T)
    omitted = .5 * (omitted + omitted.T) + 1e-6 * jnp.eye(len(jacobian))
    return {"B_mu": b_mu, "B_w": b_w, "V_omit": omitted, "J": jacobian,
            "K_mu": k_mu, "K_w": k_w, "fraction": fraction}

