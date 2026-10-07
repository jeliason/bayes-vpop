"""Population integration of conditional patient-record log-likelihoods."""

import jax.numpy as jnp
from jax.scipy.special import logsumexp


def gaussian_base_draws(size, dimension, seed, method="sobol"):
    """Create a fixed standard-normal bank outside JIT.

    Scrambled Sobol banks require a power-of-two size. Reusing the seed at a
    larger size preserves the smaller bank as a prefix. Independent seeds give
    independent scrambles for integration-error checks. `random` gives ordinary
    pseudorandom normal draws. Neither method adds inferred coordinates.
    """
    import numpy as np
    from scipy.special import ndtri
    from scipy.stats import qmc

    if not isinstance(size, (int, np.integer)) or size < 1:
        raise ValueError("size must be a positive integer")
    if not isinstance(dimension, (int, np.integer)) or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    if method == "random":
        return np.random.default_rng(seed).normal(size=(size, dimension))
    if method != "sobol":
        raise ValueError("method must be 'sobol' or 'random'")
    if size & (size - 1):
        raise ValueError("Sobol bank size must be a power of two")
    uniforms = qmc.Sobol(d=dimension, scramble=True, seed=seed).random_base2(int(size).bit_length() - 1)
    # Protect the inverse CDF from the rare exact endpoint, without discarding points.
    eps = np.finfo(uniforms.dtype).eps
    return ndtri(np.clip(uniforms, eps, 1 - eps))


def normalized_log_weights(weights):
    """Normalize nonnegative candidate weights along the final axis.

    Accepts shape (V,) or (P, V), including Boolean eligibility masks, and
    returns the same shape in log space. Exponentiate for ordinary weights
    used in population predictions or diagnostics. These are integration
    weights, not posterior patient-matching probabilities.

    Zero weights become -inf. A row with invalid weights or no positive mass
    becomes entirely -inf (zero mass after exponentiation); callers must treat
    it as an invalid conditional population, not a normalized distribution.
    """
    weights = jnp.asarray(weights)
    weights = weights.astype(jnp.result_type(weights, 1.0))
    if weights.ndim not in (1, 2) or 0 in weights.shape:
        raise ValueError("weights must have nonempty shape (V,) or (P, V)")
    valid = jnp.isfinite(weights) & (weights >= 0)
    positive = valid & (weights > 0)
    log_weights = jnp.where(positive, jnp.log(jnp.where(positive, weights, 1.0)), -jnp.inf)
    valid_row = jnp.all(valid, axis=-1, keepdims=True) & jnp.any(positive, axis=-1, keepdims=True)
    # Avoid -inf - -inf for empty eligibility masks.
    normalizer = logsumexp(log_weights, axis=-1, keepdims=True)
    return jnp.where(valid_row, log_weights - jnp.where(valid_row, normalizer, 0.0), -jnp.inf)


def marginal_patient_log_likelihood(log_likelihood, weights=None):
    """Return one marginal log-likelihood per real patient.

    `log_likelihood` has shape (real patients, virtual patients), with each entry
    already combining a complete patient record. Nonnegative finite `weights`
    have shape (virtual patients,) or (real patients, virtual patients). They
    are normalized separately for each real patient; None means equal weights.
    Boolean eligibility masks are accepted. For unequal integration weights,
    the caller multiplies by eligibility before passing them here.

    Zero-weight candidates are excluded. An invalid weight, zero total mass,
    or NaN/+inf likelihood at positive weight returns -inf for that row.
    Zero eligible mass is a numerical failure to evaluate the conditional
    population, not proof that its true eligibility probability is zero.
    Fixed integration draws define an approximate, deterministic likelihood.
    """
    log_likelihood = jnp.asarray(log_likelihood)
    log_likelihood = log_likelihood.astype(jnp.result_type(log_likelihood, 1.0))
    if log_likelihood.ndim != 2 or 0 in log_likelihood.shape:
        raise ValueError("log_likelihood must have nonempty shape (P, V)")
    if weights is None:
        weights = jnp.ones(log_likelihood.shape[-1], dtype=log_likelihood.dtype)
    weights = jnp.asarray(weights, dtype=log_likelihood.dtype)
    if weights.shape not in (log_likelihood.shape, (log_likelihood.shape[-1],)):
        raise ValueError("weights must have shape (V,) or (P, V)")
    log_weights = normalized_log_weights(weights)
    positive = jnp.isfinite(log_weights)
    valid_likelihood = ~jnp.isnan(log_likelihood) & ~jnp.isposinf(log_likelihood)
    terms = log_weights + jnp.where(positive & valid_likelihood, log_likelihood, -jnp.inf)
    valid_row = jnp.all(~positive | valid_likelihood, axis=1)
    result = logsumexp(terms, axis=1)
    return jnp.where(valid_row, result, -jnp.inf)


def population_log_likelihood(log_likelihood, weights=None):
    """Sum marginal log-likelihoods for independent real patients; excludes priors."""
    return jnp.sum(marginal_patient_log_likelihood(log_likelihood, weights))
