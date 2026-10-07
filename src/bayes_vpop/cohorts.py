"""Transformed cohort summaries, eligibility weighting, and joint likelihood.

Cohorts specify n, statistics (observable/type/transform), and
observed_stats_transformed. Inputs and random-number banks belong to the caller.
"""

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from jax.scipy.linalg import block_diag
from .integration import normalized_log_weights

COV_JITTER = 1e-6
ORDER_STATS = {"median", "quantile", "iqr"}


def weighted_mean_moments(y, n, weights=None, observation_covariance=None):
    """Mean and covariance of an iid cohort mean from a weighted candidate bank.

    `y` has shape (V, K), weights have shape (V,), and `n` is the positive
    integer REAL cohort size. Observation covariance (K, K) describes independent,
    zero-mean patient measurement noise on this same scale. Returned covariance
    is (weighted population covariance + observation covariance) / n.

    These are exact moments of the finite candidate distribution: no bootstrap,
    sample-covariance correction, or division by an effective candidate count.
    A Gaussian likelihood using these moments is still an approximation. This
    does not apply to arbitrary summaries or transforms of the cohort mean.
    Caller-supplied observation covariance must be symmetric positive semidefinite.
    Invalid weights or positive-weight nonfinite outputs return NaN moments.
    """
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer cohort size")
    y = jnp.asarray(y)
    if y.ndim != 2 or 0 in y.shape:
        raise ValueError("y must have nonempty shape (V, K)")
    weights = jnp.ones(y.shape[0]) if weights is None else jnp.asarray(weights)
    if weights.shape != (y.shape[0],):
        raise ValueError("weights must have shape (V,)")
    log_weights = normalized_log_weights(weights)
    w = jnp.exp(log_weights)
    active = jnp.isfinite(log_weights)
    finite = jnp.all(jnp.isfinite(y), axis=1)
    valid = jnp.any(active) & jnp.all(~active | finite)
    safe_y = jnp.where((active & finite)[:, None], y, 0.)
    mean = jnp.sum(w[:, None] * safe_y, axis=0)
    centered = safe_y - mean
    covariance = (centered.T * w) @ centered
    if observation_covariance is not None:
        observation_covariance = jnp.asarray(observation_covariance)
        if observation_covariance.shape != (y.shape[1], y.shape[1]):
            raise ValueError("observation_covariance must have shape (K, K)")
        covariance = covariance + observation_covariance
    return jnp.where(valid, mean, jnp.nan), jnp.where(valid, covariance / n, jnp.nan)


def weighted_resample_indices(weights, uniforms):
    """Map fixed uniforms to draws from normalized patient weights."""
    total = jnp.maximum(jnp.sum(weights), jnp.finfo(weights.dtype).tiny)
    indices = jnp.searchsorted(
        jnp.cumsum(weights), uniforms * total, side="right"
    )
    return jnp.minimum(indices, weights.size - 1)


def sorted_quantile(x, q):
	dtype = np.dtype(x.dtype)
	rank = np.asarray(q, dtype=dtype) * np.asarray(x.shape[1] - 1, dtype=dtype)
	lo = int(rank)
	hi = min(lo + 1, x.shape[1] - 1)
	weight = rank - lo
	return (1 - weight) * x[:, lo] + weight * x[:, hi]


def presort_population(y, data):
    observables = sorted({
        s["observable"]
        for d in data for s in d["statistics"]
        if s["type"] in ORDER_STATS
    })

    out = {}
    for j in observables:
        order = jnp.argsort(y[:, j])
        rank = jnp.zeros(len(y), dtype=order.dtype).at[order].set(
            jnp.arange(len(y), dtype=order.dtype)
        )
        out[j] = y[order, j], rank
    return out


def apply_statistics(y, idx, statistics, presorted):
    """
    y: (N, M), idx: (B, n)
    returns: (B, K) # total number of statistics K for a given cohort
    """
    cols = []
    sorted_values = {}

    for s in statistics:
        # Values for this observable: (B, n)
        observable = s["observable"]
        x = y[idx, observable]

        if s["type"] in ORDER_STATS:
            if observable not in sorted_values:
                values, rank = presorted[observable]
                sorted_values[observable] = values[jnp.sort(rank[idx], axis=1)]
            x_sorted = sorted_values[observable]

        if s["type"] == "mean":
            t = jnp.mean(x, axis=1)

        elif s["type"] == "mean_log":
            t = jnp.mean(jnp.log(x), axis=1)

        elif s["type"] == "sd":
            t = jnp.std(x, axis=1, ddof=1)

        elif s["type"] == "sd_log":
            t = jnp.std(jnp.log(x), axis=1, ddof=1)

        elif s["type"] == "se":
            t = jnp.std(x, axis=1, ddof=1) / jnp.sqrt(x.shape[1])

        elif s["type"] == "median":
            t = sorted_quantile(x_sorted, 0.5)

        elif s["type"] == "quantile":
            t = sorted_quantile(x_sorted, s["q"])

        elif s["type"] == "iqr":
            q75 = sorted_quantile(x_sorted, 0.75)
            q25 = sorted_quantile(x_sorted, 0.25)
            t = q75 - q25

        else:
            raise ValueError(f"Unknown statistic: {s['type']}")

        cols.append(t)

    return jnp.stack(cols, axis=1)


def transform_statistics(T, statistics):
    """
    T: (B, K)
    returns: (B, K)
    """
    cols = []

    for k, s in enumerate(statistics):
        x = T[:, k]

        if s["transform"] == "identity":
            z = x

        elif s["transform"] == "log":
            z = jnp.log(x)

        elif s["transform"] == "logit":
            eps = 1e-6
            x = jnp.clip(x, eps, 1 - eps)
            z = jnp.log(x / (1 - x))

        elif s["transform"] == "asinh":
            z = jnp.arcsinh(x)

        else:
            raise ValueError(f"Unknown transform: {s['transform']}")

        cols.append(z)

    return jnp.stack(cols, axis=1)


def bootstrap_moments(data, y, resample_idx):
	moments = []
	presorted = presort_population(y, data)
	for i, d in enumerate(data):
		T = apply_statistics(y, resample_idx[i], d['statistics'], presorted)

		# Apply the SAME fixed transformations used on observed statistics
		T = transform_statistics(T, d["statistics"])

		# Synthetic-likelihood moments
		mn = jnp.mean(T, axis=0)

		cov = jnp.atleast_2d(jnp.cov(T, rowvar=False))
		scale = jnp.maximum(jnp.mean(jnp.diag(cov)), 1.0)
		cov = cov + COV_JITTER * scale * jnp.eye(len(mn))
		moments.append((mn, cov))
	return moments


def joint_log_likelihood(data, moments, V_omit):
    mean = jnp.concatenate([mn for mn, cov in moments])
    observed = jnp.concatenate([
        jnp.asarray(d["observed_stats_transformed"])
        for d in data
    ])

    covariance = block_diag(*[
        cov for mn, cov in moments
    ]) + V_omit

    loglik = dist.MultivariateNormal(
            loc=mean,
            covariance_matrix=covariance
    ).log_prob(observed)

    return jnp.where(jnp.isfinite(loglik), loglik, -jnp.inf)


def cohort_log_likelihood(data, simulated_stats):
	loglik = 0.0
	for d, (mn, cov) in zip(data, simulated_stats):
		T_obs = jnp.asarray(d["observed_stats_transformed"])

		loglik += dist.MultivariateNormal(
				loc=mn,
				covariance_matrix=cov
		).log_prob(T_obs)
	return loglik
