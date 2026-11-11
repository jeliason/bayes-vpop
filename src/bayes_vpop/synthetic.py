"""Gaussian synthetic likelihood for complete, already-transformed joint replicates.

Rows are independent replicate experiments, columns aligned summary coordinates.
The caller owns transformations, Jacobians, participant sharing and randomness.
Unlike the legacy cohort APIs, every covariance term is estimated jointly and
regularization has no implicit default. Finite replicate estimates define a
plug-in approximation, not an unbiased likelihood estimator.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist


class JointSummaryMoments(NamedTuple):
    mean: jax.Array
    covariance: jax.Array
    sample_covariance: jax.Array
    diagonal_ridge: jax.Array
    valid: jax.Array
    n_replicates: int


def _eager(values):
    return not any(
        isinstance(value, jax.core.Tracer) for value in jax.tree.leaves(values)
    )


def joint_summary_moments(replicates, *, ridge_absolute, ridge_relative):
    """Estimate the full covariance (denominator B-1) with explicit regularization.

    Added diagonal = ridge_absolute + ridge_relative * mean(sample variances).
    Both coefficients are in transformed-summary coordinates; there is no hidden
    scale floor. Passing both as zero requests no regularization. B >= 2, K >= 1.
    Invalid eager inputs raise ValueError. During JAX tracing a validity flag is
    retained so the likelihood returns -inf for invalid numerical inputs.
    """
    values = jnp.asarray(replicates)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError("Supply a replicate-by-summary matrix with B >= 2 and K >= 1")
    if jnp.issubdtype(values.dtype, jnp.complexfloating):
        raise ValueError("Joint summaries must be real")
    if not jnp.issubdtype(values.dtype, jnp.floating):
        values = values.astype(jnp.result_type(float))
    absolute = jnp.asarray(ridge_absolute, dtype=values.dtype)
    relative = jnp.asarray(ridge_relative, dtype=values.dtype)
    if absolute.ndim != 0 or relative.ndim != 0:
        raise ValueError("Ridge coefficients must be scalars")
    if _eager((values, absolute, relative)):
        if not np.all(np.isfinite(values)):
            raise ValueError("Joint summary replicates must be finite")
        if (
            not np.isfinite(absolute)
            or not np.isfinite(relative)
            or absolute < 0
            or relative < 0
        ):
            raise ValueError("Ridge coefficients must be finite and nonnegative")
    valid = (
        jnp.all(jnp.isfinite(values))
        & jnp.isfinite(absolute)
        & jnp.isfinite(relative)
        & (absolute >= 0)
        & (relative >= 0)
    )
    mean = jnp.mean(values, axis=0)
    centered = values - mean
    sample_covariance = centered.T @ centered / (values.shape[0] - 1)
    ridge = absolute + relative * jnp.mean(jnp.diag(sample_covariance))
    covariance = sample_covariance + ridge * jnp.eye(
        values.shape[1], dtype=values.dtype
    )
    return JointSummaryMoments(
        mean, covariance, sample_covariance, ridge, valid, values.shape[0]
    )


def joint_summary_log_likelihood(observed, moments):
    """Gaussian plug-in density in the supplied summary coordinates, without jitter.

    No transformation Jacobian is included. Singular covariance is rejected in
    eager mode; traced invalid densities return -inf. JIT and differentiation are
    supported for valid inputs. This function never samples or resets RNG state.
    """
    observed = jnp.asarray(observed, dtype=moments.mean.dtype)
    if moments.mean.ndim != 1:
        raise ValueError("Joint summary mean must be a vector")
    k = moments.mean.shape[0]
    if observed.shape != (k,) or moments.covariance.shape != (k, k):
        raise ValueError(
            "Observed vector and joint moments must have matching dimensions"
        )
    if _eager((observed, moments)):
        if not bool(moments.valid) or not np.all(np.isfinite(observed)):
            raise ValueError("Observed values and moments must be finite and valid")
        if not np.all(np.isfinite(moments.mean)) or not np.all(
            np.isfinite(moments.covariance)
        ):
            raise ValueError("Joint moments must be finite")
        if not np.allclose(moments.covariance, moments.covariance.T, rtol=1e-6, atol=0):
            raise ValueError("Joint covariance must be symmetric")
        try:
            np.linalg.cholesky(np.asarray(moments.covariance))
        except np.linalg.LinAlgError as error:
            raise ValueError(
                "Joint covariance is singular; more replicates or explicit regularization are required"
            ) from error
    loglik = dist.MultivariateNormal(
        moments.mean, covariance_matrix=moments.covariance
    ).log_prob(observed)
    valid = (
        moments.valid
        & jnp.all(jnp.isfinite(observed))
        & jnp.all(jnp.isfinite(moments.mean))
        & jnp.all(jnp.isfinite(moments.covariance))
    )
    valid &= jnp.allclose(moments.covariance, moments.covariance.T, rtol=1e-6, atol=0)
    return jnp.where(valid & jnp.isfinite(loglik), loglik, -jnp.inf)
