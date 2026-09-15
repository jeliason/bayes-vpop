"""Finite-cohort synthetic likelihood for user-supplied population outputs."""

import jax.numpy as jnp
import numpyro.distributions as dist
from jax.scipy.linalg import block_diag

ORDER_STATISTICS = {"median", "quantile", "iqr"}

def quantile(sorted_values, q):
    rank = q * (sorted_values.shape[-1] - 1)
    lo = int(rank)
    hi = min(lo + 1, sorted_values.shape[-1] - 1)
    return (1 - rank + lo) * sorted_values[..., lo] + (rank - lo) * sorted_values[..., hi]


def sample_statistics(y, index, specifications):
    values, sorted_values, results = {}, {}, []
    for item in specifications:
        column = item["column"]
        if column not in values:
            values[column] = y[index, column]
        x = values[column]
        if item["kind"] in ORDER_STATISTICS and column not in sorted_values:
            sorted_values[column] = jnp.sort(x, axis=1)
        if item["kind"] == "mean":
            result = jnp.mean(x, axis=1)
        elif item["kind"] == "sd":
            result = jnp.std(x, axis=1, ddof=1)
        elif item["kind"] == "median":
            result = quantile(sorted_values[column], .5)
        elif item["kind"] == "quantile":
            result = quantile(sorted_values[column], item["q"])
        elif item["kind"] == "iqr":
            result = quantile(sorted_values[column], .75) - quantile(
                sorted_values[column], .25
            )
        else:
            raise ValueError(f"unknown statistic: {item['kind']}")
        results.append(result)
    return jnp.stack(results, axis=1)


def population_statistics(y, specifications):
    results = []
    for item in specifications:
        x = y[:, item["column"]]
        if item["kind"] == "mean":
            result = jnp.mean(x)
        elif item["kind"] == "sd":
            result = jnp.std(x)
        elif item["kind"] == "median":
            result = jnp.quantile(x, .5)
        elif item["kind"] == "quantile":
            result = jnp.quantile(x, item["q"])
        elif item["kind"] == "iqr":
            result = jnp.quantile(x, .75) - jnp.quantile(x, .25)
        else:
            raise ValueError(f"unknown statistic: {item['kind']}")
        results.append(result)
    return jnp.stack(results)


def log_likelihood(y, cohorts, resample_indices, center):
    total = 0.0
    for cohort, index in zip(cohorts, resample_indices):
        simulated = sample_statistics(y, index, cohort["statistics"])
        mean = (jnp.mean(simulated, axis=0) if center == "finite" else
                population_statistics(y, cohort["statistics"]))
        covariance = jnp.atleast_2d(jnp.cov(simulated, rowvar=False))
        scale = jnp.maximum(jnp.mean(jnp.diag(covariance)), 1.0)
        covariance += 1e-6 * scale * jnp.eye(len(mean))
        total += dist.MultivariateNormal(mean, covariance_matrix=covariance).log_prob(
            cohort["observed"]
        )
    return total


def joint_log_likelihood(y, cohorts, resample_indices, omitted_covariance):
    means, covariances, observed = [], [], []
    for cohort, index in zip(cohorts, resample_indices):
        simulated = sample_statistics(y, index, cohort["statistics"])
        covariance = jnp.atleast_2d(jnp.cov(simulated, rowvar=False))
        scale = jnp.maximum(jnp.mean(jnp.diag(covariance)), 1.0)
        means.append(jnp.mean(simulated, axis=0))
        covariances.append(
            covariance + 1e-6 * scale * jnp.eye(covariance.shape[0])
        )
        observed.append(cohort["observed"])
    return dist.MultivariateNormal(
        jnp.concatenate(means),
        covariance_matrix=block_diag(*covariances) + omitted_covariance,
    ).log_prob(jnp.concatenate(observed))

