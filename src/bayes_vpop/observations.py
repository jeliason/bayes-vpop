"""Joint patient records with Gaussian measurements or multinomial counts."""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from jax.scipy.special import gammaln


class PatientRecords(NamedTuple):
    """Arrays of shape (patients, measurement types); construct with patient_records."""

    values: jnp.ndarray
    observed: jnp.ndarray


def patient_records(values, observed=None):
    """Validate fixed data outside JIT and return a JAX-compatible record.

    Rows identify real patients; columns identify measurement types. The caller
    retains the mapping to source IDs and units. `observed` is an explicit Boolean
    mask of the same shape, defaulting to all True. Missing values may contain
    NaNs, but observed values must be finite. Masked entries are stored as harmless
    placeholders and never contribute to the likelihood. Missingness is assumed
    ignorable for this observation model.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or 0 in values.shape:
        raise ValueError("values must have nonempty shape (patients, measurement types)")
    observed = np.ones(values.shape, dtype=bool) if observed is None else np.asarray(observed)
    if observed.shape != values.shape or observed.dtype != np.dtype(bool):
        raise ValueError("observed must be a Boolean mask with the same shape as values")
    if not np.all(np.isfinite(values[observed])):
        raise ValueError("observed values must be finite")
    return PatientRecords(
        jnp.asarray(np.where(observed, values, 0.0)), jnp.asarray(observed)
    )


def gaussian_patient_log_likelihood(records, predictions, scale):
    """Return (real patients, virtual patients) conditional log-likelihoods.

    Predictions have shape (virtual patients, measurement types), or
    (real patients, virtual patients, measurement types) for patient-specific
    covariates/settings. Scale is the observation-error standard deviation,
    broadcastable to the record shape: scalar, per measurement type, or per
    observed entry. It must be finite and positive at observed entries.

    Measurements are independent conditional on a virtual patient's parameters.
    Sum over each real patient's observed measurements BEFORE population
    integration. An entirely missing record contributes zero log-likelihood.
    Invalid scales or predictions at observed entries give -inf for the affected
    patient/candidate pair. Scales may be supplied by a caller's inference model;
    this function neither estimates them nor assigns priors.
    """
    values, observed = records
    predictions = jnp.asarray(predictions)
    if predictions.ndim == 2:
        predictions = predictions[None, :, :]
    if (predictions.ndim != 3 or predictions.shape[0] not in (1, values.shape[0])
            or predictions.shape[1] == 0 or predictions.shape[2] != values.shape[1]):
        raise ValueError("predictions must have shape (V, K) or (P, V, K)")
    scale = jnp.broadcast_to(jnp.asarray(scale), values.shape)[:, None, :]
    mask = observed[:, None, :]
    valid_scale = jnp.isfinite(scale) & (scale > 0)
    valid_prediction = jnp.isfinite(predictions)
    # Sanitize before evaluating densities so masked NaNs cannot poison gradients.
    safe_scale = jnp.where(mask & valid_scale, scale, 1.0)
    safe_prediction = jnp.where(mask & valid_prediction, predictions, 0.0)
    log_prob = dist.Normal(safe_prediction, safe_scale).log_prob(values[:, None, :])
    log_prob = jnp.where(valid_scale & valid_prediction, log_prob, -jnp.inf)
    return jnp.sum(jnp.where(mask, log_prob, 0.0), axis=-1)


class MultinomialRecords(NamedTuple):
    """One exhaustive category-count vector per independent real patient."""

    counts: jnp.ndarray
    observed: jnp.ndarray


def multinomial_records(counts, observed=None):
    """Validate counts (P, K) and an optional whole-record Boolean mask (P,).

    Categories must be mutually exclusive and exhaustive; their sum is the
    measured denominator. Different patients may have different denominators.
    Partially missing categories require an explicit aggregation/observation
    model and are not accepted here. Missing whole records may contain NaNs.
    Sampling of cells is multinomial conditional on each patient's probabilities;
    cells do not become independent population draws.
    """
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 2 or counts.shape[0] == 0 or counts.shape[1] < 2:
        raise ValueError('counts must have shape (P, K) with P > 0 and K >= 2')
    observed = np.ones(counts.shape[0], dtype=bool) if observed is None else np.asarray(observed)
    if observed.shape != (counts.shape[0],) or observed.dtype != np.dtype(bool):
        raise ValueError('observed must be a Boolean whole-record mask (P,)')
    values = counts[observed]
    if not np.all(np.isfinite(values) & (values >= 0) & (values == np.floor(values))):
        raise ValueError('observed counts must be finite nonnegative integers')
    return MultinomialRecords(jnp.asarray(np.where(observed[:, None], counts, 0)), jnp.asarray(observed))


def multinomial_patient_log_likelihood(records, probabilities):
    """Return conditional log-likelihoods (P, V) for complete count vectors.

    Probabilities have shape (V, K) or (P, V, K), sum to one, and may contain
    exact zeros. Invalid candidate probability vectors yield -inf. Whole missing
    records contribute zero. Use the existing population integration functions
    afterwards; add other conditional measurements for the same patient before
    integration when conditional independence is justified.
    """
    counts, observed = records
    probabilities = jnp.asarray(probabilities)
    if probabilities.ndim == 2:
        probabilities = probabilities[None, :, :]
    if (probabilities.ndim != 3 or probabilities.shape[0] not in (1, counts.shape[0])
            or probabilities.shape[1] == 0 or probabilities.shape[2] != counts.shape[1]):
        raise ValueError('probabilities must have shape (V, K) or (P, V, K)')
    valid = (jnp.all(jnp.isfinite(probabilities) & (probabilities >= 0) & (probabilities <= 1), axis=-1)
             & jnp.isclose(probabilities.sum(axis=-1), 1., rtol=1e-6, atol=1e-7))
    positive = jnp.isfinite(probabilities) & (probabilities > 0)
    safe = jnp.where(positive, probabilities, 1.)
    log_terms = counts[:, None, :] * jnp.log(safe)
    possible = jnp.all((counts[:, None, :] == 0) | positive, axis=-1)
    coefficient = gammaln(counts.sum(axis=-1) + 1) - gammaln(counts + 1).sum(axis=-1)
    result = coefficient[:, None] + log_terms.sum(axis=-1)
    return jnp.where(observed[:, None], jnp.where(valid & possible, result, -jnp.inf), 0.)
