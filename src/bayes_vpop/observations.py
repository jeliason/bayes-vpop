"""Observation likelihoods over arrays, with setup-time data validation.

Tables retain IDs, observable definitions and provenance. Rows of observation
arrays identify patients; columns identify measurements, categories or regions.
Validate fixed data once before JIT/inference. Likelihoods accept arrays directly,
check static shapes, and mask missing entries before evaluating densities.
"""

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from jax.scipy.special import gammaln


def validate_measurements(values, observed=None):
    """Validate fixed measurement arrays outside JIT; return None.

    Rows identify real patients; columns identify measurement types. The caller
    retains the mapping to source IDs and units. `observed` is an explicit Boolean
    mask of the same shape, defaulting to all True. Missing values may contain
    NaNs, but observed values must be finite. Likelihoods sanitize masked entries
    without modifying the input arrays. Missingness is assumed ignorable for
    this observation model.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or 0 in values.shape:
        raise ValueError("values must have nonempty shape (patients, measurement types)")
    observed = np.ones(values.shape, dtype=bool) if observed is None else np.asarray(observed)
    if observed.shape != values.shape or observed.dtype != np.dtype(bool):
        raise ValueError("observed must be a Boolean mask with the same shape as values")
    if not np.all(np.isfinite(values[observed])):
        raise ValueError("observed values must be finite")


def gaussian_patient_log_likelihood(values, predictions, scale, observed=None):
    """Return (real patients, virtual patients) conditional log-likelihoods.

    Values have shape (P, K), with an optional Boolean mask of the same shape.
    Call validate_measurements once on fixed data before inference.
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
    values = jnp.asarray(values)
    if values.ndim != 2 or 0 in values.shape:
        raise ValueError('values must have nonempty shape (P, K)')
    observed = _observation_mask(observed, values.shape)
    values = jnp.where(observed, values, 0.)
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


def validate_multinomial_counts(counts, observed=None):
    """Validate counts (P, K) and a whole-patient mask (P,); return None.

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


def multinomial_patient_log_likelihood(counts, probabilities, observed=None):
    """Return conditional log-likelihoods (P, V) for complete count vectors.

    Counts have shape (P, K); observed is an optional whole-patient mask (P,).
    Call validate_multinomial_counts once on fixed data before inference.
    Probabilities have shape (V, K) or (P, V, K), sum to one, and may contain
    exact zeros. Invalid candidate probability vectors yield -inf. Whole missing
    records contribute zero. Use the existing population integration functions
    afterwards; add other conditional measurements for the same patient before
    integration when conditional independence is justified.
    """
    counts = jnp.asarray(counts)
    if counts.ndim != 2 or counts.shape[0] == 0 or counts.shape[1] < 2:
        raise ValueError('counts must have shape (P, K) with P > 0 and K >= 2')
    observed = _observation_mask(observed, (counts.shape[0],))
    counts = jnp.where(observed[:, None], counts, 0.)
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


def validate_binomial_counts(counts, totals, observed=None):
    """Validate fixed grouped binary counts outside JIT; return None.

    Rows are independent real patients; columns are regions/repeated groups
    within each patient. Both counts and totals have shape (P, R). Different
    numbers of regions can be padded using an explicit Boolean (P, R) mask;
    masked entries may contain NaNs. Source IDs remain in application code.
    Observed counts and totals must be finite integers with 0 <= count <= total.
    An observed zero denominator must have count zero and carries no information.
    Missingness and denominators are conditioned on, not modeled.
    """
    counts, totals = np.asarray(counts, dtype=float), np.asarray(totals, dtype=float)
    if counts.ndim != 2 or 0 in counts.shape or totals.shape != counts.shape:
        raise ValueError('counts and totals must have the same nonempty shape (P, R)')
    observed = np.ones(counts.shape, dtype=bool) if observed is None else np.asarray(observed)
    if observed.shape != counts.shape or observed.dtype != np.dtype(bool):
        raise ValueError('observed must be a Boolean mask with shape (P, R)')
    y, n = counts[observed], totals[observed]
    valid = (np.isfinite(y) & np.isfinite(n) & (y >= 0) & (y <= n)
             & (y == np.floor(y)) & (n == np.floor(n)))
    if not np.all(valid):
        raise ValueError('observed counts/totals must be finite integers with 0 <= count <= total')


def grouped_beta_binomial_patient_log_likelihood(counts, totals, probabilities, concentration, observed=None):
    """Return grouped conditional log-likelihoods (real patients, candidates).

    Counts and totals have shape (P, R), with an optional matching Boolean mask.
    Call validate_binomial_counts once on fixed data before inference.
    Probabilities have shape (V,) or (P, V): each candidate predicts the mean
    success fraction for all regions of a donor. Concentration is a scalar
    (shared kappa) or shape (P,) (donor-specific kappas). It may be inferred in a
    NumPyro model, including a hierarchical prior; no prior is imposed here.

    Region fractions are independent Beta(kappa*p, kappa*(1-p)) draws conditional
    on donor parameters and concentration. Finite counts are binomial given
    those fractions. The fractions are marginalized analytically, then region
    log probabilities are SUMMED WITHIN EACH DONOR before population integration.
    Add linked modalities to this (P, V) array before integrating them together.

    Requires 0 < p < 1 and finite positive kappa; exact endpoints are not treated
    as degenerate beta distributions. Invalid parameters give -inf for affected
    informative donor/candidate pairs. Missing and zero-trial regions contribute
    zero even when parameters are invalid. Use float64 for large cell totals or
    very concentrated distributions; verify numerical accuracy in that regime.
    """
    counts, totals = jnp.asarray(counts), jnp.asarray(totals)
    if counts.ndim != 2 or 0 in counts.shape or totals.shape != counts.shape:
        raise ValueError('counts and totals must have the same nonempty shape (P, R)')
    observed = _observation_mask(observed, counts.shape)
    counts, totals = jnp.where(observed, counts, 0.), jnp.where(observed, totals, 0.)
    patients = counts.shape[0]
    probabilities = jnp.asarray(probabilities)
    if probabilities.ndim == 1:
        probabilities = probabilities[None, :]
    if (probabilities.ndim != 2 or probabilities.shape[0] not in (1, patients)
            or probabilities.shape[1] == 0):
        raise ValueError('probabilities must have shape (V,) or (P, V)')
    concentration = jnp.asarray(concentration)
    if concentration.ndim == 0:
        concentration = jnp.broadcast_to(concentration, (patients,))
    if concentration.shape != (patients,):
        raise ValueError('concentration must be scalar or have shape (P,)')
    p, kappa = probabilities[..., None], concentration[:, None, None]
    mask = (observed & (totals > 0))[:, None, :]
    valid_p = jnp.isfinite(p) & (p > 0) & (p < 1)
    valid_kappa = jnp.isfinite(kappa) & (kappa > 0)
    safe_p = jnp.where(mask & valid_p, p, .5)
    safe_kappa = jnp.where(mask & valid_kappa, kappa, 2.)
    a, b = safe_kappa * safe_p, safe_kappa * (1 - safe_p)
    valid_shapes = jnp.isfinite(a) & jnp.isfinite(b) & (a > 0) & (b > 0)
    a, b = jnp.where(valid_shapes, a, 1.), jnp.where(valid_shapes, b, 1.)
    y, n = counts[:, None, :], totals[:, None, :]
    # Direct log-gamma form avoids the approximate log-beta implementation's
    # ~1e-6 errors at moderate concentrations even when JAX uses float64.
    # As with other log-gamma differences, very large arguments need an audit.
    terms = (gammaln(n + 1) - gammaln(y + 1) - gammaln(n - y + 1)
             + gammaln(y + a) - gammaln(a)
             + gammaln(n - y + b) - gammaln(b)
             + gammaln(a + b) - gammaln(n + a + b))
    valid = valid_p & valid_kappa & valid_shapes & jnp.isfinite(terms)
    return jnp.sum(jnp.where(mask, jnp.where(valid, terms, -jnp.inf), 0.), axis=-1)


def _observation_mask(observed, shape):
    """Static mask checks also work while tracing a likelihood."""
    observed = jnp.ones(shape, dtype=bool) if observed is None else jnp.asarray(observed)
    if observed.shape != shape or observed.dtype != jnp.bool_:
        raise ValueError(f'observed must be a Boolean mask with shape {shape}')
    return observed
