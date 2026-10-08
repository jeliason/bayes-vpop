"""Mixed IPD/aggregate inference against an analytic Gaussian population."""

import unittest

import jax.numpy as jnp
import numpy as np
from numpyro.infer.util import log_density
from scipy.special import roots_hermitenorm
from scipy.stats import norm

from bayes_vpop import make_model
from bayes_vpop.cohorts import bootstrap_moments, cohort_log_likelihood, weighted_resample_indices
from bayes_vpop.integration import population_log_likelihood
from bayes_vpop.observations import (validate_measurements, gaussian_patient_log_likelihood)
from examples.mixed_evidence import mean_observation_moments


class MixedEvidenceTests(unittest.TestCase):
    def test_independent_blocks_match_analytic_joint_density(self):
        nodes, weights = roots_hermitenorm(64)
        values = jnp.asarray([[.6]])
        validate_measurements(values)
        cohort = {'n': 5, 'statistics': [{'observable': 0, 'type': 'mean', 'transform': 'identity'}],
                  'observed_stats_transformed': jnp.array([.3])}
        uniforms = jnp.asarray(np.random.default_rng(12).random((16384, 5)))
        indices = weighted_resample_indices(jnp.asarray(weights), uniforms)

        def components(mu, w):
            predictions = mu + jnp.exp(w) * jnp.asarray(nodes[:, None])
            ipd = population_log_likelihood(
                gaussian_patient_log_likelihood(values, predictions, .4), jnp.asarray(weights))
            moments = bootstrap_moments([cohort], predictions, [indices])[0]
            aggregate = cohort_log_likelihood([cohort], [mean_observation_moments(moments, [.4], 5)])
            return ipd, aggregate

        mu, w = jnp.array([.2]), jnp.array([-.3])
        ipd, aggregate = components(mu, w)
        variance = np.exp(-.6) + .4**2
        np.testing.assert_allclose(ipd, norm.logpdf(.6, .2, np.sqrt(variance)), rtol=1e-6)
        np.testing.assert_allclose(aggregate, norm.logpdf(.3, .2, np.sqrt(variance / 5)), atol=.03)
        value, trace = log_density(make_model(lambda m, s: sum(components(m, s)), 1), (), {},
                                   {'z_mu': mu, 'z_w': w})
        np.testing.assert_allclose(value, float(ipd + aggregate) + norm.logpdf(.2) + norm.logpdf(-.3),
                                   rtol=1e-6)
        self.assertEqual(set(trace), {'z_mu', 'z_w', 'likelihood'})

    def test_cohort_size_scales_biological_and_measurement_variance(self):
        # Equal-mass two-point population has variance 1; use the actual bootstrap path.
        y = jnp.array([[-1.], [1.]])
        rng = np.random.default_rng(51)
        variances = []
        for n in (1, 5):
            cohort = {'statistics': [{'observable': 0, 'type': 'mean', 'transform': 'identity'}]}
            indices = weighted_resample_indices(jnp.ones(2), jnp.asarray(rng.random((32768, n))))
            moments = bootstrap_moments([cohort], y, [indices])[0]
            mean, covariance = mean_observation_moments(moments, [.5], n)
            np.testing.assert_allclose(mean, [0.], atol=.015)
            np.testing.assert_allclose(covariance[0, 0], 1.25 / n, rtol=.025)
            np.testing.assert_allclose(covariance - moments[1], [[.25 / n]], rtol=1e-6)
            variances.append(float(covariance[0, 0]))
        self.assertAlmostEqual(variances[0] / variances[1], 5., delta=.15)


if __name__ == '__main__':
    unittest.main()
