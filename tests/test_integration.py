"""Population integration against analytic mixtures and Gaussian marginals."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import roots_hermitenorm
from scipy.stats import norm
from numpyro.infer.util import log_density

from bayes_vpop import make_model
from bayes_vpop.integration import (
    marginal_patient_log_likelihood, normalized_log_weights, population_log_likelihood,
)
from bayes_vpop.observations import (validate_measurements, gaussian_patient_log_likelihood)


class IntegrationTests(unittest.TestCase):
    def test_normalized_weights_are_reusable_for_population_moments(self):
        weights = jnp.array([[0., 1., 3.], [2., 0., 0.]])
        normalized = jnp.exp(jax.jit(normalized_log_weights)(weights))
        np.testing.assert_allclose(normalized.sum(axis=1), [1., 1.], rtol=1e-6)
        np.testing.assert_allclose(normalized @ jnp.array([10., 20., 40.]), [35., 10.], rtol=1e-6)
        np.testing.assert_allclose(jnp.exp(normalized_log_weights([True, False, True])),
                                   [.5, 0., .5], rtol=1e-6)

    def test_normalization_handles_invalid_rows_and_large_weights(self):
        weights = jnp.array([[0., 0.], [-1., 2.], [jnp.nan, 1.], [jnp.inf, 1.],
                             [3e38, 3e38]])
        normalized = jax.jit(normalized_log_weights)(weights)
        self.assertTrue(np.all(np.isneginf(normalized[:4])))
        np.testing.assert_allclose(jnp.exp(normalized[4]), [.5, .5], rtol=1e-5)

    def test_mixture_and_patient_specific_eligibility(self):
        ll = jnp.log(jnp.array([[.2, .4, .8], [.1, .3, .6]]))
        weights = jnp.array([[0., 1., 3.], [1., 0., 0.]])
        expected = np.log([.7, .1])
        np.testing.assert_allclose(jax.jit(marginal_patient_log_likelihood)(ll, weights),
                                   expected, rtol=1e-6)
        np.testing.assert_allclose(population_log_likelihood(ll, weights * 100),
                                   expected.sum(), rtol=1e-6)
        np.testing.assert_allclose(marginal_patient_log_likelihood(ll),
                                   np.log([1.4 / 3, 1. / 3]), rtol=1e-6)

    def test_extreme_log_likelihoods_and_excluded_invalid_candidates(self):
        ll = jnp.array([[-10000., -10001., jnp.nan]])
        value = population_log_likelihood(ll, jnp.array([True, True, False]))
        np.testing.assert_allclose(value, -10000 + np.log1p(np.exp(-1)) - np.log(2),
                                   atol=.002, rtol=0)
        self.assertTrue(np.isneginf(population_log_likelihood(ll)))
        self.assertTrue(np.isneginf(population_log_likelihood(jnp.array([[-jnp.inf]]))))

    def test_invalid_weights_reject_proposal(self):
        for weights in [[0., 0.], [-1., 2.], [np.nan, 1.], [np.inf, 1.]]:
            with self.subTest(weights=weights):
                value = jax.jit(population_log_likelihood)(jnp.zeros((1, 2)), jnp.array(weights))
                self.assertTrue(np.isneginf(value))
        np.testing.assert_allclose(population_log_likelihood(jnp.zeros((1, 2)),
                                                           jnp.array([0., 1.])), 0.)

    def test_gaussian_marginal_and_gradient_and_model_composition(self):
        # Fixed quadrature bank integrates N(mu, exp(w)^2) against N(theta, .8^2).
        nodes, weights = roots_hermitenorm(64)
        values = jnp.asarray([[-.5], [.7], [1.2]])
        validate_measurements(values)
        def likelihood(mu, w):
            predictions = mu + jnp.exp(w) * jnp.array(nodes[:, None])
            ll = gaussian_patient_log_likelihood(values, predictions, .8)
            return population_log_likelihood(ll, jnp.array(weights))
        mu, w = jnp.array([.2]), jnp.array([-.3])
        variance = np.exp(-.6) + .8**2
        expected = norm.logpdf(np.array([-.5, .7, 1.2]), .2, np.sqrt(variance)).sum()
        np.testing.assert_allclose(jax.jit(likelihood)(mu, w), expected, rtol=1e-6)
        np.testing.assert_allclose(jax.grad(likelihood)(mu, w),
                                   [(np.array([-.5, .7, 1.2]) - .2).sum() / variance], rtol=1e-5)
        value, trace = log_density(make_model(likelihood, 1), (), {}, {'z_mu': mu, 'z_w': w})
        np.testing.assert_allclose(value, expected + norm.logpdf(.2) + norm.logpdf(-.3), rtol=1e-6)
        self.assertEqual(set(trace), {'z_mu', 'z_w', 'likelihood'})

    def test_shapes_are_explicit(self):
        for ll, weights in [(jnp.zeros(2), None), (jnp.zeros((1, 0)), None),
                            (jnp.zeros((2, 3)), jnp.ones((2, 1)))]:
            with self.assertRaises(ValueError):
                population_log_likelihood(ll, weights)


if __name__ == '__main__':
    unittest.main()
