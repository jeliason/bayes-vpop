"""Exact candidate-distribution moments, smooth eligibility, and fixed banks."""

import itertools
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from bayes_vpop.cohorts import weighted_mean_moments
from bayes_vpop.integration import gaussian_base_draws


class DirectIntegrationTests(unittest.TestCase):
    def test_mean_moments_match_enumeration_of_all_cohorts(self):
        y = np.array([[1., 3.], [4., -2.], [2., 1.]])
        w = np.array([.2, .5, .3])
        observation = np.array([[.4, .1], [.1, .3]])
        n = 3
        indices = np.array(list(itertools.product(range(3), repeat=n)))
        mass = w[indices].prod(axis=1)
        means = y[indices].mean(axis=1)
        expected_mean = mass @ means
        residuals = means - expected_mean
        expected_cov = (residuals.T * mass) @ residuals + observation / n
        mean, cov = weighted_mean_moments(y, n, w * 7, observation)
        np.testing.assert_allclose(mean, expected_mean, rtol=1e-6)
        np.testing.assert_allclose(cov, expected_cov, rtol=1e-6)

    def test_candidate_duplication_does_not_increase_real_sample_size(self):
        y = jnp.array([[1., 2.], [3., 8.]])
        a = weighted_mean_moments(y, 5)
        b = weighted_mean_moments(jnp.repeat(y, 10, axis=0), 5)
        c = weighted_mean_moments(y, 1)
        for x, z in zip(a, b):
            np.testing.assert_allclose(x, z, rtol=1e-6)
        np.testing.assert_allclose(a[1] * 5, c[1], rtol=1e-6)

    def test_zero_weights_exclude_invalid_candidates_and_empty_mass_is_invalid(self):
        mean, cov = weighted_mean_moments([[2.], [np.nan]], 2, [1., 0.], [[.4]])
        np.testing.assert_allclose(mean, [2.])
        np.testing.assert_allclose(cov, [[.2]])
        for w in [[0., 0.], [1., -1.], [1., np.inf]]:
            a, b = weighted_mean_moments([[1.], [2.]], 2, w)
            self.assertTrue(np.isnan(a).all() and np.isnan(b).all())

    def test_smooth_eligibility_gradient_matches_finite_difference(self):
        previous = jax.config.x64_enabled
        self.addCleanup(jax.config.update, 'jax_enable_x64', previous)
        jax.config.update('jax_enable_x64', True)
        y = jnp.array([[-1., 2.], [0., 1.], [2., 4.]])
        def function(q):
            predictions = y * jnp.exp(q)
            weights = jax.nn.sigmoid(predictions[:, 0] - .3)
            mean, cov = weighted_mean_moments(predictions, 5, weights, jnp.eye(2) * .1)
            return mean.sum() + jnp.linalg.slogdet(cov)[1]
        actual = jax.jit(jax.grad(function))(.2)
        expected = (function(.2 + 1e-5) - function(.2 - 1e-5)) / 2e-5
        np.testing.assert_allclose(actual, expected, rtol=1e-7)

    def test_sobol_banks_are_finite_reproducible_and_nested(self):
        small = gaussian_base_draws(1024, 8, 42)
        large = gaussian_base_draws(2048, 8, 42)
        np.testing.assert_array_equal(small, large[:1024])
        self.assertTrue(np.isfinite(small).all())
        self.assertFalse(np.array_equal(small, gaussian_base_draws(1024, 8, 43)))
        np.testing.assert_allclose(small.mean(axis=0), np.zeros(8), atol=.005)
        np.testing.assert_allclose(small.var(axis=0), np.ones(8), atol=.02)
        np.testing.assert_array_equal(gaussian_base_draws(11, 2, 42, 'random'),
                                      np.random.default_rng(42).normal(size=(11, 2)))

    def test_invalid_shapes_and_sizes_are_rejected(self):
        for size, dim, method in [(100, 2, 'sobol'), (0, 2, 'random'), (8, 0, 'sobol'),
                                  (8, 2, 'other'), (8.5, 2, 'sobol')]:
            with self.assertRaises(ValueError):
                gaussian_base_draws(size, dim, 1, method)
        with self.assertRaises(ValueError):
            weighted_mean_moments([[1.]], 0)
        with self.assertRaises(ValueError):
            weighted_mean_moments([[1.]], 1, [[1.]])


if __name__ == '__main__':
    unittest.main()
