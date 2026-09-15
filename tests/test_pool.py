import unittest

import jax.numpy as jnp
import numpy as np

from bayes_vpop.population import apply_margins, logit_median_coords
from bayes_vpop.pool import training_pool


class PopulationTests(unittest.TestCase):
    def test_bounded_and_positive_medians(self):
        mu, sd = logit_median_coords(np.log([2., .8]), np.array([.2, .1]), [False, True])
        actual = np.exp(apply_margins(mu, jnp.array([.3, .3]), jnp.zeros((1, 2)), [False, True]))
        np.testing.assert_allclose(actual, [[2., .8]], rtol=1e-6)
        np.testing.assert_allclose(sd, [.2, .5])

    def test_invalid_bounded_median_rejected(self):
        with self.assertRaises(ValueError):
            logit_median_coords(np.log([1.2]), [.1], [True])

    def test_single_component_pool_includes_independent_scoring_rows(self):
        args = (np.zeros(2), np.eye(2), np.ones(2) * .2, np.eye(2))
        theta, component = training_pool(*args, logit=[False, True], n_design=16, n_score=8, n_components=1)
        self.assertEqual(theta.shape, (24, 2))
        np.testing.assert_array_equal(component, np.zeros(24, dtype=int))
        self.assertTrue(np.all(theta > 0) and np.all(theta[:, 1] < 1))
        self.assertFalse(np.array_equal(theta[:8], theta[16:]))
        np.testing.assert_array_equal(theta, training_pool(*args, logit=[False, True], n_design=16, n_score=8, n_components=1)[0])

    def test_incompatible_arrays_and_negative_scoring_size_rejected(self):
        with self.assertRaises(ValueError):
            training_pool(np.zeros(2), np.eye(3), np.ones(2), np.eye(2), n_design=4)
        with self.assertRaises(ValueError):
            training_pool(np.zeros(2), np.eye(2), np.ones(2), np.eye(2), n_design=4, n_score=-1)
