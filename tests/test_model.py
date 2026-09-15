"""Model composition and covariance checks independent of paper artifacts."""

import unittest

import jax.numpy as jnp
import numpy as np
from numpyro.infer.util import log_density

from bayes_vpop import make_model, make_reduction
from bayes_vpop.cohorts import weighted_resample_indices, bootstrap_moments


class ModelTests(unittest.TestCase):
    def test_population_prior_and_likelihood_factor(self):
        model = make_model(lambda mu, w: -(mu[0] - 2) ** 2, 1)
        value, trace = log_density(model, (), {}, {
            'z_mu': jnp.array([1.]), 'z_w': jnp.array([0.]),
        })
        np.testing.assert_allclose(value, -np.log(2 * np.pi) - .5 - 1, rtol=1e-6)
        self.assertEqual(set(trace), {'z_mu', 'z_w', 'likelihood'})

    def test_reduced_model_maps_coordinates_into_supplied_basis(self):
        reduction = {'B_mu': jnp.array([[1.], [0.]]),
                     'B_w': jnp.array([[0.], [1.]]), 'K_mu': 1, 'K_w': 1}
        model = make_model(lambda mu, w: mu[0] + w[1], 2, reduction)
        _, trace = log_density(model, (), {}, {
            'c_mu': jnp.array([2.]), 'c_w': jnp.array([3.]),
        })
        np.testing.assert_array_equal(trace['z_mu']['value'], [2., 0.])
        np.testing.assert_array_equal(trace['z_w']['value'], [0., 3.])

    def test_linear_reduction_retains_high_sensitivity_directions(self):
        jacobian = jnp.diag(jnp.array([3., 1., 4., 1.]))
        result = make_reduction(lambda q: [(jacobian @ q, jnp.eye(4))], 2, .85)
        self.assertEqual((result['K_mu'], result['K_w']), (1, 1))
        np.testing.assert_allclose(result['V_omit'],
                                   np.diag([0., 1., 0., 1.]) + 1e-6 * np.eye(4), atol=1e-6)

    def test_weighted_resampling_skips_zero_mass(self):
        result = weighted_resample_indices(jnp.array([0., 1., 0., 3.]),
                                           jnp.array([0., .24, .25, .99]))
        np.testing.assert_array_equal(result, [1, 1, 3, 3])

    def test_transformed_cohort_moments_match_direct_calculation(self):
        y = jnp.array([[1.], [2.], [4.], [8.]])
        indices = jnp.array([[0, 1], [1, 2], [2, 3]])
        cohorts = [{'statistics': [{'observable': 0, 'type': 'mean', 'transform': 'log'}]}]
        mean, covariance = bootstrap_moments(cohorts, y, [indices])[0]
        values = np.log([1.5, 3., 6.])
        np.testing.assert_allclose(mean, [values.mean()], rtol=1e-6)
        np.testing.assert_allclose(covariance, [[values.var(ddof=1) + 1e-6]], rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
