"""Observation densities, missingness, and preservation of patient linkage."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp
from scipy.stats import multivariate_normal

from bayes_vpop.observations import patient_records, gaussian_patient_log_likelihood


class ObservationTests(unittest.TestCase):
    def test_joint_density_matches_diagonal_multivariate_normal(self):
        records = patient_records([[1., 2.], [3., 4.]])
        predictions = np.array([[0., 1.], [2., 3.], [4., 5.]])
        scale = np.array([.5, 2.])
        expected = np.array([
            [multivariate_normal.logpdf(y, mean=mu, cov=np.diag(scale**2))
             for mu in predictions] for y in records.values
        ])
        actual = jax.jit(gaussian_patient_log_likelihood)(records, predictions, scale)
        np.testing.assert_allclose(actual, expected, rtol=1e-6)

    def test_missing_values_are_omitted_with_finite_gradients(self):
        records = patient_records([[1., np.nan], [np.nan, np.nan]],
                                  [[True, False], [False, False]])
        def evaluate(mu):
            predictions = jnp.array([[mu, jnp.nan]])
            return gaussian_patient_log_likelihood(records, predictions, [2., jnp.nan])
        actual = jax.jit(evaluate)(0.)
        np.testing.assert_allclose(actual[:, 0], [-.5 * np.log(8 * np.pi) - .125, 0.],
                                   rtol=1e-6)
        np.testing.assert_allclose(jax.grad(lambda mu: evaluate(mu).sum())(0.), .25)

    def test_patient_specific_predictions_and_scales(self):
        records = patient_records([[0.], [10.]])
        predictions = jnp.array([[[0.], [1.]], [[10.], [12.]]])
        actual = gaussian_patient_log_likelihood(records, predictions, [[1.], [2.]])
        baseline = -.5 * np.log(2 * np.pi) - np.log([1., 2.])
        np.testing.assert_allclose(actual, np.column_stack([baseline, baseline - .5]),
                                   rtol=1e-6)

    def test_linkage_changes_population_likelihood_with_same_marginals(self):
        predictions = jnp.array([[-1., -1.], [1., 1.]])
        paired = patient_records([[-1., -1.], [1., 1.]])
        crossed = patient_records([[-1., 1.], [1., -1.]])
        def integrated(records):
            joint = gaussian_patient_log_likelihood(records, predictions, .25)
            return jnp.sum(logsumexp(joint, axis=1) - jnp.log(2.))
        self.assertGreater(float(integrated(paired) - integrated(crossed)), 50.)

    def test_invalid_observed_scale_or_prediction_has_zero_density(self):
        records = patient_records([[0.]])
        for scale in [0., -1., np.nan, np.inf]:
            with self.subTest(scale=scale):
                self.assertTrue(np.isneginf(
                    gaussian_patient_log_likelihood(records, [[0.]], scale)[0, 0]))
        actual = gaussian_patient_log_likelihood(records, [[0.], [np.nan]], 1.)
        self.assertTrue(np.isfinite(actual[0, 0]))
        self.assertTrue(np.isneginf(actual[0, 1]))

    def test_invalid_record_and_prediction_shapes_are_rejected(self):
        for values, mask in [([1.], None), ([[np.nan]], None), ([[1.]], [[1]]),
                             ([[1.]], [True]), ([], None)]:
            with self.subTest(values=values, mask=mask), self.assertRaises(ValueError):
                patient_records(values, mask)
        records = patient_records([[1., 2.]])
        for predictions in [jnp.ones(2), jnp.ones((3, 1)), jnp.ones((2, 3, 2))]:
            with self.subTest(shape=predictions.shape), self.assertRaises(ValueError):
                gaussian_patient_log_likelihood(records, predictions, 1.)


if __name__ == '__main__':
    unittest.main()
