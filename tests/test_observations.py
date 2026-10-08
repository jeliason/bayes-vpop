"""Observation densities, missingness, and preservation of patient linkage."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp
from scipy.stats import multivariate_normal

from bayes_vpop.observations import (
    validate_measurements, validate_multinomial_counts, validate_binomial_counts,
    gaussian_patient_log_likelihood, multinomial_patient_log_likelihood,
    grouped_beta_binomial_patient_log_likelihood,
)


class ObservationTests(unittest.TestCase):
    def test_array_inputs_and_masks_can_be_traced_without_host_validation(self):
        values = np.array([[1., 2.], [np.nan, np.nan]])
        totals = np.array([[3., 4.], [np.nan, np.nan]])
        mask = np.array([[True, True], [False, False]])
        cases = [
            (lambda x, m, z: gaussian_patient_log_likelihood(x, z.reshape(1, 2), 1., m), mask),
            (lambda x, m, z: multinomial_patient_log_likelihood(x, jax.nn.softmax(z)[None], m), mask[:, 0]),
            (lambda x, m, z: grouped_beta_binomial_patient_log_likelihood(
                x, totals, jax.nn.sigmoid(z), 10., m), mask),
        ]
        for likelihood, observed in cases:
            with self.subTest(likelihood=likelihood):
                z = jnp.array([.2, .7])
                actual = jax.jit(likelihood)(values, observed, z)
                expected = likelihood(values, observed, z)
                np.testing.assert_allclose(actual, expected, rtol=1e-6)
                np.testing.assert_array_equal(actual[1], 0.)
                gradient = jax.jit(jax.grad(lambda x, m, p: likelihood(x, m, p).sum(), argnums=2))(
                    values, observed, z)
                self.assertTrue(np.isfinite(gradient).all())

    def test_setup_validation_preserves_input_arrays(self):
        values = np.array([[1., 2.], [np.nan, np.nan]])
        mask = np.array([[True, True], [False, False]])
        original = values.copy()
        self.assertIsNone(validate_measurements(values, mask))
        self.assertIsNone(validate_multinomial_counts(values, mask[:, 0]))
        self.assertIsNone(validate_binomial_counts(values, values, mask))
        np.testing.assert_array_equal(values, original)

    def test_likelihoods_reject_broadcast_masks_during_tracing(self):
        cases = [
            (gaussian_patient_log_likelihood, ([[1., 2.]], [[1., 2.]], 1.)),
            (multinomial_patient_log_likelihood, ([[1., 2.]], [[.4, .6]])),
            (grouped_beta_binomial_patient_log_likelihood, ([[1., 2.]], [[3., 3.]], [.4], 10.)),
        ]
        for likelihood, args in cases:
            with self.subTest(likelihood=likelihood), self.assertRaises(ValueError):
                jax.jit(likelihood)(*args, observed=True)

    def test_joint_density_matches_diagonal_multivariate_normal(self):
        values = jnp.asarray([[1., 2.], [3., 4.]])
        validate_measurements(values)
        predictions = np.array([[0., 1.], [2., 3.], [4., 5.]])
        scale = np.array([.5, 2.])
        expected = np.array([
            [multivariate_normal.logpdf(y, mean=mu, cov=np.diag(scale**2))
             for mu in predictions] for y in values
        ])
        actual = jax.jit(gaussian_patient_log_likelihood)(values, predictions, scale)
        np.testing.assert_allclose(actual, expected, rtol=1e-6)

    def test_missing_values_are_omitted_with_finite_gradients(self):
        values = jnp.asarray([[1., np.nan], [np.nan, np.nan]])
        observed = jnp.asarray([[True, False], [False, False]])
        validate_measurements(values, observed)
        def evaluate(mu):
            predictions = jnp.array([[mu, jnp.nan]])
            return gaussian_patient_log_likelihood(values, predictions, [2., jnp.nan], observed=observed)
        actual = jax.jit(evaluate)(0.)
        np.testing.assert_allclose(actual[:, 0], [-.5 * np.log(8 * np.pi) - .125, 0.],
                                   rtol=1e-6)
        np.testing.assert_allclose(jax.grad(lambda mu: evaluate(mu).sum())(0.), .25)

    def test_patient_specific_predictions_and_scales(self):
        values = jnp.asarray([[0.], [10.]])
        validate_measurements(values)
        predictions = jnp.array([[[0.], [1.]], [[10.], [12.]]])
        actual = gaussian_patient_log_likelihood(values, predictions, [[1.], [2.]])
        baseline = -.5 * np.log(2 * np.pi) - np.log([1., 2.])
        np.testing.assert_allclose(actual, np.column_stack([baseline, baseline - .5]),
                                   rtol=1e-6)

    def test_linkage_changes_population_likelihood_with_same_marginals(self):
        predictions = jnp.array([[-1., -1.], [1., 1.]])
        paired = jnp.asarray([[-1., -1.], [1., 1.]])
        validate_measurements(paired)
        crossed = jnp.asarray([[-1., 1.], [1., -1.]])
        validate_measurements(crossed)
        def integrated(values):
            joint = gaussian_patient_log_likelihood(values, predictions, .25)
            return jnp.sum(logsumexp(joint, axis=1) - jnp.log(2.))
        self.assertGreater(float(integrated(paired) - integrated(crossed)), 50.)

    def test_invalid_observed_scale_or_prediction_has_zero_density(self):
        values = jnp.asarray([[0.]])
        validate_measurements(values)
        for scale in [0., -1., np.nan, np.inf]:
            with self.subTest(scale=scale):
                self.assertTrue(np.isneginf(
                    gaussian_patient_log_likelihood(values, [[0.]], scale)[0, 0]))
        actual = gaussian_patient_log_likelihood(values, [[0.], [np.nan]], 1.)
        self.assertTrue(np.isfinite(actual[0, 0]))
        self.assertTrue(np.isneginf(actual[0, 1]))

    def test_invalid_record_and_prediction_shapes_are_rejected(self):
        for values, mask in [([1.], None), ([[np.nan]], None), ([[1.]], [[1]]),
                             ([[1.]], [True]), ([], None)]:
            with self.subTest(values=values, mask=mask), self.assertRaises(ValueError):
                validate_measurements(values, mask)
        values = jnp.asarray([[1., 2.]])
        validate_measurements(values)
        for predictions in [jnp.ones(2), jnp.ones((3, 1)), jnp.ones((2, 3, 2))]:
            with self.subTest(shape=predictions.shape), self.assertRaises(ValueError):
                gaussian_patient_log_likelihood(values, predictions, 1.)


if __name__ == '__main__':
    unittest.main()
