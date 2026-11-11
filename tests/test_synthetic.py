"""Joint covariance, explicit ridge and differentiable density contracts."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import multivariate_normal

from bayes_vpop.synthetic import joint_summary_moments, joint_summary_log_likelihood


class JointSyntheticTests(unittest.TestCase):
    def setUp(self):
        enable = getattr(jax, "enable_x64", None)
        self.precision = (
            enable(True) if enable is not None else jax.experimental.enable_x64()
        )
        self.precision.__enter__()
        self.values = np.array([[1.0, 2.0], [2.0, 3.5], [4.0, 7.0], [5.0, 10.0]])

    def tearDown(self):
        self.precision.__exit__(None, None, None)

    def test_full_covariance_and_density_match_direct_calculation(self):
        moments = joint_summary_moments(
            self.values, ridge_absolute=0.0, ridge_relative=0.0
        )
        np.testing.assert_allclose(moments.mean, self.values.mean(axis=0))
        np.testing.assert_allclose(
            moments.covariance, np.cov(self.values, rowvar=False)
        )
        self.assertGreater(float(moments.covariance[0, 1]), 0.0)
        expected = multivariate_normal.logpdf(
            [2.0, 4.0],
            mean=self.values.mean(axis=0),
            cov=np.cov(self.values, rowvar=False),
        )
        self.assertAlmostEqual(
            float(joint_summary_log_likelihood([2.0, 4.0], moments)),
            expected,
            places=10,
        )
        self.assertEqual(float(moments.diagonal_ridge), 0.0)

    def test_regularization_has_no_hidden_floor(self):
        small = self.values * 1e-4
        raw = np.cov(small, rowvar=False)
        moments = joint_summary_moments(small, ridge_absolute=2e-9, ridge_relative=0.03)
        ridge = 2e-9 + 0.03 * np.diag(raw).mean()
        np.testing.assert_allclose(moments.sample_covariance, raw)
        np.testing.assert_allclose(moments.covariance, raw + ridge * np.eye(2))
        self.assertAlmostEqual(float(moments.diagonal_ridge), ridge, places=16)

    def test_scalar_summary_preserves_matrix_shape(self):
        moments = joint_summary_moments(
            [[1.0], [2.0], [3.0]], ridge_absolute=0.0, ridge_relative=0.0
        )
        self.assertEqual(moments.mean.shape, (1,))
        self.assertEqual(moments.covariance.shape, (1, 1))
        self.assertTrue(np.isfinite(joint_summary_log_likelihood([2.0], moments)))

    def test_coordinate_and_replicate_permutations(self):
        first = joint_summary_moments(
            self.values, ridge_absolute=0.0, ridge_relative=0.0
        )
        second = joint_summary_moments(
            self.values[::-1, ::-1], ridge_absolute=0.0, ridge_relative=0.0
        )
        np.testing.assert_allclose(first.mean[::-1], second.mean)
        self.assertAlmostEqual(
            float(joint_summary_log_likelihood([2.0, 4.0], first)),
            float(joint_summary_log_likelihood([4.0, 2.0], second)),
            places=10,
        )

    def test_validation_and_singular_covariance(self):
        for values in ([], [[1.0, 2.0]], [[1.0, np.nan], [2.0, 3.0]], np.ones((2, 0))):
            with self.subTest(values=str(values)), self.assertRaises(ValueError):
                joint_summary_moments(values, ridge_absolute=0.0, ridge_relative=0.0)
        for absolute, relative in ((-1.0, 0.0), (0.0, -1.0), (np.inf, 0.0)):
            with (
                self.subTest(ridge=(absolute, relative)),
                self.assertRaises(ValueError),
            ):
                joint_summary_moments(
                    self.values, ridge_absolute=absolute, ridge_relative=relative
                )
        singular = joint_summary_moments(
            np.ones((5, 2)), ridge_absolute=0.0, ridge_relative=0.0
        )
        with self.assertRaisesRegex(ValueError, "singular"):
            joint_summary_log_likelihood([1.0, 1.0], singular)
        regularized = joint_summary_moments(
            np.ones((5, 2)), ridge_absolute=0.01, ridge_relative=0.0
        )
        self.assertTrue(
            np.isfinite(joint_summary_log_likelihood([1.0, 1.0], regularized))
        )
        with self.assertRaises(ValueError):
            joint_summary_log_likelihood([1.0], regularized)

    def test_malformed_moments_are_rejected(self):
        moments = joint_summary_moments(
            self.values, ridge_absolute=0.0, ridge_relative=0.0
        )
        with self.assertRaisesRegex(ValueError, "symmetric"):
            joint_summary_log_likelihood(
                [2.0, 4.0],
                moments._replace(covariance=moments.covariance.at[0, 1].set(0.0)),
            )
        with self.assertRaisesRegex(ValueError, "vector"):
            joint_summary_log_likelihood(
                [2.0, 4.0], moments._replace(mean=moments.mean[None, :])
            )

    def test_jit_and_gradient(self):
        def score(shift):
            moments = joint_summary_moments(
                jnp.asarray(self.values) + shift,
                ridge_absolute=0.01,
                ridge_relative=0.0,
            )
            return joint_summary_log_likelihood(jnp.array([2.0, 4.0]), moments)

        value = jax.jit(score)(jnp.array([0.0, 0.0]))
        np.testing.assert_allclose(value, score(jnp.array([0.0, 0.0])), rtol=1e-10)
        expected = np.linalg.solve(
            np.cov(self.values, rowvar=False) + 0.01 * np.eye(2),
            np.array([2.0, 4.0]) - self.values.mean(axis=0),
        )
        np.testing.assert_allclose(
            jax.jit(jax.grad(score))(jnp.zeros(2)), expected, rtol=1e-9
        )

    def test_traced_invalid_values_return_negative_infinity(self):
        @jax.jit
        def score(values, ridge):
            moments = joint_summary_moments(
                values, ridge_absolute=ridge, ridge_relative=0.0
            )
            return joint_summary_log_likelihood(jnp.array([2.0, 4.0]), moments)

        self.assertEqual(
            float(score(jnp.asarray(self.values).at[0, 0].set(jnp.nan), 0.01)), -np.inf
        )
        self.assertEqual(float(score(jnp.asarray(self.values), -0.00001)), -np.inf)


if __name__ == "__main__":
    unittest.main()
