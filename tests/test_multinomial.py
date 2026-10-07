import unittest

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import roots_legendre
from scipy.stats import multinomial

from bayes_vpop.observations import multinomial_records, multinomial_patient_log_likelihood
from bayes_vpop.integration import marginal_patient_log_likelihood


class MultinomialTests(unittest.TestCase):
    def test_matches_scipy_and_different_denominators(self):
        counts = [[2, 3, 5], [0, 1, 0]]
        probs = [[.2, .3, .5], [.1, .7, .2]]
        actual = multinomial_patient_log_likelihood(multinomial_records(counts), probs)
        expected = [[multinomial.logpmf(c, sum(c), p) for p in probs] for c in counts]
        np.testing.assert_allclose(actual, expected, atol=1e-5)

    def test_integrates_patient_counts_against_uniform_beta_population(self):
        nodes, weights = roots_legendre(32)
        p = (nodes + 1) / 2
        records = multinomial_records([[3, 7], [0, 10]])
        ll = multinomial_patient_log_likelihood(records, np.column_stack([p, 1-p]))
        # Beta(1,1)-binomial is uniform over the eleven possible counts.
        np.testing.assert_allclose(marginal_patient_log_likelihood(ll, weights), -np.log(11), atol=1e-5)

    def test_zero_probabilities_missing_and_invalid_vectors(self):
        records = multinomial_records([[0, 5], [2, 3], [np.nan, np.nan]], [True, True, False])
        result = multinomial_patient_log_likelihood(records, [[0., 1.], [.2, .2], [np.nan, 1.]])
        self.assertEqual(float(result[0, 0]), 0.)
        self.assertTrue(np.isneginf(result[1, 0]))
        self.assertTrue(np.isneginf(result[:2, 1:]).all())
        np.testing.assert_array_equal(result[2], 0.)

    def test_jit_gradient_matches_binomial_score(self):
        records = multinomial_records([[3, 7]])
        def loglik(logit):
            p = jax.nn.sigmoid(logit)
            return multinomial_patient_log_likelihood(records, jnp.array([[p, 1-p]]))[0, 0]
        score = jax.jit(jax.grad(loglik))(.4)
        np.testing.assert_allclose(score, 3 - 10 * jax.nn.sigmoid(.4), atol=1e-6)

    def test_rejects_partial_masks_and_invalid_counts(self):
        for counts in ([[1.5, 2]], [[-1, 2]], [[np.nan, 2]]):
            with self.assertRaises(ValueError):
                multinomial_records(counts)
        with self.assertRaises(ValueError):
            multinomial_records([[1, 2]], [[True, False]])


if __name__ == '__main__':
    unittest.main()
