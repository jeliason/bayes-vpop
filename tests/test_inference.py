import unittest

import jax.numpy as jnp
import numpy as np

from bayes_vpop.reduction import rank_for_fraction
from bayes_vpop.likelihood import (
    joint_log_likelihood,
    log_likelihood,
    population_statistics,
    sample_statistics,
)


class SmallInferenceTest(unittest.TestCase):
    def setUp(self):
        self.y = jnp.asarray([[1.0], [2.0], [3.0], [4.0]])
        self.specifications = [
            {"column": 0, "kind": "mean", "q": None},
            {"column": 0, "kind": "sd", "q": None},
            {"column": 0, "kind": "median", "q": None},
            {"column": 0, "kind": "quantile", "q": .25},
            {"column": 0, "kind": "iqr", "q": None},
        ]

    def test_population_statistics(self):
        observed = np.asarray(population_statistics(self.y, self.specifications))
        expected = [2.5, np.std(np.arange(1, 5)), 2.5, 1.75, 1.5]
        np.testing.assert_allclose(observed, expected)

    def test_sample_statistics(self):
        index = jnp.asarray([[0, 1, 2, 3], [0, 0, 2, 2]])
        observed = np.asarray(sample_statistics(
            self.y, index, self.specifications
        ))
        self.assertEqual(observed.shape, (2, 5))
        np.testing.assert_allclose(observed[0, [0, 2, 3, 4]], [2.5, 2.5, 1.75, 1.5])

    def test_joint_likelihood_matches_independent_blocks(self):
        cohort = {
            "observed": jnp.asarray([2.5]),
            "statistics": [self.specifications[0]],
        }
        index = jnp.asarray([[0, 1], [2, 3], [0, 3]])
        separate = log_likelihood(self.y, [cohort], [index], "finite")
        joint = joint_log_likelihood(self.y, [cohort], [index], jnp.zeros((1, 1)))
        np.testing.assert_allclose(joint, separate, rtol=1e-6)

    def test_rank_for_fraction(self):
        self.assertEqual(rank_for_fraction([3, 1], .90), 1)
        self.assertEqual(rank_for_fraction([3, 1], .99), 2)


if __name__ == "__main__":
    unittest.main()
