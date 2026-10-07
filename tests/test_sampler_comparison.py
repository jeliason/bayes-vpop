"""Efficiency diagnostics must preserve dependence among ensemble walkers."""

import unittest

import numpy as np

from examples.compare_mixed_samplers import mean_efficiency


class SamplerComparisonTests(unittest.TestCase):
    def test_duplicating_correlated_walkers_does_not_inflate_information(self):
        independent = np.random.default_rng(31).normal(size=(4, 4000, 2))
        one = mean_efficiency(independent[:, None], 10., ensemble=True)
        duplicates = np.repeat(independent[:, None], 40, axis=1)
        many = mean_efficiency(duplicates, 10., ensemble=True)
        np.testing.assert_allclose(one['mean_mcse'], many['mean_mcse'], rtol=1e-12)
        np.testing.assert_allclose(one['mean_ess'], many['mean_ess'], rtol=1e-12)
        np.testing.assert_allclose(one['mean_ess'], [16000., 16000.], rtol=.3)

    def test_single_walker_and_independent_chain_diagnostics_agree(self):
        independent = np.random.default_rng(1).normal(size=(4, 400, 3))
        a = mean_efficiency(independent, 20.)
        b = mean_efficiency(independent[:, None], 20., ensemble=True)
        self.assertEqual(a, b)
        slow = mean_efficiency(independent, 40.)
        self.assertEqual(a['min_mean_ess_per_second'], 2 * slow['min_mean_ess_per_second'])


if __name__ == '__main__':
    unittest.main()
