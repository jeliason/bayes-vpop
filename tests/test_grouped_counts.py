"""Grouped counts, donor linkage and shared/hierarchical NumPyro composition."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpyro.infer.util import log_density
from scipy.integrate import quad
from scipy.special import expit, logsumexp, roots_legendre
from scipy.stats import beta, betabinom, binom, halfnorm, norm

from bayes_vpop.integration import marginal_patient_log_likelihood
from bayes_vpop.observations import (validate_binomial_counts, grouped_beta_binomial_patient_log_likelihood as grouped_ll)
from examples.grouped_counts import make_grouped_model


class GroupedCountTests(unittest.TestCase):
    def setUp(self):
        self.precision = jax.config.x64_enabled
        jax.config.update('jax_enable_x64', True)

    def tearDown(self):
        jax.config.update('jax_enable_x64', self.precision)

    def test_shared_and_donor_concentrations_match_scipy(self):
        y = np.array([[0, 2, 5], [7, 1, 0]])
        n = np.array([[4, 6, 5], [7, 4, 2]])
        counts = jnp.asarray(y)
        totals = jnp.asarray(n)
        validate_binomial_counts(counts, totals)
        p = np.array([.1, .45, .9])
        for kappa in (12., np.array([3., 40.])):
            k = np.broadcast_to(kappa, (2,))
            expected = np.array([[betabinom.logpmf(y[i], n[i], k[i]*q, k[i]*(1-q)).sum()
                                  for q in p] for i in range(2)])
            np.testing.assert_allclose(jax.jit(grouped_ll)(counts, totals, p, kappa), expected, atol=1e-10)
        np.testing.assert_allclose(grouped_ll(counts, totals, p, 12.), grouped_ll(counts, totals, p, [12., 12.]))
        patient_p = np.array([[.2, .3], [.6, .8]])
        actual = grouped_ll(counts, totals, patient_p, [5., 20.])
        expected = [[betabinom.logpmf(y[i], n[i], k*q, k*(1-q)).sum()
                     for q in patient_p[i]] for i, k in enumerate([5., 20.])]
        np.testing.assert_allclose(actual, expected, atol=1e-10)

    def test_roi_marginal_matches_integration_of_beta_and_binomial(self):
        counts = jnp.asarray([[0, 3, 8]])
        totals = jnp.asarray([[4, 6, 8]])
        validate_binomial_counts(counts, totals)
        p, kappa = .4, 8.
        expected = sum(np.log(quad(lambda q: binom.pmf(y, n, q)*beta.pdf(q, kappa*p, kappa*(1-p)),
                                   0, 1, epsabs=1e-12)[0]) for y, n in [(0, 4), (3, 6), (8, 8)])
        self.assertAlmostEqual(float(grouped_ll(counts, totals, [p], kappa)[0, 0]), expected, places=9)

    def test_group_before_integrating_matches_selected_population_quadrature(self):
        counts = jnp.asarray([[1, 2], [6, 7]])
        totals = jnp.asarray([[8, 8], [8, 8]])
        validate_binomial_counts(counts, totals)
        nodes, weights = roots_legendre(100)
        p, kappa = (nodes+1)/2, 15.
        actual = marginal_patient_log_likelihood(grouped_ll(counts, totals, p, kappa), weights*p)
        expected = [np.log(quad(lambda q: 2*q*np.prod(betabinom.pmf(y, [8, 8], kappa*q, kappa*(1-q))),
                                0, 1, epsabs=1e-12)[0]) for y in [[1, 2], [6, 7]]]
        np.testing.assert_allclose(actual, expected, atol=1e-9)
        unlinked = sum(marginal_patient_log_likelihood(grouped_ll(np.asarray(counts)[:, r:r+1], [[8], [8]], p, kappa), weights*p)
                       for r in range(2))
        self.assertGreater(float(jnp.max(jnp.abs(actual-unlinked))), .2)

    def test_missing_padding_and_zero_denominators_are_neutral(self):
        counts = jnp.asarray([[2, np.nan, 0], [np.nan, np.nan, 0]])
        totals = jnp.asarray([[5, np.nan, 0], [np.nan, np.nan, 0]])
        observed = jnp.asarray([[True, False, True], [False, False, True]])
        validate_binomial_counts(counts, totals, observed)
        actual = grouped_ll(counts, totals, [.4, .6], [10., np.nan], observed=observed)
        expected = grouped_ll([[2]], [[5]], [.4, .6], 10.)
        np.testing.assert_allclose(actual[0], expected[0], atol=1e-12)
        np.testing.assert_array_equal(actual[1], 0.)
        gradient = jax.jit(jax.grad(lambda k: grouped_ll(counts, totals, [.4], k, observed=observed).sum()))(jnp.array([10., np.nan]))
        self.assertTrue(np.isfinite(gradient).all())
        self.assertEqual(float(gradient[1]), 0.)

    def test_invalid_parameters_reject_only_informative_pairs(self):
        counts = jnp.asarray([[1], [0]])
        totals = jnp.asarray([[2], [0]])
        validate_binomial_counts(counts, totals)
        result = grouped_ll(counts, totals, [0., 1., -.2, np.nan, np.inf, .5], 10.)
        self.assertTrue(np.isneginf(result[0, :5]).all())
        self.assertTrue(np.isfinite(result[0, 5]))
        np.testing.assert_array_equal(result[1], 0.)
        for k in [0., -1., np.nan, np.inf]:
            result = grouped_ll(counts, totals, [.5], k)
            self.assertTrue(np.isneginf(result[0, 0]))
            self.assertEqual(float(result[1, 0]), 0.)

    def test_autodiff_matches_independent_finite_differences(self):
        counts = jnp.asarray([[2, 4]])
        totals = jnp.asarray([[7, 10]])
        validate_binomial_counts(counts, totals)
        def likelihood(x):
            return grouped_ll(counts, totals, jax.nn.sigmoid(x[:1]), jnp.exp(x[1]))[0, 0]
        x = np.array([-.3, np.log(12.)])
        def reference(z):
            p, k = expit(z[0]), np.exp(z[1])
            return betabinom.logpmf([2, 4], [7, 10], k*p, k*(1-p)).sum()
        h = 1e-5
        expected = [(reference(x+h*e)-reference(x-h*e))/(2*h) for e in np.eye(2)]
        np.testing.assert_allclose(jax.jit(jax.grad(likelihood))(x), expected, atol=1e-7)

    def test_large_concentration_approaches_binomial(self):
        counts = jnp.asarray([[2, 4]])
        totals = jnp.asarray([[7, 10]])
        validate_binomial_counts(counts, totals)
        result = grouped_ll(counts, totals, [.25, .6], 1e8)[0]
        expected = [binom.logpmf([2, 4], [7, 10], p).sum() for p in [.25, .6]]
        np.testing.assert_allclose(result, expected, atol=2e-6)

    def test_cell_totals_do_not_become_patient_replicates(self):
        small = grouped_ll([[1]], [[2]], [.5], 10.)
        large = grouped_ll([[50]], [[100]], [.5], 10.)
        self.assertEqual(small.shape, large.shape)
        self.assertNotAlmostEqual(float(large[0, 0]), float(small[0, 0]))

    def test_rejects_invalid_data_masks_and_shapes(self):
        for y, n in [([[1.2]], [[2]]), ([[-1]], [[2]]), ([[3]], [[2]]),
                     ([[1]], [[np.inf]]), ([[1]], [[2.5]]), ([[np.nan]], [[2]]),
                     ([1], [2]), ([[]], [[]]), ([[1]], [[2, 3]])]:
            with self.assertRaises(ValueError):
                validate_binomial_counts(y, n)
        for mask in ([[1]], [True]):
            with self.assertRaises(ValueError):
                validate_binomial_counts([[1]], [[2]], mask)
        counts = jnp.asarray([[1], [1]])
        totals = jnp.asarray([[2], [2]])
        validate_binomial_counts(counts, totals)
        for p, k in [(.5, 10.), ([], 10.), ([[.5], [.5], [.5]], 10.),
                     ([[[.5]]], 10.), ([.5], [10.]), ([.5], [[10.], [10.]])]:
            with self.assertRaises(ValueError):
                grouped_ll(counts, totals, p, k)

    def test_numpyro_modes_match_explicit_joint_density(self):
        counts = jnp.asarray([[1, 2], [3, 4]])
        totals = jnp.asarray([[5, 5], [5, 5]])
        validate_binomial_counts(counts, totals)
        bank = np.array([-1., -.2, .4, 1.2])
        values = {'z_mu': jnp.array([.2]), 'z_w': jnp.array([-.3]), 'log_kappa_mean': jnp.log(15.)}
        p = expit(.6*.2+.6*np.exp(.35*-.3)*bank)
        base_prior = norm.logpdf(.2)+norm.logpdf(-.3)+norm.logpdf(np.log(15.), np.log(20.), 1.)
        for mode in ['shared', 'hierarchical']:
            params, prior = dict(values), base_prior
            kappa = np.repeat(15., 2)
            if mode == 'hierarchical':
                params.update(log_kappa_sd=.4, kappa_offset=jnp.array([-.5, .8]))
                prior += halfnorm.logpdf(.4, scale=.5)+norm.logpdf([-.5, .8]).sum()
                kappa *= np.exp(.4*np.array([-.5, .8]))
            expected = prior + sum(logsumexp([
                betabinom.logpmf(y, [5, 5], k*q, k*(1-q)).sum() for q in p])-np.log(len(p))
                for y, k in zip([[1, 2], [3, 4]], kappa))
            actual, trace = log_density(make_grouped_model(counts, totals, bank, mode), (), {}, params)
            self.assertAlmostEqual(float(actual), expected, places=9)
            np.testing.assert_allclose(trace['kappa']['value'], kappa if mode == 'hierarchical' else 15.)
        # At zero between-donor spread, all offsets yield exactly the shared likelihood.
        params = dict(values, log_kappa_sd=0., kappa_offset=jnp.array([-2., 3.]))
        _, trace = log_density(make_grouped_model(counts, totals, bank, 'hierarchical'), (), {}, params)
        np.testing.assert_allclose(trace['kappa']['value'], [15., 15.])


if __name__ == '__main__':
    unittest.main()
