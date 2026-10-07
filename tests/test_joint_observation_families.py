"""Linked continuous and multinomial observations against scalar quadrature."""

import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre
from scipy.stats import multinomial, norm

from bayes_vpop.integration import marginal_patient_log_likelihood
from bayes_vpop.observations import (patient_records, gaussian_patient_log_likelihood,
                                   multinomial_records, multinomial_patient_log_likelihood)


class JointObservationFamilyTests(unittest.TestCase):
    def test_linked_modalities_match_independent_quadrature_under_selection(self):
        nodes, weights = roots_legendre(80)
        p = (nodes+1)/2
        probability = np.column_stack([p/2, p/2, 1-p])
        counts = [[1, 1, 8], [4, 4, 2]]
        measurements = [.15, .85]
        continuous = gaussian_patient_log_likelihood(patient_records(np.array(measurements)[:, None]), p[:, None], .15)
        categorical = multinomial_patient_log_likelihood(multinomial_records(counts), probability)
        # Enrollment probability p gives selected population density 2p.
        selected_weights = weights*p
        actual = marginal_patient_log_likelihood(continuous+categorical, selected_weights)
        expected = [np.log(quad(lambda q: 2*q*norm.pdf(y, q, .15)*
                               multinomial.pmf(c, sum(c), [q/2, q/2, 1-q]), 0, 1,
                               epsabs=1e-12)[0]) for y, c in zip(measurements, counts)]
        np.testing.assert_allclose(actual, expected, atol=2e-5)
        unlinked = (marginal_patient_log_likelihood(continuous, selected_weights)
                    + marginal_patient_log_likelihood(categorical, selected_weights))
        self.assertGreater(np.max(np.abs(np.asarray(actual-unlinked))), .2)

    def test_missing_modality_leaves_the_observed_modality_unchanged(self):
        p = np.array([.2, .5, .8])
        categorical = multinomial_patient_log_likelihood(
            multinomial_records([[2, 1, 7]]), np.column_stack([p/2, p/2, 1-p]))
        continuous = gaussian_patient_log_likelihood(
            patient_records([[np.nan]], observed=[[False]]), p[:, None], .2)
        np.testing.assert_allclose(marginal_patient_log_likelihood(continuous+categorical),
                                   marginal_patient_log_likelihood(categorical))
        missing_counts = multinomial_patient_log_likelihood(
            multinomial_records([[np.nan, np.nan, np.nan]], observed=[False]),
            np.column_stack([p/2, p/2, 1-p]))
        observed = gaussian_patient_log_likelihood(patient_records([[.4]]), p[:, None], .2)
        np.testing.assert_allclose(marginal_patient_log_likelihood(observed+missing_counts),
                                   marginal_patient_log_likelihood(observed))


if __name__ == '__main__':
    unittest.main()
